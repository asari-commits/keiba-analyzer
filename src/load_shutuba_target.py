"""
Targetソフトの出馬表エクスポートCSV（1ファイル形式）を読み込み、
predict_both_from_df() に渡せる形式に変換する。

Targetエクスポート列:
  場所, Ｒ, レース名, 芝ダ, 距離, R印1, 枠番, 馬番, B, 馬印1-4,
  馬名, Ｃ, 性別, 年齢, 騎手, 斤量, 所属, 調教師, 本賞金, 収得賞金,
  馬主, 生産者, 種牡馬, 母名, 母父名, 毛色, 騎手誕生日(歳), 調教師誕生日(歳)
"""
import re
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd


def _infer_class_num(race_name: str) -> float:
    """レース名からクラス番号を推定（master.csvと同一基準）"""
    s = str(race_name)
    if any(x in s for x in ['G1', 'Ｇ１', '(G1)', '（G1）']): return 9.0
    if any(x in s for x in ['G2', 'Ｇ２', '(G2)', '（G2）']): return 8.0
    if any(x in s for x in ['G3', 'Ｇ３', '(G3)', '（G3）']): return 7.0
    if any(x in s for x in ['(L)', '（L）', '（Ｌ）', 'Listed', 'リステッド']): return 6.0
    if any(x in s for x in ['3勝', '1600万']): return 4.0
    if any(x in s for x in ['2勝', '1000万']): return 3.0
    if any(x in s for x in ['1勝', '500万']): return 2.0
    if '未勝利' in s: return 1.0
    if '新馬' in s: return 0.0
    if any(x in s for x in ['オープン', 'OP', '特別']): return 5.0
    return float('nan')

# 場所名 → Target風開催文字略称（parse_venue が r'\d+([^\d])' で読める形式に変換）
VENUE_ABBR = {
    '東京': '東', '中山': '中', '京都': '京', '阪神': '阪',
    '中京': '名', '小倉': '小', '新潟': '新', '福島': '福',
    '函館': '函', '札幌': '札',
}


def _infer_date(filepath: str | Path) -> str:
    """
    ファイル名から日付を推定。
    例: '0621.csv' → '20260621'
        '20260621.csv' → '20260621'
    """
    stem = Path(filepath).stem
    today_year = datetime.today().strftime('%Y')

    # 8桁ならそのまま
    if re.fullmatch(r'\d{8}', stem):
        return stem
    # 4桁 MMDD → 今年を付与
    if re.fullmatch(r'\d{4}', stem):
        return today_year + stem
    # 6桁 YYYYMM or MMDDXX など → 最初の8桁を使う
    m = re.search(r'(\d{8})', stem)
    if m:
        return m.group(1)
    # 4桁以上の数字があれば今年 + MMDD
    m = re.search(r'(\d{4})', stem)
    if m:
        return today_year + m.group(1)

    return today_year + '0101'  # フォールバック


def load_shutuba_target(filepath: str | Path | None = None,
                        date_str: str = None,
                        file_bytes: bytes = None,
                        filename: str = None) -> pd.DataFrame:
    """
    Targetの出馬表エクスポートCSVを読み込み、
    master.csv互換（+ 日付/開催 付き）のDataFrameを返す。

    Parameters
    ----------
    filepath  : CSVファイルパス（ローカル読み込み用）
    date_str  : 'YYYYMMDD' 形式。省略するとファイル名から推定。
    file_bytes: バイト列（Streamlitアップローダー用）
    filename  : アップロード元のファイル名（日付推定に使用）
    """
    import io

    if file_bytes is not None:
        # Streamlit アップロード経由：バイト列を直接 pandas に渡す
        src_name = filename or 'upload.csv'
        if date_str is None:
            date_str = _infer_date(src_name)
        df = pd.read_csv(io.BytesIO(file_bytes), encoding='cp932',
                         low_memory=False, dtype=str)
    else:
        filepath = Path(filepath)
        if date_str is None:
            date_str = _infer_date(filepath)
        df = pd.read_csv(filepath, encoding='cp932', low_memory=False, dtype=str)
    # 見出し行なしで書き出されたCSV: 1頭目のデータ（'中山' 等）が列名として消費されて
    # しまうので、見出しなしとして読み直す（列は下の固定位置で取得する）。
    if str(df.columns[0]).strip() in VENUE_ABBR:
        src = io.BytesIO(file_bytes) if file_bytes is not None else filepath
        df = pd.read_csv(src, encoding='cp932', low_memory=False, dtype=str, header=None)
    df = df.fillna('')

    # ── 列位置で確実にアクセス（列名の文字化けを回避）────────────────
    # Streamlit 経由では cp932 の日本語列名が文字化けする場合があるため、
    # デバッグで確認した列インデックスを使って直接取得する。
    # Target出馬表エクスポートの固定列レイアウト:
    #  0:場所  1:Ｒ  2:レース名  3:芝ダ  4:距離
    #  6:枠番  7:馬番  8:B  13:馬名  15:性別  16:年齢
    #  17:騎手  18:斤量  20:調教師  25:種牡馬  26:母名  27:母父名
    ncols = len(df.columns)

    def _col(idx, fallback=''):
        """列インデックスで Series を取得。範囲外なら空 Series"""
        if idx is None or idx >= ncols:
            return pd.Series([fallback] * len(df), dtype=str)
        return df.iloc[:, idx]

    def _named(names, idx, fallback=''):
        """まず列名（複数候補）で取得し、無ければ列インデックスにフォールバック。
        Target出馬表は書き出し設定で列の増減（人気・単オッズ等の有無）があり、
        固定インデックスだと馬名以降がズレるため、名前優先で確実に対応付ける。"""
        if isinstance(names, str):
            names = [names]
        for nm in names:
            if nm in df.columns:
                return df[nm]
        return _col(idx, fallback)

    out = pd.DataFrame({
        '_venue_raw': _named(['場所', '開催', '場'], 0),
        'Ｒ':         _named(['Ｒ', 'R'], 1),
        'レース名':   _named(['レース名'], 2),
        '芝・ダ':     _named(['芝ダ', '芝・ダ', 'トラック'], 3),
        '距離':       _named(['距離'], 4),
        '枠番':       _named(['枠番', '枠'], 6),
        '馬番':       _named(['馬番'], 7),
        'B':          _named(['B'], 8),
        '馬名':       _named(['馬名'], 13),
        '性別':       _named(['性別', '性'], 15),
        '年齢':       _named(['年齢', '齢'], 16),
        '騎手':       _named(['騎手'], 17),
        '斤量':       _named(['斤量'], 18),
        '調教師':     _named(['調教師'], 20),
        '種牡馬':     _named(['種牡馬'], 25),
        '母名':       _named(['母名', '母'], 26),
        '母父馬':     _named(['母父名', '母父', '母父馬'], 27),
        # CSVに人気・単勝オッズがあれば取り込む（無ければ空→NaN）。表示・EV判定用。
        '_ninki_raw': _named(['人気'], None, ''),
        '_odds_raw':  _named(['単オッズ', '単勝オッズ', 'オッズ'], None, ''),
    })
    df = out

    # ── 日付・開催コード付与 ────────────────────────────────────────
    df['日付'] = date_str

    def make_kaisai(v):
        abbr = VENUE_ABBR.get(str(v).strip(), str(v).strip()[:1])
        return f'1{abbr}1'

    df['開催'] = df['_venue_raw'].apply(make_kaisai)
    df = df.drop(columns=['_venue_raw'])

    # ── 型変換 ───────────────────────────────────────────────────────
    from date_utils import to_dt
    df['日付_dt'] = to_dt(df['日付'])  # 6桁/8桁どちらでも安全に解釈
    df['Ｒ']      = pd.to_numeric(df['Ｒ'], errors='coerce')
    df['距離']    = pd.to_numeric(df['距離'], errors='coerce')
    df['年齢']    = pd.to_numeric(df['年齢'], errors='coerce')
    df['斤量']    = pd.to_numeric(
        df['斤量'].astype(str).str.extract(r'(\d+\.?\d*)')[0], errors='coerce')
    df['芝・ダ']  = df['芝・ダ'].astype(str).str.strip().str[:1]
    _ZEN = str.maketrans('０１２３４５６７８９', '0123456789')
    df['枠番']    = pd.to_numeric(df['枠番'].astype(str).str.translate(_ZEN), errors='coerce')
    df['馬番']    = pd.to_numeric(df['馬番'].astype(str).str.translate(_ZEN), errors='coerce')

    # クラス_num をレース名から推定（master.csvのクラス_numと同一基準）
    df['クラス_num'] = df['レース名'].apply(_infer_class_num)

    # 人気・単勝オッズをCSVから取り込む（あれば）。人気はモデル入力ではなく表示・EV用。
    df['人気'] = pd.to_numeric(df['_ninki_raw'], errors='coerce')
    _odds = pd.to_numeric(
        df['_odds_raw'].astype(str).str.replace(r'[^0-9.]', '', regex=True).replace('', np.nan),
        errors='coerce')
    # 出馬表段階でオッズ/人気が入っていれば、ライブ列に載せて表示・EV判定に連動させる。
    # （空なら NaN のまま＝アプリ側の「オッズ取得」やフォールバックに委ねる）
    df['単勝オッズ_live'] = _odds
    df['人気_live'] = df['人気']
    df = df.drop(columns=['_ninki_raw', '_odds_raw'])

    # 結果列はすべて NaN（未来レースのため）。人気はCSV値を活かすので含めない。
    for col in ['着順', '走破タイム', '走破秒', '着順_num', '着差', '単勝配当', '複勝配当',
                '馬体重', '上3F地点差']:
        df[col] = np.nan

    # 馬名が空の行（ヘッダー行・区切り行）を除外
    df = df[df['馬名'].astype(str).str.strip() != ''].copy()
    df = df.reset_index(drop=True)

    return df


def load_shutuba_targets(filepaths: list, date_strs: list = None) -> pd.DataFrame:
    """
    複数の出馬表CSVを結合して返す。
    date_strs を省略するとファイル名から推定。
    """
    frames = []
    for i, fp in enumerate(filepaths):
        d = date_strs[i] if date_strs and i < len(date_strs) else None
        frames.append(load_shutuba_target(fp, date_str=d))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_maesou_target(file_bytes: bytes = None, filename: str = None,
                        filepath=None) -> pd.DataFrame:
    """
    Target 前走エクスポートCSV を読み込み、merge_maesou_into_shutuba() でマージできる形式に変換。

    戻り値列（features.py の add_previous_race_features が読む名前に揃える）:
      _merge_key, 馬名S, 間隔, 前走着順, 前走人気, 前走着差タイム,
      前走頭数, 前距離, 前芝・ダ, 前走馬場状態, 前走斤量,
      前2角, 前3角, 前4角

    列位置（デバッグで確認済み）:
      [0]  場R         venue_abbr + R_num (e.g. '函1')
      [4]  馬番
      [9]  馬名S
      [12] 間隔
      [14] 前芝ダ       → 前芝・ダ
      [15] 前距離
      [19] 前馬場状態    → 前走馬場状態
      [21] 前頭数        → 前走頭数
      [23] 前人気        → 前走人気
      [24] 前着順 (全角) → 前走着順
      [25] 前着差        → 前走着差タイム
      [27] 前斤量        → 前走斤量
      [36] 前通過2       → 前2角
      [37] 前通過3       → 前3角
      [38] 前通過4       → 前4角
    """
    import io, re as _re

    def _read(**kw):
        src = io.BytesIO(file_bytes) if file_bytes is not None else filepath
        return pd.read_csv(src, encoding='cp932', dtype=str, low_memory=False, **kw)

    df = _read()
    # 見出し行なしで書き出されたCSV: 1頭目のデータ（'中1' 等）が列名として消費されて
    # しまうので、見出しなしとして読み直す（列は固定位置で取得する）。
    if _re.fullmatch(r'[札函福新東中名京阪小]\s*\d{1,2}', str(df.columns[0]).strip()):
        df = _read(header=None)
    df = df.fillna('')

    # ファイル名から当該開催日(YYYYMMDD)を推定（複数日を同時マージした際の
    # 会場+R+馬番キー衝突＝クロス結合による行膨張を防ぐため）。
    _name_for_date = filename or (str(filepath) if filepath is not None else '')
    _mdate = _re.search(r'(\d{8})', str(_name_for_date))
    _mae_date = _mdate.group(1) if _mdate else ''

    ncols = len(df.columns)

    def _c(idx):
        if idx is None or idx >= ncols:
            return pd.Series([''] * len(df), dtype=str)
        return df.iloc[:, idx].astype(str).str.strip()

    def _field(names, idx):
        """列名（候補）優先で取得し、無ければ固定インデックスにフォールバック。
        出馬表ローダ(_named)と同方針。Targetのテンプレ変更で列がズレても
        名前が一致すれば正しく対応付く（固定indexのみの静かな誤読を防ぐ）。"""
        if isinstance(names, str):
            names = [names]
        for nm in names:
            if nm in df.columns:
                return df[nm].astype(str).str.strip()
        return _c(idx)

    # 場R '函1' → venue_abbr='函', r_num=1
    venue_r = _field(['場 R', '場R'], 0)
    venue_abbr = venue_r.str[:1]
    r_num = pd.to_numeric(venue_r.str.extract(r'(\d+)')[0], errors='coerce').fillna(0).astype(int)
    umaban = pd.to_numeric(_field(['馬番'], 4), errors='coerce').fillna(0).astype(int)

    # マージキー: '函1_3' (venue_abbr + R_num + '_' + 馬番)
    # 枠順確定前（馬番='未'）は馬番が無いので、馬名で対応付ける（'函1_N馬名'）。
    _uma_key = umaban.astype(str).where(umaban > 0, 'N' + _name_key(_field(['馬名S', '馬名'], 9)))
    merge_key = venue_abbr + r_num.astype(str) + '_' + _uma_key

    # 前着順: '７着' → 7
    tr = str.maketrans('０１２３４５６７８９', '0123456789')
    chaku_raw = _field(['前着順', '前走着順'], 24).str.translate(tr).str.extract(r'(\d+)')[0]

    out = pd.DataFrame({
        '_merge_key':     merge_key,
        '_mae_date':      _mae_date,
        '馬名S':           _field(['馬名S', '馬名'], 9),
        '間隔':            pd.to_numeric(_field(['間隔'], 12), errors='coerce'),
        '前走着順':        pd.to_numeric(chaku_raw, errors='coerce'),
        '前走人気':        pd.to_numeric(_field(['前人気', '前走人気'], 23), errors='coerce'),
        '前走着差タイム':  pd.to_numeric(_field(['前着差', '前走着差タイム'], 25), errors='coerce'),
        '前走頭数':        pd.to_numeric(_field(['前頭数', '前走頭数'], 21), errors='coerce'),
        '前距離':          pd.to_numeric(_field(['前距離'], 15), errors='coerce'),
        '前芝・ダ':        _field(['前芝ダ', '前芝・ダ'], 14),
        '前走馬場状態':    _field(['前馬場状態', '前走馬場状態'], 19),
        '前走斤量':        pd.to_numeric(_field(['前斤量', '前走斤量'], 27), errors='coerce'),
        '前2角':           pd.to_numeric(_field(['前通過2', '前2角'], 36), errors='coerce'),
        '前3角':           pd.to_numeric(_field(['前通過3', '前3角'], 37), errors='coerce'),
        '前4角':           pd.to_numeric(_field(['前通過4', '前4角'], 38), errors='coerce'),
    })

    out = out[out['馬名S'].astype(str).str.strip() != ''].reset_index(drop=True)

    # ── サニティチェック: 列ズレの静かな誤読を検知して警告 ──
    if len(out):
        _warn = []
        _chk = out['前走着順'].dropna()
        if len(_chk) and ((_chk >= 1) & (_chk <= 18)).mean() < 0.5:
            _warn.append('前走着順が着順らしくない')
        _dist = out['前距離'].dropna()
        if len(_dist) and ((_dist >= 800) & (_dist <= 3600)).mean() < 0.5:
            _warn.append('前距離が距離らしくない')
        # 馬名Sが数値ばかり＝別列を掴んでいる疑い
        _numlike = out['馬名S'].astype(str).str.fullmatch(r'[\d.]+').mean()
        if _numlike > 0.5:
            _warn.append('馬名Sが数値列の疑い')
        if _warn:
            print(f"⚠️ 前走CSVの列対応に懸念: {', '.join(_warn)}。"
                  "Targetのエクスポート列レイアウトが変わった可能性があります（前走特徴量が不正確になり得ます）。")

    return out


def _name_key(s: pd.Series) -> pd.Series:
    """結合用の馬名正規化。出馬表は外国産'*'・地方'$'等の印が先頭に付き、前走CSVの馬名Sには付かない。"""
    return s.astype(str).str.strip().str.lstrip('*＊$＄□○◇〇').str.strip()


def merge_maesou_into_shutuba(shutuba_df: pd.DataFrame,
                               maesou_df: pd.DataFrame) -> pd.DataFrame:
    """
    出馬表DataFrameに前走データをマージ。
    既存列はNaNの場合のみ前走データで補完。

    マージキー: venue_abbr + R_num + '_' + 馬番
      shutuba 側: '1函1'→'函' + R + '_' + 馬番
      maesou  側: load_maesou_target() の _merge_key 列
    """
    df = shutuba_df.copy()
    mz_df = maesou_df.copy()

    kai_abbr = df['開催'].astype(str).str.extract(r'\d+([^\d])')[0].fillna('')
    r_str   = pd.to_numeric(df['Ｒ'],   errors='coerce').fillna(0).astype(int).astype(str)
    _uma = pd.to_numeric(df['馬番'], errors='coerce').fillna(0).astype(int)
    # 馬番未確定（枠順発表前）の馬は馬名で結合（前走側も同じ規則でキーを作る）。
    # 馬番0のまま結合すると同じレースの全馬が同じ前走データを受け取ってしまう。
    uma_str = _uma.astype(str).where(_uma > 0, 'N' + _name_key(df['馬名']))
    _base_key = kai_abbr + r_str + '_' + uma_str

    # 複数日を同時にアップロードすると「会場+R+馬番」キーが日付をまたいで衝突し、
    # 左結合がクロスして行が膨張（＝前走特徴量の汚染＋頭数水増しで信頼度が激減）する。
    # 前走側に日付(_mae_date)があり出馬表に日付列がある場合のみ、日付付きキーで結合する。
    _use_date = ('_mae_date' in mz_df.columns and '日付' in df.columns
                 and mz_df['_mae_date'].astype(str).str.len().gt(0).any())
    if _use_date:
        df['_merge_key'] = df['日付'].astype(str) + '#' + _base_key
        mz_df['_merge_key'] = mz_df['_mae_date'].astype(str) + '#' + mz_df['_merge_key'].astype(str)
    else:
        df['_merge_key'] = _base_key

    maesou_cols = [c for c in mz_df.columns if c not in ('馬名S', '_mae_date')]

    # 防御的措置: 前走側キーが万一重複していても左結合で行が膨張しないよう先頭のみ残す。
    mz_df = mz_df.drop_duplicates(subset=['_merge_key'], keep='first')

    merged = df.merge(
        mz_df[maesou_cols],
        on='_merge_key',
        how='left',
        suffixes=('', '_mz')
    )

    # 衝突列: 元がNaNの場合のみ前走値で埋める
    data_cols = [c for c in maesou_cols if c != '_merge_key']
    for col in data_cols:
        mz = col + '_mz'
        if mz in merged.columns:
            if col in merged.columns:
                merged[col] = merged[col].where(merged[col].notna(), merged[mz])
            else:
                merged[col] = merged[mz]
            merged = merged.drop(columns=[mz])

    merged = merged.drop(columns=['_merge_key'], errors='ignore')
    return merged


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    df = load_shutuba_target(r'C:\Users\asari\Downloads\0621.csv')
    print(f'読み込み: {len(df)}頭')
    print(df[['日付', '開催', 'Ｒ', '馬名', '騎手', '斤量', '芝・ダ', '距離']].head(10).to_string())
    print('\n開催値ユニーク:', df['開催'].unique())
