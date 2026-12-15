# -*- coding: utf-8 -*-
"""
アプリでオッズを取得したときの人気を、Googleスプレッドシートに残す。

保存先は馬ノートと同じスプレッドシートの「odds_log」タブ（無ければ作る）。
既存の race_notes タブには触れない。1回の取得 × 1レース ＝ 1行（追記のみ）。

  列: date8, venue, r, ts（取得日時 JST）, pops（{馬番: 人気} のJSON）, odds（{馬番: 単勝オッズ}）

回収率トラッキングでは、レースごとに「レース当日までの最後の取得」の人気と、記録して
おいたモデルスコアから、実際に画面に出ていた人気補正◎を求め直す（発走時刻は記録して
いないため、当日の発走後に取り直した場合はほぼ確定オッズになる）。

Streamlit Cloud はアプリが休止するとファイルが消えるため、シートに置いて永続化する。
secrets（gcp_service_account / race_notes_sheet）が無い環境では何もしない。
"""
import datetime as _dt
import json
import threading
import time

import pandas as pd

WS_TITLE = "odds_log"
COLS = ["date8", "venue", "r", "ts", "pops", "odds"]
_JST = _dt.timezone(_dt.timedelta(hours=9))
_state = {"ws": None, "df": None, "t": 0.0, "err": ""}
_lock = threading.Lock()


def _get_ws():
    if _state["ws"] is not None:
        return _state["ws"]
    import gspread
    from google.oauth2.service_account import Credentials
    import sheets_store as ss

    creds = Credentials.from_service_account_info(ss._load_sa_info(), scopes=ss._SCOPES)
    client = gspread.authorize(creds)
    ref = ss._get_secret("race_notes_sheet")
    if not ref:
        raise KeyError("race_notes_sheet が secrets にありません。")
    sh = client.open_by_key(ss._sheet_key(ref))
    try:
        ws = sh.worksheet(WS_TITLE)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=WS_TITLE, rows=1000, cols=len(COLS))
        ws.update([COLS], value_input_option="RAW")
    if not ws.row_values(1):
        ws.update([COLS], value_input_option="RAW")
    _state["ws"] = ws
    return ws


def enabled() -> bool:
    try:
        import sheets_store as ss
        return ss.configured()
    except Exception:
        return False


def last_error() -> str:
    return _state.get("err", "")


def _rows(date8, venue, races: dict) -> list:
    ts = _dt.datetime.now(_JST).strftime("%Y-%m-%d %H:%M:%S")
    out = []
    for r, od in races.items():
        if od is None or len(od) == 0 or "馬番" not in od.columns or "単勝オッズ" not in od.columns:
            continue
        u = pd.to_numeric(od["馬番"], errors="coerce")
        o = pd.to_numeric(od["単勝オッズ"], errors="coerce")
        p = pd.to_numeric(od["人気"], errors="coerce") if "人気" in od.columns else pd.Series(pd.NA, index=od.index)
        if p.notna().sum() == 0:
            p = o.rank(method="min")           # 人気が無ければオッズ順（アプリの表示と同じ）
        ok = u.notna() & o.notna()
        if ok.sum() == 0:
            continue
        pops = {str(int(a)): int(b) for a, b in zip(u[ok], p[ok]) if pd.notna(b)}
        odds = {str(int(a)): float(b) for a, b in zip(u[ok], o[ok])}
        out.append([str(date8), str(venue), int(r), ts,
                    json.dumps(pops, ensure_ascii=False), json.dumps(odds, ensure_ascii=False)])
    return out


def append_races(date8, venue, races: dict) -> int:
    """races = {R: DataFrame[馬番, 単勝オッズ, 人気]} をシートに追記する。戻り値は行数。"""
    import sheets_store as ss
    rows = _rows(date8, venue, races)
    if not rows:
        return 0
    with _lock:
        ws = _get_ws()
        ss._with_retry(lambda: ws.append_rows(rows, value_input_option="RAW"))
        _state["df"] = None
    return len(rows)


def append_async(date8, venue, races: dict) -> None:
    """画面を待たせないよう別スレッドで追記する（失敗しても画面には影響させない）。"""
    if not enabled():
        return
    races = {r: (od.copy() if od is not None else None) for r, od in races.items()}

    def _run():
        try:
            append_races(date8, venue, races)
            _state["err"] = ""
        except Exception as e:      # noqa: BLE001
            _state["err"] = str(e)

    threading.Thread(target=_run, daemon=True).start()


def read_log(ttl: float = 300.0) -> pd.DataFrame:
    """シート全行（COLS）。ttl 秒キャッシュ。未設定・失敗時は空。"""
    now = time.time()
    if _state["df"] is not None and now - _state["t"] < ttl:
        return _state["df"]
    if not enabled():
        return pd.DataFrame(columns=COLS)
    try:
        ws = _get_ws()
        df = pd.DataFrame(ws.get_all_records())
        for c in COLS:
            if c not in df.columns:
                df[c] = ""
        df = df[COLS].astype(str)
        _state["err"] = ""
    except Exception as e:          # noqa: BLE001
        _state["err"] = str(e)
        return pd.DataFrame(columns=COLS)
    _state["df"], _state["t"] = df, now
    return df


def latest_pops(log: pd.DataFrame) -> dict:
    """{(date8, 競馬場正式名, R): (取得日時, {馬番(int): 人気})}。同じレースは最後の取得を採る。"""
    from result_tracker import normalize_venue
    if log is None or log.empty:
        return {}
    d = log.copy()
    d["_r"] = pd.to_numeric(d["r"], errors="coerce")
    d = d[d["_r"].notna()].sort_values("ts")
    out = {}
    for _, x in d.iterrows():
        d8 = "".join(ch for ch in str(x["date8"]) if ch.isdigit())
        d8 = "20" + d8 if len(d8) == 6 else d8
        # レース翌日以降の取得（後から見返したとき）は確定オッズなので使わない
        if str(x["ts"])[:10].replace("-", "") > d8:
            continue
        try:
            pops = {int(k): int(v) for k, v in json.loads(x["pops"]).items()}
        except Exception:
            continue
        if pops:
            out[(d8, normalize_venue(x["venue"]), int(x["_r"]))] = (str(x["ts"]), pops)
    return out
