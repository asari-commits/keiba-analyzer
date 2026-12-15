# -*- coding: utf-8 -*-
"""
学習方式の比較（本番モデルは書き換えない）。

旧方式（現行 train.py）:
  直近5年のうち最後の20%の日付を検証用に取り分け、残り80%で学習。
  検証の ndcg@1/3/5 のどれかが50ラウンド改善しなければ打ち切り → 木の本数が週ごとにぶれる。
  しかも最新の約1年は学習に使われない。
新方式:
  木の本数を固定（事前に、比較期間より前のデータだけで決める）し、直近5年の全データで学習。

比較: 直近 N 開催週それぞれについて「その週の前日までのデータ」で両方式を学習し、
その週のレースを予測（前向き検証）。さらに翌週も予測して、隣り合う週のモデルで
◎がどれだけ入れ替わるか（＝ぶれ）を測る。

  python analysis/train_stability_ab.py [--weeks 10]
"""
import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

from features import build_features, filter_recent_years, FEATURE_COLS, TARGET_COL  # noqa: E402
from train import PARAMS_NORMAL, PARAMS_ANABA, ANABA_FEATURE_COLS, make_label, \
    NUM_ROUNDS, EARLY_STOPPING, TEST_RATIO  # noqa: E402
from pred_utils import blended_score  # noqa: E402

OUT = ROOT / "analysis" / "out"


def _pay(v):
    s = str(v).replace(",", "").strip()
    if s in ("", "nan", "None") or s.startswith("("):
        return 0.0
    try:
        return float(s)
    except Exception:
        return 0.0


def _ds(df, cols, ref=None):
    return lgb.Dataset(df[cols].fillna(0).astype(float), label=df["_label"].values,
                       group=df.groupby("_rk", sort=False).size().values,
                       feature_name=cols, reference=ref)


def fit_old(tr, cols, params):
    dates = sorted(tr["日付_dt"].unique())
    sd = dates[int(len(dates) * (1 - TEST_RATIO))]
    a, b = tr[tr["日付_dt"] < sd], tr[tr["日付_dt"] >= sd]
    da = _ds(a, cols)
    db = _ds(b, cols, da)
    m = lgb.train(params, da, num_boost_round=NUM_ROUNDS, valid_sets=[da, db],
                  valid_names=["train", "valid"],
                  callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)])
    return m


def fit_new(tr, cols, params, rounds):
    return lgb.train(params, _ds(tr, cols), num_boost_round=rounds)


def pick_rounds(feat, cols, params, c0, folds=3, block_days=84):
    """c0 より前のデータだけで木の本数を決める。12週ずつの検証ブロックを3つ取り、
    ndcg@3 だけを見て（100ラウンド我慢）最良の本数を平均する。"""
    p = {**params, "ndcg_eval_at": [3]}
    its = []
    for k in range(folds):
        v_end = c0 - pd.Timedelta(days=block_days * k)
        v_start = v_end - pd.Timedelta(days=block_days)
        tr = feat[(feat["日付_dt"] < v_start) & (feat["日付_dt"] >= v_start - pd.DateOffset(years=5))]
        va = feat[(feat["日付_dt"] >= v_start) & (feat["日付_dt"] < v_end)]
        da = _ds(tr, cols)
        db = _ds(va, cols, da)
        m = lgb.train(p, da, num_boost_round=1500, valid_sets=[db], valid_names=["valid"],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        its.append(m.best_iteration)
        print(f"    fold{k}: 検証 {v_start.date()}〜{v_end.date()} → 最良 {m.best_iteration} 本", flush=True)
    return int(round(np.mean(its))), its


def score_week(W, s, tag):
    """W: その週の行（chk, pop, tanp, fukup, _rk）。s: スコア。◎とブレンド◎の成績。"""
    W = W.assign(s=s)
    rows = []
    for rk, g in W.groupby("_rk"):
        if g["chk"].notna().sum() < 5:
            continue
        i_m = g["s"].idxmax()
        b = blended_score(g["s"], g["pop"])
        i_b = b.idxmax() if b is not None else i_m
        e = np.exp(g["s"] - g["s"].max())
        top_p = float(e.max() / e.sum())
        for kind, i in (("model", i_m), ("blend", i_b)):
            c = g.loc[i, "chk"]
            rows.append({"tag": tag, "rk": rk, "kind": kind, "horse": g.loc[i, "馬名"],
                         "win": c == 1, "plc": pd.notna(c) and c <= 3,
                         "tan": g.loc[i, "tanp"] if c == 1 else 0.0,
                         "fuku": g.loc[i, "fukup"] if pd.notna(c) and c <= 3 else 0.0,
                         "top_p": top_p})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()

    m = pd.read_parquet(ROOT / "data" / "processed" / "master.parquet")
    m["日付_dt"] = pd.to_datetime(m["日付_dt"], errors="coerce")
    feat = build_features(filter_recent_years(m), verbose=False)
    feat["日付_dt"] = pd.to_datetime(feat["日付_dt"], errors="coerce")
    feat = feat[feat["日付_dt"].notna()].copy()
    feat["_label"] = make_label(feat[TARGET_COL])
    feat["_rk"] = feat["日付"].astype(str) + feat["開催"].astype(str) + feat["Ｒ"].astype(str)
    feat["chk"] = pd.to_numeric(feat["着順_num"], errors="coerce")
    feat["pop"] = pd.to_numeric(feat["人気"], errors="coerce")
    feat["tanp"] = feat["単勝配当"].map(_pay)
    feat["fukup"] = feat["複勝配当"].map(_pay)
    feat = feat.sort_values(["日付_dt", "_rk"]).reset_index(drop=True)
    lab = feat[feat["_label"] > 0]
    colsN = [c for c in FEATURE_COLS if c in feat.columns]
    colsA = [c for c in ANABA_FEATURE_COLS if c in feat.columns]
    print(f"特徴量構築 {time.time()-t0:.0f}s  行={len(feat)}  特徴量 N={len(colsN)} A={len(colsA)}", flush=True)

    # 開催週（3日以内に続く日付を1つの週とみなす）
    days = sorted(lab["日付_dt"].unique())
    weeks, cur = [], [days[0]]
    for d in days[1:]:
        if (d - cur[-1]).days <= 3:
            cur.append(d)
        else:
            weeks.append(cur)
            cur = [d]
    weeks.append(cur)
    weeks = weeks[-(a.weeks + 1):]          # 最後の1週は「翌週予測」用
    c0 = pd.Timestamp(weeks[0][0])
    print(f"比較期間: {pd.Timestamp(weeks[0][0]).date()}〜{pd.Timestamp(weeks[-1][-1]).date()}（{len(weeks)}週）", flush=True)

    print("\n木の本数を決める（比較期間より前のデータのみ）", flush=True)
    rN, itsN = pick_rounds(lab, colsN, PARAMS_NORMAL, c0)
    rA, itsA = pick_rounds(lab, colsA, PARAMS_ANABA, c0)
    print(f"  通常 {rN} 本 {itsN} / 穴 {rA} 本 {itsA}", flush=True)

    rows, trees, prev = [], [], {}
    for k, wk in enumerate(weeks[:-1]):
        c = pd.Timestamp(wk[0])
        tr = lab[(lab["日付_dt"] < c) & (lab["日付_dt"] >= c - pd.DateOffset(years=5))]
        Wcur = feat[feat["日付_dt"].isin(wk)]
        Wnext = feat[feat["日付_dt"].isin(weeks[k + 1])]
        t1 = time.time()
        mods = {"old": fit_old(tr, colsN, PARAMS_NORMAL), "new": fit_new(tr, colsN, PARAMS_NORMAL, rN),
                "oldA": fit_old(tr, colsA, PARAMS_ANABA), "newA": fit_new(tr, colsA, PARAMS_ANABA, rA)}
        trees.append({"週": str(c.date()), **{n: mm.num_trees() for n, mm in mods.items()}})
        for n, mm in mods.items():
            cols = colsA if n.endswith("A") else colsN
            sc = mm.predict(Wcur[cols].fillna(0).astype(float))
            rows += [dict(r, week=str(c.date()), method=n) for r in score_week(Wcur, sc, "cur")]
            # 翌週も予測（隣の週のモデルとの◎一致率に使う）
            sn = mm.predict(Wnext[cols].fillna(0).astype(float))
            rows += [dict(r, week=str(pd.Timestamp(weeks[k + 1][0]).date()), method=n)
                     for r in score_week(Wnext, sn, "prevmodel")]
        print(f"  週 {c.date()}: 木 {trees[-1]}  {time.time()-t1:.0f}s", flush=True)

    R = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    R.to_parquet(OUT / "train_stability_ab.parquet", index=False)
    T = pd.DataFrame(trees)
    print("\n=== 木の本数（週ごと）===")
    print(T.to_string(index=False))

    cur = R[R["tag"] == "cur"]
    print("\n=== 前向き検証の成績（各週、その週の前日までで学習したモデル）===")
    g = cur.groupby(["method", "kind"])
    S = pd.DataFrame({"R数": g.size(), "勝率": g["win"].mean() * 100, "複勝率": g["plc"].mean() * 100,
                      "単回収": g["tan"].sum() / g.size(), "複回収": g["fuku"].sum() / g.size(),
                      "1位の勝率予測(中央値)": g["top_p"].median() * 100}).round(1)
    print(S.to_string())

    print("\n=== 週ごとの「1位の勝率予測（中央値）」＝自信度・予想複勝%の目盛りのぶれ ===")
    wk = (cur[cur["kind"] == "model"].groupby(["week", "method"])["top_p"].median() * 100).unstack().round(1)
    print(wk.to_string())
    print("  標準偏差:", wk.std().round(2).to_dict())

    print("\n=== 隣り合う週のモデルで◎が同じ馬だった割合（高いほどぶれが小さい）===")
    a_ = R[(R["tag"] == "prevmodel") & (R["kind"] == "model")][["week", "method", "rk", "horse"]]
    b_ = cur[cur["kind"] == "model"][["week", "method", "rk", "horse"]]
    j = a_.merge(b_, on=["week", "method", "rk"], suffixes=("_prev", "_cur"))
    print((j.assign(same=j["horse_prev"] == j["horse_cur"]).groupby("method")["same"].mean() * 100).round(1).to_string())
    print(f"\n所要 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
