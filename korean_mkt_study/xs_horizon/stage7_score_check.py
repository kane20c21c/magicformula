# -*- coding: utf-8 -*-
"""xs_horizon/stage7_score_check.py — 4단계 ②: 운영 피처로 매긴 점수·고르기가 연구 피처와 같은가 (케인 2026-12-07).

    cd korean_mkt_study && python3 xs_horizon/stage7_score_check.py [--train-end 2025-09-30] [--start 2026-01-02]

연구 레시피 그대로 LGB 4개 (T3·T3k × 학습 3·4년, walkforward.LGB_PARAMS · 끝 10% 조기 멈춤) 를 train-end 까지 배우고,
start 이후 같은 (날짜, 종목) 공통 행에 연구 피처 / 운영 피처(tene.features)로 각각 점수 → ENS(같은 날 백분위 평균).
비교: 날짜별 ENS 순위상관 · 상위 10 겹침 (공통 행 안) · 피처별 영향(운영 피처 하나만 바꿔 넣은 점수 상관).
산출: out/stage7/score_check.md
"""
import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import walkforward as WF  # noqa: E402
from tene import features as TF  # noqa: E402

OUT = HERE / "out" / "stage7"
H = 10


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def train(P, y, end, years, feats):
    dates = pd.DatetimeIndex(sorted(P.date.unique()))
    tr_end = dates[dates <= pd.Timestamp(end)][-(H + 2)]
    tr_start = pd.Timestamp(end) - pd.DateOffset(years=years)
    T = P[(P.date >= tr_start) & (P.date <= tr_end) & P[y].notna()]
    td = pd.DatetimeIndex(sorted(T.date.unique()))
    cut, cut_lo = td[int(len(td) * 0.9)], td[max(0, int(len(td) * 0.9) - (H + 2))]
    A, B = T[T.date < cut_lo], T[T.date >= cut]
    m = lgb.LGBMRegressor(**WF.LGB_PARAMS)
    m.fit(A[feats], A[y], eval_set=[(B[feats], B[y])], callbacks=[lgb.early_stopping(WF.EARLY_STOP, verbose=False)])
    log(f"  {y} 학습 {years}년 · {len(T):,}행 · 나무 {m.best_iteration_}")
    return m


def ens(models, X, dates):
    S = pd.DataFrame({k: m.predict(X) for k, m in models.items()})
    S["date"] = dates.to_numpy()
    return S.groupby("date")[list(models)].rank(pct=True).mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-end", default="2025-09-30")
    ap.add_argument("--start", default="2026-01-02")
    ap.add_argument("--rerank", action="store_true", help="공통 행 안에서 다시 백분위 (정의 차이만)")
    ap.add_argument("--same", nargs="*", help="연구 값으로 맞춰 둘 피처")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    feats = TF.FEATURES
    P = pd.read_parquet(HERE / "out" / "panel.parquet", columns=["date", "ticker", "T3_10", "T3k_10"] + feats)
    P["ticker"] = P.ticker.astype(str).str.zfill(6)
    log("학습 (연구 피처)")
    models = {f"{t}_y{y}": train(P, f"{t}_10", a.train_end, y, feats) for t in ("T3", "T3k") for y in (3, 4)}
    R = P[P.date >= a.start].copy()
    mem = {d: set(g.ticker) for d, g in R.groupby("date")}
    log("운영 피처")
    listing = TF.listing_dates()
    if listing.empty:
        sys.path.insert(0, str(TF.LLV_ROOT))
        from stolab_data import issue_status as IS
        listing = IS.collect().set_index("Ticker").ListingDate.dropna()
    O = TF.build(end=R.date.max(), start=R.date.min(), members=mem, out_dates=sorted(mem), listing=listing)
    M = R.merge(O[["date", "ticker"] + feats], on=["date", "ticker"], suffixes=("_r", "_o"))
    log(f"  공통 {len(M):,}행 / 연구 {len(R):,}")
    Xr = M[[f + "_r" for f in feats]].set_axis(feats, axis=1)
    Xo = M[[f + "_o" for f in feats]].set_axis(feats, axis=1)
    if a.rerank:   # 같은 기준 집합: 공통 행 안에서 두 피처 세트를 다시 백분위로 (모집단 결손 효과를 빼고 정의 차이만 본다)
        for X in (Xr, Xo):
            for f in feats:
                if f not in TF.NO_RANK:
                    X[f] = X[f].groupby(M.date.to_numpy()).rank(pct=True).to_numpy()
    for f in (a.same or []):            # 이 피처들은 연구 값으로 맞춰 둔다 (남는 차이가 어디서 오나)
        Xo[f] = Xr[f]
    M["s_r"] = ens(models, Xr, M.date).to_numpy()
    M["s_o"] = ens(models, Xo, M.date).to_numpy()
    rho = M.groupby("date").apply(lambda g: g.s_r.rank().corr(g.s_o.rank()))
    def top_overlap(g, n=10):
        return len(set(g.nlargest(n, "s_r").ticker) & set(g.nlargest(n, "s_o").ticker)) / n
    ov10 = M.groupby("date").apply(top_overlap)
    ov30 = M.groupby("date").apply(lambda g: top_overlap(g, 30))
    # 피처 하나만 운영 값으로 바꿨을 때 점수 상관 (어느 피처가 차이를 만드나)
    imp = []
    for f in feats:
        X1 = Xr.copy(); X1[f] = Xo[f]
        s1 = ens(models, X1, M.date).to_numpy()
        c = pd.DataFrame({"d": M.date.to_numpy(), "a": M.s_r.to_numpy(), "b": s1}).groupby("d").apply(lambda g: g.a.rank().corr(g.b.rank())).mean()
        imp.append((f, c))
    imp = sorted(imp, key=lambda z: z[1])
    md = ["# 4단계 ② — 운영 피처 점수 재현" + (" (공통 행 안 다시 백분위 — 정의 차이만)" if a.rerank else ""), f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 학습 끝 {a.train_end} · 점수 구간 {a.start} ~ {M.date.max().date()}", "",
          f"- 공통 행 {len(M):,} / 연구 {len(R):,} ({len(M) / len(R):.1%}) · 날짜 {M.date.nunique()}",
          f"- ENS 날짜별 순위상관: 평균 **{rho.mean():.3f}** · 하위 10% 날 {rho.quantile(0.1):.3f} · 최저 {rho.min():.3f}",
          f"- 상위 10 겹침: 평균 **{ov10.mean():.1%}** · 하위 10% 날 {ov10.quantile(0.1):.0%} · 상위 30 겹침 평균 {ov30.mean():.1%}",
          f"- 월별 상위 10 겹침: " + ", ".join(f"{k} {v:.0%}" for k, v in ov10.groupby(pd.DatetimeIndex(ov10.index).to_period('M')).mean().items()), "",
          "## 피처 하나만 운영 값으로 바꾼 점수의 순위상관 (낮을수록 그 피처 차이가 점수를 흔든다)", "",
          "| 피처 | 순위상관 |", "|---|---:|"] + [f"| {f} | {c:.4f} |" for f, c in imp[:12]]
    (OUT / (("score_check_rerank" if a.rerank else "score_check") + ("_same_" + "_".join(a.same) if a.same else "") + ".md")).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
