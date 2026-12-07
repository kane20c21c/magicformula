# -*- coding: utf-8 -*-
"""xs_horizon/stage7_retrain_freq.py — 재학습 주기 비교: 매월 · 분기 · 반년 · 1년 (케인 2026-12-07 질문 "자주 학습하면 예측력이 좋아지나").

    cd korean_mkt_study && python3 xs_horizon/stage7_retrain_freq.py [--start 2024-01-01] [--end 2026-12-04]

모델 = 테느포트 ENS (LGB T3·T3k × 학습 3·4년, walkforward 레시피 그대로 — h+2 비움 · 끝 10% 조기 멈춤 · 고정 하이퍼파라미터).
매월 첫 거래일마다 4개를 배우고(학습 끝 = 그날 12거래일 전), 주기별로 '가장 최근 재학습 시점의 모델'로 그 뒤 날짜를 점수 매긴다.
  매월 = 매달 · 분기 = 1·4·7·10월 · 반년 = 1·7월 · 1년 = 1월.  (모든 주기가 같은 학습 결과를 공유 — 차이는 '언제 바꾸나'뿐)
운용 = 테느포트 규칙: 거래대금 상위 300 ∩ 새 유니버스(out/univ2/members) · 10/30 · t+1 시가 · 순 0.23%.
비교: 수익·MDD·Sharpe·Martin · 연 교체율 · 점수 IC(R10 순위상관) · 재학습 날 상위 10 교체 수.
산출: out/stage7/retrain_freq.md · retrain_freq_preds.parquet (매월 학습 예측 캐시)
"""
import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import walkforward as WF  # noqa: E402
import sim_metrics as SM  # noqa: E402
from stage3_gate import sim_gated  # noqa: E402

OUT = HERE / "out" / "stage7"
H = 10
CADENCE = {"매월": range(1, 13), "분기": (1, 4, 7, 10), "반년": (1, 7), "1년": (1,)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit(P, y, fs, years, feats, dates):
    i = dates.searchsorted(fs)
    tr_end = dates[i - (H + 2)]
    tr_start = fs - pd.DateOffset(years=years)
    T = P[(P.date >= tr_start) & (P.date <= tr_end) & P[y].notna()]
    td = pd.DatetimeIndex(sorted(T.date.unique()))
    cut, cut_lo = td[int(len(td) * 0.9)], td[max(0, int(len(td) * 0.9) - (H + 2))]
    A, B = T[T.date < cut_lo], T[T.date >= cut]
    m = lgb.LGBMRegressor(**WF.LGB_PARAMS)
    m.fit(A[feats], A[y], eval_set=[(B[feats], B[y])], callbacks=[lgb.early_stopping(WF.EARLY_STOP, verbose=False)])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-12-04")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    feats = [f for g in __import__("json").load(open(HERE / "out" / "features.json"))["10"].values() for f in g]
    P = pd.read_parquet(HERE / "out" / "panel.parquet", columns=["date", "ticker", "R10", "T3_10", "T3k_10"] + feats)
    dates = pd.DatetimeIndex(sorted(P.date.unique()))
    ev = dates[(dates >= a.start) & (dates <= a.end)]
    month_firsts = pd.DatetimeIndex(pd.Series(ev).groupby(ev.to_period("M")).min().values)
    cache = OUT / "retrain_freq_preds.parquet"
    done = pd.read_parquet(cache) if cache.exists() else pd.DataFrame()
    have = set(done["fs"].unique()) if len(done) else set()
    V = P[P.date.isin(ev)][["date", "ticker", "R10"] + feats]
    parts = [done] if len(done) else []
    for fs in month_firsts:
        if fs in have:
            continue
        t0 = time.time()
        W = V[V.date >= fs]
        out = W[["date", "ticker"]].copy(); out["fs"] = fs
        for t in ("T3", "T3k"):
            for yrs in (3, 4):
                m = fit(P, f"{t}_10", fs, yrs, feats, dates)
                out[f"{t}_y{yrs}"] = m.predict(W[feats])
        parts.append(out)
        pd.concat(parts, ignore_index=True).to_parquet(cache, index=False)
        log(f"  학습 {fs.date()} · 예측 {len(W):,}행 · {time.time() - t0:.0f}초")
    Pr = pd.concat(parts, ignore_index=True)
    cols = ["T3_y3", "T3_y4", "T3k_y3", "T3k_y4"]

    mem = pd.read_parquet(HERE / "out" / "univ2" / "members.parquet")
    oo = SM.price_matrix(); days = oo.index
    rng = days[days.get_loc(ev[0]) + 1: min(days.get_loc(ev[-1]) + 1, len(days) - 2) + 1]
    R = V[["date", "ticker", "R10"]]
    rows, sims = [], {}
    for nm, months in CADENCE.items():
        fss = month_firsts[month_firsts.month.isin(list(months))]
        if fss[0] != month_firsts[0]:
            fss = fss.insert(0, month_firsts[0])                     # 시작 달엔 모두 새로 학습한 모델로 시작
        use = pd.Series(fss[fss.searchsorted(ev, side="right") - 1], index=ev)   # 날짜 → 쓰는 모델의 학습 시점
        E = Pr.merge(use.rename("fs").rename_axis("date").reset_index(), on=["date", "fs"])
        for c in cols:
            E[c + "_p"] = E.groupby("date")[c].rank(pct=True)
        E["ENS"] = E[[c + "_p" for c in cols]].mean(axis=1)
        E = E.merge(R, on=["date", "ticker"])
        ic = E.groupby("date").apply(lambda g: g.ENS.rank().corr(g.R10.rank())).mean()
        Eu = E.merge(mem, on=["date", "ticker"])
        s, tv = sim_gated(Eu, oo, "ENS", 0.0023, rng, 10, 30, {}, {})
        sims[nm] = s
        # 재학습 날 상위 10 이 얼마나 바뀌나 (모델 교체 자체의 흔들림)
        top = Eu.sort_values("ENS", ascending=False).groupby("date").head(10).groupby("date").ticker.apply(set)
        sw = [len(top[d] - top[p]) for p, d in zip(top.index[:-1], top.index[1:]) if d in set(fss)]
        mt = SM.metrics(s)
        by_y = {str(y): (1 + s[s.index.year == y]).prod() - 1 for y in sorted(set(s.index.year))}
        rows.append({"주기": nm, "재학습 횟수": len(fss), "CAGR": mt["CAGR"], "MDD": mt["MDD"], "Sharpe": mt.get("Sharpe"),
                     "Martin": mt.get("Martin"), "연 교체율": tv, "IC(R10)": ic,
                     "재학습 날 상위10 교체(평균)": np.mean(sw) if sw else np.nan, **by_y})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "retrain_freq.csv", index=False)
    md = ["# 재학습 주기 비교 (테느포트 ENS · 10/30 · 순 0.23%)", f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 평가 {rng[0].date()} ~ {rng[-1].date()}", "",
          "| " + " | ".join(T.columns) + " |", "|" + "---|" * len(T.columns)]
    for r in T.itertuples(index=False):
        md.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    (OUT / "retrain_freq.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
