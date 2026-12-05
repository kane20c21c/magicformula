# -*- coding: utf-8 -*-
"""xs_horizon/diag_stage2.py — 2단계 결과 의심 점검 (개발 구간만).

    cd korean_mkt_study && python3 xs_horizon/diag_stage2.py

1 생존 편향: 월말 거래대금(meta.value) 상위 300 중 가격 자료가 없는 종목 비율
2 고른 종목 성격: 상위 20 의 주요 피쳐 평균 백분위 · 업종 쏠림 · 하루 교체율
3 극단값 의존: 코호트 초과 평균 vs 중앙값, 종목 수익 ±50% 절단 후
4 진입 하루 늦춤: 전날 점수로 고른 상위 20 (t+1 시가 진입 → 사실상 하루 늦은 신호)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import kms_data as K  # noqa: E402

OUT = HERE / "out"
TOP = 20
MODELS = ["B_lowvol", "Ridge_T3", "LGB_T1", "LGB_T3"]


def top_excess(Pr, score, R, clip=None):
    r = Pr[R].clip(-clip, clip) if clip else Pr[R]
    d = Pr.assign(_r=r)
    bench = d.groupby("date")["_r"].mean()
    rk = d.groupby("date")[score].rank(ascending=False, method="first")
    top = d[rk <= TOP].groupby("date")["_r"].mean()
    return (top - bench).dropna()


def main():
    L = ["# 2단계 의심 점검", ""]
    # 1 생존 편향
    px = K.load("prices", columns=["close"]).reset_index()
    have = px.groupby(px["date"].dt.to_period("M"))["ticker"].apply(set)
    m = K.load("meta").reset_index()
    m = m[(m["date"] <= "2023-12-31") & ~m["is_pref"].astype(bool) & ~m["is_spac"].astype(bool)]
    m["ym"] = m["date"].dt.to_period("M")
    miss = []
    for ym, g in m.groupby("ym"):
        top = g.nlargest(300, "value")["ticker"]
        nxt = have.get(ym + 1, set())
        miss.append((~top.isin(nxt)).mean())
    L += ["## 1 생존 편향", f"- 월말 거래대금 상위 300(우선주·스팩 제외) 중 다음 달 가격이 없는 종목: 평균 {np.mean(miss):.2%} · 최대 {np.max(miss):.2%}", ""]

    P = pd.read_parquet(OUT / "panel.parquet")
    for h in (5, 10):
        Pr = pd.read_parquet(OUT / f"wf_preds_{h}.parquet")
        Pr = Pr[Pr[f"R{h}"].notna()].merge(P[["date", "ticker", "sector", "logmcap", "r5", "r20", "exh", "bp",
                                              "vol10" if h == 5 else "vol20", "turn5", "f5", "i5"]], on=["date", "ticker"], how="left")
        R = f"R{h}"
        ann = 252 / h
        L += [f"## {h}일 모델", "", "### 2 상위 20 의 성격 (피쳐 평균 백분위, 0.5 = 보통)"]
        cols = ["logmcap", "vol10" if h == 5 else "vol20", "turn5", "r5", "r20", "exh", "bp", "f5", "i5"]
        L += ["| 모델 | " + " | ".join(cols) + " | 최다 업종(비중) | 하루 교체율 |", "|---|" + "---:|" * len(cols) + "---|---:|"]
        for mdl in MODELS:
            rk = Pr.groupby("date")[mdl].rank(ascending=False, method="first")
            T = Pr[rk <= TOP]
            sec = T["sector"].value_counts(normalize=True)
            sets = T.groupby("date")["ticker"].apply(set)
            chg = np.mean([len(b - a) / TOP for a, b in zip(sets.iloc[:-1], sets.iloc[1:])])
            L.append(f"| {mdl} | " + " | ".join(f"{T[c].mean():.2f}" for c in cols) + f" | {sec.index[0]} ({sec.iloc[0]:.0%}) | {chg:.0%} |")
        L += ["", "### 3 극단값 의존 · 4 진입 하루 늦춤 (상위 20 초과, 연율, 비용 전)",
              "| 모델 | 평균 | 코호트 중앙값×연율 | ±50% 절단 | 하루 늦춤 | 하루 늦춤 순(0.23%) |", "|---|---:|---:|---:|---:|---:|"]
        for mdl in MODELS:
            e = top_excess(Pr, mdl, R)
            ec = top_excess(Pr, mdl, R, clip=0.5)
            lag = Pr.sort_values("date").copy()
            lag["_lag"] = lag.groupby("ticker")[mdl].shift(1)
            # 전날도 U300 에 있던 종목만 — 전날 점수로 오늘 고른다
            el = top_excess(lag[lag["_lag"].notna()], "_lag", R)
            L.append(f"| {mdl} | {e.mean() * ann:+.1%} | {e.median() * ann:+.1%} | {ec.mean() * ann:+.1%} | {el.mean() * ann:+.1%} | {(el.mean() - 0.0023) * ann:+.1%} |")
        L += [""]
    (OUT / "diag_stage2.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
