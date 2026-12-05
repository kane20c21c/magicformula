# -*- coding: utf-8 -*-
"""xs_horizon/diag_market.py — '시장' 을 U300 동일가중으로 둘 때와 코스피200 으로 둘 때의 차이 (개발 구간만).

    cd korean_mkt_study && python3 xs_horizon/diag_market.py

1 두 시장 자체: 일수익 상관 · 변동성 · U300 의 K200 베타 · 연도별 수익
2 종목 베타: 60일 베타를 두 시장으로 각각 → 같은 날 순위 상관 · 평균 수준 · 시총과의 관계
3 타깃: T3(U300) vs T3'(K200: R − β_K200 × R_K200) 같은 날 순위 상관, T1 과의 상관
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import kms_data as K  # noqa: E402

OUT = HERE / "out"
END = "2023-12-31"


def main():
    px = K.load("prices", columns=["open", "close", "volume"]).reset_index()
    px = px[px["date"] <= "2024-01-31"].drop_duplicates(["date", "ticker"]).set_index(["date", "ticker"])
    C = px["close"].unstack("ticker"); V = px["volume"].unstack("ticker"); O = px["open"].unstack("ticker")
    halt = V.isna() | (V <= 0)
    Cff = C.where(~halt).ffill()
    C = Cff.where(C.notna())
    ret1 = C / C.shift(1) - 1
    P = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker", "logmcap", "beta", "R5", "R10", "T1_5", "T1_10", "T3_5", "T3_10"])
    P = P[P["date"] <= END]
    M = pd.DataFrame(False, index=C.index, columns=C.columns)
    M.values[C.index.get_indexer(P["date"]), C.columns.get_indexer(P["ticker"])] = True
    u = ret1.where(M).mean(axis=1)
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    k2 = k2.set_index("Date").reindex(C.index)
    k = k2["Close"].pct_change()
    D = pd.DataFrame({"u": u, "k": k}).loc["2015-04-01":END].dropna()
    L = ["# '시장' 정의 비교 — U300 동일가중 vs 코스피200 (2015-04 ~ 2023)", "", "## 1 두 시장 자체 (일 종가 기준)"]
    b = np.cov(D.u, D.k)[0, 1] / D.k.var()
    L += [f"- 일수익 상관 {D.u.corr(D.k):.3f} · 연변동성 U300 {D.u.std()*np.sqrt(252):.1%} / K200 {D.k.std()*np.sqrt(252):.1%} · U300 의 K200 베타 {b:.2f}",
          "- 연도별 수익 (U300 동일가중 매일 재균형 / 코스피200 / 차이)"]
    for y, g in D.groupby(D.index.year):
        a, c = (1 + g.u).prod() - 1, (1 + g.k).prod() - 1
        L.append(f"  - {y}: {a:+.1%} / {c:+.1%} / {a - c:+.1%}")
    # 2 종목 베타
    def beta(m):
        mr = m.rolling(60, min_periods=40).mean()
        cov = ret1.mul(m, axis=0).rolling(60, min_periods=40).mean() - ret1.rolling(60, min_periods=40).mean().mul(mr, axis=0)
        var = (m * m).rolling(60, min_periods=40).mean() - mr * mr
        return cov.div(var, axis=0).clip(-1, 4)
    bk = beta(k.reindex(C.index))
    ri = C.index.get_indexer(P["date"]); ci = C.columns.get_indexer(P["ticker"])
    P["beta_k"] = bk.values[ri, ci]
    g = P.dropna(subset=["beta", "beta_k"]).groupby("date")
    rc = g.apply(lambda x: x["beta"].rank().corr(x["beta_k"].rank()))
    sz_u = g.apply(lambda x: x["beta"].rank().corr(x["logmcap"]))
    sz_k = g.apply(lambda x: x["beta_k"].rank().corr(x["logmcap"]))
    L += ["", "## 2 종목 베타 (60일, U300 행)",
          f"- 평균 베타: U300 기준 {P['beta'].mean():.2f} · K200 기준 {P['beta_k'].mean():.2f} (중앙값 {P['beta'].median():.2f} / {P['beta_k'].median():.2f})",
          f"- 같은 날 두 베타의 순위 상관 평균 {rc.mean():.3f}",
          f"- 베타 순위와 시총(log) 순위의 상관: U300 기준 {sz_u.mean():+.3f} · K200 기준 {sz_k.mean():+.3f}"]
    # 3 타깃
    kO = k2["Open"]
    L += ["", "## 3 베타 잔차 타깃 — T3(U300) vs T3'(K200)"]
    for h in (5, 10):
        rk = (kO.shift(-(1 + h)) / kO.shift(-1) - 1)
        P[f"Rk{h}"] = rk.reindex(P["date"]).values
        P[f"T3k_{h}"] = (P[f"R{h}"] - P["beta_k"].fillna(1.0) * P[f"Rk{h}"]).groupby(P["date"]).rank(pct=True)
        gg = P.dropna(subset=[f"T3_{h}", f"T3k_{h}"]).groupby("date")
        c33 = gg.apply(lambda x: x[f"T3_{h}"].corr(x[f"T3k_{h}"]))
        c13 = gg.apply(lambda x: x[f"T1_{h}"].corr(x[f"T3_{h}"]))
        c13k = gg.apply(lambda x: x[f"T1_{h}"].corr(x[f"T3k_{h}"]))
        big = P.assign(mu=P.groupby("date")[f"R{h}"].transform("mean"))
        dd = big.groupby("date").first()
        dif = (dd["mu"] - dd[f"Rk{h}"]).abs()
        q = c33.groupby(dif.reindex(c33.index) > dif.quantile(0.9)).mean()
        L += [f"- {h}일: T3·T3' 순위 상관 평균 {c33.mean():.3f} (최저 1% {c33.quantile(0.01):.3f}) · T1 과의 상관 T3 {c13.mean():.3f} / T3' {c13k.mean():.3f}",
              f"  - 두 시장의 {h}일 수익 차이가 큰 날(상위 10%) 상관 {q.get(True, np.nan):.3f} vs 나머지 {q.get(False, np.nan):.3f}"]
    (OUT / "diag_market.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
