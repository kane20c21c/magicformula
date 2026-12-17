# -*- coding: utf-8 -*-
"""golden_state/s2b_small_sector.py — 작은 섹터가 문제인지 (케인 2026-12-17 "섹터가 작아서 문제가 되는지 봐줘").

    cd korean_mkt_study && python3 golden_state/s2b_small_sector.py

물음: 같은 대분류 멤버(자기 제외)가 m 개뿐일 때, 그 평균이 '섹터 흐름'을 얼마나 담는가.
① 실제 섹터를 그날 멤버 수(자기 제외) n 으로 나눠, 종목 e 와 섹터 평균 e 의 상관 (일별 · 5일 합).
   — 섹터마다 성격이 달라서 n 효과와 섹터 효과가 섞인다.
② 그래서 큰 섹터(그날 자기 제외 15 이상)에서 무작위로 m 개만 뽑아 '작은 섹터를 흉내' — 같은 섹터·같은 날이라 n 효과만 남는다.
   비교: 종목 e 와의 상관(작은 평균 vs 전체 평균) · 작은 평균과 전체 평균의 상관.
③ 최소 멤버 기준별로 섹터 묘사값이 남는 멤버·일 비중.
산출: golden_state/out/s2b_small_sector.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s1_descriptors import base, OUT  # noqa: E402
from s2_report import md  # noqa: E402

NBINS = [0, 1, 2, 3, 4, 7, 12, 20, 999]
NLAB = ["1", "2", "3", "4", "5~7", "8~12", "13~20", "21+"]
MS = [1, 2, 3, 4, 6, 8, 12]
BIG = 15
SEED = 7


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 30 else np.nan


def main():
    B = base(min_sec=1)
    M, e, sec_e, sec_n, sec = B["M"], B["e"], B["sec_e"], B["sec_n"], B["sec"]
    e5 = e.rolling(5, min_periods=5).sum(); s5 = sec_e.rolling(5, min_periods=5).sum()
    out = ["# 작은 섹터 점검 (s2b)", ""]

    # ① 실제 n 구간별
    msk = M & sec_e.notna()
    df = pd.DataFrame({"n": sec_n[msk].stack(), "e": e[msk].stack(), "s": sec_e[msk].stack(),
                       "e5": e5[msk].stack(), "s5": s5[msk].stack()})
    df["bin"] = pd.cut(df["n"], NBINS, labels=NLAB)
    t1 = df.groupby("bin", observed=True).apply(lambda x: pd.Series({
        "멤버·일": len(x), "상관(일별)": corr(x["e"].values, x["s"].values), "상관(5일 합)": corr(x["e5"].values, x["s5"].values)}),
        include_groups=False)
    t1.index.name = "자기 제외 멤버 수"
    out += ["## ① 실제 섹터 — 그날 멤버 수별 종목·섹터 상관", md(t1, "{:,.3f}"), ""]

    # ② 큰 섹터 무작위 축소
    rng = np.random.default_rng(SEED)
    rows = {m: {"a": [], "b": [], "c": [], "a5": [], "b5": [], "c5": []} for m in MS}
    em = e.where(M)
    for g in sec.dropna().unique():
        cg = sec.index[sec == g]
        X = em[cg].to_numpy()                      # T × Ng
        full = sec_e[cg].to_numpy()                # 자기 제외 전체 평균 (min_sec=1)
        cnt = np.isfinite(X).sum(axis=1)
        ok_day = cnt - 1 >= BIG
        if ok_day.sum() < 100:
            continue
        for m in MS:
            key = rng.random(X.shape); key[~np.isfinite(X)] = np.inf
            rank = key.argsort(axis=1).argsort(axis=1)
            S = (rank < m) & np.isfinite(X)
            sub = np.where(S, X, 0).sum(axis=1) / np.maximum(S.sum(axis=1), 1)
            ev = np.isfinite(X) & ~S & ok_day[:, None]
            subm = np.broadcast_to(sub[:, None], X.shape)
            rows[m]["a"].append(X[ev]); rows[m]["b"].append(subm[ev]); rows[m]["c"].append(full[ev])
            # 5일 합: 날마다 다시 뽑힌 표본의 평균을 5일 더한다 (실제로 작은 섹터는 같은 종목들이지만 근사)
            sub5 = pd.Series(sub).rolling(5, min_periods=5).sum().to_numpy()
            X5 = pd.DataFrame(X).rolling(5, min_periods=5).sum().to_numpy()
            F5 = pd.DataFrame(full).rolling(5, min_periods=5).sum().to_numpy()
            rows[m]["a5"].append(X5[ev]); rows[m]["b5"].append(np.broadcast_to(sub5[:, None], X.shape)[ev]); rows[m]["c5"].append(F5[ev])
    t2 = []
    for m in MS:
        a, b, c = (np.concatenate(rows[m][k]) for k in "abc")
        a5, b5, c5 = (np.concatenate(rows[m][k]) for k in ["a5", "b5", "c5"])
        t2.append({"뽑은 멤버 수 m": m, "멤버·일": len(a), "종목~작은평균(일)": corr(a, b), "종목~전체평균(일)": corr(a, c),
                   "작은평균~전체평균(일)": corr(b, c), "종목~작은평균(5일)": corr(a5, b5), "종목~전체평균(5일)": corr(a5, c5),
                   "작은평균~전체평균(5일)": corr(b5, c5)})
    t2 = pd.DataFrame(t2).set_index("뽑은 멤버 수 m")
    out += [f"## ② 큰 섹터(자기 제외 {BIG}↑)에서 m 개만 뽑아 흉내 — 같은 섹터·같은 날", md(t2, "{:,.3f}"), "",
            "읽는 법: '작은평균~전체평균' = 작은 표본이 섹터 흐름을 얼마나 따라가나. 1 에 가까울수록 작은 섹터도 괜찮다.", ""]

    # ③ 기준별 커버리지
    has_sec = sec.reindex(M.columns).notna().to_numpy()
    tot = M.values.sum()
    t3 = []
    for th in [1, 2, 3, 4, 5]:
        t3.append({"최소 멤버(자기 제외)": th, "섹터값 있는 멤버·일%": float((M & (sec_n >= th) & pd.DataFrame(np.broadcast_to(has_sec, M.shape), index=M.index, columns=M.columns)).values.sum() / tot * 100)})
    t3 = pd.DataFrame(t3).set_index("최소 멤버(자기 제외)")
    out += ["## ③ 최소 멤버 기준별 커버리지 (섹터 배정 후)", md(t3, "{:,.1f}"), ""]
    mj = pd.DataFrame({"n": sec_n.where(M).stack(), "g": pd.Series(np.broadcast_to(sec.reindex(M.columns).to_numpy(), M.shape).ravel(),
                       index=pd.MultiIndex.from_product([M.index, M.columns]))[M.stack()[M.stack()].index]})
    t4 = mj.dropna().groupby("g")["n"].describe(percentiles=[.1, .5, .9])[["count", "10%", "50%", "90%"]].sort_values("50%")
    t4.index.name = "대분류"; t4.columns = ["멤버·일", "자기제외 p10", "중앙", "p90"]
    out += ["## 대분류별 그날 멤버 수(자기 제외) 분포", md(t4, "{:,.0f}"), ""]
    (OUT / "s2b_small_sector.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
