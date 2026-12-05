# -*- coding: utf-8 -*-
"""xs_horizon/ic_scan.py — 단일 피쳐 일별 Rank IC (개발 구간만) + 누출 점검.

    cd korean_mkt_study && python3 xs_horizon/ic_scan.py [--end 2023-12-31] [--target T1]

피쳐·타깃 모두 같은 날 백분위라 피어슨 = 스피어만(동순위 근사). 확인 구간(2024~)은 열지 않는다 (PLAN.md §5).
누출 점검: 어떤 피쳐든 |평균 IC| ≥ 0.15 면 미래 정보가 섞였을 가능성이 크다 → exit 1.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
LEAK_IC = 0.15


def daily_ic(P: pd.DataFrame, feats: list[str], target: str) -> pd.DataFrame:
    rows = {}
    for d, g in P.groupby("date"):
        y = g[target].to_numpy(float)
        X = g[feats].to_numpy(float)
        ok_y = ~np.isnan(y)
        r = {}
        for j, f in enumerate(feats):
            ok = ok_y & ~np.isnan(X[:, j])
            if ok.sum() < 30 or np.nanstd(X[ok, j]) == 0:
                r[f] = np.nan
                continue
            r[f] = np.corrcoef(X[ok, j], y[ok])[0, 1]
        rows[d] = r
    return pd.DataFrame.from_dict(rows, orient="index")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--target", default="T1")
    a = ap.parse_args()
    P = pd.read_parquet(OUT / "panel.parquet")
    P = P[P["date"] <= pd.Timestamp(a.end)]
    fj = json.load(open(OUT / "features.json"))
    res = {}
    for h in ("5", "10"):
        feats = [f for g in fj[h].values() for f in g]
        ic = daily_ic(P, feats, f"{a.target}_{h}")
        grp = {f: k for k, g in fj[h].items() for f in g}
        res[h] = pd.DataFrame({"묶음": pd.Series(grp), "IC": ic.mean(), "ICIR": ic.mean() / ic.std(),
                               "양수비율": (ic > 0).mean()})
    lines = [f"# 단일 피쳐 Rank IC — 타깃 {a.target}, ~{a.end} (개발 구간)", ""]
    worst = 0.0
    for h, r in res.items():
        r = r.sort_values("IC")
        worst = max(worst, r["IC"].abs().max())
        lines += [f"## {h}일 모델 피쳐", "| 피쳐 | 묶음 | IC | ICIR(일간) | IC>0 날 비율 |", "|---|---|---:|---:|---:|"]
        lines += [f"| {f} | {x.묶음} | {x.IC:+.4f} | {x.ICIR:+.3f} | {x.양수비율:.0%} |" for f, x in r.iterrows()]
        lines += [""]
    lines += [f"누출 점검: 최대 |IC| = {worst:.3f} (기준 {LEAK_IC}) → {'통과' if worst < LEAK_IC else '⚠ 의심'}"]
    p = OUT / f"ic_scan_{a.target}.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    sys.exit(0 if worst < LEAK_IC else 1)


if __name__ == "__main__":
    main()
