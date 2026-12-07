# -*- coding: utf-8 -*-
"""xs_horizon/stage7_ops_reproduce.py — 4단계: 운영 피처(MagicFormula/tene) 가 연구 패널 피처를 재현하는가 (케인 2026-12-07).

    cd korean_mkt_study && python3 xs_horizon/stage7_ops_reproduce.py [--start 2024-01-02] [--end 2026-12-04]

한 방향 원칙: 연구가 운영 코드를 import 한다 (운영은 연구를 읽지 않는다). 운영 재료 = 이 기계의 LLV data/ (에어 사본).
같은 (날짜, 종목) — 연구 패널 행(거래대금 상위 300 ∩ 거래 가능)을 모집단으로 넘겨 운영 피처를 다시 만든다.
비교 = 날짜별 순위상관(Spearman, 공통 행) 평균 — 백분위의 기준 집합이 달라도(운영 패널에 없는 종목) 원값 정의가 같으면 1 에 가깝다.
산출: out/stage7/reproduce.md · per_feature.csv · by_year.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MF = HERE.parents[1]
sys.path.insert(0, str(MF))
from tene import features as TF  # noqa: E402

OUT = HERE / "out" / "stage7"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def daily_spearman(a: pd.Series, b: pd.Series, d: pd.Series, min_n: int = 30) -> pd.Series:
    df = pd.DataFrame({"a": a.to_numpy(), "b": b.to_numpy(), "d": d.to_numpy()}).dropna()
    out = {}
    for k, g in df.groupby("d"):
        if len(g) >= min_n and g.a.nunique() > 1 and g.b.nunique() > 1:
            out[k] = g.a.rank().corr(g.b.rank())
    return pd.Series(out, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-01-02")
    ap.add_argument("--end", default="2026-12-04")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log("연구 패널")
    R = pd.read_parquet(HERE / "out" / "panel.parquet", columns=["date", "ticker", "market", "sector"] + TF.FEATURES)
    R = R[(R.date >= a.start) & (R.date <= a.end)]
    R["ticker"] = R.ticker.astype(str).str.zfill(6)
    mem = {d: set(g.ticker) for d, g in R.groupby("date")}
    log(f"  {len(R):,}행 · {len(mem)}일")
    log("운영 피처 (tene.features.build)")
    t0 = time.time()
    listing = TF.listing_dates()
    if listing.empty:   # 에어 사본에 ListingDate 가 아직 없으면(미니 12-08 08:01 부터) 오늘 종목 마스터를 직접 받는다 (공개 파일, 키 없음)
        sys.path.insert(0, str(TF.LLV_ROOT))
        from stolab_data import issue_status as IS
        snap = IS.collect()
        listing = snap.set_index("Ticker").ListingDate.dropna()
        log(f"  상장일: 오늘 종목 마스터에서 {len(listing):,}종목")
    P = TF.build(end=R.date.max(), start=R.date.min(), members=mem, out_dates=sorted(mem), listing=listing)
    log(f"  {len(P):,}행 · {time.time() - t0:.0f}초")
    M = R.merge(P, on=["date", "ticker"], how="left", suffixes=("_r", "_o"), indicator=True)
    cov = (M["_merge"] == "both").mean()
    cov_y = (M["_merge"] == "both").groupby(M.date.dt.year).mean()
    rows = []
    for f in TF.FEATURES:
        a_, b_ = M[f"{f}_o"], M[f"{f}_r"]
        both = M["_merge"] == "both"
        rs = daily_spearman(a_[both], b_[both], M.date[both])
        o_na = (both & a_.isna() & b_.notna()).sum() / both.sum()
        r_na = (both & b_.isna() & a_.notna()).sum() / both.sum()
        by_y = rs.groupby(pd.DatetimeIndex(rs.index).year).mean()
        rows.append({"feature": f, "group": next(g for g, v in TF.F10.items() if f in v), "spearman": rs.mean(),
                     "p10": rs.quantile(0.1), "ops_only_na": o_na, "res_only_na": r_na,
                     **{f"y{y}": v for y, v in by_y.items()}})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "per_feature.csv", index=False)
    sec_same = (M.loc[M["_merge"] == "both", "sector_r"] == M.loc[M["_merge"] == "both", "sector_o"]).mean()
    mk_same = (M.loc[M["_merge"] == "both", "market_r"] == M.loc[M["_merge"] == "both", "market_o"]).mean()
    md = ["# 4단계 — 운영 피처 재현 점검", f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 구간 {a.start} ~ {a.end}", "",
          f"- 연구 행 {len(R):,} 중 운영에도 있는 행 **{cov:.1%}** (연도별 " + ", ".join(f"{y} {v:.1%}" for y, v in cov_y.items()) + ")",
          f"- 업종 이름 일치 {sec_same:.1%} · 시장 일치 {mk_same:.1%}", "",
          "| 피처 | 묶음 | 순위상관 평균 | 하위 10% 날 | 운영만 빔 | 연구만 빔 | " + " | ".join(c for c in T.columns if c.startswith("y")) + " |",
          "|---|---|---:|---:|---:|---:|" + "---:|" * sum(c.startswith("y") for c in T.columns)]
    for r in T.itertuples(index=False):
        d = r._asdict()
        md.append(f"| {r.feature} | {r.group} | {r.spearman:.3f} | {r.p10:.3f} | {r.ops_only_na:.1%} | {r.res_only_na:.1%} | "
                  + " | ".join(f"{d[c]:.3f}" for c in T.columns if c.startswith("y")) + " |")
    md += ["", "원천 차이 메모 (tene.features.SOURCE_NOTES):"] + [f"- {k}: {v}" for k, v in TF.SOURCE_NOTES.items()]
    (OUT / "reproduce.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
