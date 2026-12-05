# -*- coding: utf-8 -*-
"""xs_horizon/prune_eval.py — 3-4 피쳐 묶음 가지치기 평가 (학습 3년판, 개발 구간만).

    cd korean_mkt_study && python3 xs_horizon/prune_eval.py

비교: 전체 피쳐 vs 묶음 하나를 뺀 판 (walkforward.py --drop-groups G). 모델 LGB_T3 · LGB_T3k · Ridge_T3.
잣대(코호트 기준, 버퍼 없음): 일별 IC(T1) · 상위 20 평균 수익 − 같은 기간 코스피200 (h일 시가→시가) − 왕복 0.23%.
판정 규칙(사전): 2023H2 를 뺀 11개 폴드 중 7개 이상에서 '뺀 판'이 K200 대비 순초과가 낮으면 그 묶음은 '기여', 4개 이하면 '해로움',
그 사이는 '중립'. 2023H2 폴드 값은 보고만 한다.
산출: out/stage3/prune.csv · prune_folds.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import kms_data as K  # noqa: E402

OUT = HERE / "out"
S3 = OUT / "stage3"
GROUPS = ["price", "flow", "fund", "sector"]
MODELS = ["LGB_T3", "LGB_T3k", "Ridge_T3"]
TOP, COST = 20, 0.0023


def k200_h(h):
    k = K.load("kospi200_daily").reset_index()
    k["Date"] = pd.to_datetime(k["Date"])
    o = k.set_index("Date")["Open"]
    return o.shift(-(1 + h)) / o.shift(-1) - 1


def fold_stats(Pr, m, h, kh):
    Pr = Pr[Pr[f"R{h}"].notna()]
    rk = Pr.groupby("date")[m].rank(ascending=False, method="first")
    top = Pr[rk <= TOP].groupby("date")[f"R{h}"].mean()
    ex = (top - kh.reindex(top.index) - COST) * 252 / h
    ic = Pr.groupby("date").apply(lambda g: np.corrcoef(g[m].rank(), g[f"T1_{h}"])[0, 1])
    fold = Pr[["date", "fold"]].drop_duplicates().set_index("date")["fold"]
    return pd.DataFrame({"IC": ic.groupby(fold.reindex(ic.index)).mean(), "K200초과": ex.groupby(fold.reindex(ex.index)).mean()})


def main():
    S3.mkdir(parents=True, exist_ok=True)
    rows, frows = [], []
    for h in (5, 10):
        kh = k200_h(h)
        full = pd.read_parquet(OUT / f"wf_preds_{h}_y3.parquet")
        for m in MODELS:
            base = fold_stats(full, m, h, kh)
            for g in GROUPS:
                p = OUT / f"wf_preds_{h}_y3_no_{g}.parquet"
                if not p.exists() or (m.startswith("Ridge") and False):
                    continue
                dr = pd.read_parquet(p)
                if m not in dr.columns:
                    continue
                st = fold_stats(dr, m, h, kh)
                d = (st["K200초과"] - base["K200초과"])
                dec = d.drop(index="2023-07", errors="ignore")
                worse = int((dec < 0).sum())
                verdict = "기여" if worse >= 7 else ("해로움" if worse <= 4 else "중립")
                rows.append({"길이": h, "모델": m, "뺀묶음": g, "IC_전체": base["IC"].mean(), "IC_뺀판": st["IC"].mean(),
                             "K200초과_전체": base["K200초과"].mean(), "K200초과_뺀판": st["K200초과"].mean(),
                             "뺀판이낮은폴드": f"{worse}/{len(dec)}", "2023H2_차이": d.get("2023-07", np.nan), "판정": verdict})
                for f_, v in d.items():
                    frows.append({"길이": h, "모델": m, "뺀묶음": g, "폴드": f_, "차이": v})
    R = pd.DataFrame(rows)
    R.to_csv(S3 / "prune.csv", index=False)
    pd.DataFrame(frows).to_csv(S3 / "prune_folds.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
