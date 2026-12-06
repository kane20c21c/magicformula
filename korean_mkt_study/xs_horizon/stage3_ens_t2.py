# -*- coding: utf-8 -*-
"""xs_horizon/stage3_ens_t2.py — 앙상블에 LGB_T2(섹터 잔차)를 넣으면? (케인 질문 2026-12-06, 개발 구간만)

    cd korean_mkt_study && python3 xs_horizon/stage3_ens_t2.py

비교 (10일 · 장부 하나 · 10/30 · 순0.23%/0.43% · 게이트 없음 / ⑦ 게이트, 이자 0):
  ENS      = LGB_T3 · LGB_T3k × 학습 3·4년 (현재 제안)
  ENS+T2   = LGB_T2 · LGB_T3 · LGB_T3k × 학습 3·4년
  T2 단독  = LGB_T2 학습 3년 / 4년 각각 (학습 기간 민감도 확인)
기간 2018~2023 (4년판이 없는 2018 은 있는 것만 평균) · 공통 2019~2023 따로.
산출: out/stage3/ens_t2.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
sys.path.insert(0, str(KMS)); sys.path.insert(0, str(HERE))
import kms_data as K  # noqa: E402
import sim_metrics as SM  # noqa: E402
from stage3_gate import sim_gated  # noqa: E402

OUT = HERE / "out"; S3 = OUT / "stage3"; H = 10


def main():
    oo = SM.price_matrix()
    a = pd.read_parquet(OUT / f"wf_preds_{H}_y3.parquet", columns=["date", "ticker", f"R{H}", "LGB_T2", "LGB_T3", "LGB_T3k"])
    b = pd.read_parquet(OUT / f"wf_preds_{H}_y4.parquet", columns=["date", "ticker", "LGB_T2", "LGB_T3", "LGB_T3k"])
    b = b.rename(columns={c: c + "_y4" for c in ["LGB_T2", "LGB_T3", "LGB_T3k"]})
    E = a.merge(b, on=["date", "ticker"], how="left")
    for c in ["LGB_T2", "LGB_T3", "LGB_T3k", "LGB_T2_y4", "LGB_T3_y4", "LGB_T3k_y4"]:
        E[c + "_p"] = E.groupby("date")[c].rank(pct=True)
    E["ENS"] = E[["LGB_T3_p", "LGB_T3k_p", "LGB_T3_y4_p", "LGB_T3k_y4_p"]].mean(axis=1)
    E["ENS_T2"] = E[["LGB_T2_p", "LGB_T3_p", "LGB_T3k_p", "LGB_T2_y4_p", "LGB_T3_y4_p", "LGB_T3k_y4_p"]].mean(axis=1)
    sig = sorted(E.loc[E[f"R{H}"].notna(), "date"].unique())
    rng = oo.index[oo.index.get_loc(sig[0]) + 1 + H: oo.index.get_loc(sig[-1]) + H + 1]
    h = pd.read_parquet(KMS.parent / "output" / "market_layer" / "regime_history.parquet"); h.index = pd.to_datetime(h.index)
    cash_day = (h["p7"].reindex(oo.index).shift(1) == False).to_dict()   # noqa: E712
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(oo.index); k200 = ko.shift(-1) / ko - 1
    rows = []
    for name, col in [("ENS (T3·T3k)", "ENS"), ("ENS+T2", "ENS_T2"), ("T2 단독 3년", "LGB_T2"), ("T2 단독 4년", "LGB_T2_y4"),
                      ("T3 단독 3년", "LGB_T3"), ("T3 단독 4년", "LGB_T3_y4")]:
        Pr = E if not col.endswith("_y4") else E[E["date"] >= "2019-01-01"]
        for gname, cd in (("게이트 없음", {}), ("⑦ 게이트", cash_day)):
            for ck, rt in (("023", 0.0023), ("043", 0.0043)):
                s, tv = sim_gated(Pr, oo, col, rt, rng, 10, 30, cd, {})
                for per, (x0, x1) in {"2018~2023": ("2018-01-01", "2023-12-31"), "2019~2023": ("2019-01-01", "2023-12-31")}.items():
                    if col.endswith("_y4") and per == "2018~2023":
                        continue
                    ss = s.loc[x0:x1]; kb = k200.reindex(ss.index).fillna(0); x = ss - kb
                    hy = x.groupby([x.index.year, x.index.month > 6]).apply(lambda v: (1 + v).prod() - 1)
                    m = SM.metrics(ss); mk = SM.metrics(x)
                    rows.append({"모델": name, "게이트": gname, "비용": ck, "기간": per, "CAGR": m["CAGR"], "Sharpe": m["Sharpe"], "MDD": m["MDD"],
                                 "Martin": m["Martin"], "K200대비CAGR": mk["CAGR"], "반기플러스": f"{int((hy > 0).sum())}/{len(hy)}", "연교체율": tv})
                print(name, gname, ck, flush=True)
    R = pd.DataFrame(rows); R.to_csv(S3 / "ens_t2.csv", index=False)
    pd.set_option("display.width", 220)
    print(R[R["기간"] == "2019~2023"].round(3).to_string(index=False))
    print(R[R["기간"] == "2018~2023"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
