# -*- coding: utf-8 -*-
"""xs_horizon/diag_u300_in_uni.py — U300 에서 학습한 테느포트 점수가 '유니버스 안'에서도 통하나 (케인 2026-12-06, 다시 만들기 전 진단).

    cd korean_mkt_study && python3 xs_horizon/diag_u300_in_uni.py

유니버스 판(유니버스로 학습)은 개발 IC 0.037 로 다시 만들기 기준에 걸렸다. 원인이 '유니버스 안에 예측할 거리가 없어서'인지,
'학습 모집단이 좁아져서'인지 가른다: U300 판 점수(U300 위에서 학습·백분위)를 유니버스(uni_pit) 행만 남겨 다시 순위.
  · IC: 유니버스 행 안에서 R10 순위와의 일별 상관
  · 운용: 5/15 · 10/30, 순 0.23%, 개발 → ① → ② 이어 굴림
산출: out/stage5/u300_in_uni_{ic,metrics}.csv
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
from stage4_eval import ensemble as ens_u300  # noqa: E402
from stage5_highvol import ic_within  # noqa: E402
from stage5_unipit import run_chain, ens_up, SPANS  # noqa: E402

OUT = HERE / "out"; S5 = OUT / "stage5"; H = 10


def main():
    oo = SM.price_matrix()
    U = pd.read_parquet(OUT / "uni_pit" / "panel.parquet", columns=["date", "ticker"]).assign(_in=True)
    def u300(tag):
        E = pd.read_parquet(OUT / f"wf_preds_{H}_ens.parquet") if tag == "dev" else ens_u300(tag)
        return E
    def u300_in(tag):
        E = u300(tag).merge(U, on=["date", "ticker"], how="inner")
        return E
    rows = []
    E = u300("dev"); E = E[(E["date"] >= "2019-01-01") & E[f"R{H}"].notna()]
    Ei = E.merge(U, on=["date", "ticker"], how="inner"); Eo = E.merge(U, on=["date", "ticker"], how="left"); Eo = Eo[Eo["_in"].isna()]
    Ef = ens_up("dev"); Ef = Ef[(Ef["date"] >= "2019-01-01") & Ef[f"R{H}"].notna()]
    for nm, D in (("U300 점수 · U300 전체", E), ("U300 점수 · 유니버스 행만", Ei), ("U300 점수 · 유니버스 밖 행만", Eo),
                  ("유니버스 학습 점수 · 유니버스", Ef)):
        ic = ic_within(D, "ENS")
        rows.append({"판": nm, "하루 종목": round(D.groupby("date").size().mean()), "IC": ic.mean(), "ICIR": ic.mean() / ic.std(),
                     **{str(y): v for y, v in ic.groupby(ic.index.year).mean().items()}})
    T = pd.DataFrame(rows); T.to_csv(S5 / "u300_in_uni_ic.csv", index=False)
    pd.set_option("display.width", 240); pd.set_option("display.max_columns", 20)
    print(T.round(4).to_string(index=False))
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(oo.index); k_oo = ko.shift(-1) / ko - 1
    strat = {}
    for N, X in ((5, 15), (10, 30)):
        strat[f"U300 점수 → 유니버스 안 {N}/{X}"] = run_chain(u300_in, oo, N, X)[0]
        strat[f"U300 점수 → U300 {N}/{X}"] = run_chain(u300, oo, N, X)[0]
    rows = []
    for sp, (a, b) in SPANS.items():
        for nm, s in strat.items():
            s = s.loc[a:b]; kb = k_oo.reindex(s.index).fillna(0)
            rows.append({"구간": sp, "판": nm, **SM.metrics(s), "K200대비_자산비": (1 + s).prod() / (1 + kb).prod() - 1})
    M = pd.DataFrame(rows); M.to_csv(S5 / "u300_in_uni_metrics.csv", index=False)
    print(M[["구간", "판", "CAGR", "MDD", "Sharpe", "Martin", "K200대비_자산비"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
