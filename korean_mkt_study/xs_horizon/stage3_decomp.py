# -*- coding: utf-8 -*-
"""xs_horizon/stage3_decomp.py — 3-5 분해 · 3-6 스윙 포트와 상관 (학습 3년판, 개발 구간만).

    cd korean_mkt_study && python3 xs_horizon/stage3_decomp.py

3-5 코호트(매일 상위 20, h일 보유, 비용 전) 의 코스피200 대비 초과를 세 조각으로:
    상위20 평균 − K200 = (U300 평균 − K200)              ← 시장 구성 (U300 이 K200 과 다른 몫)
                       + (상위20 의 업종 평균 − U300 평균)  ← 업종 선택
                       + (상위20 − 그 업종 평균)            ← 업종 안 종목 선택
    업종 평균 = 그날 U300 같은 업종 (5종목 미만이면 U300 평균). 연율 = × 252/h.
3-6 스윙 연구 엔진(backtest.run_backtest 기준선, 동결 데이터 data/) 일별 수익과 상관 — 절대 · 코스피200 대비 · 월별.
산출: out/stage3/decomp.csv · decomp_year.csv · swing_corr.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
sys.path.insert(0, str(KMS))
import kms_data as K  # noqa: E402

OUT = HERE / "out"
S3 = OUT / "stage3"
TOP = 20
MODELS = ["B_lowvol", "Ridge_T3", "LGB_T2", "LGB_T3", "LGB_T3k"]


def main():
    P = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker", "sector"])
    k = K.load("kospi200_daily").reset_index(); k["Date"] = pd.to_datetime(k["Date"])
    ko = k.set_index("Date")["Open"]
    rows, yrows = [], []
    for h in (5, 10):
        kh = ko.shift(-(1 + h)) / ko.shift(-1) - 1
        Pr = pd.read_parquet(OUT / f"wf_preds_{h}_y3.parquet")
        Pr = Pr[Pr[f"R{h}"].notna()].merge(P, on=["date", "ticker"], how="left")
        R = f"R{h}"
        g = Pr.groupby("date")[R]
        Pr["u"] = g.transform("mean")
        gs = Pr.groupby(["date", "sector"])[R]
        Pr["sm"] = gs.transform("mean").where(gs.transform("count") >= 5, Pr["u"])
        Pr.loc[Pr["sector"].isna(), "sm"] = Pr.loc[Pr["sector"].isna(), "u"]
        for m in MODELS:
            rk = Pr.groupby("date")[m].rank(ascending=False, method="first")
            T = Pr[rk <= TOP].groupby("date").agg(top=(R, "mean"), sec=("sm", "mean"), u=("u", "first"))
            T["k"] = kh.reindex(T.index)
            T = T.dropna()
            parts = pd.DataFrame({"시장구성": T.u - T.k, "업종선택": T.sec - T.u, "업종안종목": T.top - T.sec, "합계_K200대비": T.top - T.k})
            ann = 252 / h
            d = (parts.mean() * ann).to_dict()
            d.update({"길이": h, "모델": m})
            rows.append(d)
            for y, py in parts.groupby(parts.index.year):
                dy = (py.mean() * ann).to_dict(); dy.update({"길이": h, "모델": m, "연도": y}); yrows.append(dy)
    pd.DataFrame(rows).to_csv(S3 / "decomp.csv", index=False)
    pd.DataFrame(yrows).to_csv(S3 / "decomp_year.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # 3-6 스윙 상관
    sys.path.insert(0, str(KMS))
    import backtest as BT
    panel = BT.load_panel(BT.UniverseParams(), BT.VolScaleParams())
    res = BT.run_backtest(panel, BT.EntryParams(), start="2018-01-01", end="2023-12-31")
    eq = res["equity"]["equity"]                      # 열: equity · cash · mv · n_pos
    sw = eq.pct_change().dropna()
    C = pd.read_csv(S3 / "curves.csv", parse_dates=["date"])
    kd = k.set_index("Date")["Close"].pct_change()
    out = []
    for (h, m, ap), gq in C[C["모델"].isin(MODELS)].groupby(["길이", "모델", "방식"]):
        gq = gq.set_index("date").sort_index()
        r = (1 + gq["누적"]) / (1 + gq["누적"].shift(1)) - 1
        r = r.dropna()
        j = pd.concat({"m": r, "sw": sw, "k": kd}, axis=1).dropna()   # 열 이름 xs 는 DataFrame.xs 메서드와 겹친다
        mo = (1 + j).groupby(j.index.to_period("M")).prod() - 1
        out.append({"길이": h, "모델": m, "방식": ap, "일수": len(j), "상관_절대": j.m.corr(j.sw),
                    "상관_K200대비": (j.m - j.k).corr(j.sw - j.k), "월별상관_절대": mo.m.corr(mo.sw),
                    "월별상관_K200대비": (mo.m - mo.k).corr(mo.sw - mo.k)})
    S = pd.DataFrame(out)
    S.to_csv(S3 / "swing_corr.csv", index=False)
    print(S.round(3).to_string(index=False))
    print("스윙 기준선 2018~2023:", BT.fmt(BT.metrics(res), "swing"))


if __name__ == "__main__":
    main()
