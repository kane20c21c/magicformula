# -*- coding: utf-8 -*-
"""xs_horizon/diag_pick_size.py — 넓은 모집단에서 고르면 실제로 산 종목은 얼마나 작았나 (케인 2026-12-06 "결국 가벼운 종목을 사는 것 아니냐").

    cd korean_mkt_study && python3 xs_horizon/diag_pick_size.py

넓은 모집단 점수(개발 → ① → ②)로 10/30 장부를 굴려 매수 건마다: 그 날 유니버스(시점 그대로) 안이었나 · 매수일 시총 · 보유 수익.
연도별로 유니버스 밖 매수 비율 · 밖 매수의 시총 분포 · 안/밖 평균 보유 수익(비용 전)을 낸다.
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
from stage4_eval import ensemble  # noqa: E402
import diag_tene_nov as DN  # noqa: E402

OUT = HERE / "out"


def main():
    DN.N, DN.X = 10, 30
    oo = SM.price_matrix()
    E = pd.concat([pd.read_parquet(OUT / "wf_preds_10_ens.parquet", columns=["date", "ticker", "ENS"]).query("date <= '2023-12-31'"),
                   ensemble("h1")[["date", "ticker", "ENS"]], ensemble("h2b")[["date", "ticker", "ENS"]]])
    E = E[E["date"] >= "2018-12-01"].drop_duplicates(["date", "ticker"])
    ev, eq, held = DN.run(E, oo, {})
    b = ev[ev["구분"] == "매수"][["신호일", "체결일", "티커"]].reset_index(drop=True)
    s = ev[ev["구분"] == "매도"][["티커", "보유수익"]]
    # 같은 종목의 매수 → 다음 매도 짝짓기
    rets = []
    for t, g in b.groupby("티커"):
        ss = s[s["티커"] == t]["보유수익"].tolist()
        for k, idx in enumerate(g.index):
            rets.append((idx, ss[k] if k < len(ss) else np.nan))
    b["보유수익"] = pd.Series(dict(rets))
    b["신호일"] = pd.to_datetime(b["신호일"])
    U = pd.read_parquet(OUT / "uni_pit" / "panel.parquet", columns=["date", "ticker"]).assign(in_uni=True)
    M = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker", "mcap"])
    b = b.merge(U, left_on=["신호일", "티커"], right_on=["date", "ticker"], how="left").drop(columns=["date", "ticker"])
    b = b.merge(M, left_on=["신호일", "티커"], right_on=["date", "ticker"], how="left").drop(columns=["date", "ticker"])
    b["in_uni"] = b["in_uni"].fillna(False).astype(bool)
    b = b[b["신호일"] >= "2019-01-01"]
    b["연도"] = b["신호일"].dt.year
    g = b.groupby("연도")
    T = pd.DataFrame({
        "매수건수": g.size(),
        "유니버스 밖 비율": g["in_uni"].apply(lambda x: 1 - x.mean()),
        "밖 시총 중앙(억)": b[~b.in_uni].groupby("연도")["mcap"].median() / 1e8,
        "밖 시총 25%(억)": b[~b.in_uni].groupby("연도")["mcap"].quantile(0.25) / 1e8,
        "안 시총 중앙(억)": b[b.in_uni].groupby("연도")["mcap"].median() / 1e8,
        "밖 평균수익": b[~b.in_uni].groupby("연도")["보유수익"].mean(),
        "안 평균수익": b[b.in_uni].groupby("연도")["보유수익"].mean(),
    })
    pd.set_option("display.width", 220)
    print(T.round(3).to_string())
    for nm, x in (("밖", b[~b.in_uni]), ("안", b[b.in_uni])):
        print(f"{nm}: {len(x)}건 · 시총 중앙 {x.mcap.median() / 1e8:,.0f}억 · 3천억 미만 {(x.mcap < 3e11).mean():.0%} · 1조 미만 {(x.mcap < 1e12).mean():.0%}"
              f" · 평균 보유수익 {x['보유수익'].mean():+.2%} · 승률 {(x['보유수익'] > 0).mean():.0%}")
    T.to_csv(OUT / "stage5" / "pick_size.csv")


if __name__ == "__main__":
    main()
