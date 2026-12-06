# -*- coding: utf-8 -*-
"""xs_horizon/diag_defensive.py — '모델이 하락장에 강한 건 U300 동일가중 때문인가' (케인 질문 2026-12-06).

    cd korean_mkt_study && python3 xs_horizon/diag_defensive.py

확인 구간 ② (2025-10 ~ 2026-12-04, 분기 재학습 h2b) 와 ① (h1):
1 기준 셋의 분기 수익: 코스피200 · U300 동일가중 · U300 시총가중 (시가→시가, 전날 U300)
2 모델(새 모델 게이트 없음, 10/30)의 베타·상관: 코스피200 · U300 동일가중 · U300 시총가중
3 보유 성격: 보유 종목의 시총 순위(U300 안 백분위)·20일 변동성 백분위 평균, 삼성전자·SK하이닉스 보유일 비율 (분기별)
4 앙상블 구성별: T3(U300 동일가중 베타) 만 · T3k(K200 베타) 만 으로 굴렸을 때 ② 분기 수익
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
from stage3_qa import sim_book  # noqa: E402
from stage3_sim import bench_cw  # noqa: E402
from stage4_eval import ensemble  # noqa: E402

OUT = HERE / "out"


def main():
    oo = SM.price_matrix()
    P = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker", "mcap", "logmcap", "vol20"])
    P = P[P["date"] >= "2023-12-01"]
    bew = SM.bench(P[["date", "ticker"]], oo); bcw = bench_cw(P, oo)
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(oo.index); k200 = ko.shift(-1) / ko - 1
    for tag in ("h1", "h2b"):
        E = ensemble(tag)
        sig = sorted(E["date"].unique())
        last = min(oo.index.get_loc(sig[-1]) + 1, len(oo.index) - 2)
        rng = oo.index[oo.index.get_loc(sig[0]) + 1: last + 1]
        B = pd.DataFrame({"코스피200": k200, "U300동일": bew, "U300시총": bcw}).reindex(rng).fillna(0)
        print(f"\n===== {tag} {rng[0].date()} ~ {rng[-1].date()}")
        res = {}
        for name, col in [("앙상블(T3+T3k)", "ENS"), ("T3만(3·4년)", "T3only"), ("T3k만(3·4년)", "T3konly")]:
            if col == "T3only":
                E[col] = E[["LGB_T3_p", "LGB_T3_y4_p"]].mean(axis=1)
            if col == "T3konly":
                E[col] = E[["LGB_T3k_p", "LGB_T3k_y4_p"]].mean(axis=1)
            s, info, holds = sim_book(E, oo, col, 0.0023, rng, 10, 30, keep_hold=True)
            res[name] = (s, holds)
        tab = pd.concat({**{k: v for k, v in B.items()}, **{k: v[0] for k, v in res.items()}}, axis=1)
        q = (1 + tab).groupby(tab.index.to_period("Q")).prod() - 1
        print("1·4 분기 수익"); print(q.round(3).to_string())
        s = res["앙상블(T3+T3k)"][0]
        print("2 베타·상관 (앙상블, 일 시가→시가)")
        for b in B:
            x = B[b]
            beta = np.cov(s, x)[0, 1] / x.var()
            print(f"   vs {b}: 베타 {beta:.2f} · 상관 {s.corr(x):.2f} · 기준 변동성 {x.std()*np.sqrt(252):.1%}")
        print(f"   모델 변동성 {s.std()*np.sqrt(252):.1%}")
        holds = res["앙상블(T3+T3k)"][1]
        P2 = P.copy(); P2["mcap_pct"] = P2.groupby("date")["mcap"].rank(pct=True)
        P2 = P2.set_index(["date", "ticker"])
        rows = []
        for d in rng:
            prev = oo.index[oo.index.get_loc(d) - 1]
            hs = holds.get(d, set())
            if not hs:
                rows.append({"date": d, "보유수": 0}); continue
            sub = P2.reindex([(prev, t) for t in hs])
            rows.append({"date": d, "보유수": len(hs), "시총백분위": sub["mcap_pct"].mean(), "변동성백분위": sub["vol20"].mean(),
                         "삼성전자": "005930" in hs, "SK하이닉스": "000660" in hs})
        H = pd.DataFrame(rows).set_index("date")
        print("3 보유 성격 (분기 평균)"); print(H.groupby(H.index.to_period("Q")).mean(numeric_only=True).round(2).to_string())


if __name__ == "__main__":
    main()
