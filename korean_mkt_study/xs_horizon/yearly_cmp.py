# -*- coding: utf-8 -*-
"""xs_horizon/yearly_cmp.py — 연도별 수익: 유니버스용으로 새로 만든 모델들 vs 넓은 모집단 '새 10/30' (케인 2026-12-06).

    cd korean_mkt_study && zsh xs_horizon/run_a_ref.sh && python3 xs_horizon/yearly_cmp.py

모두 10/30 · 순 0.23% · 개발(2019~2023) → ①(6개월 재학습) → ②(분기 재학습) 이어 굴림 (각 판 자기 예측).
  넓은 모집단 새 10/30          : 4단계 ENS (stage5_compare 의 '새 10/30' 과 같은 판)
  넓은 모집단 점수 → 유니버스 안 : 같은 점수, 유니버스(시점 그대로) 종목만 남겨 순위
  ④ 유니버스로 학습            : §19
  ⑤B 넓게 학습·유니버스 분포     : §20
  A ENS_H (5·10·15 묶음)        : §21 미리 정한 길이 묶음 앙상블
  A h15 ENS_TREE                : §21 개발 구간 10/30 최고 (사후 선택이라 참고)
기준: 코스피200 (시가→시가) · 유니버스 동일가중.
산출: out/stage5/yearly_cmp.csv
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
import stage5_unipit as UP4  # noqa: E402
import stage5_uniwide as UW  # noqa: E402

OUT = HERE / "out"; UA = OUT / "uni_a"; S5 = OUT / "stage5"
MODELS = ["LGB_reg", "LGB_rank", "LGB_top20", "Ridge", "ExtraTrees", "MLP", "CatBoost"]
TREE = ["LGB_reg", "LGB_rank", "LGB_top20", "CatBoost", "ExtraTrees"]
U = pd.read_parquet(OUT / "uni_pit" / "panel.parquet", columns=["date", "ticker"])


def a_load(h, tag):
    sfx = "" if tag == "dev" else f"_{tag}"
    E = pd.read_parquet(UA / f"wfa_preds_{h}{sfx}.parquet")
    for c in MODELS:
        E[c + "_p"] = E.groupby("date")[c].rank(pct=True)
    E["ENS_ALL"] = E[[c + "_p" for c in MODELS]].mean(axis=1)
    E["ENS_TREE"] = E[[c + "_p" for c in TREE]].mean(axis=1)
    E["R10"] = E[f"R{h}"]
    return E


def a_ensh(tag):
    J = None
    for h in (5, 10, 15):
        x = a_load(h, tag)[["date", "ticker", "ENS_ALL"] + (["R10"] if h == 10 else [])].rename(columns={"ENS_ALL": f"e{h}"})
        J = x if J is None else J.merge(x, on=["date", "ticker"])
    J["ENS"] = J[["e5", "e10", "e15"]].mean(axis=1)
    return J


def u300(tag):
    return pd.read_parquet(OUT / "wf_preds_10_ens.parquet") if tag == "dev" else ens_u300(tag)


def main():
    oo = SM.price_matrix(); days = oo.index
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(days); k_oo = ko.shift(-1) / ko - 1
    getters = {
        "넓은 모집단 새 10/30": u300,
        "넓은 모집단 점수 → 유니버스 안": lambda t: u300(t).merge(U, on=["date", "ticker"]),
        "④ 유니버스로 학습": UP4.ens_up,
        "⑤B 넓게 학습·유니버스 분포": UW.ens_w,
        "A ENS_H (5·10·15 묶음)": a_ensh,
        "A h15 ENS_TREE (참고)": lambda t: a_load(15, t).assign(ENS=lambda d: d["ENS_TREE"]),
    }
    S = {nm: UP4.run_chain(g, oo, 10, 30)[0] for nm, g in getters.items()}
    mem = U.groupby("date")["ticker"].apply(list)
    idx = S["넓은 모집단 새 10/30"].index
    S["유니버스 동일가중"] = pd.Series({d: oo.loc[d, oo.columns.intersection(mem.get(days[days.get_loc(d) - 1], []))].mean()
                                  for d in idx}).fillna(0)
    S["코스피200"] = k_oo.reindex(idx).fillna(0)
    rows = {}
    for nm, s in S.items():
        s = s.reindex(idx).fillna(0)
        r = {str(y): (1 + s[s.index.year == y]).prod() - 1 for y in range(2019, 2027)}
        for sp, (a, b) in UP4.SPANS.items():
            x = s.loc[a:b]; r[sp + " CAGR"] = SM.metrics(x)["CAGR"]; r[sp + " MDD"] = SM.metrics(x)["MDD"]
        rows[nm] = r
    T = pd.DataFrame(rows).T; T.to_csv(S5 / "yearly_cmp.csv")
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print(T[[str(y) for y in range(2019, 2027)]].round(3).to_string())
    print(T[[c for c in T.columns if "CAGR" in c or "MDD" in c]].round(3).to_string())


if __name__ == "__main__":
    main()
