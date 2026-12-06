# -*- coding: utf-8 -*-
"""xs_horizon/eval_a.py — A 단계 평가 (개발 2019~2023만, 케인 2026-12-06).

    cd korean_mkt_study && python3 xs_horizon/eval_a.py

입력: out/uni_a/wfa_preds_{5,10,15}.parquet · wfa_sel_{h}.csv (wf_a.py)
점수: 모델 7종 + 미리 정한 앙상블 — ENS_ALL(7종 같은 날 백분위 평균) · ENS_TREE(LGB 3종 + CatBoost + ExtraTrees)
      · ENS_H(길이 5·10·15 의 ENS_ALL 평균, 셋 다 있는 날·종목).
IC = 유니버스 행 안에서 원수익 R_h 순위와의 일별 상관.
운용 = 기본 10/30 (케인), 참고 5/15. 순 0.23%. 기준: 코스피200 (시가→시가) · 유니버스 동일가중.
판정 (결과 보기 전 고정): IC ≥ 0.10 그리고 10/30 CAGR ≥ 18% 그리고 연도별 코스피200 대비 플러스 ≥ 4/5.
산출: out/stage5/a_{ic,metrics,yearly,features}.csv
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
from stage5_highvol import ic_within  # noqa: E402

UA = HERE / "out" / "uni_a"; S5 = HERE / "out" / "stage5"
MODELS = ["LGB_reg", "LGB_rank", "LGB_top20", "Ridge", "ExtraTrees", "MLP", "CatBoost"]
TREE = ["LGB_reg", "LGB_rank", "LGB_top20", "CatBoost", "ExtraTrees"]


def load(h):
    E = pd.read_parquet(UA / f"wfa_preds_{h}.parquet")
    for c in MODELS:
        E[c + "_p"] = E.groupby("date")[c].rank(pct=True)
    E["ENS_ALL"] = E[[c + "_p" for c in MODELS]].mean(axis=1)
    E["ENS_TREE"] = E[[c + "_p" for c in TREE]].mean(axis=1)
    return E.rename(columns={f"R{h}": "R"})


def main():
    S5.mkdir(parents=True, exist_ok=True)
    oo = SM.price_matrix(); days = oo.index
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(days); k_oo = ko.shift(-1) / ko - 1
    Es = {h: load(h) for h in (5, 10, 15)}
    J = None
    for h, E in Es.items():
        x = E[["date", "ticker", "ENS_ALL"]].rename(columns={"ENS_ALL": f"e{h}"})
        J = x if J is None else J.merge(x, on=["date", "ticker"])
    J["ENS_H"] = J[["e5", "e10", "e15"]].mean(axis=1)
    for h in Es:
        Es[h] = Es[h].merge(J[["date", "ticker", "ENS_H"]], on=["date", "ticker"], how="left")
    scores = MODELS + ["ENS_ALL", "ENS_TREE", "ENS_H"]
    rows = []
    for h, E in Es.items():
        D = E[E["R"].notna()]
        for sc in scores:
            ic = ic_within(D.dropna(subset=[sc]), sc, "R")
            rows.append({"h": h, "점수": sc, "IC": ic.mean(), "ICIR": ic.mean() / ic.std(),
                         **{str(y): v for y, v in ic.groupby(ic.index.year).mean().items()}})
    T = pd.DataFrame(rows); T.to_csv(S5 / "a_ic.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print("=== IC (유니버스 안, 원수익 순위) 2019~2023 ===\n" + T.round(4).to_string(index=False))
    # 운용
    U = pd.read_parquet(HERE / "out" / "uni_pit" / "panel.parquet", columns=["date", "ticker"])
    mem = U.groupby("date")["ticker"].apply(list)
    rows, yrows = [], []
    for h, E in Es.items():
        st = sorted(E["date"].unique())
        rng = days[days.get_loc(st[0]) + 1: days.get_loc(st[-1]) + 2]
        rng = rng[rng <= "2023-12-31"]
        kb = k_oo.reindex(rng).fillna(0)
        ew = pd.Series({d: oo.loc[d, oo.columns.intersection(mem.get(days[days.get_loc(d) - 1], []))].mean() for d in rng}).fillna(0)
        for sc in scores:
            for N, X in ((10, 30), (5, 15)):
                s, tv = sim_gated(E.dropna(subset=[sc]), oo, sc, 0.0023, rng, N, X, {}, {})
                m = SM.metrics(s)
                yx = [(1 + s[s.index.year == y]).prod() / (1 + kb[kb.index.year == y]).prod() - 1 for y in range(2019, 2024)]
                rows.append({"h": h, "점수": sc, "운용": f"{N}/{X}", **m, "K200대비_자산비": (1 + s).prod() / (1 + kb).prod() - 1,
                             "K200대비_플러스연도": int(sum(v > 0 for v in yx)), "연교체율": tv})
                if N == 10:
                    yrows.append({"h": h, "점수": sc, **{str(y): (1 + s[s.index.year == y]).prod() - 1 for y in range(2019, 2024)}})
        if h == 10:
            rows.append({"h": "-", "점수": "코스피200", "운용": "-", **SM.metrics(kb)})
            rows.append({"h": "-", "점수": "유니버스 동일가중", "운용": "-", **SM.metrics(ew)})
            yrows.append({"h": "-", "점수": "코스피200", **{str(y): (1 + kb[kb.index.year == y]).prod() - 1 for y in range(2019, 2024)}})
    M = pd.DataFrame(rows); M.to_csv(S5 / "a_metrics.csv", index=False)
    Y = pd.DataFrame(yrows); Y.to_csv(S5 / "a_yearly.csv", index=False)
    cols = ["h", "점수", "운용", "CAGR", "변동성", "Sharpe", "MDD", "Calmar", "Martin", "K200대비_자산비", "K200대비_플러스연도", "연교체율"]
    print("\n=== 운용 2019~2023 (순 0.23%) ===\n" + M[cols].round(3).to_string(index=False))
    print("\n=== 10/30 연도별 수익 ===\n" + Y.round(3).to_string(index=False))
    icd = T.set_index(["h", "점수"])["IC"]
    ok = M[(M["운용"] == "10/30")].copy()
    ok["IC"] = [icd.get((r.h, r.점수), np.nan) for r in ok.itertuples()]
    ok["통과"] = (ok["IC"] >= 0.10) & (ok["CAGR"] >= 0.18) & (ok["K200대비_플러스연도"] >= 4)
    print("\n=== 판정 (IC ≥ 0.10 · 10/30 CAGR ≥ 18% · K200 대비 플러스 ≥ 4/5) ===")
    print(ok[["h", "점수", "IC", "CAGR", "K200대비_플러스연도", "통과"]].round(3).to_string(index=False))
    # 피쳐 선택 요약
    fr = []
    for h in (5, 10, 15):
        S = pd.read_csv(UA / f"wfa_sel_{h}.csv")
        g = S.groupby("feature").agg(남은폴드=("kept", "sum"), 평균IC=("ic", "mean"), 평균퍼뮤=("perm_drop", "mean"))
        g["h"] = h; fr.append(g.reset_index())
    F = pd.concat(fr); F.to_csv(S5 / "a_features.csv", index=False)
    for h in (5, 10, 15):
        f = F[F["h"] == h].sort_values(["남은폴드", "평균퍼뮤"], ascending=False)
        print(f"\n-- h={h} 10폴드 중 남은 횟수 상위 15 / 한 번도 안 남은 {int((f['남은폴드'] == 0).sum())}개 --")
        print(", ".join(f"{r.feature}({int(r.남은폴드)}, IC {r.평균IC:+.3f})" for r in f.head(15).itertuples()))


if __name__ == "__main__":
    main()
