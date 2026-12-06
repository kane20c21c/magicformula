# -*- coding: utf-8 -*-
"""xs_horizon/stage5_m3f30.py — 5단계 ③ 모집단 M3/30 (월말 시총 ≥ 3조원 명목 고정 & 외인 ≥ 30%, 케인 2026-12-06).

    cd korean_mkt_study && python3 xs_horizon/build_panel.py --univ m3f30
    for y in 4 3: python3 xs_horizon/walkforward.py --univ m3f30 --h 10 --targets T1 T3 T3k --train-years $y \
                     --folds (6개월, 2019·2018 ~ 2026-07) --eval-end 2026-12-04 --tag full
    python3 xs_horizon/stage5_m3f30.py

(가) M3/30 안에서도 저변동 우위인가 — vol20 5분위(모집단 안 백분위)별 초과수익, 국면(⑦·브레드스)별.
(나) 같은 모델(ENS = LGB T3·T3k × 학습 3·4년 백분위 평균) 5종목, 버퍼 5/15, 순 0.23%.
     참고로 Ridge ENS(같은 조합의 Ridge)도 — M3/30 에서 Ridge IC 가 LGB 보다 높았다.
기준: M3/30 동일가중 · M3/30 시총가중 · 코스피200 · U300 새 모델(ENS 10/30, 그리고 5/15).
구간: 개발 2019~2023 · ① 2024-01~2025-09 (참고) · ② 2025-10~ (참고).
  M3/30 은 6개월 재학습 한 줄로 이어 굴리고 잘라 본다. U300 은 4단계 판(① 6개월 재학습 · ② 분기 재학습 b)을 그대로 쓴다.
산출: out/stage5/m3f30_{decile,metrics,yearly}.csv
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
from stage3_sim import bench_cw  # noqa: E402
from stage4_eval import ensemble  # noqa: E402

OUT = HERE / "out"; MO = OUT / "m3f30"; S5 = OUT / "stage5"; H = 10
DEV_END = pd.Timestamp("2023-12-31")
SPANS = {"개발 2019~2023": ("2019-01-01", "2023-12-31"), "① 2024-01~2025-09 (참고)": ("2024-01-01", "2025-09-30"),
         "② 2025-10~ (참고)": ("2025-10-01", "2026-12-31")}


def ens_m3(kind="LGB"):
    a = pd.read_parquet(MO / f"wf_preds_{H}_full_y3.parquet"); b = pd.read_parquet(MO / f"wf_preds_{H}_full_y4.parquet")
    cols = [f"{kind}_T3", f"{kind}_T3k"]
    b = b[["date", "ticker"] + cols].rename(columns={c: c + "_y4" for c in cols})
    E = a[["date", "ticker", f"R{H}"] + cols].merge(b, on=["date", "ticker"], how="inner")
    cc = cols + [c + "_y4" for c in cols]
    for c in cc:
        E[c + "_p"] = E.groupby("date")[c].rank(pct=True)
    E["ENS"] = E[[c + "_p" for c in cc]].mean(axis=1)
    return E


def decile_table(P):
    hh = pd.read_parquet(KMS.parent / "output" / "market_layer" / "regime_history.parquet"); hh.index = pd.to_datetime(hh.index)
    X = P[(P["date"] <= DEV_END) & P["R10"].notna()].copy()
    X["q"] = np.minimum((X["vol20"] * 5).astype(int), 4) + 1
    X["xs"] = X["R10"] - X.groupby("date")["R10"].transform("mean")
    X = X.merge(pd.DataFrame({"p7": hh["p7"].map({True: "⑦보유", False: "⑦현금"}),
                              "breadth": hh["breadth"].map({True: "브레드스상승", False: "브레드스하락"})}),
                left_on="date", right_index=True, how="left")
    out = {"전체": X.groupby("q")["xs"].mean()}
    for key in ("p7", "breadth"):
        for v, g in X.dropna(subset=[key]).groupby(key):
            out[v] = g.groupby("q")["xs"].mean()
    T = pd.DataFrame(out) * 100
    d = {}
    for nm, g in [("전체", X)] + [(v, g) for key in ("p7", "breadth") for v, g in X.dropna(subset=[key]).groupby(key)]:
        s = g[g["q"] == 5].groupby("date")["xs"].mean() - g[g["q"] == 1].groupby("date")["xs"].mean()
        d[nm] = (s.mean() * 100, s.mean() / s.std() * np.sqrt(s.count()))
    T.loc["고(5)−저(1) %p"] = {k: v[0] for k, v in d.items()}
    T.loc["  t값"] = {k: v[1] for k, v in d.items()}
    yr = X.assign(y=X["date"].dt.year)
    Y = (yr[yr["q"] == 5].groupby("y")["xs"].mean() - yr[yr["q"] == 1].groupby("y")["xs"].mean()) * 100
    return T, Y


def main():
    S5.mkdir(parents=True, exist_ok=True)
    P = pd.read_parquet(MO / "panel.parquet", columns=["date", "ticker", "vol20", "R10", "mcap"])
    T, Y = decile_table(P)
    T.to_csv(S5 / "m3f30_decile.csv")
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print("=== (가) M3/30 안 vol20 5분위별 10일 초과수익 평균% (개발 2015~2023) ===")
    print(T.round(3).to_string()); print("연도별 고−저 %p:", Y.round(2).to_dict())


    # ── (나) 운용 ────────────────────────────────────────────────────────
    oo = SM.price_matrix(); days = oo.index
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(oo.index); k200 = ko.shift(-1) / ko - 1
    E = ens_m3("LGB"); ER = ens_m3("Ridge")
    sig = sorted(E["date"].unique())
    last = min(days.get_loc(sig[-1]) + 1, len(days) - 2)
    rng = days[days.get_loc(sig[0]) + 1: last + 1]
    strat, turn = {}, {}
    strat["M3/30 ENS 5/15"], turn["M3/30 ENS 5/15"] = sim_gated(E, oo, "ENS", 0.0023, rng, 5, 15, {}, {})
    strat["M3/30 ENS 10/20"], turn["M3/30 ENS 10/20"] = sim_gated(E, oo, "ENS", 0.0023, rng, 10, 20, {}, {})
    strat["M3/30 Ridge ENS 5/15 (참고)"], turn["M3/30 Ridge ENS 5/15 (참고)"] = sim_gated(ER, oo, "ENS", 0.0023, rng, 5, 15, {}, {})
    mem = P.groupby("date")["ticker"].apply(list)
    ew = {}
    for i in range(days.get_loc(rng[0]), days.get_loc(rng[-1]) + 1):
        tk = mem.get(days[i - 1]); ew[days[i]] = np.nan if tk is None else oo.iloc[i][oo.columns.intersection(tk)].mean()
    strat["M3/30 동일가중"] = pd.Series(ew).reindex(rng).fillna(0)
    strat["M3/30 시총가중"] = bench_cw(P, oo).reindex(rng).fillna(0)
    strat["코스피200"] = k200.reindex(rng).fillna(0)
    # U300 새 모델 — 개발(wf_preds_10_ens) · ①(h1) · ②(h2b) 이어붙임
    for N, X_ in ((10, 30), (5, 15)):
        parts = []
        Eu = pd.read_parquet(OUT / f"wf_preds_{H}_ens.parquet")
        su = sorted(Eu.loc[Eu[f"R{H}"].notna(), "date"].unique())
        r0 = days[days.get_loc(su[0]) + 1 + H: days.get_loc(su[-1]) + H + 1]
        parts.append(sim_gated(Eu, oo, "ENS", 0.0023, r0, N, X_, {}, {})[0].loc[:"2023-12-31"])
        for tag in ("h1", "h2b"):
            Et = ensemble(tag); st = sorted(Et["date"].unique())
            lt = min(days.get_loc(st[-1]) + 1, len(days) - 2)
            parts.append(sim_gated(Et, oo, "ENS", 0.0023, days[days.get_loc(st[0]) + 1: lt + 1], N, X_, {}, {})[0])
        u = pd.concat(parts); strat[f"U300 새 모델 ENS {N}/{X_}"] = u[~u.index.duplicated()]
    rows, yrows = [], []
    for sp, (a_, b_) in SPANS.items():
        kb = strat["코스피200"].loc[a_:b_]
        for k, s in strat.items():
            s = s.loc[a_:b_].reindex(kb.index).fillna(0)
            m = SM.metrics(s)
            rows.append({"구간": sp, "판": k, **m, "K200대비_자산비": (1 + s).prod() / (1 + kb).prod() - 1,
                         "베타": np.cov(s, kb)[0, 1] / kb.var(), "연교체율": turn.get(k, np.nan)})
    for k, s in strat.items():
        for y, sy in s.loc["2019-01-01":].groupby(s.loc["2019-01-01":].index.year):
            yrows.append({"판": k, "연도": y, "수익": (1 + sy).prod() - 1})
    M = pd.DataFrame(rows); M.to_csv(S5 / "m3f30_metrics.csv", index=False)
    Yr = pd.DataFrame(yrows).pivot(index="판", columns="연도", values="수익"); Yr.to_csv(S5 / "m3f30_yearly.csv")
    cols = ["구간", "판", "CAGR", "변동성", "Sharpe", "MDD", "Calmar", "Martin", "K200대비_자산비", "베타", "연교체율"]
    print("\n=== (나) 운용, 순 0.23% ===")
    print(M[cols].round(3).to_string(index=False)); print(Yr.round(3).to_string())
    # 보유 성격: M3/30 ENS 상위 5 의 모집단 안 vol20·시총 백분위
    Pm = pd.read_parquet(MO / "panel.parquet", columns=["date", "ticker", "vol20", "mcap"])
    Pm["mc_p"] = Pm.groupby("date")["mcap"].rank(pct=True)
    t5 = E.assign(r=E.groupby("date")["ENS"].rank(ascending=False)).query("r <= 5").merge(Pm, on=["date", "ticker"])
    print("\nM3/30 ENS 상위 5 — 모집단 안 vol20·시총 백분위 (연평균)")
    print(t5.groupby(t5["date"].dt.year)[["vol20", "mc_p"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
