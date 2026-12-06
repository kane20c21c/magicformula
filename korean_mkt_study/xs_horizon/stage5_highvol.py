# -*- coding: utf-8 -*-
"""xs_horizon/stage5_highvol.py — 5단계 ① 고변동 안에서 승자 고르기 (케인 2026-12-06 "수익 추구형").

    cd korean_mkt_study && python3 xs_horizon/stage5_highvol.py [--skip-train]

고변동 = 그날 vol20 백분위 ≥ 0.7 (U300 안 8~10분위, t 에 아는 값). 개발 구간만 (2019~2023 검증, 학습 4년).
1a 진단 (새 학습 없음): 기존 개발 예측(wf_preds_10_y4 · ENS)과 10일 단일 피쳐가 고변동 안에서도 순위를 맞히나
   — IC = 점수 vs 고변동 안 R10 순위 (일별 스피어만), 상위 10 − 고변동 평균 (10일, 비용 전).
1b 새 학습: 고변동 행만으로 학습. 타깃 = 고변동 안 순위로 다시 매긴 T1·T3k (같은 날 순위라 단조 — 잔차 순위와 같다).
   walkforward.run_h 그대로 (LGB 고정 보수값 · Ridge). 운용 = 장부 하나 10/30 (고변동에서 빠지면 다음 날 매도).
기준: 고변동 동일가중 · U300 동일가중 · 코스피200 · 새 모델(ENS 10/30).
산출: out/stage5/highvol_{ic,feat_ic,metrics,yearly}.csv · wf_preds_10_hv.parquet
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
sys.path.insert(0, str(KMS)); sys.path.insert(0, str(HERE))
import kms_data as K  # noqa: E402
import sim_metrics as SM  # noqa: E402
import walkforward as WF  # noqa: E402
from stage3_gate import sim_gated  # noqa: E402

OUT = HERE / "out"; S5 = OUT / "stage5"; H = 10; HV = 0.7


def ic_within(df, score, ref="R10"):
    """일별 스피어만 (벡터화). 그날 20종목 미만은 버림."""
    D = df[["date", score, ref]].dropna()
    g = D.groupby("date")
    x = g[score].rank(); y = g[ref].rank()
    t = pd.DataFrame({"date": D["date"], "x": x, "y": y})
    t["xc"] = t["x"] - t.groupby("date")["x"].transform("mean"); t["yc"] = t["y"] - t.groupby("date")["y"].transform("mean")
    t["xy"] = t["xc"] * t["yc"]; t["xx"] = t["xc"] ** 2; t["yy"] = t["yc"] ** 2
    s_ = t.groupby("date")[["xy", "xx", "yy"]].sum(); n = t.groupby("date").size()
    ic = s_["xy"] / np.sqrt(s_["xx"] * s_["yy"])
    return ic[(n >= 20) & (s_["xx"] > 0)]


def top_minus_mean(df, score, n=10):
    r = df.assign(_r=df.groupby("date")[score].rank(ascending=False, method="first"))
    return (r[r["_r"] <= n].groupby("date")["R10"].mean() - df.groupby("date")["R10"].mean()).dropna()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-train", action="store_true"); a = ap.parse_args()
    S5.mkdir(parents=True, exist_ok=True)
    feats = [f for g in json.load(open(OUT / "features.json"))[str(H)].values() for f in g]
    P = pd.read_parquet(OUT / "panel.parquet")
    P = P[P["date"] <= WF.DEV_END]
    hv = P[P["vol20"] >= HV].copy()
    print("고변동 행", len(hv), "하루 평균", round(hv.groupby("date").size().mean(), 1), flush=True)

    # ── 1a: 기존 예측 · 단일 피쳐의 고변동 안 IC ─────────────────────────
    W = pd.read_parquet(OUT / f"wf_preds_{H}_y4.parquet")
    E = pd.read_parquet(OUT / f"wf_preds_{H}_ens.parquet", columns=["date", "ticker", "ENS"])
    W = W.merge(E, on=["date", "ticker"], how="left").merge(P[["date", "ticker", "vol20"]], on=["date", "ticker"])
    W = W[W["R10"].notna() & (W["date"] >= "2019-01-01")]
    rows = []
    for sc in ["ENS", "LGB_T1", "LGB_T3", "LGB_T3k", "Ridge_T1", "B_reversal", "B_momentum", "B_lowvol"]:
        for nm, D in (("U300 전체", W), ("고변동 안", W[W["vol20"] >= HV])):
            ic = ic_within(D, sc); ex = top_minus_mean(D, sc)
            rows.append({"점수": sc, "범위": nm, "IC": ic.mean(), "IC>0 날 비율": (ic > 0).mean(),
                         "ICIR": ic.mean() / ic.std(), "상위10−평균(10일)": ex.mean(),
                         "연도별IC": " ".join(f"{y}:{v:+.3f}" for y, v in ic.groupby(ic.index.year).mean().items())})
    T = pd.DataFrame(rows); T.to_csv(S5 / "highvol_ic.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 20); pd.set_option("display.max_colwidth", 90)
    print("\n=== 1a 기존 예측: U300 전체 vs 고변동 안 (2019~2023) ===")
    print(T.round(4).to_string(index=False))
    fr = []
    hd = hv[hv["R10"].notna()]
    ud = P[P["R10"].notna()]
    for f in feats:
        a_ = ic_within(hd, f).mean(); b_ = ic_within(ud, f).mean()
        fr.append({"피쳐": f, "고변동 안 IC": a_, "U300 전체 IC": b_})
    F = pd.DataFrame(fr).sort_values("고변동 안 IC", key=abs, ascending=False); F.to_csv(S5 / "highvol_feat_ic.csv", index=False)
    print("\n=== 1a 단일 피쳐 IC (2015~2023, 고변동 안 |IC| 상위 15) ===")
    print(F.head(15).round(4).to_string(index=False))


    # ── 1b: 고변동 전용 학습 ─────────────────────────────────────────────
    pp = OUT / f"wf_preds_{H}_hv.parquet"
    if not a.skip_train or not pp.exists():
        X = hv.copy()
        for t in ("T1", "T3k"):
            X[f"{t}_{H}"] = X.groupby("date")[f"{t}_{H}"].rank(pct=True)     # 고변동 안 순위로 다시 매김
        WF.TRAIN_YEARS = 4
        Pr = WF.run_h(X, H, feats, ["T1", "T3k"])
        Pr.to_parquet(pp, index=False)
    Pr = pd.read_parquet(pp)
    for c in ("LGB_T1", "LGB_T3k"):
        Pr[c + "_p"] = Pr.groupby("date")[c].rank(pct=True)
    Pr["HV_ENS"] = Pr[["LGB_T1_p", "LGB_T3k_p"]].mean(axis=1)
    rows = []
    for sc in ["LGB_T1", "LGB_T3k", "Ridge_T1", "Ridge_T3k", "HV_ENS"]:
        ic = ic_within(Pr[Pr["R10"].notna()], sc); ex = top_minus_mean(Pr[Pr["R10"].notna()], sc)
        rows.append({"점수": sc, "IC": ic.mean(), "IC>0 날 비율": (ic > 0).mean(), "ICIR": ic.mean() / ic.std(),
                     "상위10−고변동평균(10일)": ex.mean(),
                     "연도별IC": " ".join(f"{y}:{v:+.3f}" for y, v in ic.groupby(ic.index.year).mean().items())})
    print("\n=== 1b 고변동 전용 학습 — 고변동 안 IC (2019~2023) ===")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # ── 운용 비교 (10/30, 순 0.23%) ──────────────────────────────────────
    oo = SM.price_matrix()
    sig = sorted(Pr.loc[Pr["R10"].notna(), "date"].unique())
    rng = oo.index[oo.index.get_loc(sig[0]) + 1 + H: oo.index.get_loc(sig[-1]) + H + 1]
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(oo.index); kb = (ko.shift(-1) / ko - 1).reindex(rng).fillna(0)
    Eall = pd.read_parquet(OUT / f"wf_preds_{H}_ens.parquet")
    strat, turn = {"코스피200": kb}, {}
    for sc in ("HV_ENS", "LGB_T1", "LGB_T3k"):
        strat[f"고변동 전용 {sc} 10/30"], turn[sc] = sim_gated(Pr, oo, sc, 0.0023, rng, 10, 30, {}, {})
    strat["새 모델 ENS 10/30 (U300)"], turn["ENS"] = sim_gated(Eall, oo, "ENS", 0.0023, rng, 10, 30, {}, {})
    # 동일가중 기준: 그날 집합을 다음 날 시가→시가로 (비용 없음)
    days = oo.index
    def ew(D):
        r = []
        for i in range(days.get_loc(rng[0]), days.get_loc(rng[-1]) + 1):
            tk = D.get(days[i - 1])
            r.append(np.nan if tk is None else oo.iloc[i][oo.columns.intersection(tk)].mean())
        return pd.Series(r, index=rng).fillna(0)
    P2 = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker", "vol20"])
    strat["고변동 동일가중"] = ew({d: g["ticker"].tolist() for d, g in P2[P2["vol20"] >= HV].groupby("date")})
    strat["U300 동일가중"] = ew({d: g["ticker"].tolist() for d, g in P2.groupby("date")})
    mrows, yrows = [], []
    for k, s in strat.items():
        s = s.loc["2019-01-01":"2023-12-31"]; k_ = kb.loc[s.index]
        m = SM.metrics(s)
        mrows.append({"판": k, **m, "K200대비_자산비": (1 + s).prod() / (1 + k_).prod() - 1,
                      "베타": np.cov(s, k_)[0, 1] / k_.var(),
                      "연교체율": next((v for kk, v in turn.items() if kk in k), np.nan)})
        for y, sy in s.groupby(s.index.year):
            yrows.append({"판": k, "연도": y, "수익": (1 + sy).prod() - 1})
    M = pd.DataFrame(mrows); M.to_csv(S5 / "highvol_metrics.csv", index=False)
    Y = pd.DataFrame(yrows).pivot(index="판", columns="연도", values="수익"); Y.to_csv(S5 / "highvol_yearly.csv")
    print("\n=== 운용 2019~2023, 순 0.23% ===")
    print(M.round(3).to_string(index=False)); print(Y.round(3).to_string())


if __name__ == "__main__":
    main()
