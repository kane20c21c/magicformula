# -*- coding: utf-8 -*-
"""xs_horizon/stage3_gate.py — 제안 모델 + ⑦ 게이트 ('유-새 모델') 추정 (케인 2026-12-05 밤, 개발 구간만).

    cd korean_mkt_study && python3 xs_horizon/stage3_gate.py

모델: 10일 · 장부 하나 · 버퍼 10/30 (비교 20/40) · 앙상블 점수 (stage3_final.py 가 만든 out/wf_preds_10_ens.parquet).
게이트 (유스윙과 같은 규칙): 전날 ⑦(통일장 C2+갭쇼크, regime_history p7) = 현금이면 그날 시가에 전량 매도·매수 없음.
  보유로 돌아오면 그날 시가에 점수 상위로 다시 채운다. 매도 비용은 매수 때 왕복으로 이미 낸 관례(A·B 와 같음).
현금 이자: 0 / 콜 1일물(ECOS CALL1D, 연구 Rf 기본 — 케인 2026-11-17) 두 가지. 게이트 없는 판도 같은 기준.
기준: 코스피200 (시가→시가). 기간 2018~2023 · 2019~2023. 사전 등록 기준(PLAN §12)도 판정.
산출: out/stage3/gate_{metrics,yearly}.csv · gate_curves.csv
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

OUT = HERE / "out"; S3 = OUT / "stage3"
H = 10


def sim_gated(Pr, oo, model, rt, rng, N, X, cash_day, rf):
    """cash_day: 날짜 → True 면 그날 시가부터 현금. rf: 날짜 → 그날 현금 일이자(없으면 0)."""
    days = oo.index; A = oo.to_numpy(); col = {t: j for j, t in enumerate(oo.columns)}
    rank = Pr.assign(_r=Pr.groupby("date")[model].rank(ascending=False, method="first"))
    by_day = {d: g.set_index("ticker")["_r"] for d, g in rank.groupby("date")}
    pos, cash, bought = {}, 1.0, 0.0
    ret = pd.Series(np.nan, index=days)
    s, e = days.get_loc(rng[0]), days.get_loc(rng[-1])
    for i in range(s, e + 1):
        d = days[i]; total = cash + sum(pos.values())
        if cash_day.get(d, False):
            cash += sum(pos.values()); pos = {}
        else:
            r = by_day.get(days[i - 1])
            if r is not None:
                for t in list(pos):
                    rr = r.get(t)
                    if rr is None or rr > X:
                        cash += pos.pop(t)
                for t in r[r <= N].sort_values().index:
                    if len(pos) >= N: break
                    if t in pos or t not in col: continue
                    amt = min(cash, total / N)
                    if amt <= 1e-12: break
                    cash -= amt; pos[t] = amt * (1 - rt); bought += amt / total
        for t in pos: pos[t] *= 1 + A[i, col[t]]
        cash *= 1 + rf.get(d, 0.0)
        after = cash + sum(pos.values())
        ret.iloc[i] = after / total - 1
    return ret.reindex(rng).fillna(0), bought / (len(rng) / 252)


def main():
    oo = SM.price_matrix()
    E = pd.read_parquet(OUT / f"wf_preds_{H}_ens.parquet")
    sig = sorted(E.loc[E[f"R{H}"].notna(), "date"].unique())
    rng = oo.index[oo.index.get_loc(sig[0]) + 1 + H: oo.index.get_loc(sig[-1]) + H + 1]
    h = pd.read_parquet(KMS.parent / "output" / "market_layer" / "regime_history.parquet"); h.index = pd.to_datetime(h.index)
    p7 = h["p7"].reindex(oo.index)
    cash_day = (p7.shift(1) == False).to_dict()                     # noqa: E712 — 전날 판정이 현금(False)인 날
    er = K.load("ecos_rates", set="indices"); er["date"] = pd.to_datetime(er["date"])
    call = er[er["name"] == "CALL1D"].set_index("date")["rate"].sort_index().reindex(oo.index).ffill() / 100 / 252
    rf0, rfc = {}, call.fillna(0).to_dict()
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(oo.index); k200 = ko.shift(-1) / ko - 1
    ki = K.load("krx_indices", set="indices"); ki["date"] = pd.to_datetime(ki["date"])
    cl = ki.pivot_table(index="date", columns="name", values="close"); r60 = cl / cl.shift(60) - 1
    small = ((r60["코스피 소형주"] - r60["코스피 대형주"]) > 0).shift(1)
    nogate = {}
    series, turn = {}, {}
    for N, X in [(10, 30), (20, 40)]:
        for ck, rt in (("023", 0.0023), ("043", 0.0043)):
            for gname, cd in (("게이트 없음", {}), ("⑦ 게이트", cash_day)):
                for rname, rf in (("이자0", rf0), ("콜금리", rfc)):
                    if gname == "게이트 없음" and rname == "콜금리":
                        continue
                    key = f"{N}/{X} · 순{ck} · {gname} · {rname}"
                    series[key], turn[key] = sim_gated(E, oo, "ENS", rt, rng, N, X, cd, rf)
                    print(key, "완료", flush=True)
    rows, yrows = [], []
    cash_share = {}
    for per, (a, b) in {"2018~2023": ("2018-01-01", "2023-12-31"), "2019~2023": ("2019-01-01", "2023-12-31")}.items():
        cs = pd.Series(cash_day).reindex(rng).fillna(False).loc[a:b]
        cash_share[per] = float(cs.mean())
        kb = k200.reindex(rng).fillna(0).loc[a:b]
        rows.append({"기간": per, "전략": "코스피200", **SM.metrics(kb)})
        for key, s in series.items():
            s = s.loc[a:b]
            x = s - kb
            hy = x.groupby([x.index.year, x.index.month > 6]).apply(lambda v: (1 + v).prod() - 1)
            sm = small.reindex(x.index).fillna(False).astype(bool)
            d = {"기간": per, "전략": key, **SM.metrics(s)}
            mk = SM.metrics(x)
            d.update({"K200대비CAGR": mk["CAGR"], "K200대비Sharpe": mk["Sharpe"], "K200대비MDD": mk["MDD"],
                      "반기플러스": f"{int((hy > 0).sum())}/{len(hy)}", "중소형우위_K200대비연율": x[sm].mean() * 252,
                      "연교체율": turn[key]})
            rows.append(d)
            if per == "2018~2023":
                for y, sy in s.groupby(s.index.year):
                    yrows.append({"전략": key, "연도": y, "수익": (1 + sy).prod() - 1, "MDD": SM.metrics(sy)["MDD"],
                                  "코스피200": (1 + kb.reindex(sy.index)).prod() - 1})
    M = pd.DataFrame(rows); M.to_csv(S3 / "gate_metrics.csv", index=False)
    Y = pd.DataFrame(yrows); Y.to_csv(S3 / "gate_yearly.csv", index=False)
    cur = pd.DataFrame({k: (1 + v).cumprod() - 1 for k, v in series.items() if "순023" in k})
    cur["코스피200"] = (1 + k200.reindex(rng).fillna(0)).cumprod() - 1
    cur.to_csv(S3 / "gate_curves.csv")
    # 유스윙과 상관
    fc = pd.read_csv(S3 / "final_curves.csv", index_col=0, parse_dates=True)
    us = ((1 + fc["유스윙 (스윙+⑦)"]) / (1 + fc["유스윙 (스윙+⑦)"].shift(1)) - 1).dropna()
    g = series["10/30 · 순023 · ⑦ 게이트 · 이자0"]
    j = pd.concat({"g": g, "u": us}, axis=1).dropna()
    mo = (1 + j).groupby(j.index.to_period("M")).prod() - 1
    pd.set_option("display.width", 280); pd.set_option("display.max_columns", 30)
    cols = ["기간", "전략", "CAGR", "변동성", "Sharpe", "Sortino", "MDD", "Calmar", "Ulcer", "Martin", "Omega", "K200대비CAGR", "K200대비Sharpe",
            "반기플러스", "중소형우위_K200대비연율", "연교체율"]
    print(M[cols].round(3).to_string(index=False))
    print(Y.pivot_table(index="전략", columns="연도", values="수익").round(3).to_string())
    print(Y.pivot_table(index="전략", columns="연도", values="MDD").round(3).to_string())
    print("⑦ 현금일 비율", {k: round(v, 3) for k, v in cash_share.items()})
    print("유-새모델 vs 유스윙 상관 일", round(j.g.corr(j.u), 3), "월", round(mo.g.corr(mo.u), 3))


if __name__ == "__main__":
    main()
