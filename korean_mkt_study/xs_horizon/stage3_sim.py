# -*- coding: utf-8 -*-
"""xs_horizon/stage3_sim.py — 3단계 운용 시뮬레이션 · 기준 3개 · 사전 등록 기준 판정 (개발 구간만).

    cd korean_mkt_study && python3 xs_horizon/stage3_sim.py

입력: out/wf_preds_{h}_{y4|y3}.parquet (walkforward.py --train-years 4/3), out/panel.parquet, out/regime.parquet
운용 (PLAN §12 3-3)
  A  1/h 몫 · 상계 · 버퍼 없음 (sim_metrics.py 와 같음 — 그 함수를 재사용)
  B  장부 하나 · 버퍼 20/40: 매일 t 점수로 t+1 시가에 — 40위 밖(또는 그날 순위 없음) 보유 매도,
     빈 칸은 20위 안 미보유 종목을 순위대로 (한 칸 = 그때 총자산의 1/20, 현금 한도 안). 보유 중엔 가중 표류.
  비용: 매수 금액 × 왕복 비용 (A 와 같은 관례). 0.23% · 0.43%.
기준: 코스피200(주) · U300 동일가중 · U300 시총가중(전날 시총 비중, 매일 재균형). 모두 시가→시가, 비용 없음.
사전 등록 기준 (PLAN §12): C1 K200 대비 순(0.23%) CAGR > 0 · C1b 반기 중 K200 대비 플러스 ≥ 60%
  · C2 '중소형 우위' 날 K200 대비 연율 > −5% · C3 순(0.43%) K200 대비 CAGR ≥ 0 → '견고'.
산출 (git 밖): out/stage3/{metrics,criteria,yearly,regime,curves}.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import kms_data as K  # noqa: E402
import sim_metrics as SM  # noqa: E402

OUT = HERE / "out"
S3 = OUT / "stage3"
TOP, EXIT = 20, 40
COSTS = {"순023": 0.0023, "순043": 0.0043}
TARGETS = ("T1", "T2", "T3", "T3k")
BASE = ["B_reversal", "B_momentum", "B_lowvol"]
CURVE_MODELS = ["B_lowvol", "Ridge_T3", "LGB_T2", "LGB_T3", "LGB_T3k"]


def sim_A(Pr, oo, h, model, rng):
    g, c, f = SM.simulate(Pr, oo, h, model)
    out = {"비용전": g}
    for k, v in c.items():
        out["순" + k.replace(".", "").replace("%", "")] = g - v
    return {k: v.reindex(rng) for k, v in out.items()}, f * 252 / h


def sim_B(Pr, oo, model, rt, rng):
    days = oo.index
    A = oo.to_numpy()
    col = {t: j for j, t in enumerate(oo.columns)}
    rank = Pr.assign(_r=Pr.groupby("date")[model].rank(ascending=False, method="first"))
    by_day = {d: g.set_index("ticker")["_r"] for d, g in rank.groupby("date")}
    pos: dict = {}
    cash = 1.0
    ret = pd.Series(np.nan, index=days)
    bought = 0.0
    start = days.get_loc(rng[0])
    end = days.get_loc(rng[-1])
    for i in range(start, end + 1):
        sig = days[i - 1]
        r = by_day.get(sig)
        total = cash + sum(pos.values())
        if r is not None:
            for t in list(pos):
                if r.get(t, 1e9) > EXIT:
                    cash += pos.pop(t)
            cands = r[r <= TOP].sort_values().index
            for t in cands:
                if len(pos) >= TOP:
                    break
                if t in pos or t not in col:
                    continue
                amt = min(cash, total / TOP)
                if amt <= 1e-12:
                    break
                cash -= amt
                pos[t] = amt * (1 - rt)
                bought += amt / total          # 그때 포트 평가액 대비 (2026-12-05 수정: 종전엔 처음 자본 대비라 회전율이 부풀었다)
        before = cash + sum(pos.values())
        for t in pos:
            pos[t] *= 1 + A[i, col[t]]
        after = cash + sum(pos.values())
        ret.iloc[i] = after / total - 1 if total > 0 else 0.0
    years = len(rng) / 252
    return ret.reindex(rng), bought / years


def bench_cw(P, oo):
    days = oo.index
    nxt = dict(zip(days[:-1], days[1:]))
    col = {t: j for j, t in enumerate(oo.columns)}
    A = oo.to_numpy()
    out = {}
    for d, g in P.groupby("date"):
        if d not in nxt:
            continue
        g = g[g["ticker"].isin(col) & (g["mcap"] > 0)]
        w = g["mcap"].to_numpy(float)
        r = A[days.get_loc(nxt[d]), [col[t] for t in g["ticker"]]]
        out[nxt[d]] = float((w * r).sum() / w.sum())
    return pd.Series(out)


def main():
    S3.mkdir(parents=True, exist_ok=True)
    oo = SM.price_matrix()
    P = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker", "mcap"])
    P = P[P["date"] <= "2023-12-31"]
    bew = SM.bench(P[["date", "ticker"]], oo)
    bcw = bench_cw(P, oo)
    k2 = K.load("kospi200_daily").reset_index()
    k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(oo.index)
    k200 = ko.shift(-1) / ko - 1
    reg = pd.read_parquet(OUT / "regime.parquet").set_index("date")
    reg_prev = reg.shift(1).reindex(oo.index)                  # 그날 시가→다음 시가 수익엔 전날 마감 태그
    rows, crit, yrows, rrows, curves = [], [], [], [], []
    for tag in ("y4", "y3"):
        for h in (5, 10):
            Pr = pd.read_parquet(OUT / f"wf_preds_{h}_{tag}.parquet")
            Prl = Pr[Pr[f"R{h}"].notna()]
            sig = sorted(Prl["date"].unique())
            first = oo.index.get_loc(sig[0]) + 1 + h
            last = oo.index.get_loc(sig[-1]) + h
            rng = oo.index[first:last + 1]
            B = {"K200": k200.reindex(rng).fillna(0), "U300EW": bew.reindex(rng).fillna(0), "U300CW": bcw.reindex(rng).fillna(0)}
            for bn, b in B.items():
                d = SM.metrics(b)
                d.update({"학습": tag, "길이": h, "모델": "기준:" + bn, "방식": "-", "비용": "없음", "구분": "절대", "연교체율": np.nan})
                rows.append(d)
            models = BASE + [f"{m}_{t}" for m in ("Ridge", "LGB") for t in TARGETS]
            for m in models:
                series = {}
                sa, fa = sim_A(Prl, oo, h, m, rng)
                for k, s in sa.items():
                    series[("A", k)] = (s, fa)
                for k, rt in COSTS.items():
                    sb, fb = sim_B(Pr, oo, m, rt, rng)
                    series[("B", k)] = (sb, fb)
                for (ap, ck), (s, f) in series.items():
                    s = s.fillna(0)
                    for kind, r in (("절대", s), ("K200대비", s - B["K200"]), ("U300EW대비", s - B["U300EW"]), ("U300CW대비", s - B["U300CW"])):
                        d = SM.metrics(r)
                        d.update({"학습": tag, "길이": h, "모델": m, "방식": ap, "비용": ck, "구분": kind, "연교체율": f})
                        rows.append(d)
                for ap in ("A", "B"):
                    s23 = series[(ap, "순023")][0].fillna(0)
                    s43 = series[(ap, "순043")][0].fillna(0)
                    x = s23 - B["K200"]
                    x43 = s43 - B["K200"]
                    hy = x.groupby([x.index.year, (x.index.month > 6)]).apply(lambda v: (1 + v).prod() - 1)
                    sl = reg_prev["small_lead"].reindex(x.index).fillna(False).astype(bool)
                    small = x[sl].mean() * 252
                    large = x[~sl].mean() * 252
                    c1 = SM.metrics(x)["CAGR"]
                    c3 = SM.metrics(x43)["CAGR"]
                    crit.append({"학습": tag, "길이": h, "모델": m, "방식": ap, "K200대비CAGR_023": c1, "반기플러스비율": (hy > 0).mean(),
                                 "반기수": len(hy), "중소형우위_연율": small, "중소형우위_일수": int(sl.sum()), "대형우위_연율": large,
                                 "K200대비CAGR_043": c3, "C1": c1 > 0, "C1b": (hy > 0).mean() >= 0.6, "C2": small > -0.05,
                                 "통과": (c1 > 0) and ((hy > 0).mean() >= 0.6) and (small > -0.05), "견고": c3 >= 0})
                    for col_, msk in (("브레드스상승", reg_prev["breadth_up"]), ("U300_20일상승", reg_prev["mkt_up"]), ("중소형우위", reg_prev["small_lead"])):
                        mk = msk.reindex(x.index).fillna(False).astype(bool)
                        rrows.append({"학습": tag, "길이": h, "모델": m, "방식": ap, "나눔": col_, "예_연율": x[mk].mean() * 252,
                                      "아니오_연율": x[~mk].mean() * 252, "예_일수": int(mk.sum()), "아니오_일수": int((~mk).sum())})
                    for y, sy in s23.groupby(s23.index.year):
                        by = {bn: (1 + b.reindex(sy.index)).prod() - 1 for bn, b in B.items()}
                        yrows.append({"학습": tag, "길이": h, "모델": m, "방식": ap, "연도": y, "순수익": (1 + sy).prod() - 1,
                                      "K200": by["K200"], "U300EW": by["U300EW"], "U300CW": by["U300CW"],
                                      "K200대비": (1 + sy - B["K200"].reindex(sy.index)).prod() - 1, "MDD": SM.metrics(sy)["MDD"]})
                    if tag == "y3" and m in CURVE_MODELS:
                        eq = (1 + s23).cumprod()
                        curves.append(pd.DataFrame({"date": s23.index, "길이": h, "모델": m, "방식": ap, "누적": eq.values - 1,
                                                    "K200대비누적": ((1 + x).cumprod() - 1).values, "낙폭": (eq / eq.cummax() - 1).values}))
                print(tag, h, m, "완료", flush=True)
            if tag == "y3":
                for bn, b in B.items():
                    eq = (1 + b).cumprod()
                    curves.append(pd.DataFrame({"date": b.index, "길이": h, "모델": "기준:" + bn, "방식": "-", "누적": eq.values - 1,
                                                "K200대비누적": np.nan, "낙폭": (eq / eq.cummax() - 1).values}))
    pd.DataFrame(rows).to_csv(S3 / "metrics.csv", index=False)
    pd.DataFrame(crit).to_csv(S3 / "criteria.csv", index=False)
    pd.DataFrame(yrows).to_csv(S3 / "yearly.csv", index=False)
    pd.DataFrame(rrows).to_csv(S3 / "regime.csv", index=False)
    pd.concat(curves).to_csv(S3 / "curves.csv", index=False)
    C = pd.DataFrame(crit)
    pd.set_option("display.width", 250)
    print(C[C["모델"].str.startswith(("LGB", "Ridge_T3", "B_lowvol"))].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
