"""golden_state/s31_overlay_rank.py — 3-2단계: C6 점수의 쓰임새 세 가지 비교 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s31_overlay_rank.py

(원) 게이트 통과(A·B 하단 제외 OFF) 종목 안에서 C6 점수 — IC · 상위 10% 초과 (전체 유니버스와 비교).
(가) 테느 상위 30 안에서 C6 로 다시 줄 세우기 — s30 시뮬 엔진(테느 규칙: 30위 밖 매도), 매수 순위만 바꿈.
     가-1 = 테느 상위 30 안 C6 순위 상위 10 · 가-2 = 테느 백분위 + C6 백분위 평균 (상위 30 안) 상위 10. 기준 = 테느 상위 10.
(나) 스윙 신호 우선순위 — 연구 엔진 backtest.run_backtest 의 후보 순위만 바꿈 (기본 = 눌림 깊은 순).
     나-1 C6 높은 순 · 나-2 C1 조용한 상승 먼저(그 안은 깊은 순) · 나-3 게이트(A·B 하단 제외) ON 신호 제외 · 나-4 나-3 + C1 먼저.
비용·슬롯은 s30 과 같다 (10 × 400만, 왕복 0.23% · 스윙 엔진은 자체 비용 0.03%+세 0.2%).
산출: out/s31/s31_report.md
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from s24_flow_share import KMS, OUT, base  # noqa: F401
from s7_ridge import daily_ic, nonover, tstat
from s27_compact_model import top_spread
from s30_port_sim import CAP, NSLOT, SLOT, START, fmtrow, metrics, simulate, tene_all

sys.path.insert(0, str(KMS))
import backtest as bt  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def part_orig(P, gt, rep):
    d = P.merge(gt, on=["date", "ticker"], how="left")
    d = d[d.date >= START]
    d["pass"] = ~(d.gA.fillna(False) | d.gB_noLow.fillna(False))
    rep += ["## (원) 게이트 통과 종목 안 C6 점수", "| 집합 | 비율 | IC A10 | IC L10 | 상위10% A10 | 상위10% L10 | 집합 평균 A10 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for nm, x in [("유니버스 전체", d), ("게이트 통과", d[d["pass"]]), ("게이트 걸림", d[~d["pass"]])]:
        cells = []
        for yc in ["A10", "L10"]:
            ic = daily_ic(x, "C6|A10", yc); cells.append(f"{ic.mean():+.4f} ({tstat(nonover(ic, 10)):+.1f})")
        for yc in ["A10", "L10"]:
            m_, t_ = top_spread(x, "C6|A10", yc, 10); cells.append(f"{m_:+.2f} ({t_:+.1f})")
        lv = x.groupby("date")["A10"].mean(); cells.append(f"{lv.mean():+.2f} ({tstat(nonover(lv.dropna(), 10)):+.1f})")
        rep.append(f"| {nm} | {len(x) / len(d) * 100:.0f}% | " + " | ".join(cells) + " |")
    rep.append("")
    return rep


def sim_rerank(T, C6, O, C, mode):
    """테느 규칙: 보유 판정 = 테느 순위(>30 매도), 매수 = mode 순위 ≤ 10."""
    S = T.copy(); S["rk_t"] = S.groupby("date")["score"].rank(ascending=False, method="first")
    if mode == "base":
        S["buy"] = S["rk_t"]
    else:
        top = S[S.rk_t <= 30].merge(C6, on=["date", "ticker"], how="left")
        if mode == "c6":
            top["k"] = top["c6"]
        else:
            top["k"] = top.groupby("date")["score"].rank(pct=True) + top.groupby("date")["c6"].rank(pct=True)
        top["buy"] = top.groupby("date")["k"].rank(ascending=False, method="first")
        S = S.merge(top[["date", "ticker", "buy"]], on=["date", "ticker"], how="left")
    # simulate() 는 score 순위 하나만 쓴다 → 매도 판정은 테느 순위, 매수 순위는 buy 로 넣기 위해 작은 래퍼
    return simulate_two(S, O, C)


def simulate_two(S, O, C):
    rk_t = {d: dict(zip(g.ticker, g.rk_t)) for d, g in S.groupby("date")}
    rk_b = {d: dict(zip(g.ticker, g.buy)) for d, g in S.dropna(subset=["buy"]).groupby("date")}
    from s30_port_sim import FEE
    days = [d for d in O.index if START <= d <= S.date.max()]
    Oa, Ca = O.reindex(days), C.reindex(days).ffill()
    cash, pos, pend_buy, pend_sell, eq, trades = CAP, {}, [], set(), [], []
    for i, d in enumerate(days):
        o = Oa.iloc[i]
        for tk in list(pend_sell):
            px = o.get(tk, np.nan)
            if tk in pos and np.isfinite(px) and px > 0:
                q = pos.pop(tk); cash += q["sh"] * px * (1 - FEE)
                trades.append((q["d0"], d, tk, px / q["px"] * (1 - FEE) / (1 + FEE) - 1, i - q["i"])); pend_sell.discard(tk)
        for tk in pend_buy:
            px = o.get(tk, np.nan)
            if tk in pos or len(pos) >= NSLOT or not (np.isfinite(px) and px > 0):
                continue
            amt = min(SLOT, cash)
            if amt < SLOT * 0.5:
                continue
            pos[tk] = {"sh": amt / (1 + FEE) / px, "px": px, "i": i, "d0": d}; cash -= amt
        c = Ca.iloc[i]
        mv = sum(q["sh"] * (c.get(tk) if np.isfinite(c.get(tk, np.nan)) else q["px"]) for tk, q in pos.items())
        eq.append((d, cash + mv, mv, len(pos)))
        rt, rb = rk_t.get(d, {}), rk_b.get(d, {})
        for tk in pos:
            if rt.get(tk, 1e9) > 30:
                pend_sell.add(tk)
        free = NSLOT - len(pos) + len(pend_sell & set(pos))
        pend_buy = [tk for tk, k in sorted(rb.items(), key=lambda x: x[1]) if k <= 10 and tk not in pos][:free]
    E = pd.DataFrame(eq, columns=["date", "equity", "mv", "npos"]).set_index("date")
    return E, pd.DataFrame(trades, columns=["d0", "d1", "ticker", "ret", "hold"])


def swing_run(p, mode, W):
    orig = bt.compute_signals

    def patched(pp, ep):
        s = orig(pp, ep)
        rk = s["rank"].astype(float)
        if mode == "c6":
            s["rank"] = W["c6"].reindex_like(rk)
        elif mode in ("c1", "gate_c1"):
            s["rank"] = W["c1"].reindex_like(rk).fillna(0) * 1e9 + rk.fillna(-1e8)
        if mode in ("gate", "gate_c1"):
            g = W["gate"].reindex_like(s["signal"]).fillna(False).astype(bool)
            s["signal"] = s["signal"] & ~g
        return s

    bt.compute_signals = patched
    try:
        res = bt.run_backtest(p, bt.EntryParams(), bt.ExitParams(vol_linked=False),
                              bt.PortfolioParams(capital_krw=CAP, max_positions=NSLOT, slot_krw=SLOT, max_slots_per_stock=2),
                              start="2019-01-02", end="2026-06-30")
    finally:
        bt.compute_signals = orig
    E = res["equity"][["equity", "mv", "n_pos"]].rename(columns={"n_pos": "npos"})
    tr = res["trades"]; s = tr[tr.side == "SELL"]
    return E, pd.DataFrame({"d0": s.date, "d1": s.date, "ticker": s.ticker, "ret": s.ret, "hold": s.hold_days})


def main():
    out = OUT / "s31"; out.mkdir(parents=True, exist_ok=True)
    P = pd.read_parquet(OUT / "s27" / "preds.parquet", columns=["date", "ticker", "C6|A10", "A10", "L10"])
    gt = pd.read_parquet(OUT / "s28" / "gates.parquet", columns=["date", "ticker", "gA", "gB_noLow", "C1 조용한 상승"])
    rep = ["# 3-2단계 — C6 점수 쓰임새 세 가지 (s31)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "C6 = 후보 6 산술 10일 워크포워드 예측 (2019~). 포트 조건 = s30 과 같음 (10 × 400만 고정, 왕복 0.23%).", ""]
    rep = part_orig(P, gt, rep); log("원")
    B = base(); O = B["O"].where(~B["halt"]); C = B["C"]
    C6 = P[["date", "ticker", "C6|A10"]].rename(columns={"C6|A10": "c6"})
    T = tene_all(P[["date", "ticker"]])
    hdr = "| 포트 | 총수익률 | CAGR | MDD | UI | Martin | 거래 | 승률 | 거래당 평균 | 평균 보유일 | 투자비중 |"
    end = pd.Timestamp("2026-06-30")
    rep += ["## (가) 테느 상위 30 안에서 C6 로 다시 줄 세우기 (테느 규칙)", "테느 상위 30 안 C6 점수와 이후 수익 — 아래 표 뒤에 IC.", "",
            f"### 공통 구간 {START.date()} ~ {end.date()}", hdr, "|---|" + "---:|" * 10]
    runs_g = {}
    for mode, nm in [("base", "테느 기준 (상위 10)"), ("c6", "가-1 테느 30 안 C6 상위 10"), ("avg", "가-2 테느·C6 백분위 평균 상위 10")]:
        runs_g[nm] = sim_rerank(T, C6, O, C, mode); log(nm)
        rep.append(fmtrow(nm, metrics(*runs_g[nm], START, end)))
    rep += ["", "### 전체 구간 (~2026-11)", hdr, "|---|" + "---:|" * 10]
    for nm, (E, Tr) in runs_g.items():
        rep.append(fmtrow(nm, metrics(E, Tr)))
    tt = T.copy(); tt["rk_t"] = tt.groupby("date")["score"].rank(ascending=False, method="first")
    t30 = tt[tt.rk_t <= 30].merge(P, on=["date", "ticker"], how="left")
    ic = daily_ic(t30, "C6|A10", "A10"); ic2 = daily_ic(t30, "score", "A10")
    cr = t30.groupby("date").apply(lambda g: g["score"].corr(g["C6|A10"], method="spearman"), include_groups=False).mean()
    rep += ["", f"테느 상위 30 안: C6 IC(A10) {ic.mean():+.4f} ({tstat(nonover(ic, 10)):+.1f}) · 테느 점수 IC {ic2.mean():+.4f} ({tstat(nonover(ic2, 10)):+.1f}) · 두 점수 순위상관 {cr:+.2f}", ""]
    rep += ["### 연도별 (%)", "| 포트 | " + " | ".join(str(y) for y in range(2019, 2027)) + " |", "|---|" + "---:|" * 8]
    for nm, (E, Tr) in runs_g.items():
        yr = E["equity"].groupby(E.index.year).last(); prev = yr.shift(1); prev.iloc[0] = E["equity"].iloc[0]
        rep.append(f"| {nm} | " + " | ".join(f"{(yr.get(y) / prev.get(y) - 1) * 100:+.1f}" for y in range(2019, 2027)) + " |")
    # (나) 스윙
    p = bt.load_panel(bt.UniverseParams(), bt.VolScaleParams()); log("스윙 패널")
    wide = lambda df, c: df.pivot_table(index="date", columns="ticker", values=c)  # noqa: E731
    gt2 = gt.assign(gate=(gt.gA | gt.gB_noLow).astype(float), c1=gt["C1 조용한 상승"].astype(float))
    W = {"c6": wide(C6, "c6"), "gate": wide(gt2, "gate") > 0, "c1": wide(gt2, "c1")}
    rep += ["", "## (나) 스윙 신호 우선순위 · 걸러내기 (연구 엔진, 2019-01-02 ~ 2026-06-30)", hdr, "|---|" + "---:|" * 10]
    runs_s = {}
    for mode, nm in [("base", "스윙 기준 (눌림 깊은 순)"), ("c6", "나-1 C6 높은 순"), ("c1", "나-2 C1 조용한 상승 먼저"),
                     ("gate", "나-3 게이트 ON 신호 제외"), ("gate_c1", "나-4 게이트 제외 + C1 먼저")]:
        runs_s[nm] = swing_run(p, mode, W); log(nm)
        rep.append(fmtrow(nm, metrics(*runs_s[nm])))
    rep += ["", "### 연도별 (%)", "| 포트 | " + " | ".join(str(y) for y in range(2019, 2027)) + " |", "|---|" + "---:|" * 8]
    for nm, (E, Tr) in runs_s.items():
        yr = E["equity"].groupby(E.index.year).last(); prev = yr.shift(1); prev.iloc[0] = E["equity"].iloc[0]
        rep.append(f"| {nm} | " + " | ".join(f"{(yr.get(y, np.nan) / prev.get(y, np.nan) - 1) * 100:+.1f}" for y in range(2019, 2027)) + " |")
    (out / "s31_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
