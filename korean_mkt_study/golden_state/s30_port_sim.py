"""golden_state/s30_port_sim.py — 3-1단계: 1+2 결합 모델 단독 포트 vs 테느포트 · 스윙포트 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s30_port_sim.py

구성 (케인): 4,000만 = 10 슬롯 × 400만 (고정 금액), 왕복 비용 0.23% (매수·매도 각 0.115%), 신호 t 종가 → 체결 t+1 시가.
점수: C6 = s27 후보 6 산술 10일 워크포워드 예측 · C6R = 후보 6 + 최근 5·20일 수익 · 테느 = xs_horizon ENS (s29 와 같은 재구성).
게이트 (s28, 사건 뒤 5거래일): A 약세 하나라도 OR B 과열(BB 하단 제외) 하나라도 → 그날 신규 매수 안 함.
규칙: H10 = 그날 점수 상위 10 중 (게이트 통과 · 미보유) 을 빈 슬롯만큼 사서 10거래일 뒤 시가에 판다 (11위 아래로 채우지 않음).
      TN  = 테느 규칙: 상위 10 중 (게이트 통과 · 미보유) 매수, 순위 30 밖(또는 점수 없음) 이 되면 다음 날 시가 매도.
순위는 그날 PIT 유니버스(431 이력) 안 점수 순위. 거래정지 등 시가 없음 = 매수 취소 / 매도 다음 날로.
스윙 = 연구 엔진 backtest.run_backtest 기준선 (4조·외인 30% 유니버스 · W1 눌림 · 청산③ 고정폭(변동배율 끔) · 10×400만 · max 2슬롯) —
       운영 v1.2.3.8 의 R²·YZR 제외 필터 · 종가 확인 손절은 엔진에 없어 빠졌다. 데이터 = 동결본 data/ (2026-06-30 까지).
지표: 총수익률 · CAGR · MDD · Ulcer Index(낙폭% 제곱평균 제곱근) · Martin(CAGR ÷ UI) · 거래 수 · 평균 보유일 · 평균 투자비중.
산출: out/s30/s30_report.md · equity.parquet
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from s24_flow_share import KMS, OUT, base  # noqa: F401
from s29_port_overlay import tene_scores  # noqa: F401

sys.path.insert(0, str(KMS))
CAP, SLOT, NSLOT, FEE = 40_000_000.0, 4_000_000.0, 10, 0.00115
START = pd.Timestamp("2019-01-02")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tene_all(univ):
    a = pd.read_parquet(KMS / "xs_horizon" / "out" / "wf_preds_10_ens.parquet", columns=["date", "ticker", "ENS"])
    a = a[(a.date >= "2019-01-01") & (a.date < "2024-01-01")]
    b = pd.read_parquet(KMS / "xs_horizon" / "out" / "stage7" / "retrain_freq_preds.parquet")
    q = sorted(f for f in b.fs.unique() if pd.Timestamp(f).month in (1, 4, 7, 10))
    b = b[b.fs.isin(q)].copy(); b["fsq"] = b.groupby("date")["fs"].transform("max"); b = b[b.fs == b.fsq]
    b["ENS"] = sum(b.groupby("date")[c].rank(pct=True) for c in ["T3_y3", "T3_y4", "T3k_y3", "T3k_y4"]) / 4
    s = pd.concat([a, b[["date", "ticker", "ENS"]]]).merge(univ, on=["date", "ticker"], how="inner")
    return s.rename(columns={"ENS": "score"})


def simulate(S, G, O, C, rule, gated):
    """S: date,ticker,score · G: set of (date,ticker) gate ON · O,C wide."""
    S = S.dropna(subset=["score"]).copy()
    S["rk"] = S.groupby("date")["score"].rank(ascending=False, method="first")
    rk = {d: dict(zip(g.ticker, g.rk)) for d, g in S.groupby("date")}
    days = [d for d in O.index if d >= START and d <= S.date.max()]
    Oa, Ca = O.reindex(days), C.reindex(days).ffill()
    cash, pos, pend_buy, pend_sell, eq, trades = CAP, {}, [], set(), [], []
    for i, d in enumerate(days):
        o = Oa.iloc[i]
        # 1) 시가 체결
        for tk in list(pend_sell):
            px = o.get(tk, np.nan)
            if tk in pos and np.isfinite(px) and px > 0:
                q = pos.pop(tk); cash += q["sh"] * px * (1 - FEE)
                trades.append((q["d0"], d, tk, px / q["px"] * (1 - FEE) / (1 + FEE) - 1, i - q["i"]))
                pend_sell.discard(tk)
        for tk in pend_buy:
            px = o.get(tk, np.nan)
            if tk in pos or len(pos) >= NSLOT or not (np.isfinite(px) and px > 0):
                continue
            amt = min(SLOT, cash)
            if amt < SLOT * 0.5:
                continue
            pos[tk] = {"sh": amt / (1 + FEE) / px, "px": px, "i": i, "d0": d}; cash -= amt
        pend_buy = []
        # 2) 종가 평가
        c = Ca.iloc[i]
        mv = sum(q["sh"] * (c.get(tk) if np.isfinite(c.get(tk, np.nan)) else q["px"]) for tk, q in pos.items())
        eq.append((d, cash + mv, mv, len(pos)))
        # 3) 신호 (그날 종가) → 다음 날 주문
        r = rk.get(d, {})
        for tk, q in pos.items():
            if rule == "H10" and i - q["i"] + 1 >= 10:
                pend_sell.add(tk)
            if rule == "TN" and r.get(tk, 1e9) > 30:
                pend_sell.add(tk)
        free = NSLOT - len(pos) + len(pend_sell & set(pos))
        cands = [tk for tk, k in sorted(r.items(), key=lambda x: x[1]) if k <= 10 and tk not in pos and not (gated and (d, tk) in G)]
        pend_buy = cands[:free]
    E = pd.DataFrame(eq, columns=["date", "equity", "mv", "npos"]).set_index("date")
    T = pd.DataFrame(trades, columns=["d0", "d1", "ticker", "ret", "hold"])
    return E, T


def metrics(E, T=None, start=None, end=None):
    e = E["equity"]
    if start is not None:
        e = e[(e.index >= start) & (e.index <= end)]
    e = e / e.iloc[0]
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    cagr = e.iloc[-1] ** (1 / yrs) - 1
    dd = (e / e.cummax() - 1) * 100
    ui = np.sqrt((dd ** 2).mean())
    out = {"총수익률": (e.iloc[-1] - 1) * 100, "CAGR": cagr * 100, "MDD": dd.min(), "UI": ui, "Martin": cagr * 100 / ui if ui > 0 else np.nan}
    if T is not None and len(T):
        t = T[(T.d1 >= e.index[0]) & (T.d1 <= e.index[-1])]
        out.update({"거래": len(t), "승률": (t.ret > 0).mean() * 100, "평균수익": t.ret.mean() * 100, "평균보유": t.hold.mean()})
    if "mv" in E:
        ee = E.loc[e.index]; out["투자비중"] = (ee.mv / ee.equity).mean() * 100
    return out


def swing_baseline():
    sys.path.insert(0, str(KMS))
    import backtest as bt
    p = bt.load_panel(bt.UniverseParams(), bt.VolScaleParams())
    res = bt.run_backtest(p, bt.EntryParams(), bt.ExitParams(vol_linked=False),
                          bt.PortfolioParams(capital_krw=CAP, max_positions=NSLOT, slot_krw=SLOT, max_slots_per_stock=2),
                          start="2019-01-02", end="2026-06-30")
    E = res["equity"][["equity", "mv", "n_pos"]].rename(columns={"n_pos": "npos"})
    tr = res["trades"]; s = tr[tr.side == "SELL"]
    T = pd.DataFrame({"d0": s.date, "d1": s.date, "ticker": s.ticker, "ret": s.ret, "hold": s.hold_days})
    return E, T


def fmtrow(nm, m):
    g = lambda k, f: (f.format(m[k]) if k in m and pd.notna(m[k]) else "")  # noqa: E731
    return (f"| {nm} | {g('총수익률', '{:+.1f}%')} | {g('CAGR', '{:+.1f}%')} | {g('MDD', '{:.1f}%')} | {g('UI', '{:.1f}')} | {g('Martin', '{:.2f}')} | "
            f"{g('거래', '{:,}')} | {g('승률', '{:.1f}%')} | {g('평균수익', '{:+.2f}%')} | {g('평균보유', '{:.1f}')} | {g('투자비중', '{:.0f}%')} |")


def main():
    out = OUT / "s30"; out.mkdir(parents=True, exist_ok=True)
    B = base(); O, C, M, r = B["O"], B["C"], B["M"], B["r"]
    O = O.where(~B["halt"])
    P = pd.read_parquet(OUT / "s27" / "preds.parquet", columns=["date", "ticker", "C6|A10", "C6+|A10"])
    gt = pd.read_parquet(OUT / "s28" / "gates.parquet", columns=["date", "ticker", "gA", "gB_noLow"])
    gt = gt[gt.gA | gt.gB_noLow]; G = set(zip(gt.date, gt.ticker))
    log("게이트 ON 행", len(G))
    univ = P[["date", "ticker"]]
    scores = {"C6": P.rename(columns={"C6|A10": "score"})[["date", "ticker", "score"]],
              "C6R": P.rename(columns={"C6+|A10": "score"})[["date", "ticker", "score"]],
              "테느": tene_all(univ)}
    runs = {}
    for sn, S in scores.items():
        for rule in ("H10", "TN"):
            for gated in (True, False):
                nm = f"{sn} · {'10일 보유' if rule == 'H10' else '테느 규칙'} · {'게이트' if gated else '게이트 없음'}"
                runs[nm] = simulate(S, G, O, C, rule, gated); log(nm, f"{runs[nm][0].equity.iloc[-1] / 1e4:,.0f}만")
    runs["스윙 엔진 기준선 (4조·30%, W1, 청산③ 고정폭)"] = swing_baseline(); log("스윙")
    sr = C.where(~B["halt"]).pct_change(fill_method=None)   # 단순수익 (r 은 로그라 그대로 곱하면 안 된다)
    ew = sr.where(M & M.shift(1, fill_value=False)).mean(axis=1).fillna(0); ew = ew[ew.index >= START]
    runs["유니버스 동일가중 (참고, 비용 없음)"] = (pd.DataFrame({"equity": CAP * (1 + ew).cumprod(), "mv": CAP * (1 + ew).cumprod()}), None)
    end_common = pd.Timestamp("2026-06-30")
    hdr = "| 포트 | 총수익률 | CAGR | MDD | UI | Martin | 거래 | 승률 | 거래당 평균 | 평균 보유일 | 투자비중 |"
    rep = ["# 3-1단계 — 1+2 결합 모델 단독 포트 vs 테느포트 · 스윙포트 (s30)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "4,000만 = 10 × 400만 고정 · 왕복 0.23% · t 종가 신호 → t+1 시가. 게이트 = A 약세 OR B 과열(BB 하단 제외), 사건 뒤 5거래일 신규 매수 안 함.",
           "C6 = 후보 6 (산술 10일 워크포워드) · C6R = 후보 6 + 최근 5·20일 수익 · 테느 = xs_horizon ENS 재구성 (PIT 유니버스 안 순위).",
           "⚠ 연구 재구성 — 운영 원장이 아니다. 스윙 엔진 기준선은 R²·YZR 제외 필터·종가 확인 손절이 없는 판.", "",
           f"## 1. 공통 구간 {START.date()} ~ {end_common.date()}", hdr, "|---|" + "---:|" * 10]
    for nm, (E, T) in runs.items():
        rep.append(fmtrow(nm, metrics(E, T, START, end_common)))
    rep += ["", "## 2. 전체 구간 (점수 끝까지 — 스윙 제외)", hdr, "|---|" + "---:|" * 10]
    for nm, (E, T) in runs.items():
        if not nm.startswith("스윙"):
            m = metrics(E, T); rep.append(fmtrow(nm + f" (~{E.index[-1].date()})", m))
    rep += ["", "## 3. 연도별 수익률 (%)", "| 포트 | " + " | ".join(str(y) for y in range(2019, 2027)) + " |", "|---|" + "---:|" * 8]
    for nm, (E, T) in runs.items():
        yr = E["equity"].groupby(E.index.year).last(); prev = yr.shift(1); prev.iloc[0] = E["equity"].iloc[0]
        rep.append(f"| {nm} | " + " | ".join(f"{(yr.get(y, np.nan) / prev.get(y, np.nan) - 1) * 100:+.1f}" for y in range(2019, 2027)) + " |")
    pd.concat({nm: E["equity"] for nm, (E, T) in runs.items()}, axis=1).to_parquet(out / "equity.parquet")
    (out / "s30_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
