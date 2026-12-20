"""golden_state/s32_v3_rule.py — 운영 황금률 v3 매매 규칙 그대로 PIT 재검증 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s32_v3_rule.py

규칙 (configs/active_strategy.yaml · CLAUDE.md §1):
  점수 = s6 panel m0_v3 (0.8·(RSI14−50)/5 + 0.2·[0.6·(52주위치−0.5)·20 + 0.4·BB꺾임], 각 클립 ±10)
  진입 = 점수 6.0 상향 돌파 (전일 ≤ 6.0 < 당일) → 다음 날 시가 · 종목당 1포지션 · 같은 날 후보가 많으면 점수 높은 순
  청산 = 종가 < 진입가 − ATR(14)×1 (ATR = 신호일 TR 14일 단순평균) → 다음 날 시가
         보유 20거래일 이상 & 누적손익 ≤ 0% → 다음 날 시가 (이익이면 시간청산 안 함)
  ⚠ Wyckoff 게이트(Markdown 제외)는 연구 데이터에 국면 라벨이 없어 빠졌다.
포트: 10 × 400만 고정, 왕복 0.23% (CLAUDE.md 실운용 검증은 0.43% — 함께 표시), PIT 유니버스(431 이력).
비교: 유니버스 동일가중(비용 없음) · s30 테느·스윙(2019~).
구간: 2016-01-04 ~ 끝 (v3 는 학습이 없어 전 구간 시험 가능) + 2019-01-02 ~ 2026-06-30 공통 구간.
산출: out/s32/s32_report.md
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from s24_flow_share import KMS, OUT, base  # noqa: F401
from s30_port_sim import CAP, NSLOT, SLOT, fmtrow, metrics

sys.path.insert(0, str(KMS))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sim_v3(score, M, O, C, ATR, start, thr=6.0, fee=0.00115):
    days = [d for d in O.index if d >= start]
    sc = score.reindex(days); prev = score.shift(1).reindex(days)
    cross = (sc > thr) & (prev <= thr) & M.reindex(days).fillna(False)
    Oa, Ca, Aa = O.reindex(days), C.reindex(days), ATR.reindex(days)
    Cf = Ca.ffill()
    cash, pos, pend_buy, pend_sell, eq, trades = CAP, {}, [], set(), [], []
    for i, d in enumerate(days):
        o = Oa.iloc[i]
        for tk in list(pend_sell):
            px = o.get(tk, np.nan)
            if tk in pos and np.isfinite(px) and px > 0:
                q = pos.pop(tk); cash += q["sh"] * px * (1 - fee)
                trades.append((q["d0"], d, tk, px / q["px"] * (1 - fee) / (1 + fee) - 1, i - q["i"], q["why"]))
                pend_sell.discard(tk)
        for tk, atr in pend_buy:
            px = o.get(tk, np.nan)
            if tk in pos or len(pos) >= NSLOT or not (np.isfinite(px) and px > 0):
                continue
            amt = min(SLOT, cash)
            if amt < SLOT * 0.5:
                continue
            pos[tk] = {"sh": amt / (1 + fee) / px, "px": px, "i": i, "d0": d, "stop": px - atr, "why": ""}; cash -= amt
        pend_buy = []
        c = Cf.iloc[i]
        mv = sum(q["sh"] * (c.get(tk) if np.isfinite(c.get(tk, np.nan)) else q["px"]) for tk, q in pos.items())
        eq.append((d, cash + mv, mv, len(pos)))
        cc = Ca.iloc[i]
        for tk, q in pos.items():
            x = cc.get(tk, np.nan)
            if not np.isfinite(x):
                continue
            if x < q["stop"]:
                pend_sell.add(tk); q["why"] = "손절"
            elif i - q["i"] >= 20 and x * (1 - fee) <= q["px"] * (1 + fee):
                pend_sell.add(tk); q["why"] = "시간"
        free = NSLOT - len(pos) + len(pend_sell & set(pos))
        row = cross.iloc[i]
        cands = row[row].index
        if len(cands) and free > 0:
            s = sc.iloc[i][cands].sort_values(ascending=False)
            a = Aa.iloc[i]
            pend_buy = [(tk, a.get(tk, np.nan)) for tk in s.index if tk not in pos and np.isfinite(a.get(tk, np.nan))][:free]
    E = pd.DataFrame(eq, columns=["date", "equity", "mv", "npos"]).set_index("date")
    T = pd.DataFrame(trades, columns=["d0", "d1", "ticker", "ret", "hold", "why"])
    return E, T


def yearly(E):
    yr = E["equity"].groupby(E.index.year).last(); prev = yr.shift(1); prev.iloc[0] = E["equity"].iloc[0]
    return (yr / prev - 1) * 100


def main():
    out = OUT / "s32"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, H, L, C, halt = B["M"], B["O"], B["H"], B["L"], B["C"], B["halt"]
    O = O.where(~halt)
    d = pd.read_parquet(OUT / "s6" / "panel.parquet", columns=["date", "ticker", "m0_v3"])
    score = d.pivot(index="date", columns="ticker", values="m0_v3").reindex(index=M.index, columns=M.columns)
    tr = pd.concat({"a": H - L, "b": (H - C.shift(1)).abs(), "c": (L - C.shift(1)).abs()}).groupby(level=1).max()
    ATR = tr.reindex(index=M.index, columns=M.columns).where(~halt).rolling(14).mean()
    log("점수·ATR")
    S16, S19, E26 = pd.Timestamp("2016-01-04"), pd.Timestamp("2019-01-02"), pd.Timestamp("2026-06-30")
    runs = {}
    for nm, thr, fee in [("v3 · 6.0 돌파 · 0.23%", 6.0, 0.00115), ("v3 · 6.0 돌파 · 0.43%", 6.0, 0.00215), ("v3 · 5.0 돌파 · 0.23% (후보 임계)", 5.0, 0.00115)]:
        runs[nm] = sim_v3(score, M, O, C, ATR, S16, thr, fee); log(nm, f"{runs[nm][0].equity.iloc[-1] / 1e4:,.0f}만")
    sr = C.where(~halt).pct_change(fill_method=None)
    ew = sr.where(M & M.shift(1, fill_value=False)).mean(axis=1).fillna(0); ew = ew[ew.index >= S16]
    runs["유니버스 동일가중 (비용 없음)"] = (pd.DataFrame({"equity": CAP * (1 + ew).cumprod(), "mv": CAP * (1 + ew).cumprod()}), None)
    s30 = pd.read_parquet(OUT / "s30" / "equity.parquet")
    hdr = "| 포트 | 총수익률 | CAGR | MDD | UI | Martin | 거래 | 승률 | 거래당 평균 | 평균 보유일 | 투자비중 |"
    rep = ["# 운영 황금률 v3 매매 규칙 PIT 재검증 (s32)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "규칙 = 6.0 상향 돌파 → 다음 날 시가 · 종가 < 진입가 − ATR14 → 다음 날 시가 · 20거래일 & 손익 ≤ 0 → 다음 날 시가 · 이익이면 보유 계속.",
           "PIT 유니버스(431 이력), 10 × 400만 고정. ⚠ Wyckoff Markdown 게이트 미적용 (연구 데이터에 국면 없음).", "",
           f"## 1. 전체 {S16.date()} ~ 끝", hdr, "|---|" + "---:|" * 10]
    for nm, (E, T) in runs.items():
        rep.append(fmtrow(nm, metrics(E, T)))
    rep += ["", f"## 2. 공통 구간 {S19.date()} ~ {E26.date()} (s30 과 같은 구간)", hdr, "|---|" + "---:|" * 10]
    for nm, (E, T) in runs.items():
        rep.append(fmtrow(nm, metrics(E, T, S19, E26)))
    for nm in ["테느 · 테느 규칙 · 게이트 없음", "스윙 엔진 기준선 (4조·30%, W1, 청산③ 고정폭)"]:
        e = s30[nm].dropna(); rep.append(fmtrow(nm + " (s30)", metrics(pd.DataFrame({"equity": e}), None, S19, E26)))
    rep += ["", "## 3. 연도별 수익률 (%)", "| 포트 | " + " | ".join(str(y) for y in range(2016, 2027)) + " |", "|---|" + "---:|" * 11]
    for nm, (E, T) in runs.items():
        y = yearly(E); rep.append(f"| {nm} | " + " | ".join(f"{y.get(k, np.nan):+.1f}" for k in range(2016, 2027)) + " |")
    E, T = runs["v3 · 6.0 돌파 · 0.23%"]
    rep += ["", "## 4. v3 6.0 거래 내역 요약", f"- 청산 사유: " + " · ".join(f"{k or '보유 중'} {v:,}건 (평균 {T[T.why == k].ret.mean() * 100:+.2f}%)" for k, v in T.why.value_counts().items()),
            f"- 연도별 신호 수 (돌파일 기준, 유니버스 안): " + " · ".join(f"{y} {n:,}" for y, n in
              ((score.shift(1) <= 6) & (score > 6) & M).sum(axis=1).groupby(lambda x: x.year).sum().items() if y >= 2016),
            f"- 투자비중 평균 {metrics(E, T)['투자비중']:.0f}% · 평균 보유 {T.hold.mean():.1f}일 · 승률 {(T.ret > 0).mean() * 100:.1f}%"]
    (out / "s32_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
