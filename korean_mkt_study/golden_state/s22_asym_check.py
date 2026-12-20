"""golden_state/s22_asym_check.py — '하락 신호만 잘 맞는다' 가 로그수익·변동성 탓인지 확인 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s22_asym_check.py

같은 사건을 네 방식으로 잰다 (모두 t+1 시가 → t+1+h 시가, 유니버스 대비 상대, 날짜 평균 · Newey-West t):
  ① 로그 · 통제 A (5일×14일 수익 5분위 25칸)      — s14~s21 과 같은 방식
  ② 산술 · 통제 A                                   — 변동성 손실(σ²/2) 을 뺀 수익
  ③ 로그 · 통제 B (5일×14일 3분위 × YZ 수준 5분위 45칸) — 변동성까지 맞춘 비교
  ④ 산술 · 통제 B
사건 = 하락 쪽 5 + 그 짝 상승 쪽 5 + 단기 과매수·과매도 4 (정의는 s14·s15·s20·s21 과 같다).
YZ 수준 = s6 va_yzlvl (YZ_60). 산출: out/s22/s22_report.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s14_rsi import nw_t  # noqa: E402
from s6_theory_panel import yz_k  # noqa: E402
from magic_formula.indicators import _rsi  # noqa: E402

HS = [5, 20]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stack(X):
    return X.stack(future_stack=True)


def entry(X):
    return X & ~X.shift(1, fill_value=False)


def main():
    out = OUT / "s22"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, H, L, C, halt, bad, e, r = B["M"], B["O"], B["H"], B["L"], B["C"], B["halt"], B["bad"], B["e"], B["r"]
    Cf = C.where(~halt).ffill()
    ma = {n: Cf.rolling(n, min_periods=n).mean() for n in (5, 20, 60)}
    up_al = (ma[5] > ma[20]) & (ma[20] > ma[60]); dn_al = (ma[5] < ma[20]) & (ma[20] < ma[60])
    hi252 = Cf.shift(1).rolling(251, min_periods=240).max(); lo252 = Cf.shift(1).rolling(251, min_periods=240).min()
    nh = Cf > hi252; nl = Cf < lo252
    nh1 = nh & (nh.shift(1, fill_value=False).astype(int).rolling(20, min_periods=1).sum() == 0)
    nl1 = nl & (nl.shift(1, fill_value=False).astype(int).rolling(20, min_periods=1).sum() == 0)
    dd20 = np.log(C / H.where(~halt).rolling(20, min_periods=15).max())
    gap, intra = B["gap"], B["intra"]
    vo10 = gap.rolling(10, min_periods=10).var(ddof=1); vo60 = gap.rolling(60, min_periods=60).var(ddof=1)
    vgap = 0.5 * np.log(vo10 / vo60); rkg = vgap.where(M).rank(axis=1, pct=True)
    rk20 = e.rolling(20, min_periods=20).sum().where(M).rank(axis=1, pct=True)
    RSI = Cf.apply(_rsi).where(Cf.notna().cumsum() > 28)
    sd20 = Cf.rolling(20, min_periods=20).std(ddof=1); Z = (Cf - ma[20]) / sd20.where(sd20 > 0)
    lu = np.log(H / O).where(~halt); ld = np.log(L / O).where(~halt)
    rs = lu * (lu - intra) + ld * (ld - intra); k = yz_k(60)
    yz60 = np.sqrt((gap.rolling(60, min_periods=60).var(ddof=1) + k * intra.rolling(60, min_periods=60).var(ddof=1)
                    + (1 - k) * rs.rolling(60, min_periods=60).mean()).clip(lower=0))
    rr = r.fillna(0)
    rk5 = rr.rolling(5).sum().where(M).rank(axis=1, pct=True); rk14 = rr.rolling(14).sum().where(M).rank(axis=1, pct=True)
    rky = yz60.where(M).rank(axis=1, pct=True)
    q = lambda R, n: np.minimum((R * n).fillna(-1).astype(int), n - 1)  # noqa: E731
    cA = q(rk5, 5) * 5 + q(rk14, 5)
    cB = (q(rk5, 3) * 3 + q(rk14, 3)) * 5 + q(rky, 5)
    lo = np.log(O.where((O > 0) & ~halt))
    ok = M & ~bad & ma[60].notna() & rk20.notna() & rky.notna()
    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for h in HS:
        f = lo.shift(-(1 + h)) - lo.shift(-1)
        rl = f.sub(f.where(M).mean(axis=1), axis=0)
        a = np.expm1(f); ra = a.sub(a.where(M).mean(axis=1), axis=0)
        A[f"L{h}"] = stack(rl).reindex(A.index) * 100; A[f"A{h}"] = stack(ra).reindex(A.index) * 100
    A["cA"] = stack(cA).reindex(A.index); A["cB"] = stack(cB).reindex(A.index); A["yzq"] = stack(q(rky, 5)).reindex(A.index)
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])
    cells = {(c, k_): A.groupby(["date", c])[k_].mean().rename("cm") for c in ("cA", "cB") for k_ in [f"{x}{h}" for x in "LA" for h in HS]}
    Ai = A.set_index(["date", "ticker"])
    log("행", len(A))

    hot = entry((rkg > 0.9).fillna(False))
    EV = [
        ("하락", "20일 고점 대비 −15% 이하 이탈", entry((dd20 <= np.log(0.85)).fillna(False)), -1),
        ("하락", "데드크로스 20/60", (ma[20] < ma[60]) & (ma[20].shift(1) >= ma[60].shift(1)), -1),
        ("하락", "역배열 진입", entry(dn_al), -1),
        ("하락", "52주 신저가 첫 이탈", nl1, -1),
        ("하락", "갭 변동 급증 · 하락 중", hot & (rk20 <= 0.3), -1),
        ("상승 짝", "20일 고가 최고 1% 안 도달", entry((dd20 >= -0.01).fillna(False)), +1),
        ("상승 짝", "골든크로스 20/60", (ma[20] > ma[60]) & (ma[20].shift(1) <= ma[60].shift(1)), +1),
        ("상승 짝", "정배열 진입", entry(up_al), +1),
        ("상승 짝", "52주 신고가 첫 돌파", nh1, +1),
        ("상승 짝", "갭 변동 급증 · 상승 중", hot & (rk20 > 0.7), +1),
        ("단기", "RSI 30 아래 진입 (반등 기대)", (RSI <= 30) & (RSI.shift(1) > 30), +1),
        ("단기", "RSI 70 위 진입 (되돌림 기대)", (RSI >= 70) & (RSI.shift(1) < 70), -1),
        ("단기", "볼린저 −2σ 이탈 (반등 기대)", (Z <= -2) & (Z.shift(1) > -2), +1),
        ("단기", "볼린저 +2σ 돌파 (되돌림 기대)", (Z >= 2) & (Z.shift(1) < 2), -1),
    ]
    rows = []
    for grp, name, mask, sgn in EV:
        E = stack(mask & ok); E = E[E].index
        ev = Ai.loc[Ai.index.intersection(E)].reset_index()
        row = {"묶음": grp, "사건": name, "기대": "▲" if sgn > 0 else "▼", "건수": len(ev),
               "YZ 상위 2분위 비중%": (ev["yzq"] >= 3).mean() * 100}
        for h in HS:
            for x in "LA":
                for c in ("cA", "cB"):
                    z = ev.join(cells[(c, f"{x}{h}")], on=["date", c]); dd = (z[f"{x}{h}"] - z["cm"]).groupby(z["date"]).mean()
                    row[f"{x}{h}{c}"] = dd.mean(); row[f"{x}{h}{c}_t"] = nw_t(dd, h)
        rows.append(row); log(name, len(ev))
    R = pd.DataFrame(rows); R.to_csv(out / "s22.csv", index=False)
    rep = ["# 하락 신호만 잘 맞나 — 로그수익·변동성 탓인지 확인 (s22)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "값 = 같은 날 같은 칸 비사건 대비 초과 상대수익(%) · 괄호 t. 통제 A = 5일×14일 수익 5분위, 통제 B = 5일×14일 3분위 × YZ 수준 5분위. "
           "로그 = 로그수익, 산술 = exp−1. 'YZ 상위 2분위 비중' 은 사건 종목 중 변동성 상위 40% 비율 (무작위면 40%).", "",
           f"행 {len(A):,}", ""]
    for h in HS:
        rep += [f"## {h}일", "| 묶음 | 사건 | 기대 | 건수 | YZ 상위 2분위% | ① 로그·A | ② 산술·A | ③ 로그·B | ④ 산술·B |", "|---|---|:-:|---:|---:|---:|---:|---:|---:|"]
        for _, q_ in R.iterrows():
            cell = lambda x, c: f"{q_[f'{x}{h}{c}']:+.2f} ({q_[f'{x}{h}{c}_t']:+.1f})"  # noqa: E731
            rep.append(f"| {q_['묶음']} | {q_['사건']} | {q_['기대']} | {int(q_['건수']):,} | {q_['YZ 상위 2분위 비중%']:.0f} | "
                       f"{cell('L', 'cA')} | {cell('A', 'cA')} | {cell('L', 'cB')} | {cell('A', 'cB')} |")
        rep.append("")
    (out / "s22_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
