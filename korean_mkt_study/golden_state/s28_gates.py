"""golden_state/s28_gates.py — 2단계: 약세·과열 게이트 장치별 효과 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s28_gates.py

장치 (사건이 난 날부터 5거래일 동안 ON — 케인 2026-12-20):
  A 약세 → 매수 금지: 역배열 진입 · 20/60 데드크로스 · 52주 신저가 첫 이탈 · 20일 고점 −15% 첫 이탈
  B 과열 → 신규 매수 보류: RSI14 70 상향 돌파 · 5일 상대수익 그날 상위 10% · 주가·거래량 동반 상승(20일 수익 상위 30% 안 거래량 5/60 상위 3분위)
                           · BB 상단 위(종가 > MA20+2σ) · BB 하단 아래(종가 < MA20−2σ)
  C 매수 표시: 조용한 상승 (20일 수익 상위 30% 안 거래량 5/60 하위 3분위) — 케인 (나) '거래량 증가 없이 주가만 오르는 경우'
측정: ON 인 날 − OFF 인 날 (같은 날 비교, 날짜 평균, t = Newey-West). 수익 = t+1 시가 → t+1+h 시가 유니버스 대비 상대(%).
  원 = 통제 없음 · B통제 = 같은 날 5일×14일 수익 3분위 × YZ 수준 5분위 칸 안 초과. 로그(L)·산술(A).
산출: out/s28/s28_report.md · gates.parquet (3단계·포트 대조에서 재사용)
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from s24_flow_share import KMS, OUT, base, nw_t, stack, yz_k  # noqa: F401

sys.path.insert(0, str(KMS))
WIN = 5
GATES = {
    "A1 역배열 진입": "A", "A2 20/60 데드크로스": "A", "A3 52주 신저가 첫 이탈": "A", "A4 20일 고점 −15% 첫 이탈": "A",
    "B1 RSI 70 상향 돌파": "B", "B2 5일 급등(상위 10%)": "B", "B3 주가·거래량 동반 상승": "B", "B4 BB 상단 위": "B", "B5 BB 하단 아래": "B",
    "C1 조용한 상승": "C",
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build():
    B = base(); M, O, H, L, C, V, halt, bad, r, e = (B[k] for k in ["M", "O", "H", "L", "C", "V", "halt", "bad", "r", "e"])
    Cc = C.where(~halt).ffill().where(C.notna())
    ma = {n: Cc.rolling(n, min_periods=n).mean() for n in (5, 20, 60)}
    first = lambda X: X & ~X.shift(1, fill_value=False)  # noqa: E731
    inv = (ma[5] < ma[20]) & (ma[20] < ma[60])
    ev = {}
    ev["A1 역배열 진입"] = first(inv)
    ev["A2 20/60 데드크로스"] = first(ma[20] < ma[60])
    lo252 = Cc.shift(1).rolling(252, min_periods=200).min()
    ev["A3 52주 신저가 첫 이탈"] = first(Cc < lo252)
    dd = Cc / H.where(~halt).rolling(20, min_periods=15).max() - 1
    ev["A4 20일 고점 −15% 첫 이탈"] = first(dd <= -0.15)
    d = Cc.diff(); a = 1 / 14
    rsi = 100 - 100 / (1 + d.clip(lower=0).ewm(alpha=a, adjust=False).mean() / (-d.clip(upper=0)).ewm(alpha=a, adjust=False).mean().replace(0, np.nan))
    ev["B1 RSI 70 상향 돌파"] = first(rsi >= 70)
    e5 = e.rolling(5, min_periods=5).sum().where(M); e20 = e.rolling(20, min_periods=20).sum().where(M)
    ev["B2 5일 급등(상위 10%)"] = e5.rank(axis=1, pct=True) >= 0.9
    Vh = V.where(~halt); v560 = np.log(Vh.rolling(5, min_periods=4).mean() / Vh.rolling(60, min_periods=45).mean())
    rising = e20.rank(axis=1, pct=True) >= 0.7
    vr = v560.where(rising & M).rank(axis=1, pct=True)
    ev["B3 주가·거래량 동반 상승"] = rising & (vr >= 2 / 3)
    sd = Cc.rolling(20, min_periods=20).std(ddof=1)
    ev["B4 BB 상단 위"] = Cc > ma[20] + 2 * sd
    ev["B5 BB 하단 아래"] = Cc < ma[20] - 2 * sd
    ev["C1 조용한 상승"] = rising & (vr <= 1 / 3)
    G = {k: (X.fillna(False).astype(float).rolling(WIN, min_periods=1).max() > 0) for k, X in ev.items()}
    # 수익·통제
    gap, intra = B["gap"], B["intra"]
    lu = np.log(H / O).where(~halt); ld = np.log(L / O).where(~halt); rs = lu * (lu - intra) + ld * (ld - intra); k = yz_k(60)
    yz = np.sqrt((gap.rolling(60, min_periods=60).var(ddof=1) + k * intra.rolling(60, min_periods=60).var(ddof=1) + (1 - k) * rs.rolling(60, min_periods=60).mean()).clip(lower=0))
    rr = r.fillna(0)
    rk5 = rr.rolling(5).sum().where(M).rank(axis=1, pct=True); rk14 = rr.rolling(14).sum().where(M).rank(axis=1, pct=True); rky = yz.where(M).rank(axis=1, pct=True)
    q = lambda R, n: np.minimum((R * n).fillna(-1).astype(int), n - 1)  # noqa: E731
    cB = (q(rk5, 3) * 3 + q(rk14, 3)) * 5 + q(rky, 5)
    lo = np.log(O.where((O > 0) & ~halt))
    ok = M & ~bad & rky.notna()
    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for h in (5, 10, 20):
        f = lo.shift(-(1 + h)) - lo.shift(-1)
        A[f"L{h}"] = stack(f.sub(f.where(M).mean(axis=1), axis=0)).reindex(A.index) * 100
        af = np.expm1(f); A[f"A{h}"] = stack(af.sub(af.where(M).mean(axis=1), axis=0)).reindex(A.index) * 100
    A["cB"] = stack(cB).reindex(A.index)
    for kname, X in G.items():
        A[kname] = stack(X).reindex(A.index).fillna(False).astype(bool)
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])
    for y in [f"{p}{h}" for p in "LA" for h in (5, 10, 20)]:
        A[f"x{y}"] = A[y] - A.groupby(["date", "cB"])[y].transform("mean")
    A["gA"] = A[[g for g, t in GATES.items() if t == "A"]].any(axis=1)
    A["gB"] = A[[g for g, t in GATES.items() if t == "B"]].any(axis=1)
    A["gB_noLow"] = A[[g for g, t in GATES.items() if t == "B" and g != "B5 BB 하단 아래"]].any(axis=1)
    A["gAB"] = A["gA"] | A["gB"]
    log("행", len(A))
    return A


def onoff(A, col, y, h):
    m = A.groupby(["date", col])[y].mean().unstack()
    if True not in m or False not in m:
        return np.nan, np.nan
    dd = (m[True] - m[False]).dropna()
    return dd.mean(), nw_t(dd, h)


def level(A, mask, y, h):
    s = A[mask].groupby("date")[y].mean().dropna()
    return s.mean(), nw_t(s, h)


def f2(v):
    return f"{v[0]:+.2f} ({v[1]:+.1f})"


def main():
    out = OUT / "s28"; out.mkdir(parents=True, exist_ok=True)
    A = build()
    cols = [("L5", 5), ("L20", 20), ("A10", 10), ("A20", 20), ("xA10", 10), ("xA20", 20)]
    rep = ["# 2단계 — 약세·과열 게이트 장치별 효과 (s28)", f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 행 {len(A):,} · 사건 뒤 {WIN}거래일 ON", "",
           "값 = ON 인 날 − OFF 인 날 상대수익(%), 같은 날 비교 · 괄호 t. L = 로그, A = 산술, x = B통제(5일×14일 수익 3분위 × YZ 5분위 칸 안 초과).",
           "게이트가 '맞다' 는 ON − OFF 가 마이너스 (A·B) / 플러스 (C).", "",
           "## 1. 장치별", "| 장치 | ON 비율 | L5 | L20 | A10 | A20 | B통제 A10 | B통제 A20 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    rows = list(GATES) + [("gA", "A 묶음 (약세 하나라도)"), ("gB", "B 묶음 (과열·불안정 하나라도)"), ("gB_noLow", "B 묶음 − BB 하단"), ("gAB", "A+B 하나라도")]
    for g in rows:
        col, nm = (g, g) if isinstance(g, str) else g
        rep.append(f"| {nm} | {A[col].mean() * 100:.1f}% | " + " | ".join(f2(onoff(A, col, y, h)) for y, h in cols) + " |")
        log(nm)
    rep += ["", "## 2. 게이트 통과 종목 vs 전체 (수준 — 그날 유니버스 평균 대비)", "| 집합 | 비율 | L5 | L20 | A10 | A20 | B통제 A10 | B통제 A20 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    sets = {"A·B 모두 OFF (통과)": ~A["gAB"], "A OFF 만": ~A["gA"], "A·B(하단 제외) 모두 OFF": ~(A["gA"] | A["gB_noLow"]),
            "통과 + C1 조용한 상승": ~A["gAB"] & A["C1 조용한 상승"], "A ON (약세)": A["gA"], "B ON (과열)": A["gB"]}
    for nm, mk in sets.items():
        rep.append(f"| {nm} | {mk.mean() * 100:.1f}% | " + " | ".join(f2(level(A, mk, y, h)) for y, h in cols) + " |")
    rep += ["", "## 3. 장치끼리 겹침 (ON 인 행 중 다른 장치도 ON 인 비율, %)", "| | " + " | ".join(g.split(" ")[0] for g in GATES) + " |", "|---|" + "---:|" * len(GATES)]
    for g in GATES:
        on = A[A[g]]
        rep.append(f"| {g} | " + " | ".join(f"{on[h_].mean() * 100:.0f}" for h_ in GATES) + " |")
    rep += ["", "## 4. 연도별 — A·B 모두 OFF(통과) 의 B통제 A20 · A ON · B ON", "| 연도 | 통과 | A ON | B ON |", "|---|---:|---:|---:|"]
    A["year"] = A["date"].dt.year
    for yv, gg in A.groupby("year"):
        v = [gg[mk.loc[gg.index]].groupby("date")["xA20"].mean().mean() for mk in (~A["gAB"], A["gA"], A["gB"])]
        rep.append(f"| {yv} | " + " | ".join(f"{x:+.2f}" for x in v) + " |")
    A[["date", "ticker"] + list(GATES) + ["gA", "gB", "gB_noLow", "gAB"]].to_parquet(out / "gates.parquet", index=False)
    (out / "s28_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
