"""golden_state/s33_surge_abs.py — '5일 급등' 게이트를 종목 자체 5일 상승률(절대 임계)로 다시 재기 (케인 2026-12-21).

    cd korean_mkt_study && python3 golden_state/s33_surge_abs.py

s28 의 B2 는 '5일 상대수익 그날 상위 10%' (다른 종목과 비교) 였고, 최근 수익 통제 칸 안에서 재면 효과가 사라졌다.
케인: 종목 자기 주가 변화로만 보면 효과가 있으니 게이트로 써야 한다 → 절대 임계로 정의하고, 통제 없이(원) · 통제 A 둘 다 본다.
사건 = 5일 수익 C_t / C_{t−5} − 1 ≥ X (그날 조건이 맞는 날), 사건 뒤 5거래일 ON.
결과 = t+1 시가 → t+1+h 시가 유니버스 대비 상대수익(%) (로그 L · 산술 A). 원 = 같은 날 ON − OFF.
통제 A = 같은 날 최근 5일×14일 수익 5분위 칸(25칸) 안 평균 대비 초과 — s14~s28 과 같은 통제.
산출: out/s33/s33_report.md
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from s24_flow_share import KMS, OUT, base, nw_t, stack  # noqa: F401
from s28_gates import onoff, f2

sys.path.insert(0, str(KMS))


def main():
    out = OUT / "s33"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, C, halt, bad, r = B["M"], B["O"], B["C"], B["halt"], B["bad"], B["r"]
    Cc = C.where(~halt).ffill().where(C.notna())
    r5 = Cc / Cc.shift(5) - 1
    rr = r.fillna(0)
    rk5 = rr.rolling(5).sum().where(M).rank(axis=1, pct=True); rk14 = rr.rolling(14).sum().where(M).rank(axis=1, pct=True)
    q = lambda R, n: np.minimum((R * n).fillna(-1).astype(int), n - 1)  # noqa: E731
    cA = q(rk5, 5) * 5 + q(rk14, 5)
    lo = np.log(O.where((O > 0) & ~halt))
    ok = M & ~bad
    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for h in (5, 10, 20):
        f = lo.shift(-(1 + h)) - lo.shift(-1)
        A[f"L{h}"] = stack(f.sub(f.where(M).mean(axis=1), axis=0)).reindex(A.index) * 100
        af = np.expm1(f); A[f"A{h}"] = stack(af.sub(af.where(M).mean(axis=1), axis=0)).reindex(A.index) * 100
    A["cA"] = stack(cA).reindex(A.index)
    TH = [0.10, 0.15, 0.20, 0.30]
    for x in TH:
        g = ((r5 >= x).astype(float).rolling(5, min_periods=1).max() > 0)
        A[f"g{int(x * 100)}"] = stack(g).reindex(A.index).fillna(False).astype(bool)
    rel = (rk5 >= 0.9).astype(float).rolling(5, min_periods=1).max() > 0
    A["grel"] = stack(rel).reindex(A.index).fillna(False).astype(bool)
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])
    for y in ["L5", "L10", "L20", "A5", "A10", "A20"]:
        A[f"x{y}"] = A[y] - A.groupby(["date", "cA"])[y].transform("mean")
    rep = ["# '5일 급등' — 종목 자체 5일 상승률로 다시 재기 (s33)", f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 행 {len(A):,}", "",
           "사건 = 5일 수익 ≥ X (자기 주가), 사건 뒤 5거래일 ON. 값 = ON − OFF 상대수익(%) · 괄호 t.",
           "원 = 통제 없음 (같은 날 비교만). 통제 A = 최근 5일×14일 수익 5분위 칸 안 비교 (급등 종목은 급등 종목끼리 비교하게 된다).", "",
           "| 정의 | ON 비율 | 원 L5 | 원 A10 | 원 A20 | 통제A L5 | 통제A A10 | 통제A A20 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    cols = [("L5", 5), ("A10", 10), ("A20", 20), ("xL5", 5), ("xA10", 10), ("xA20", 20)]
    for g, nm in [(f"g{int(x * 100)}", f"5일 수익 ≥ +{int(x * 100)}%") for x in TH] + [("grel", "(참고 s28) 5일 상대수익 상위 10%")]:
        rep.append(f"| {nm} | {A[g].mean() * 100:.1f}% | " + " | ".join(f2(onoff(A, g, y, h)) for y, h in cols) + " |")
    A["year"] = A.date.dt.year
    rep += ["", "## 연도별 — 5일 수익 ≥ +15%, 원 A10 (ON − OFF)", "| 연도 | ON − OFF |", "|---|---:|"]
    for yv, gg in A.groupby("year"):
        v = onoff(gg, "g15", "A10", 10); rep.append(f"| {yv} | {v[0]:+.2f} |")
    (out / "s33_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
