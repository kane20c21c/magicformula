"""golden_state/s19_smart_net.py — 스마트머니(외국인+기관) 순매수 하나의 변수: 방향이 나오나 (미리보기, 케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s19_smart_net.py

총액(investor_gross) 수집 전, 순매수 자료만으로 만든 '합친 방향 변수':
  스마트 = (외국인 + 기관) 순매수 합 ÷ 같은 기간 거래대금(종가×거래량 근사)   [≈ 스마트 참여 비중 × 매수 우위]
  비교 = 외국인 단독 · 기관 단독 · 개인 (같은 식)
그리고 '외국인과 기관이 같은 방향인가' 로 나눈 스마트: 둘 다 + / 둘 다 − / 엇갈림.
결과·t·통제는 s18 과 같다. 산출: out/s19/s19_report.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(KMS))
import kms_data as K  # noqa: E402
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s14_rsi import nw_t, HS  # noqa: E402


def stack(X):
    return X.stack(future_stack=True)


def main():
    out = OUT / "s19"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, C, V, halt, bad = B["M"], B["O"], B["C"], B["V"], B["halt"], B["bad"]
    idx, cols = M.index, M.columns
    fl = K.load("investor_flow").reset_index(); fl["date"] = pd.to_datetime(fl["date"])
    F = fl.pivot_table(index="date", columns="ticker", values="외국인").reindex(index=idx, columns=cols)
    I = fl.pivot_table(index="date", columns="ticker", values="기관").reindex(index=idx, columns=cols)
    P = fl.pivot_table(index="date", columns="ticker", values="개인").reindex(index=idx, columns=cols)
    val = (C * V).where(~halt)
    r = B["r"].fillna(0)
    rk14 = r.rolling(14).sum().where(M).rank(axis=1, pct=True); rk5 = r.rolling(5).sum().where(M).rank(axis=1, pct=True)
    bin2 = np.minimum((rk5 * 5).fillna(-1).astype(int), 4) * 5 + np.minimum((rk14 * 5).fillna(-1).astype(int), 4)
    lo = np.log(O.where((O > 0) & ~halt))
    ok = M & ~bad & F.notna() & I.notna()
    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for h in HS:
        f = lo.shift(-(1 + h)) - lo.shift(-1); rel = f.sub(f.where(M).mean(axis=1), axis=0)
        A[f"rel{h}"] = stack(rel).reindex(A.index) * 100
    A["b2"] = stack(bin2).reindex(A.index)
    VARS = {}
    for n in (5, 20):
        vs = val.rolling(n, min_periods=n).sum().where(lambda x: x > 0)
        fs, is_, ps = (X.rolling(n, min_periods=n).sum() for X in (F, I, P))
        VARS[f"스마트(외+기) {n}일"] = (fs + is_) / vs
        VARS[f"외국인 {n}일"] = fs / vs
        VARS[f"기관 {n}일"] = is_ / vs
        VARS[f"개인 {n}일"] = ps / vs
        A[f"agree{n}"] = stack(np.sign(fs) * 10 + np.sign(is_)).reindex(A.index)
    for k, X in VARS.items():
        A[k] = stack(X).reindex(A.index)
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])

    def q_diff(col):
        q = A.groupby("date")[col].rank(pct=True); A["_q"] = np.minimum((q * 5).fillna(-1).astype(int), 4)
        res, prof = {}, [A[A["_q"] == k].groupby("date")["rel20"].mean().mean() for k in range(5)]
        for h in HS:
            m = A.groupby(["date", "_q"])[f"rel{h}"].mean().unstack(); d = (m[4] - m[0]).dropna()
            mc = A.groupby(["date", "b2", "_q"])[f"rel{h}"].mean().unstack(); dc = (mc[4] - mc[0]).dropna().groupby(level="date").mean()
            res[h] = (d.mean(), nw_t(d, h), dc.mean(), nw_t(dc, h))
            if h == 10:
                yv = d.groupby(d.index.year).mean(); res["yrs"] = f"{(yv > 0).sum()}/{len(yv)}"
        return res, prof

    rep = ["# 스마트머니(외국인+기관) 순매수 하나의 변수 — 미리보기 (s19)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "변수 = 순매수 합 ÷ 같은 기간 거래대금(종가×거래량 근사). 5분위 상위 − 하위 이후 상대수익(%) · 날짜 평균 · Newey-West t. "
           "통제 = 같은 날 5일×14일 수익 5분위 칸 안 차이.", "", f"행 {len(A):,}", "",
           "## 1. 5분위 상위 − 하위", "| 변수 | 1일 | 5일 | 10일 | 20일 | 5일 t | 20일 t | 통제 5일 | t | 통제 20일 | t | 10일 + 해 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    profs = []
    for k in VARS:
        res, prof = q_diff(k); profs.append((k, prof))
        rep.append(f"| {k} | " + " | ".join(f"{res[h][0]:+.2f}" for h in HS) + f" | {res[5][1]:+.1f} | {res[20][1]:+.1f} | "
                   f"{res[5][2]:+.2f} | {res[5][3]:+.1f} | {res[20][2]:+.2f} | {res[20][3]:+.1f} | {res['yrs']} |")
    rep += ["", "## 2. 5분위별 20일 상대수익 (%)", "| 변수 | 1 (순매도 최대) | 2 | 3 | 4 | 5 (순매수 최대) |", "|---|---:|---:|---:|---:|---:|"]
    rep += [f"| {k} | " + " | ".join(f"{v:+.2f}" for v in p) + " |" for k, p in profs]
    lab = {11: "둘 다 순매수", -11: "둘 다 순매도", 9: "외국인 + · 기관 −", -9: "외국인 − · 기관 +"}
    for n in (5, 20):
        rep += ["", f"## 3. 외국인·기관 {n}일 방향 조합별 이후 상대수익 (%) — 날짜 평균 · 통제(같은 칸 평균 대비)",
                "| 조합 | 비중% | 5일 | 20일 | 통제 5일 | t | 통제 20일 | t |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        cm = {h: A.groupby(["date", "b2"])[f"rel{h}"].mean().rename("cm") for h in (5, 20)}
        for code, nm in lab.items():
            g = A[A[f"agree{n}"] == code]
            row = [len(g) / len(A) * 100]
            for h in (5, 20):
                row.append(g.groupby("date")[f"rel{h}"].mean().mean())
            for h in (5, 20):
                z = g.join(cm[h], on=["date", "b2"]); dd = (z[f"rel{h}"] - z["cm"]).groupby(z["date"]).mean()
                row += [dd.mean(), nw_t(dd, h)]
            rep.append(f"| {nm} | {row[0]:.1f} | {row[1]:+.2f} | {row[2]:+.2f} | {row[3]:+.2f} | {row[4]:+.1f} | {row[5]:+.2f} | {row[6]:+.1f} |")
    (out / "s19_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
