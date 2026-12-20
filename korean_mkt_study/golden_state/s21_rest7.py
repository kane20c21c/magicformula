"""golden_state/s21_rest7.py — 남은 이론 변수 7개: 통상 해석대로 움직이나 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s21_rest7.py

변수 = s6 panel 원값 (정의는 s6 머리):
  tr_r2 추세 매끈함(R²×기울기 부호) · tr_dd20 20일 고점 대비 · mo_r60x 60일 모멘텀(5일 제외) · mo_sec 섹터 안 상대강도
  vo_effort 노력 대비 결과 · va_updn 상승·하락 변동 비 · va_yz YZ 증가 10/60
A. 5분위 (그날 멤버 안): 이후 상대수익 · 상위−하위 · 통제(5일×14일 수익 5분위 칸) · 이후 변동 크기.
B. 사건 = 그날 상위·하위 10% 에 새로 들어온 날 (20일 고점 대비는 '20일 고가 최고 도달' 과 '−15% 이하 이탈').
   YZ 증가는 방향 대신 '크게 움직임' + 상승 중(20일 상위 30%) · 하락 중(하위 30%) 조합.
결과·t = s20 과 같다. 산출: out/s21/s21_report.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s14_rsi import nw_t, REGIME, HS  # noqa: E402

VARS = {"tr_r2": ("추세 매끈함 R²", "매끈한 상승", "매끈한 하락"),
        "tr_dd20": ("20일 고점 대비", "고점 근처", "고점서 멀리"),
        "mo_r60x": ("60일 모멘텀(5일 제외)", "중기 강세", "중기 약세"),
        "mo_sec": ("섹터 안 상대강도", "섹터 대장", "섹터 꼴찌"),
        "vo_effort": ("노력 대비 결과", "효율 상승", "효율 하락"),
        "va_updn": ("상승·하락 변동 비", "상승일 변동 큼", "하락일 변동 큼"),
        "va_yz": ("YZ 증가 10/60", "YZ 급증", "YZ 급감")}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stack(X):
    return X.stack(future_stack=True)


def main():
    out = OUT / "s21"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, halt, bad, e, r = B["M"], B["O"], B["halt"], B["bad"], B["e"], B["r"]
    P = pd.read_parquet(OUT / "s6" / "panel.parquet", columns=["date", "ticker"] + list(VARS))
    P["date"] = pd.to_datetime(P["date"])
    rk20 = e.rolling(20, min_periods=20).sum().where(M).rank(axis=1, pct=True)
    rr = r.fillna(0)
    rk14 = rr.rolling(14).sum().where(M).rank(axis=1, pct=True); rk5 = rr.rolling(5).sum().where(M).rank(axis=1, pct=True)
    bin2 = np.minimum((rk5 * 5).fillna(-1).astype(int), 4) * 5 + np.minimum((rk14 * 5).fillna(-1).astype(int), 4)
    fvol = np.log(r.rolling(20, min_periods=15).std().shift(-20) / r.rolling(60, min_periods=40).std()) * 100
    lo = np.log(O.where((O > 0) & ~halt))
    ix = pd.MultiIndex.from_frame(P[["date", "ticker"]])
    for h in HS:
        f = lo.shift(-(1 + h)) - lo.shift(-1); rel = f.sub(f.where(M).mean(axis=1), axis=0)
        P[f"rel{h}"] = stack(rel).reindex(ix).to_numpy() * 100
    for k, X in [("b2", bin2), ("fvol", fvol), ("rk20", rk20), ("bad", bad)]:
        P[k] = stack(X).reindex(ix).to_numpy()
    P = P[(P["bad"] != True) & P["rk20"].notna()].drop(columns="bad").reset_index(drop=True)  # noqa: E712
    reg = pd.read_parquet(REGIME)["p7"]
    P["p7"] = P["date"].map(reg).map({True: "⑦ 보유", False: "⑦ 현금"}).fillna("판정 전")
    cells = {k: P.groupby(["date", "b2"])[k].mean().rename("cm") for k in [f"rel{h}" for h in HS] + ["fvol"]}
    base_fvol = P.groupby("date")["fvol"].mean().mean()
    log("행", len(P))

    def ctrl(g, k, lag):
        z = g.join(cells[k], on=["date", "b2"]); dd = (z[k] - z["cm"]).groupby(z["date"]).mean()
        return dd.mean(), nw_t(dd, lag)

    rep = ["# 남은 이론 변수 7개 — 통상 해석대로 움직이나 (s21)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "수익 = t+1 시가 → t+1+h 시가 상대 로그수익(%), 날짜 평균 · Newey-West t. 통제 = 같은 날 5일×14일 수익 5분위 칸 대비. "
           "이후 변동 = ln(이후 20일 변동성 / 직전 60일)×100 의 전체 평균 대비 차이. 이론 방향은 7개 모두 '높을수록 ▲'.", "",
           f"행 {len(P):,}", "",
           "## A. 5분위 상위 − 하위 (이론: +)", "| 변수 | 5일 | 20일 | 5일 t | 20일 t | 통제 5일 | t | 통제 20일 | t | 10일 + 해 | 이후 변동 (상위−하위) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    prof = []
    for v, (nm, _, _) in VARS.items():
        q = P.groupby("date")[v].rank(pct=True); P["_q"] = np.minimum((q * 5).fillna(-1).astype(int), 4)
        res = {}
        for h in (5, 10, 20):
            m = P.groupby(["date", "_q"])[f"rel{h}"].mean().unstack(); d = (m[4] - m[0]).dropna(); res[h] = (d.mean(), nw_t(d, h), d)
            mc = P.groupby(["date", "b2", "_q"])[f"rel{h}"].mean().unstack(); dc = (mc[4] - mc[0]).dropna().groupby(level="date").mean()
            res[f"c{h}"] = (dc.mean(), nw_t(dc, h))
        yv = res[10][2].groupby(res[10][2].index.year).mean()
        mf = P.groupby(["date", "_q"])["fvol"].mean().unstack(); fd = (mf[4] - mf[0]).mean()
        rep.append(f"| {nm} | {res[5][0]:+.2f} | {res[20][0]:+.2f} | {res[5][1]:+.1f} | {res[20][1]:+.1f} | {res['c5'][0]:+.2f} | {res['c5'][1]:+.1f} | "
                   f"{res['c20'][0]:+.2f} | {res['c20'][1]:+.1f} | {(yv > 0).sum()}/{len(yv)} | {fd:+.1f} |")
        prof.append((nm, [P[P["_q"] == k].groupby("date")["rel20"].mean().mean() for k in range(5)]))
        log("A", v)
    rep += ["", "### 5분위별 20일 상대수익 (%)", "| 변수 | 1 (낮음) | 2 | 3 | 4 | 5 (높음) |", "|---|---:|---:|---:|---:|---:|"]
    rep += [f"| {n} | " + " | ".join(f"{x:+.2f}" for x in p) + " |" for n, p in prof]

    # B. 사건
    P = P.sort_values(["ticker", "date"]).reset_index(drop=True)
    tix = P.groupby("ticker")["date"].rank()
    prev_ok = P.groupby("ticker")["date"].shift(1).notna()
    EV = []
    for v, (nm, hi_nm, lo_nm) in VARS.items():
        if v == "tr_dd20":
            hi = P[v] >= -0.01; lo_ = P[v] <= np.log(0.85)
            hi_lab, lo_lab = "20일 고가 최고 1% 안 도달", "20일 고점 대비 −15% 이하 이탈"
        else:
            q = P.groupby("date")[v].rank(pct=True); hi = q > 0.9; lo_ = q <= 0.1
            hi_lab, lo_lab = f"{hi_nm} (상위 10% 진입)", f"{lo_nm} (하위 10% 진입)"
        for cond, lab, sgn in [(hi, hi_lab, +1), (lo_, lo_lab, -1)]:
            prev = cond.groupby(P["ticker"]).shift(1).fillna(False).astype(bool)
            entry = cond & ~prev & prev_ok
            if v == "va_yz":
                EV.append((nm, lab, entry, 0))
                if sgn > 0:
                    EV.append((nm, "YZ 급증 · 상승 중", entry & (P["rk20"] > 0.7), +1))
                    EV.append((nm, "YZ 급증 · 하락 중", entry & (P["rk20"] <= 0.3), -1))
            else:
                EV.append((nm, lab, entry, sgn))
    rep += ["", "## B. 사건 — 이후 상대수익 (%) · 이후 변동", "| 변수 | 사건 | 기대 | 건수 | 1일 | 5일 | 10일 | 20일 | 5일 t | 20일 t | 통제 5일 | t | 통제 20일 | t | 기대방향 해(10일) | 이후 변동 (통제) | t | ⑦ 보유 20일 | ⑦ 현금 20일 |",
            "|---|---|:-:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for nm, lab, mask, sgn in EV:
        ev = P[mask.to_numpy()]
        vals = [ev.groupby("date")[f"rel{h}"].mean() for h in HS]
        c5, c5t = ctrl(ev, "rel5", 5); c20, c20t = ctrl(ev, "rel20", 20); fv, fvt = ctrl(ev, "fvol", 20)
        yv = ev.groupby([ev["date"].dt.year, "date"])["rel10"].mean().groupby(level=0).mean()
        yrs = f"{(np.sign(yv) == sgn).sum()}/{len(yv)}" if sgn else ""
        exp = {1: "▲", -1: "▼", 0: "크게 움직임"}[sgn]
        p7 = [ev[ev["p7"] == p].groupby("date")["rel20"].mean().mean() for p in ["⑦ 보유", "⑦ 현금"]]
        rep.append(f"| {nm} | {lab} | {exp} | {len(ev):,} | " + " | ".join(f"{d.mean():+.2f}" for d in vals)
                   + f" | {nw_t(vals[1], 5):+.1f} | {nw_t(vals[3], 20):+.1f} | {c5:+.2f} | {c5t:+.1f} | {c20:+.2f} | {c20t:+.1f} | {yrs} | {fv:+.1f} | {fvt:+.1f} | {p7[0]:+.2f} | {p7[1]:+.2f} |")
        log(lab, len(ev))
    rep.append("")
    (out / "s21_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
