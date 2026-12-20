"""golden_state/s20_trend_pos_vol.py — 정배열·52주 위치·장중 변동 증감·갭 변동 증감: 통상 해석대로 움직이나 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s20_trend_pos_vol.py

정의 (운영·s6 과 같게):
  정배열 = MA5 > MA20 > MA60 (운영 trend_variants._align_A 와 같은 세 선) · 역배열 = 반대
  교차   = MA5/MA20 (운영 _cross_A) · 보조로 MA20/MA60
  52주   = 종가 252일 최고·최저 (운영 _pos_52w). 신고가 첫 돌파 = 직전 251일 최고 초과 & 직전 20일 안에 그런 날 없음
  장중 변동 증감 = 0.5·ln(장중 분산 10일 / 60일)  · 갭 변동 증감 = 0.5·ln(갭 분산 10일 / 60일)  (s6 va_intra·va_gap)
  급증·급감 = 그날 멤버 안 상위·하위 10% 에 새로 들어온 날
결과 = t+1 시가 → t+1+h 시가 상대 로그수익(%) · 날짜 평균 · Newey-West t · 통제(5일×14일 수익 5분위 칸 평균 대비).
변동 크기 결과 = ln(이후 20일 실현 변동성 ÷ 직전 60일 변동성)×100 — '큰 움직임이 온다' 해석 검증용.
산출: out/s20/s20_report.md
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
from s14_rsi import nw_t, REGIME, HS  # noqa: E402
from s6_theory_panel import yz_k  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stack(X):
    return X.stack(future_stack=True)


def entry(X):
    return X & ~X.shift(1, fill_value=False)


def main():
    out = OUT / "s20"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, H, L, C, halt, bad, e = B["M"], B["O"], B["H"], B["L"], B["C"], B["halt"], B["bad"], B["e"]
    Cf = C.where(~halt).ffill()
    ma = {n: Cf.rolling(n, min_periods=n).mean() for n in (5, 20, 60)}
    up_al = (ma[5] > ma[20]) & (ma[20] > ma[60]); dn_al = (ma[5] < ma[20]) & (ma[20] < ma[60])
    hi252 = Cf.shift(1).rolling(251, min_periods=240).max(); lo252 = Cf.shift(1).rolling(251, min_periods=240).min()
    hi_all = Cf.rolling(252, min_periods=60).max(); lo_all = Cf.rolling(252, min_periods=60).min()
    pos52 = (Cf - lo_all) / (hi_all - lo_all).where(lambda x: x > 0)
    nh = Cf > hi252; nl = Cf < lo252
    nh1 = nh & (nh.shift(1, fill_value=False).astype(int).rolling(20, min_periods=1).sum() == 0)
    nl1 = nl & (nl.shift(1, fill_value=False).astype(int).rolling(20, min_periods=1).sum() == 0)
    gap, intra = B["gap"], B["intra"]
    lu = np.log(H / O).where(~halt); ld = np.log(L / O).where(~halt)
    rs = lu * (lu - intra) + ld * (ld - intra)

    def comps(n):
        k = yz_k(n)
        return (gap.rolling(n, min_periods=n).var(ddof=1),
                k * intra.rolling(n, min_periods=n).var(ddof=1) + (1 - k) * rs.rolling(n, min_periods=n).mean())
    vo10, vi10 = comps(10); vo60, vi60 = comps(60)
    vgap = 0.5 * np.log(vo10 / vo60); vint = 0.5 * np.log(vi10.clip(lower=1e-12) / vi60.clip(lower=1e-12))
    rkg, rki = vgap.where(M).rank(axis=1, pct=True), vint.where(M).rank(axis=1, pct=True)
    rk20 = e.rolling(20, min_periods=20).sum().where(M).rank(axis=1, pct=True)
    r = B["r"]
    past_sd = r.rolling(60, min_periods=40).std()
    fut_sd = r.rolling(20, min_periods=15).std().shift(-20)          # t+1 … t+20
    fvol = np.log(fut_sd / past_sd) * 100
    rr = r.fillna(0)
    rk14 = rr.rolling(14).sum().where(M).rank(axis=1, pct=True); rk5 = rr.rolling(5).sum().where(M).rank(axis=1, pct=True)
    bin2 = np.minimum((rk5 * 5).fillna(-1).astype(int), 4) * 5 + np.minimum((rk14 * 5).fillna(-1).astype(int), 4)
    lo = np.log(O.where((O > 0) & ~halt))
    rel = {}
    for h in HS:
        f = lo.shift(-(1 + h)) - lo.shift(-1); rel[h] = f.sub(f.where(M).mean(axis=1), axis=0)
    reg = pd.read_parquet(REGIME)["p7"].reindex(M.index)
    ok = M & ~bad & ma[60].notna() & rk20.notna()

    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for h in HS:
        A[f"rel{h}"] = stack(rel[h]).reindex(A.index) * 100
    for k, X in [("b2", bin2), ("fvol", fvol), ("pos52", pos52), ("vgap", vgap), ("vint", vint)]:
        A[k] = stack(X).reindex(A.index)
    A["al"] = stack(up_al.astype(int) - dn_al.astype(int)).reindex(A.index)
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])
    A["p7"] = A["date"].map(reg).map({True: "⑦ 보유", False: "⑦ 현금"}).fillna("판정 전")
    cells = {k: A.groupby(["date", "b2"])[k].mean().rename("cm") for k in [f"rel{h}" for h in HS] + ["fvol"]}
    base_fvol = A.groupby("date")["fvol"].mean().mean()
    log("행", len(A))

    def hot(R):
        return entry((R > 0.9).fillna(False))

    def cold(R):
        return entry((R <= 0.1).fillna(False))
    up30, dn30 = rk20 > 0.7, rk20 <= 0.3
    EV = [
        ("정배열", "정배열 진입 (5>20>60)", entry(up_al), +1),
        ("정배열", "역배열 진입", entry(dn_al), -1),
        ("정배열", "골든크로스 5/20", (ma[5] > ma[20]) & (ma[5].shift(1) <= ma[20].shift(1)), +1),
        ("정배열", "데드크로스 5/20", (ma[5] < ma[20]) & (ma[5].shift(1) >= ma[20].shift(1)), -1),
        ("정배열", "골든크로스 20/60", (ma[20] > ma[60]) & (ma[20].shift(1) <= ma[60].shift(1)), +1),
        ("정배열", "데드크로스 20/60", (ma[20] < ma[60]) & (ma[20].shift(1) >= ma[60].shift(1)), -1),
        ("52주", "52주 신고가 첫 돌파", nh1, +1),
        ("52주", "52주 신저가 첫 이탈", nl1, -1),
        ("장중 변동", "장중 변동 급증", hot(rki), 0),
        ("장중 변동", "장중 변동 급증 · 상승 중", hot(rki) & up30, +1),
        ("장중 변동", "장중 변동 급증 · 하락 중", hot(rki) & dn30, -1),
        ("장중 변동", "장중 변동 급감", cold(rki), 0),
        ("갭 변동", "갭 변동 급증", hot(rkg), 0),
        ("갭 변동", "갭 변동 급증 · 상승 중", hot(rkg) & up30, +1),
        ("갭 변동", "갭 변동 급증 · 하락 중", hot(rkg) & dn30, -1),
        ("갭 변동", "갭 변동 급감", cold(rkg), 0),
    ]
    Ai = A.set_index(["date", "ticker"])
    rows = []
    for grp, name, mask, sgn in EV:
        E = stack(mask & ok); E = E[E].index
        ev = Ai.loc[Ai.index.intersection(E)].reset_index()
        row = {"묶음": grp, "사건": name, "기대": {1: "▲", -1: "▼", 0: "크게 움직임"}[sgn], "건수": len(ev)}
        for h in HS:
            d = ev.groupby("date")[f"rel{h}"].mean(); row[f"r{h}"] = d.mean(); row[f"r{h}_t"] = nw_t(d, h)
            z = ev.join(cells[f"rel{h}"], on=["date", "b2"]); dd = (z[f"rel{h}"] - z["cm"]).groupby(z["date"]).mean()
            row[f"c{h}"] = dd.mean(); row[f"c{h}_t"] = nw_t(dd, h)
        row["hit5"] = (np.sign(ev["rel5"]) == sgn).mean() * 100 if sgn else np.nan
        row["fvol"] = ev.groupby("date")["fvol"].mean().mean() - base_fvol
        z = ev.join(cells["fvol"], on=["date", "b2"]); dd = (z["fvol"] - z["cm"]).groupby(z["date"]).mean()
        row["fvol_c"] = dd.mean(); row["fvol_c_t"] = nw_t(dd, 20)
        yv = ev.groupby([ev["date"].dt.year, "date"])["rel10"].mean().groupby(level=0).mean()
        row["yrs"] = f"{(np.sign(yv) == sgn).sum()}/{len(yv)}" if sgn else ""
        for p in ["⑦ 보유", "⑦ 현금"]:
            row[p] = ev[ev["p7"] == p].groupby("date")["rel20"].mean().mean()
        rows.append(row); log(name, len(ev))
    R = pd.DataFrame(rows); R.to_csv(out / "s20_events.csv", index=False)

    rep = ["# 정배열·52주 위치·장중/갭 변동 증감 — 통상 해석대로 움직이나 (s20)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "수익 = t+1 시가 → t+1+h 시가 상대 로그수익(%), 날짜 평균 · Newey-West t. 통제 = 같은 날 5일×14일 수익 5분위 칸 대비. "
           "이후 변동 = ln(이후 20일 변동성 / 직전 60일 변동성)×100 의 전체 평균 대비 차이(통제는 같은 칸 대비).", "",
           f"행 {len(A):,}", "",
           "## 1. 사건 — 이후 상대수익", "| 묶음 | 사건 | 기대 | 건수 | 1일 | 5일 | 10일 | 20일 | 5일 t | 20일 t | 통제 5일 | t | 통제 20일 | t | 5일 기대방향% | 기대방향 해(10일) |",
           "|---|---|:-:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, q in R.iterrows():
        hit = f"{q['hit5']:.1f}" if pd.notna(q["hit5"]) else ""
        rep.append(f"| {q['묶음']} | {q['사건']} | {q['기대']} | {int(q['건수']):,} | " + " | ".join(f"{q[f'r{h}']:+.2f}" for h in HS)
                   + f" | {q['r5_t']:+.1f} | {q['r20_t']:+.1f} | {q['c5']:+.2f} | {q['c5_t']:+.1f} | {q['c20']:+.2f} | {q['c20_t']:+.1f} | {hit} | {q['yrs']} |")
    rep += ["", "## 2. 사건 — 이후 20일 변동 크기 (직전 60일 대비, 전체 평균과의 차이 %)", "| 사건 | 이후 변동 차이 | 통제 | t | ⑦ 보유 20일 상대 | ⑦ 현금 20일 상대 |", "|---|---:|---:|---:|---:|---:|"]
    rep += [f"| {q['사건']} | {q['fvol']:+.1f} | {q['fvol_c']:+.1f} | {q['fvol_c_t']:+.1f} | {q['⑦ 보유']:+.2f} | {q['⑦ 현금']:+.2f} |" for _, q in R.iterrows()]

    rep += ["", "## 3. 상태 5분위 / 정배열 상태 — 이후 상대수익(%) · 이후 변동 차이", "| 변수 | 구간 | 비중% | 5일 | 20일 | 통제 20일 | 이후 변동 차이 |", "|---|---|---:|---:|---:|---:|---:|"]
    for col, nm in [("pos52", "52주 위치"), ("vint", "장중 변동 증감"), ("vgap", "갭 변동 증감")]:
        q = A.groupby("date")[col].rank(pct=True); A["_q"] = np.minimum((q * 5).fillna(-1).astype(int), 4)
        for k in range(5):
            g = A[A["_q"] == k]
            z = g.join(cells["rel20"], on=["date", "b2"]); c20 = (z["rel20"] - z["cm"]).groupby(z["date"]).mean().mean()
            tag = " (낮음)" if k == 0 else (" (높음)" if k == 4 else "")
            rep.append(f"| {nm} | {k + 1}분위{tag} | {len(g) / len(A) * 100:.1f} | "
                       f"{g.groupby('date')['rel5'].mean().mean():+.2f} | {g.groupby('date')['rel20'].mean().mean():+.2f} | {c20:+.2f} | "
                       f"{g.groupby('date')['fvol'].mean().mean() - base_fvol:+.1f} |")
    for v, nm in [(1, "정배열 상태"), (0, "그 외"), (-1, "역배열 상태")]:
        g = A[A["al"] == v]
        z = g.join(cells["rel20"], on=["date", "b2"]); c20 = (z["rel20"] - z["cm"]).groupby(z["date"]).mean().mean()
        rep.append(f"| 정배열 | {nm} | {len(g) / len(A) * 100:.1f} | {g.groupby('date')['rel5'].mean().mean():+.2f} | "
                   f"{g.groupby('date')['rel20'].mean().mean():+.2f} | {c20:+.2f} | {g.groupby('date')['fvol'].mean().mean() - base_fvol:+.1f} |")
    rep.append("")
    (out / "s20_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
