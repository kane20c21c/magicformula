"""golden_state/s17_rise_volume.py — "오를 때 거래량이 따라와야 추세가 이어진다" 직접 검증 (케인 2026-12-19, 가설 2).

    cd korean_mkt_study && python3 golden_state/s17_rise_volume.py

상승 중 = 그날 유니버스 멤버 중 20일 상대 로그수익 상위 30% (케인 (가) 정의).
거래량 변수 (s6 과 같은 식, 거래정지일 제외):
  거래량 증가 5/60   = ln(5일 평균 거래량 / 60일 평균 거래량)
  상승일 거래량 우위 = ln(20일 중 상승일 거래량 합 / 하락일 거래량 합)
  둘 다 따라옴      = 두 변수 모두 상위 3분위 vs 모두 하위 3분위
3분위 = 그날 '상승 중' 종목 안에서 나눔. 결과 = t+1 시가 → t+1+h 시가 상대 로그수익(%).
차이 = 상위 3분위 − 하위 3분위 (날짜별 → 평균, Newey-West t).
통제 = 같은 날 · 같은 상승 크기 칸(20일 수익 순위 70~80/80~90/90~100%) × 5일 수익 3분위 안에서의 차이를 평균.
비교 = '그 외 70%' 종목에서 같은 계산 — 상승 중일 때만 다른지.
산출: out/s17/s17_report.md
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
from s14_rsi import nw_t, REGIME  # noqa: E402

HS = [1, 5, 10, 20]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stack(X):
    return X.stack(future_stack=True)


def main():
    out = OUT / "s17"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, V, halt, bad, e, r = B["M"], B["O"], B["V"], B["halt"], B["bad"], B["e"], B["r"]
    Vh = V.where(~halt)
    mn = lambda X, n: X.rolling(n, min_periods=int(n * 0.8)).mean()  # noqa: E731
    v560 = np.log(mn(Vh, 5) / mn(Vh, 60))
    up_v = Vh.where(r > 0, 0).rolling(20, min_periods=16).sum(); dn_v = Vh.where(r < 0, 0).rolling(20, min_periods=16).sum()
    updn = np.log(up_v / dn_v.where(dn_v > 0))
    r20 = e.rolling(20, min_periods=20).sum(); r5 = e.rolling(5, min_periods=5).sum()
    rk20 = r20.where(M).rank(axis=1, pct=True); rk5 = r5.where(M).rank(axis=1, pct=True)
    ok = M & ~bad & rk20.notna() & rk5.notna() & v560.notna() & updn.notna()
    lo = np.log(O.where((O > 0) & ~halt))
    rel = {}
    for h in HS:
        f = lo.shift(-(1 + h)) - lo.shift(-1)
        rel[h] = f.sub(f.where(M).mean(axis=1), axis=0)
    reg = pd.read_parquet(REGIME)["p7"].reindex(M.index)

    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for k, X in [("rk20", rk20), ("rk5", rk5), ("v560", v560), ("updn", updn), ("r20", r20)]:
        A[k] = stack(X).reindex(A.index)
    for h in HS:
        A[f"rel{h}"] = stack(rel[h]).reindex(A.index) * 100
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])
    A["grp"] = np.where(A["rk20"] > 0.70, "상승 중", "그 외")
    A["mag"] = np.select([A["rk20"] > 0.90, A["rk20"] > 0.80, A["rk20"] > 0.70], ["90~100", "80~90", "70~80"], "아래")
    A["c5"] = np.minimum((A.groupby(["date", "grp"])["rk5"].rank(pct=True) * 3).astype(int), 2)
    for v in ["v560", "updn"]:
        A[f"{v}_q"] = np.minimum((A.groupby(["date", "grp"])[v].rank(pct=True) * 3).astype(int), 2)   # 0 하위 · 2 상위
    A["both"] = np.where((A["v560_q"] == 2) & (A["updn_q"] == 2), 2, np.where((A["v560_q"] == 0) & (A["updn_q"] == 0), 0, 1))
    A["year"] = A["date"].dt.year
    A["p7"] = A["date"].map(reg).map({True: "⑦ 보유", False: "⑦ 현금"}).fillna("판정 전")
    log("행", len(A), "상승 중", (A["grp"] == "상승 중").sum())

    VARS = [("v560_q", "거래량 증가 5/60"), ("updn_q", "상승일 거래량 우위"), ("both", "둘 다 따라옴")]

    def diff_series(g, q, h, ctrl):
        if not ctrl:
            m = g.groupby(["date", q])[f"rel{h}"].mean().unstack()
            return (m.get(2) - m.get(0)).dropna()
        cellkey = ["date", "mag", "c5"] if (g["grp"].iloc[0] == "상승 중") else ["date", "c5"]
        m = g.groupby(cellkey + [q])[f"rel{h}"].mean().unstack()
        d = (m.get(2) - m.get(0)).dropna()
        return d.groupby(level="date").mean()

    rep = ["# 오를 때 거래량이 따라오면 더 오르나 (s17, 가설 2)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "상승 중 = 20일 상대수익 상위 30%. 3분위는 그날 그 그룹 안에서. 수익 = t+1 시가 → t+1+h 시가 상대 로그수익(%). "
           "차이 = 상위 3분위 − 하위 3분위, 날짜 평균 · Newey-West t. 통제 = 같은 상승 크기 칸 × 5일 수익 3분위 안의 차이.", "",
           f"행 {len(A):,} (상승 중 {(A['grp'] == '상승 중').sum():,})", ""]
    up = A[A["grp"] == "상승 중"]
    rep += ["## 0. 상승 중 종목 안에서 거래량 변수와 상승 크기의 상관 (순위상관, 날짜 평균)"]
    for v, lab in [("v560", "거래량 증가 5/60"), ("updn", "상승일 거래량 우위")]:
        c = up.groupby("date").apply(lambda g: g[v].rank().corr(g["r20"].rank()), include_groups=False).mean()
        rep.append(f"- {lab} ↔ 20일 수익: {c:+.2f}")
    rep.append("")

    for grp in ["상승 중", "그 외"]:
        g = A[A["grp"] == grp]
        rep += [f"## {'1' if grp == '상승 중' else '3'}. {grp} — 3분위별 상대수익 평균(%, 날짜 평균)",
                "| 변수 | 3분위 | " + " | ".join(f"{h}일" for h in HS) + " |", "|---|---|" + "---:|" * len(HS)]
        for q, lab in VARS:
            for k, nm in [(0, "하위 (거래량 덜 따라옴)"), (1, "중간"), (2, "상위 (거래량 따라옴)")]:
                if q == "both" and k == 1:
                    continue
                vals = [g[g[q] == k].groupby("date")[f"rel{h}"].mean().mean() for h in HS]
                rep.append(f"| {lab} | {nm} | " + " | ".join(f"{v:+.2f}" for v in vals) + " |")
        rep += ["", f"### {grp} — 상위 − 하위 차이 (%) · t", "| 변수 | 통제 | " + " | ".join(f"{h}일" for h in HS) + " | " + " | ".join(f"{h}일 t" for h in HS) + " |",
                "|---|---|" + "---:|" * (2 * len(HS))]
        for q, lab in VARS:
            for ctrl in [False, True]:
                ds = [diff_series(g, q, h, ctrl) for h in HS]
                rep.append(f"| {lab} | {'예' if ctrl else '아니오'} | " + " | ".join(f"{d.mean():+.2f}" for d in ds) + " | "
                           + " | ".join(f"{nw_t(d, h):+.1f}" for d, h in zip(ds, HS)) + " |")
        rep.append("")

    rep += ["## 2. 상승 중 — 상위 − 하위 10일 차이의 연도별 (%, 통제 없음)", "| 변수 | " + " | ".join(str(y) for y in sorted(up["year"].unique())) + " | 플러스 해 |",
            "|---|" + "---:|" * (up["year"].nunique() + 1)]
    for q, lab in VARS:
        d = diff_series(up, q, 10, False)
        yv = d.groupby(d.index.year).mean()
        rep.append(f"| {lab} | " + " | ".join(f"{v:+.2f}" for v in yv) + f" | {(yv > 0).sum()}/{len(yv)} |")
    rep += ["", "### 상승 중 — ⑦ 국면별 상위 − 하위 차이 (%, 통제 없음)", "| 변수 | 국면 | 5일 | 10일 | 20일 |", "|---|---|---:|---:|---:|"]
    for q, lab in VARS:
        for p in ["⑦ 보유", "⑦ 현금"]:
            gg = up[up["p7"] == p]
            rep.append(f"| {lab} | {p} | " + " | ".join(f"{diff_series(gg, q, h, False).mean():+.2f}" for h in [5, 10, 20]) + " |")
    rep.append("")
    (out / "s17_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
