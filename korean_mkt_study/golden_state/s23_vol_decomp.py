"""golden_state/s23_vol_decomp.py — YZ 수준·증가를 갭(밤사이)과 장중으로 쪼개 본다 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s23_vol_decomp.py

질문: (가) '저변동이 좋다' 는 갭 쪽인가 장중 쪽인가?  (나) '갭 변동 급증 뒤 약세' 는 고변동 효과의 다른 얼굴인가 별개인가?
변수 (s6 과 같은 성분 · LLV yz_k):
  수준  YZ60 = √(갭분산60 + 장중분산60) · 갭 수준 = √갭분산60 · 장중 수준 = √장중분산60 · 갭 비중 = 갭분산60 ÷ (갭+장중)
  변화  YZ 증가 = ln(YZ10/YZ60) · 갭 증감 = ½ln(갭분산10/60) · 장중 증감 = ½ln(장중분산10/60)
1. 날마다 종목 순위상관 평균 (변수끼리)
2. 단일 5분위 상위−하위 (통제 A = 5일×14일 수익 5분위 칸) — 로그 / 산술
3. 이중 정렬: YZ 수준 5분위 안에서 갭 증감 상위−하위 · 갭 비중 상위−하위
4. 날마다 횡단면 회귀 (Fama-MacBeth): 이후 수익 ~ 변수들 (그날 정규점수) + 최근 5·14일 수익 → 계수(1σ 당 %) 날짜 평균 · NW t
수익 = t+1 시가 → t+1+h 시가 상대 (로그·산술), h = 5·20. 산출: out/s23/s23_report.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s14_rsi import nw_t  # noqa: E402
from s6_theory_panel import yz_k  # noqa: E402

HS = [5, 20]
NM = {"yz": "YZ 수준", "gl": "갭 수준", "il": "장중 수준", "gs": "갭 비중", "dyz": "YZ 증가", "dg": "갭 증감", "di": "장중 증감"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stack(X):
    return X.stack(future_stack=True)


def main():
    out = OUT / "s23"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, H, L, halt, bad, r = B["M"], B["O"], B["H"], B["L"], B["halt"], B["bad"], B["r"]
    gap, intra = B["gap"], B["intra"]
    lu = np.log(H / O).where(~halt); ld = np.log(L / O).where(~halt)
    rs = lu * (lu - intra) + ld * (ld - intra)

    def comps(n):
        k = yz_k(n)
        return (gap.rolling(n, min_periods=n).var(ddof=1),
                (k * intra.rolling(n, min_periods=n).var(ddof=1) + (1 - k) * rs.rolling(n, min_periods=n).mean()).clip(lower=1e-12))
    vo10, vi10 = comps(10); vo60, vi60 = comps(60)
    V = {"yz": np.sqrt(vo60 + vi60), "gl": np.sqrt(vo60), "il": np.sqrt(vi60), "gs": vo60 / (vo60 + vi60),
         "dyz": 0.5 * np.log((vo10 + vi10) / (vo60 + vi60)), "dg": 0.5 * np.log(vo10 / vo60), "di": 0.5 * np.log(vi10 / vi60)}
    rr = r.fillna(0)
    rk5 = rr.rolling(5).sum().where(M).rank(axis=1, pct=True); rk14 = rr.rolling(14).sum().where(M).rank(axis=1, pct=True)
    cA = np.minimum((rk5 * 5).fillna(-1).astype(int), 4) * 5 + np.minimum((rk14 * 5).fillna(-1).astype(int), 4)
    lo = np.log(O.where((O > 0) & ~halt))
    ok = M & ~bad & V["yz"].notna() & V["dg"].notna() & np.isfinite(V["dg"]) & rk14.notna()
    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for h in HS:
        f = lo.shift(-(1 + h)) - lo.shift(-1)
        A[f"L{h}"] = stack(f.sub(f.where(M).mean(axis=1), axis=0)).reindex(A.index) * 100
        a = np.expm1(f); A[f"A{h}"] = stack(a.sub(a.where(M).mean(axis=1), axis=0)).reindex(A.index) * 100
    for k, X in V.items():
        A[k] = stack(X).reindex(A.index)
    A["cA"] = stack(cA).reindex(A.index); A["rk5"] = stack(rk5).reindex(A.index); A["rk14"] = stack(rk14).reindex(A.index)
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])
    A = A.replace([np.inf, -np.inf], np.nan).dropna(subset=list(V))
    for k in list(V) + ["rk5", "rk14"]:          # 그날 정규점수
        A["z_" + k] = norm.ppf(((A.groupby("date")[k].rank(method="average") - 0.5) / A.groupby("date")[k].transform("count")).clip(1e-4, 1 - 1e-4))
    log("행", len(A))
    rep = ["# YZ 수준·증가의 갭/장중 분해 (s23)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "수익 = t+1 시가 → t+1+h 시가 유니버스 대비 상대(%). 로그 / 산술(exp−1). 통제 A = 같은 날 5일×14일 수익 5분위 칸 대비. t = Newey-West(h).", "",
           f"행 {len(A):,}", ""]

    # 1. 상관
    ks = list(V)
    cm = np.zeros((len(ks), len(ks))); n = 0
    for _, g in A.groupby("date"):
        cm += g[ks].rank().corr().to_numpy(); n += 1
    cm /= n
    rep += ["## 1. 변수끼리 순위상관 (날짜 평균)", "| | " + " | ".join(NM[k] for k in ks) + " |", "|---|" + "---:|" * len(ks)]
    rep += [f"| {NM[a]} | " + " | ".join(f"{cm[i, j]:+.2f}" for j in range(len(ks))) + " |" for i, a in enumerate(ks)] + [""]
    log("상관")

    # 2. 단일 5분위
    def qcol(col, n=5, by=("date",)):
        q = A.groupby(list(by))[col].rank(pct=True); return np.minimum((q * n).fillna(-1).astype(int), n - 1)

    cell = {y: A.groupby(["date", "cA"])[y].mean().rename("cm") for y in [f"{x}{h}" for x in "LA" for h in HS]}
    for y in cell:
        A["x" + y] = A[y] - A.join(cell[y], on=["date", "cA"])["cm"]          # 통제 A 초과
    rep += ["## 2. 단일 5분위 — 상위 − 하위 (%) · 통제 A 초과 · 괄호 t", "| 변수 | 로그 5일 | 로그 20일 | 산술 5일 | 산술 20일 | 5분위별 로그 20일 (1→5) |", "|---|---:|---:|---:|---:|---|"]
    for k in ks:
        A["_q"] = qcol(k)
        cells_ = []
        for x in "LA":
            for h in HS:
                m = A.groupby(["date", "_q"])["x" + f"{x}{h}"].mean().unstack(); d = (m[4] - m[0]).dropna()
                cells_.append(f"{d.mean():+.2f} ({nw_t(d, h):+.1f})")
        prof = [A[A["_q"] == j].groupby("date")["xL20"].mean().mean() for j in range(5)]
        rep.append(f"| {NM[k]} | " + " | ".join(cells_) + " | " + " · ".join(f"{p:+.2f}" for p in prof) + " |")
    rep.append(""); log("단일")

    # 3. 이중 정렬
    A["yq"] = qcol("yz")
    for k in ["dg", "gs", "di"]:
        A["_q"] = qcol(k, by=("date", "yq"))
        rep += [f"## 3. YZ 수준 5분위 안에서 {NM[k]} 상위 − 하위 (통제 A 초과 %, 괄호 t)",
                "| YZ 수준 분위 | 로그 5일 | 로그 20일 | 산술 5일 | 산술 20일 |", "|---|---:|---:|---:|---:|"]
        for yq in range(5):
            g = A[A["yq"] == yq]; cells_ = []
            for x in "LA":
                for h in HS:
                    m = g.groupby(["date", "_q"])["x" + f"{x}{h}"].mean().unstack(); d = (m[4] - m[0]).dropna()
                    cells_.append(f"{d.mean():+.2f} ({nw_t(d, h):+.1f})")
            rep.append(f"| {yq + 1}{' (저변동)' if yq == 0 else (' (고변동)' if yq == 4 else '')} | " + " | ".join(cells_) + " |")
        rep.append("")
    log("이중")

    # 4. Fama-MacBeth
    MODELS = {"M1 YZ 수준만": ["yz"], "M2 갭·장중 수준": ["gl", "il"], "M3 YZ 수준 + 갭 비중": ["yz", "gs"],
              "M4 YZ 수준 + 갭·장중 증감": ["yz", "dg", "di"], "M5 전부(수준 + 비중 + 증감)": ["yz", "gs", "dg", "di"]}
    rep += ["## 4. 날마다 횡단면 회귀 — 계수 = 변수 1σ 당 이후 상대수익(%) · 괄호 t (모든 모델에 최근 5·14일 수익 정규점수 포함)",
            "| 모델 | 수익 | " + " | ".join(NM[k] for k in ks if k != "dyz") + " |", "|---|---|" + "---:|" * (len(ks) - 1)]
    for mn, xs in MODELS.items():
        cols = ["z_" + c for c in xs] + ["z_rk5", "z_rk14"]
        for y in ["L5", "L20", "A5", "A20"]:
            coefs = []
            for dt, g in A.groupby("date"):
                g = g.dropna(subset=cols + [y])
                if len(g) < 50:
                    continue
                X = np.column_stack([np.ones(len(g))] + [g[c].to_numpy() for c in cols])
                b = np.linalg.lstsq(X, g[y].to_numpy(), rcond=None)[0]
                coefs.append(pd.Series(b[1:1 + len(xs)], index=xs, name=dt))
            Cf = pd.DataFrame(coefs); h = int(y[1:])
            cells_ = [f"{Cf[k].mean():+.3f} ({nw_t(Cf[k], h):+.1f})" if k in xs else "" for k in ks if k != "dyz"]
            rep.append(f"| {mn} | {'로그' if y[0] == 'L' else '산술'} {h}일 | " + " | ".join(cells_) + " |")
        log(mn)
    rep.append("")
    (out / "s23_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
