"""golden_state/s25_inst_detail.py — 기관 세부 주체별 수급 + 개인 1일 매수 우위 점검 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s25_inst_detail.py

재료 = data_2015/investor_gross. 측정·통제는 s24 와 같다 (A = 5일×14일 수익 칸, B = A + YZ 수준 칸, t+1 시가 진입).
(1) 주체별 참여 비중 분포 · 거래가 0 인 날 비율
(2) 주체별 5일 순매수/거래대금 · 매수 우위 · 참여 비중 5분위 상위 − 하위 (+ 1일 순매수/거래대금)
(3) 주체별 매수 우위 효과를 그 주체 참여 비중 3분위로 나눠 보기
(4) 날마다 회귀: 7 주체 5일 순매수/거래대금 동시 투입 (+ 최근 5·14일 수익·YZ 수준)
(5) 1일 매수 우위(개인·외국인·기관)가 1일 수익을 통제해도 남는지 — 회귀에 최근 1일 수익 정규점수 추가 전후 비교
산출: out/s25/s25_report.md
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from s24_flow_share import HERE, KMS, INST, K, OUT, base, diff, fmt, log, nw_t, qd, stack, yz_k, zs  # noqa: F401

sys.path.insert(0, str(KMS))
GROUPS = {c: [c] for c in INST}
GROUPS["기관 합계"] = INST
GROUPS["기관 (금융투자 제외)"] = [c for c in INST if c != "금융투자"]
OTHERS = {"외국인": ["외국인", "기타외국인"], "개인": ["개인"]}


def build():
    out = OUT / "s25"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, H, L, halt, bad, r = B["M"], B["O"], B["H"], B["L"], B["halt"], B["bad"], B["r"]
    idx, cols = M.index, M.columns
    g = pd.read_parquet(KMS / "data_2015" / "investor_gross.parquet")
    piv = lambda c: g.pivot_table(index="date", columns="ticker", values=c).reindex(index=idx, columns=cols).fillna(0)  # noqa: E731
    T = g.pivot_table(index="date", columns="ticker", values="매수_전체").reindex(index=idx, columns=cols)
    RAW = {}
    for nm, parts in {**GROUPS, **OTHERS}.items():
        RAW[nm] = (sum(piv(f"매수_{c}") for c in parts), sum(piv(f"매도_{c}") for c in parts))
    log("총액 피벗")
    gap, intra = B["gap"], B["intra"]
    lu = np.log(H / O).where(~halt); ld = np.log(L / O).where(~halt); rs = lu * (lu - intra) + ld * (ld - intra); k = yz_k(60)
    yz = np.sqrt((gap.rolling(60, min_periods=60).var(ddof=1) + k * intra.rolling(60, min_periods=60).var(ddof=1)
                  + (1 - k) * rs.rolling(60, min_periods=60).mean()).clip(lower=0))
    rr = r.fillna(0)
    rk1 = rr.where(M).rank(axis=1, pct=True)
    rk5 = rr.rolling(5).sum().where(M).rank(axis=1, pct=True); rk14 = rr.rolling(14).sum().where(M).rank(axis=1, pct=True)
    rky = yz.where(M).rank(axis=1, pct=True)
    q = lambda R, n: np.minimum((R * n).fillna(-1).astype(int), n - 1)  # noqa: E731
    cA = q(rk5, 5) * 5 + q(rk14, 5); cB = (q(rk5, 3) * 3 + q(rk14, 3)) * 5 + q(rky, 5)
    lo = np.log(O.where((O > 0) & ~halt))
    ok = M & ~bad & T.notna() & (T > 0) & rky.notna()
    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for h in (5, 20):
        f = lo.shift(-(1 + h)) - lo.shift(-1)
        A[f"L{h}"] = stack(f.sub(f.where(M).mean(axis=1), axis=0)).reindex(A.index) * 100
    a20 = np.expm1(lo.shift(-21) - lo.shift(-1)); A["A20"] = stack(a20.sub(a20.where(M).mean(axis=1), axis=0)).reindex(A.index) * 100
    names = list(RAW)
    for kk in (1, 5):
        T_k = T.rolling(kk, min_periods=kk).sum()
        for i, nm in enumerate(names):
            b, s_ = (X.rolling(kk, min_periods=kk).sum() for X in RAW[nm])
            A[f"s{i}_{kk}"] = stack((b + s_) / (2 * T_k)).reindex(A.index)
            A[f"u{i}_{kk}"] = stack((b - s_) / (b + s_).where(lambda x: x > 0)).reindex(A.index)
            A[f"nt{i}_{kk}"] = stack((b - s_) / T_k).reindex(A.index)
    for kx, X in [("cA", cA), ("cB", cB), ("rk1", rk1), ("rk5", rk5), ("rk14", rk14), ("rky", rky)]:
        A[kx] = stack(X).reindex(A.index)
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])
    for y in ["L5", "L20", "A20"]:
        for c in ("cA", "cB"):
            A[f"x{c}{y}"] = A[y] - A.groupby(["date", c])[y].transform("mean")
    log("행", len(A))
    return A, names, out


def fm(A, xs, y, ctrl):
    cols = xs + ctrl; coefs = []
    for _, gg in A.groupby("date"):
        gg = gg.dropna(subset=cols + [y])
        if len(gg) < 50:
            continue
        X = np.column_stack([np.ones(len(gg))] + [gg[c].to_numpy() for c in cols])
        coefs.append(pd.Series(np.linalg.lstsq(X, gg[y].to_numpy(), rcond=None)[0][1:1 + len(xs)], index=xs))
    Cf = pd.DataFrame(coefs); h = int(y[1:])
    return {k: (Cf[k].mean(), nw_t(Cf[k], h)) for k in xs}


def analyze(A, names, out):
    rep = ["# 기관 세부 주체별 수급 + 개인 1일 매수 우위 점검 (s25)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "s = 참여 비중 (매수+매도)/(2×전체), u = 매수 우위 (매수−매도)/(매수+매도), nt = 순매수/거래대금. "
           "값 = 통제 초과 상대수익(%) · 괄호 t. A = 5일×14일 수익 칸, B = A + YZ 수준 칸. 로그 L5·L20, 산술 A20.", "",
           f"행 {len(A):,}", "", "## 1. 참여 비중 분포 (5일)", "| 주체 | 중앙 | 10% | 90% | 5일 거래 0 비율 |", "|---|---:|---:|---:|---:|"]
    for i, nm in enumerate(names):
        s = A[f"s{i}_5"]
        rep.append(f"| {nm} | {s.median() * 100:.2f}% | {s.quantile(.1) * 100:.2f}% | {s.quantile(.9) * 100:.2f}% | {(s == 0).mean() * 100:.1f}% |")
    rep += ["", "## 2. 주체별 5분위 상위 − 하위", "| 주체 | 형태 | B·L5 | B·L20 | B·A20 | A·L20 |", "|---|---|---:|---:|---:|---:|"]
    for i, nm in enumerate(names):
        for f_, fn in [("nt", "5일 순매수/거래대금"), ("u", "5일 매수 우위"), ("s", "5일 참여 비중"), ("nt1", "1일 순매수/거래대금")]:
            col = f"nt{i}_1" if f_ == "nt1" else f"{f_}{i}_5"
            A["_q"] = qd(A, col, 5)
            cells = [diff(A, "_q", f"x{c}{y}", 4, 0, int(y[1:])) for c, y in [("cB", "L5"), ("cB", "L20"), ("cB", "A20"), ("cA", "L20")]]
            rep.append(f"| {nm} | {fn} | " + " | ".join(fmt(c) for c in cells) + " |")
    rep.append(""); log("2")

    rep += ["## 3. 5일 매수 우위 상위 − 하위 — 그 주체 참여 비중 3분위별 (B·L20, 산술은 B·A20)",
            "| 주체 | 낮음 L20 | 중간 L20 | 높음 L20 | 낮음 A20 | 중간 A20 | 높음 A20 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for i, nm in enumerate(names):
        A["_u"] = qd(A, f"u{i}_5", 5); A["_s"] = qd(A, f"s{i}_5", 3)
        cl = []
        for y in ["xcBL20", "xcBA20"]:
            for sv in range(3):
                gg = A[A["_s"] == sv]; cl.append(fmt(diff(gg, "_u", y, 4, 0, 20)))
        rep.append(f"| {nm} | " + " | ".join(cl) + " |")
    rep.append(""); log("3")
    return rep


def analyze2(A, names, rep):
    inst_i = [names.index(c) for c in INST]
    for c in [f"nt{i}_5" for i in inst_i] + ["rk1", "rk5", "rk14", "rky"]:
        A["z_" + c] = zs(A, c)
    xs = [f"z_nt{i}_5" for i in inst_i]
    rep += ["## 4. 날마다 회귀 — 기관 7 주체 5일 순매수/거래대금 동시 투입 (계수 = 1σ 당 %, 괄호 t; 최근 5·14일 수익·YZ 수준 포함)",
            "| 주체 | L5 | L20 | A20 |", "|---|---:|---:|---:|"]
    R = {y: fm(A, xs, y, ["z_rk5", "z_rk14", "z_rky"]) for y in ["L5", "L20", "A20"]}
    for i, x in zip(inst_i, xs):
        rep.append(f"| {names[i]} | " + " | ".join(f"{R[y][x][0]:+.3f} ({R[y][x][1]:+.1f})" for y in ["L5", "L20", "A20"]) + " |")
    rep.append(""); log("4")

    rep += ["## 5. 1일 매수 우위 — 최근 1일 수익 통제 전후 (회귀 계수 = 1σ 당 %, 괄호 t)",
            "통제 공통 = 최근 5·14일 수익 · YZ 수준. '후' 는 최근 1일 수익 정규점수를 더한 것.", "",
            "| 주체 | 수익 | 통제 전 | 1일 수익 통제 후 |", "|---|---|---:|---:|"]
    for nm in ["개인", "외국인", "기관 합계"]:
        i = names.index(nm); A[f"z_u{i}_1"] = zs(A, f"u{i}_1")
        for y in ["L5", "L20", "A20"]:
            a = fm(A, [f"z_u{i}_1"], y, ["z_rk5", "z_rk14", "z_rky"])[f"z_u{i}_1"]
            b = fm(A, [f"z_u{i}_1"], y, ["z_rk1", "z_rk5", "z_rk14", "z_rky"])[f"z_u{i}_1"]
            rep.append(f"| {nm} | {y} | {a[0]:+.3f} ({a[1]:+.1f}) | {b[0]:+.3f} ({b[1]:+.1f}) |")
    pi, fi = names.index("개인"), names.index("외국인")
    rep += ["", f"참고: 1일 개인 매수 우위와 최근 1일 수익의 순위상관 (날짜 평균) "
            f"{A.groupby('date').apply(lambda d: d[f'u{pi}_1'].corr(d['rk1'], method='spearman')).mean():+.2f} · "
            f"외국인 {A.groupby('date').apply(lambda d: d[f'u{fi}_1'].corr(d['rk1'], method='spearman')).mean():+.2f}", ""]
    log("5")
    return rep


if __name__ == "__main__":
    A, names, out = build()
    rep = analyze(A, names, out)
    rep = analyze2(A, names, rep)
    (out / "s25_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
