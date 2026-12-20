"""golden_state/s24_flow_share.py — 수급 재정의: 참여 비중 · 매수 우위 · 외국인 순매수 절대 규모 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s24_flow_share.py

재료 = data_2015/investor_gross (주체별 매수·매도 금액, 원). 기관 = 7 합계, 외국인 = 외국인 + 기타외국인.
k일 합으로 (k = 1·5):
  참여 비중 s = (매수 + 매도) ÷ (2 × 전체 거래대금)      매수 우위 u = (매수 − 매도) ÷ (매수 + 매도)   (−1~+1)
  순매수/거래대금 = 2·s·u  ·  순매수/시총 = (매수 − 매도) ÷ 직전 월말 시총
(가) 기관: 매수 우위 5분위 × 참여 비중 3분위, 그리고 날마다 회귀 (u · s · u×s + 최근 5·14일 수익 + YZ 수준).
(나) 외국인 순매수 > 0 인 종목만: 규모 10분위 (원 금액은 시총 5분위 안에서 / 시총 대비 / 거래대금 대비) · 외국인 참여 비중 3분위 × 거래대금 대비 5분위.
결과 = t+1 시가 → t+1+h 시가 상대수익(%) 의 통제 초과: A = 5일×14일 수익 5분위 칸, B = 5일×14일 3분위 × YZ 수준 5분위 칸.
산출: out/s24/s24_report.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(KMS))
import kms_data as K  # noqa: E402
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s14_rsi import nw_t  # noqa: E402
from s6_theory_panel import yz_k  # noqa: E402

INST = ["금융투자", "보험", "투신", "사모", "은행", "기타금융", "연기금"]
HS = [5, 20]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stack(X):
    return X.stack(future_stack=True)


def zs(A, col):
    g = A.groupby("date")[col]
    return norm.ppf(((g.rank(method="average") - 0.5) / g.transform("count")).clip(1e-4, 1 - 1e-4))


def main():
    out = OUT / "s24"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, H, L, halt, bad, r = B["M"], B["O"], B["H"], B["L"], B["halt"], B["bad"], B["r"]
    idx, cols = M.index, M.columns
    g = pd.read_parquet(KMS / "data_2015" / "investor_gross.parquet")
    piv = lambda c: g.pivot_table(index="date", columns="ticker", values=c).reindex(index=idx, columns=cols)  # noqa: E731
    RAW = {"I_b": sum(piv(f"매수_{c}") for c in INST), "I_s": sum(piv(f"매도_{c}") for c in INST),
           "F_b": piv("매수_외국인") + piv("매수_기타외국인"), "F_s": piv("매도_외국인") + piv("매도_기타외국인"),
           "P_b": piv("매수_개인"), "P_s": piv("매도_개인"), "T": piv("매수_전체")}
    log("총액 피벗")
    meta = K.load("meta").reset_index(); meta["date"] = pd.to_datetime(meta["date"])
    cap = meta.pivot_table(index="date", columns="ticker", values="mktcap"); cap.index = cap.index.to_period("M") + 1
    capd = cap.reindex(idx.to_period("M")).set_axis(idx).reindex(columns=cols).ffill(limit=70)
    gap, intra = B["gap"], B["intra"]
    lu = np.log(H / O).where(~halt); ld = np.log(L / O).where(~halt); rs = lu * (lu - intra) + ld * (ld - intra); k = yz_k(60)
    yz = np.sqrt((gap.rolling(60, min_periods=60).var(ddof=1) + k * intra.rolling(60, min_periods=60).var(ddof=1)
                  + (1 - k) * rs.rolling(60, min_periods=60).mean()).clip(lower=0))
    rr = r.fillna(0)
    rk5 = rr.rolling(5).sum().where(M).rank(axis=1, pct=True); rk14 = rr.rolling(14).sum().where(M).rank(axis=1, pct=True)
    rky = yz.where(M).rank(axis=1, pct=True)
    q = lambda R, n: np.minimum((R * n).fillna(-1).astype(int), n - 1)  # noqa: E731
    cA = q(rk5, 5) * 5 + q(rk14, 5); cB = (q(rk5, 3) * 3 + q(rk14, 3)) * 5 + q(rky, 5)
    lo = np.log(O.where((O > 0) & ~halt))
    ok = M & ~bad & RAW["T"].notna() & (RAW["T"] > 0) & rky.notna() & capd.notna()
    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for h in HS:
        f = lo.shift(-(1 + h)) - lo.shift(-1)
        A[f"L{h}"] = stack(f.sub(f.where(M).mean(axis=1), axis=0)).reindex(A.index) * 100
    a20 = np.expm1(lo.shift(-21) - lo.shift(-1)); A["A20"] = stack(a20.sub(a20.where(M).mean(axis=1), axis=0)).reindex(A.index) * 100
    for kk in (1, 5):
        S = {c: X.rolling(kk, min_periods=kk).sum() for c, X in RAW.items()}
        for who in "IFP":
            b, s_ = S[f"{who}_b"], S[f"{who}_s"]
            A[f"s{who}{kk}"] = stack((b + s_) / (2 * S["T"])).reindex(A.index)
            A[f"u{who}{kk}"] = stack((b - s_) / (b + s_).where(lambda x: x > 0)).reindex(A.index)
            A[f"nt{who}{kk}"] = stack((b - s_) / S["T"]).reindex(A.index)
            A[f"nc{who}{kk}"] = stack((b - s_) / capd).reindex(A.index)
            A[f"nw{who}{kk}"] = stack(b - s_).reindex(A.index)
    for kx, X in [("cA", cA), ("cB", cB), ("rk5", rk5), ("rk14", rk14), ("rky", rky), ("capq", q(capd.where(M).rank(axis=1, pct=True), 5))]:
        A[kx] = stack(X).reindex(A.index)
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])
    for y in ["L5", "L20", "A20"]:
        for c in ("cA", "cB"):
            A[f"x{c}{y}"] = A[y] - A.groupby(["date", c])[y].transform("mean")
    log("행", len(A))
    return A, out


def qd(A, col, n, by=("date",)):
    qq = A.groupby(list(by))[col].rank(pct=True)
    return np.minimum((qq * n).fillna(-1).astype(int), n - 1)


def diff(A, qcol, y, hi, lo_, lag):
    m = A.groupby(["date", qcol])[y].mean().unstack()
    if hi not in m or lo_ not in m:
        return np.nan, np.nan
    d = (m[hi] - m[lo_]).dropna(); return d.mean(), nw_t(d, lag)


def fmt(v):
    return f"{v[0]:+.2f} ({v[1]:+.1f})"


def analyze(A, out):
    rep = ["# 수급 재정의 — 참여 비중 · 매수 우위 · 외국인 순매수 절대 규모 (s24)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "s = 참여 비중 (매수+매도)/(2×전체), u = 매수 우위 (매수−매도)/(매수+매도), nt = 순매수/거래대금, nc = 순매수/시총. "
           "값 = 통제 초과 상대수익(%) · 괄호 t. A = 5일×14일 수익 칸, B = A + YZ 수준 칸. 로그 L5·L20, 산술 A20.", "",
           f"행 {len(A):,}", "", "## 0. 참여 비중 분포 (5일, 중앙값)"]
    for w, nm in zip("IFP", ["기관", "외국인", "개인"]):
        rep.append(f"- {nm}: 중앙 {A[f's{w}5'].median() * 100:.1f}% · 10~90% {A[f's{w}5'].quantile(.1) * 100:.1f}~{A[f's{w}5'].quantile(.9) * 100:.1f}%")
    rep += ["", "## 1. 신호 형태 비교 — 5분위 상위 − 하위", "| 주체 | 기간 | 형태 | A·L5 | A·L20 | B·L5 | B·L20 | B·A20 |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for w, nm in zip("IFP", ["기관", "외국인", "개인"]):
        for kk in (1, 5):
            for f_, fn in [("u", "매수 우위"), ("nt", "순매수/거래대금"), ("nc", "순매수/시총"), ("s", "참여 비중")]:
                A["_q"] = qd(A, f"{f_}{w}{kk}", 5)
                cells = [diff(A, "_q", f"x{c}{y}", 4, 0, int(y[1:])) for c, y in [("cA", "L5"), ("cA", "L20"), ("cB", "L5"), ("cB", "L20"), ("cB", "A20")]]
                rep.append(f"| {nm} | {kk}일 | {fn} | " + " | ".join(fmt(c) for c in cells) + " |")
    rep.append(""); log("1")

    rep += ["## 2. 기관 — 매수 우위 5분위 × 참여 비중 3분위 (같은 날 독립 정렬)", "### 매수 우위 상위 − 하위 (참여 비중 구간별)",
            "| 기간 | 기관 참여 비중 | 건수% | A·L5 | A·L20 | B·L5 | B·L20 |", "|---|---|---:|---:|---:|---:|---:|"]
    for kk in (1, 5):
        A["_u"] = qd(A, f"uI{kk}", 5); A["_s"] = qd(A, f"sI{kk}", 3)
        for sv, sn in [(0, "낮음"), (1, "중간"), (2, "높음")]:
            gg = A[A["_s"] == sv]
            cells = [diff(gg, "_u", f"x{c}{y}", 4, 0, int(y[1:])) for c, y in [("cA", "L5"), ("cA", "L20"), ("cB", "L5"), ("cB", "L20")]]
            rep.append(f"| {kk}일 | {sn} | {len(gg) / len(A) * 100:.0f} | " + " | ".join(fmt(c) for c in cells) + " |")
    A["_u"] = qd(A, "uI5", 5); A["_s"] = qd(A, "sI5", 3)
    rep += ["", "### 5일 — 칸별 B·L20 초과 평균 (%)", "| 참여 비중 \\ 매수 우위 | 1 (매도 우위) | 2 | 3 | 4 | 5 (매수 우위) |", "|---|---:|---:|---:|---:|---:|"]
    for sv, sn in [(0, "낮음"), (1, "중간"), (2, "높음")]:
        vals = [A[(A["_s"] == sv) & (A["_u"] == j)].groupby("date")["xcBL20"].mean().mean() for j in range(5)]
        rep.append(f"| {sn} | " + " | ".join(f"{v:+.2f}" for v in vals) + " |")
    rep.append(""); log("2")
    return rep


def analyze2(A, rep):
    # 2-b. 날마다 회귀 (기관)
    for c in ["uI5", "sI5", "rk5", "rk14", "rky", "ntI5"]:
        A["z_" + c] = zs(A, c)
    A["z_us"] = A["z_uI5"] * A["z_sI5"]
    rep += ["### 5일 — 날마다 횡단면 회귀 (계수 = 1σ 당 %, 괄호 t; 최근 5·14일 수익·YZ 수준 정규점수 포함)",
            "| 모델 | 수익 | 매수 우위 u | 참여 비중 s | u × s | 순매수/거래대금 |", "|---|---|---:|---:|---:|---:|"]
    for mn, xs in {"u + s + u×s": ["z_uI5", "z_sI5", "z_us"], "순매수/거래대금 만": ["z_ntI5"]}.items():
        for y in ["L5", "L20", "A20"]:
            cols = xs + ["z_rk5", "z_rk14", "z_rky"]; coefs = []
            for dt, gg in A.groupby("date"):
                gg = gg.dropna(subset=cols + [y])
                if len(gg) < 50:
                    continue
                X = np.column_stack([np.ones(len(gg))] + [gg[c].to_numpy() for c in cols])
                coefs.append(pd.Series(np.linalg.lstsq(X, gg[y].to_numpy(), rcond=None)[0][1:1 + len(xs)], index=xs))
            Cf = pd.DataFrame(coefs); h = int(y[1:])
            cell = lambda k: f"{Cf[k].mean():+.3f} ({nw_t(Cf[k], h):+.1f})" if k in Cf else ""  # noqa: E731
            rep.append(f"| {mn} | {y} | {cell('z_uI5')} | {cell('z_sI5')} | {cell('z_us')} | {cell('z_ntI5')} |")
    rep.append(""); log("2b")

    # 3. 외국인 순매수 절대 규모 (5일, 순매수 > 0 만)
    pos = A[A["ntF5"] > 0].copy(); neg = A[A["ntF5"] <= 0]
    ref = {c: neg.groupby("date")[c].mean().mean() for c in ["xcAL20", "xcBL20", "xcBL5"]}
    rep += ["## 3. 외국인 5일 순매수 > 0 종목 — 규모 10분위별 통제 초과 (%)",
            f"비교: 외국인 순매도·0 종목 평균 A·L20 {ref['xcAL20']:+.2f} · B·L20 {ref['xcBL20']:+.2f} · B·L5 {ref['xcBL5']:+.2f}  (순매수 종목 비중 {len(pos) / len(A) * 100:.0f}%)", "",
            "| 규모 잣대 | 결과 | " + " | ".join(f"D{i + 1}" for i in range(10)) + " | D10 − D1 |", "|---|---|" + "---:|" * 11]
    for col, nm, by in [("nwF5", "원 금액 (시총 5분위 안에서)", ("date", "capq")), ("ncF5", "시총 대비", ("date",)), ("ntF5", "거래대금 대비", ("date",))]:
        pos["_d"] = qd(pos, col, 10, by)
        for y in ["xcBL5", "xcBL20", "xcAL20"]:
            vals = [pos[pos["_d"] == j].groupby("date")[y].mean().mean() for j in range(10)]
            dd = diff(pos, "_d", y, 9, 0, int(y[4:]))
            rep.append(f"| {nm} | {y[1:3]}·{y[3:]} | " + " | ".join(f"{v:+.2f}" for v in vals) + f" | {fmt(dd)} |")
    rep.append(""); log("3")

    pos["_s"] = qd(pos, "sF5", 3); pos["_n"] = qd(pos, "ntF5", 5)
    rep += ["### 외국인 참여 비중 3분위 × 순매수/거래대금 5분위 (순매수 > 0 만, B·L20 초과 %)",
            "| 외국인 참여 비중 | 1 (작은 순매수) | 2 | 3 | 4 | 5 (큰 순매수) | 5 − 1 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for sv, sn in [(0, "낮음"), (1, "중간"), (2, "높음")]:
        gg = pos[pos["_s"] == sv]
        vals = [gg[gg["_n"] == j].groupby("date")["xcBL20"].mean().mean() for j in range(5)]
        rep.append(f"| {sn} | " + " | ".join(f"{v:+.2f}" for v in vals) + f" | {fmt(diff(gg, '_n', 'xcBL20', 4, 0, 20))} |")
    rep.append("")
    return rep


if __name__ == "__main__":
    A, out = main()
    rep = analyze(A, out)
    rep = analyze2(A, rep)
    (out / "s24_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
