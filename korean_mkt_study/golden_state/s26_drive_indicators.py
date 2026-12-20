"""golden_state/s26_drive_indicators.py — 드라이브 연장 확률 × RSI14 · 볼린저 · OBV (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s26_drive_indicators.py

질문: 드라이브가 k일차(3·4·5)에서 하루 더 이어질 확률은 동전(상승 44~46% · 하락 48~50%)이었다.
      RSI 70/80(상승)·30/20(하락), 볼린저 밴드 밖, OBV 신고·신저 동반이 걸린 날은 그 확률이 달라지나?
재료: out/crash/drive_pit_{up,down}.parquet (drive_types.build_pit, 2016~, eligible) + data_2015 가격으로 Dk 종가 시점 지표.
      지표는 운영 magic_formula.indicators 와 같은 식(RSI = Wilder ewm 1/14, BB = 20일 ±2σ ddof=1). OBV = Σ sign(ΔC)·거래량.
연장 = 1 − ended (D+1 종가가 같은 방향). 차이의 t = 날짜 묶음(cluster) 표준오차. 낙폭 보정 = 같은 k·같은 낙폭 3분위 안 차이의 가중평균.
산출: out/s26/s26_report.md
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


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def indicators():
    px = K.load("prices", columns=["close", "volume"]).reset_index()
    C = px.pivot(index="date", columns="ticker", values="close").sort_index()
    V = px.pivot(index="date", columns="ticker", values="volume").reindex_like(C)
    d = C.diff(); a = 1 / 14
    ag = d.clip(lower=0).ewm(alpha=a, adjust=False).mean(); al = (-d.clip(upper=0)).ewm(alpha=a, adjust=False).mean()
    rsi = 100 - 100 / (1 + ag / al.replace(0, np.nan))
    ma = C.rolling(20).mean(); sd = C.rolling(20).std(ddof=1)
    z = (C - ma) / (2 * sd).replace(0, np.nan) * 2          # BB z (±2 = 밴드)
    obv = (np.sign(d).fillna(0) * V.fillna(0)).cumsum()
    out = {"rsi": rsi, "rsi_p": rsi.shift(1), "z": z, "z_p": z.shift(1),
           "c_hi": C >= C.rolling(20).max(), "c_lo": C <= C.rolling(20).min(),
           "o_hi": obv >= obv.rolling(20).max(), "o_lo": obv <= obv.rolling(20).min(), "close": C}
    S = pd.DataFrame({k: v.stack(future_stack=True) for k, v in out.items()})
    S.index.names = ["date", "ticker"]
    return S.reset_index()


def cl_diff(y, x, g):
    """y ~ 1 + x, x 계수와 날짜 묶음 t."""
    m = ~(np.isnan(y) | np.isnan(x))
    y, x, g = y[m], x[m], g[m]
    if x.sum() < 30 or (1 - x).sum() < 30:
        return np.nan, np.nan
    X = np.column_stack([np.ones(len(x)), x]); XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y; e = y - X @ b
    s = pd.DataFrame(X * e[:, None]).groupby(g).sum().to_numpy()
    V = XtX @ (s.T @ s) @ XtX
    return b[1], b[1] / np.sqrt(V[1, 1])


def conds(d, up):
    if up:
        return {
            "RSI ≥ 70": d.rsi >= 70, "RSI ≥ 80": d.rsi >= 80, "RSI 70 첫 돌파 (그날)": (d.rsi >= 70) & (d.rsi_p < 70),
            "BB 상단 위 (z ≥ 2)": d.z >= 2, "BB z ≥ 2.5": d.z >= 2.5, "BB 상단 첫 돌파 (그날)": (d.z >= 2) & (d.z_p < 2),
            "가격 20일 신고 + OBV 신고 (동반)": d.c_hi & d.o_hi, "가격 20일 신고 · OBV 미경신 (다이버전스)": d.c_hi & ~d.o_hi,
        }
    return {
        "RSI ≤ 30": d.rsi <= 30, "RSI ≤ 20": d.rsi <= 20, "RSI 30 첫 이탈 (그날)": (d.rsi <= 30) & (d.rsi_p > 30),
        "BB 하단 아래 (z ≤ −2)": d.z <= -2, "BB z ≤ −2.5": d.z <= -2.5, "BB 하단 첫 이탈 (그날)": (d.z <= -2) & (d.z_p > -2),
        "가격 20일 신저 + OBV 신저 (동반)": d.c_lo & d.o_lo, "가격 20일 신저 · OBV 미경신 (다이버전스)": d.c_lo & ~d.o_lo,
    }


def table(d, up, rep, title):
    d = d.copy(); d["cont"] = (~d["ended"].astype(bool)).astype(float)
    d["dq"] = d.groupby("k")["drop"].transform(lambda s: pd.qcut(s.abs().rank(method="first"), 3, labels=False))
    g = d["date"].to_numpy()
    rep += [f"### {title}", f"기준 연장 확률: k3 {d[d.k == 3].cont.mean() * 100:.1f}% · k4 {d[d.k == 4].cont.mean() * 100:.1f}% · "
            f"k5 {d[d.k == 5].cont.mean() * 100:.1f}% · 전체 {d.cont.mean() * 100:.1f}% ({len(d):,}건)", "",
            "| 조건 | 건수 | 비중 | 연장 k3 | 연장 k4 | 연장 k5 | 연장 전체 | 차이 (t) | 낙폭 보정 차이 (t) | 다음날 수익 | 10일 수익 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for nm, c in conds(d, up).items():
        x = c.fillna(False).to_numpy().astype(float)
        dd, t = cl_diff(d["cont"].to_numpy(), x, g)
        adj, w = [], []
        for (_, _), gg in d.assign(_x=x).groupby(["k", "dq"]):
            if gg._x.sum() >= 20 and (1 - gg._x).sum() >= 20:
                adj.append(gg.loc[gg._x == 1, "cont"].mean() - gg.loc[gg._x == 0, "cont"].mean()); w.append(gg._x.sum())
        # 낙폭 보정 t: 칸 더미를 넣은 회귀
        D = pd.get_dummies(d["k"].astype(str) + "_" + d["dq"].astype(str)).to_numpy(float)
        X = np.column_stack([x, D]); y = d["cont"].to_numpy()
        XtX = np.linalg.pinv(X.T @ X); b = XtX @ X.T @ y; e = y - X @ b
        s = pd.DataFrame(X * e[:, None]).groupby(g).sum().to_numpy(); ta = b[0] / np.sqrt((XtX @ (s.T @ s) @ XtX)[0, 0])
        sel = d[x == 1]
        ks = [sel[sel.k == k].cont.mean() * 100 for k in (3, 4, 5)]
        rep.append(f"| {nm} | {len(sel):,} | {len(sel) / len(d) * 100:.1f}% | " + " | ".join(f"{v:.1f}%" for v in ks)
                   + f" | {sel.cont.mean() * 100:.1f}% | {dd * 100:+.1f}%p ({t:+.1f}) | {np.average(adj, weights=w) * 100:+.1f}%p ({ta:+.1f})"
                   + f" | {sel.next_r1.mean() * 100:+.2f}% | {sel.r10.mean() * 100:+.2f}% |")
    rep += ["", f"참고: 조건 없는 전체 다음날 수익 {d.next_r1.mean() * 100:+.2f}% · 10일 수익 {d.r10.mean() * 100:+.2f}% (원수익, 시장 대비 아님)", ""]
    return rep


def main():
    out = OUT / "s26"; out.mkdir(parents=True, exist_ok=True)
    S = indicators(); log("지표", len(S))
    mem = pd.read_parquet(OUT / "s0_members.parquet")
    if isinstance(mem.index, pd.DatetimeIndex):
        mem = mem.stack(future_stack=True); mem = mem[mem.astype(bool)].reset_index().iloc[:, :2]
    mem.columns = ["date", "ticker"]; mem["univ"] = True
    rep = ["# 드라이브 연장 확률 × RSI14 · 볼린저 · OBV (s26)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "드라이브 = 종가 등락 부호가 3일 이상 같은 구간 (drive_types). k일차 종가에 서서 '다음 날도 같은 방향인가'(연장) 를 본다.",
           "지표는 Dk 종가까지의 값. 차이 = 조건이 걸린 날 − 안 걸린 날 (같은 방향 드라이브 안). 낙폭 보정 = 같은 k · 드라이브 누적 낙폭 3분위 칸 안 비교.",
           "다음날·10일 수익 = 드라이브 표의 next_r1 · r10 (Dk 종가 기준 원수익). t = 날짜 묶음 표준오차.", ""]
    for name, up in [("up", True), ("down", False)]:
        d = pd.read_parquet(KMS / "out" / "crash" / f"drive_pit_{name}.parquet")
        d = d[d.eligible.fillna(False) & d.k.isin([3, 4, 5])]
        d["ticker"] = d.ticker.astype(str); d["date"] = pd.to_datetime(d.date)
        d = d.merge(S, on=["date", "ticker"], how="left", suffixes=("", "_s"))
        okc = (d.close_s / d.close - 1).abs() < 1e-3
        log(name, len(d), "가격 일치", round(okc.mean() * 100, 2))
        rep += [f"## {'상승' if up else '하락'} 드라이브", f"Dk 종가 대조 (드라이브 표 vs data_2015): 일치 {okc.mean() * 100:.2f}% · 지표 결측 {d.rsi.isna().mean() * 100:.2f}%", ""]
        rep = table(d, up, rep, "시장 전 종목 (eligible)")
        du = d.merge(mem, on=["date", "ticker"], how="inner")
        rep = table(du, up, rep, "PIT 유니버스만")
    (out / "s26_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
