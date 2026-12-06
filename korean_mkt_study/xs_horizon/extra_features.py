# -*- coding: utf-8 -*-
"""xs_horizon/extra_features.py — A 단계 새 피쳐 후보 (케인 2026-12-06 "피쳐 구성부터 다시").

LLV indicator_calculator 와 같은 정의를 연구 데이터(wide: 날짜 × 종목)로 계산한다. 운영 재현 = LLV 컬럼.
  yz20 · yz60      Yang–Zhang σ (LLV YZ_20·YZ_60, min_periods = n)
  yzr              YZ_10 / YZ_120 (스윙 R²·YZR 필터와 같은 축)
  yz20_p252        YZ_20 의 자기 과거 252일 백분위 (LLV YZ_20_Pctl252)
  weis_dir/days/chg/eqd/er   HillStorm compute_weis_wave (ATR×1.5) · eqd = Weis_Vol/Vol_MA20 · er = chg×100/eqd
  ev20 · ev60 · ev120        종가 / EVWMA_n − 1 (LLV EVWMA 재귀식, 유동물량 = n일 거래량 합)
  avwap_gap · avwap_age      최근 252일 안 상대거래량 ≥ 2 인 가장 최근 날부터의 VWAP 이격·경과일 (거래대금 = 종가×거래량 근사)
  pos52 · ma120 · ma5_20     52주(종가) 위치 · 120일선 이격 · MA5/MA20 − 1
  macd_h · rsi14 · stoch_k · stoch_d · bbpb · obv_dir20 · atr14
  smart_p · smart_streak     (외인+기관 5일 합)/(거래대금 5일 합) · 같은 부호 연속일(±)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HILL = Path(__file__).resolve().parents[3] / "HillStorm"
EXTRA = ["yz20", "yz60", "yzr", "yz20_p252", "weis_dir", "weis_days", "weis_chg", "weis_eqd", "weis_er",
         "ev20", "ev60", "ev120", "avwap_gap", "avwap_age", "pos52", "ma120", "ma5_20", "macd_h", "rsi14",
         "stoch_k", "stoch_d", "bbpb", "obv_dir20", "atr14", "smart_p", "smart_streak"]
EXTRA_NO_RANK = {"weis_dir", "obv_dir20"}


def yz(O, H, L, C, n):
    o = np.log(O / C.shift(1)); c = np.log(C / O); u = np.log(H / O); d = np.log(L / O)
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    vo = o.rolling(n, min_periods=n).var(); vc = c.rolling(n, min_periods=n).var()
    vrs = (u * (u - c) + d * (d - c)).rolling(n, min_periods=n).mean()
    return np.sqrt(vo + k * vc + (1 - k) * vrs)


def evwma(C, V, n):
    Cv, Vv = C.to_numpy(float), V.fillna(0).to_numpy(float)
    W = V.rolling(n, min_periods=n).sum().to_numpy(float)
    out = np.full(Cv.shape, np.nan); prev = np.full(Cv.shape[1], np.nan)
    for t in range(Cv.shape[0]):
        ok = np.isfinite(W[t]) & (W[t] > 0) & np.isfinite(Cv[t])
        start = ok & ~np.isfinite(prev)
        prev = np.where(start, Cv[t], prev)
        v = np.minimum(Vv[t], np.where(ok, W[t], 0))
        nxt = prev * (W[t] - v) / np.where(ok, W[t], 1) + Cv[t] * v / np.where(ok, W[t], 1)
        prev = np.where(ok, nxt, prev)
        out[t] = np.where(ok, prev, np.nan)
    return pd.DataFrame(out, index=C.index, columns=C.columns)


def avwap(C, V, lookback=252, thr=2.0):
    vma = V.rolling(20, min_periods=20).mean(); rv = (V / vma).to_numpy(float)
    Cv, Vv = C.to_numpy(float), V.fillna(0).to_numpy(float)
    T, N = Cv.shape
    age = np.full(N, np.nan); ca = np.zeros(N); cv = np.zeros(N)
    gap = np.full((T, N), np.nan); ag = np.full((T, N), np.nan)
    for t in range(T):
        hit = np.nan_to_num(rv[t]) >= thr
        amt = np.nan_to_num(Cv[t] * Vv[t])
        ca = np.where(hit, amt, ca + amt); cv = np.where(hit, Vv[t], cv + Vv[t])
        age = np.where(hit, 0.0, age + 1)
        live = np.isfinite(age) & (age <= lookback) & (cv > 0) & np.isfinite(Cv[t])
        vw = np.where(live, ca / np.where(cv > 0, cv, 1), np.nan)
        gap[t] = Cv[t] / vw - 1; ag[t] = np.where(live, age, np.nan)
    return (pd.DataFrame(gap, index=C.index, columns=C.columns), pd.DataFrame(ag, index=C.index, columns=C.columns))


def weis(O, H, L, C, V):
    sys.path.insert(0, str(HILL))
    from weis_wave import compute_weis_wave
    cols = {k: {} for k in ("dir", "days", "chg", "vol")}
    for t in C.columns:
        df = pd.DataFrame({"Open": O[t], "High": H[t], "Low": L[t], "Close": C[t], "Volume": V[t]}).dropna(subset=["Close"])
        df = df[df["High"].notna() & df["Low"].notna()]
        if len(df) < 30:
            continue
        w = compute_weis_wave(df)
        cols["dir"][t], cols["days"][t] = w["Weis_Dir"], w["Weis_Days"]
        cols["chg"][t], cols["vol"][t] = w["Weis_Chg"], w["Weis_Vol"]
    return {k: pd.DataFrame(v).reindex(index=C.index, columns=C.columns) for k, v in cols.items()}


def rsi(C, n=14):
    d = C.diff(); up = d.clip(lower=0); dn = (-d).clip(lower=0)
    au = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean(); ad = dn.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + au / ad.replace(0, np.nan))


def streak(x):
    s = np.sign(x.to_numpy(float)); out = np.full(s.shape, np.nan); cur = np.zeros(s.shape[1])
    for t in range(s.shape[0]):
        st = s[t]; ok = np.isfinite(st) & (st != 0)
        same = ok & (np.sign(cur) == st)
        cur = np.where(same, cur + st, np.where(ok, st, 0.0))
        out[t] = np.where(np.isfinite(st), cur, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def compute(O, H, L, C, V, VAL, FL, log=print):
    """O 는 정지일 NaN 처리된 시가. 반환 = {이름: wide DataFrame}."""
    f = {}
    log("  YZ"); y10, y20, y60, y120 = (yz(O, H, L, C, n) for n in (10, 20, 60, 120))
    f["yz20"], f["yz60"], f["yzr"] = y20, y60, y10 / y120
    f["yz20_p252"] = y20.rolling(252, min_periods=120).rank(pct=True)
    log("  Weis"); w = weis(O, H, L, C, V)
    vma20 = V.rolling(20, min_periods=20).mean()
    f["weis_dir"], f["weis_days"], f["weis_chg"] = w["dir"], w["days"], w["chg"]
    f["weis_eqd"] = w["vol"] / vma20
    f["weis_er"] = (w["chg"] * 100 / f["weis_eqd"]).where(f["weis_eqd"] > 0)
    log("  EVWMA·AVWAP")
    for n in (20, 60, 120):
        f[f"ev{n}"] = C / evwma(C, V, n) - 1
    f["avwap_gap"], f["avwap_age"] = avwap(C, V)
    log("  추세·오실레이터")
    hi, lo = C.rolling(252, min_periods=120).max(), C.rolling(252, min_periods=120).min()
    f["pos52"] = ((C - lo) / (hi - lo)).where(hi > lo)
    f["ma120"] = C / C.rolling(120, min_periods=120).mean() - 1
    f["ma5_20"] = C.rolling(5, min_periods=5).mean() / C.rolling(20, min_periods=20).mean() - 1
    e12, e26 = C.ewm(span=12, adjust=False, min_periods=12).mean(), C.ewm(span=26, adjust=False, min_periods=26).mean()
    m = e12 - e26; f["macd_h"] = (m - m.ewm(span=9, adjust=False, min_periods=9).mean()) / C
    f["rsi14"] = rsi(C)
    l14, h14 = L.rolling(14, min_periods=14).min(), H.rolling(14, min_periods=14).max()
    f["stoch_k"] = ((C - l14) / (h14 - l14)).where(h14 > l14); f["stoch_d"] = f["stoch_k"].rolling(3, min_periods=3).mean()
    ma20, sd20 = C.rolling(20, min_periods=20).mean(), C.rolling(20, min_periods=20).std()
    f["bbpb"] = ((C - (ma20 - 2 * sd20)) / (4 * sd20)).where(sd20 > 0)
    f["obv_dir20"] = np.sign((np.sign(C.diff()) * V).rolling(20, min_periods=20).sum())
    cp = C.shift(1)
    tr = np.fmax(np.fmax(H - L, (H - cp).abs()), (L - cp).abs())
    f["atr14"] = tr.rolling(14, min_periods=14).mean() / C
    log("  수급 연속")
    sm = (FL["f"] + FL["i"]).rolling(5, min_periods=5).sum()
    f["smart_p"] = (sm / VAL.rolling(5, min_periods=5).sum()).clip(-1, 1)
    f["smart_streak"] = streak(f["smart_p"])
    return f
