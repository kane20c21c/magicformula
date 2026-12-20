# -*- coding: utf-8 -*-
"""신규 매수 보류 표식 계산 — 넓은 표(날짜 × 종목) 입력, 연구(s28·s33) 정의 그대로.

compute_events(C, H, V, U)  → {code: 날짜×종목 bool (사건이 난 날)}
summarize(events, asof, ...) → {ticker: {grade, flags:[{code, name, grade, event_date, d, left}], values}}

C = 종가 · H = 고가 · V = 거래량 (0·결측 = 정지) · U = 그날 유니버스 소속 (순위 기준집합).
순위형 표식(VOLRISE·QUIET)의 경계값은 유니버스 안에서 정하고, 유니버스 밖 종목에도 같은 경계를 적용한다.
연구는 로그 초과수익(종목 − 유니버스 평균)의 20일 합으로 순위를 매겼다 — 같은 날 공통 평균은 순위를 바꾸지 않아 20일 로그수익 순위와 같다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEFAULT, FLAGS, GRADE_ORDER, BuyHoldConfig


def _first(X: pd.DataFrame) -> pd.DataFrame:
    X = X.fillna(False).astype(bool)
    return X & ~X.shift(1, fill_value=False)


def _rsi(C: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = C.diff(); a = 1.0 / n
    up = d.clip(lower=0).ewm(alpha=a, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=a, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def compute_events(C: pd.DataFrame, H: pd.DataFrame, V: pd.DataFrame, U: pd.DataFrame,
                   cfg: BuyHoldConfig = DEFAULT) -> dict[str, pd.DataFrame]:
    halt = ~(V > 0)
    Cc = C.where(~halt).ffill().where(C.notna())
    ma = {n: Cc.rolling(n, min_periods=n).mean() for n in (5, 20, 60)}
    sd = Cc.rolling(20, min_periods=20).std(ddof=1)
    ev: dict[str, pd.DataFrame] = {}
    r5 = Cc / Cc.shift(5) - 1
    ev["S30"] = r5 >= cfg.surge_strong
    ev["S10"] = (r5 >= cfg.surge) & ~ev["S30"]
    r20 = np.log(Cc / Cc.shift(20))
    Uf = U.reindex_like(C).fillna(False).astype(bool)
    cut = r20.where(Uf).quantile(cfg.rising_q, axis=1)
    rising = r20.ge(cut, axis=0)
    Vh = V.where(~halt)
    v560 = np.log(Vh.rolling(5, min_periods=4).mean() / Vh.rolling(60, min_periods=45).mean())
    base = v560.where(rising & Uf)
    hi, lo = base.quantile(cfg.vol_hi, axis=1), base.quantile(cfg.vol_lo, axis=1)
    ev["VOLRISE"] = rising & v560.ge(hi, axis=0)
    ev["QUIET"] = rising & v560.le(lo, axis=0)
    ev["BBUP"] = Cc > ma[20] + cfg.bb_k * sd
    ev["BBLOW"] = Cc < ma[20] - cfg.bb_k * sd
    dd = Cc / H.where(~halt).rolling(20, min_periods=15).max() - 1
    ev["DD15"] = _first(dd <= cfg.dd)
    ev["RSI70"] = _first(_rsi(Cc) >= cfg.rsi)
    ev["DC2060"] = _first(ma[20] < ma[60])
    ev["INV"] = _first((ma[5] < ma[20]) & (ma[20] < ma[60]))
    lo252 = Cc.shift(1).rolling(252, min_periods=200).min()
    ev["LOW52"] = _first(Cc < lo252)
    out = {k: v.fillna(False).astype(bool) for k, v in ev.items()}
    out["_values"] = {"r5": r5, "r20": r20, "v560": v560, "dd20": dd, "rsi": _rsi(Cc),
                      "bbz": (Cc - ma[20]) / sd}
    return out


def on_frames(events: dict, cfg: BuyHoldConfig = DEFAULT) -> dict[str, pd.DataFrame]:
    """사건 뒤 window 거래일 동안 켜진 상태 (D+0 ~ D+window−1)."""
    return {k: (v.astype(float).rolling(cfg.window, min_periods=1).max() > 0)
            for k, v in events.items() if not k.startswith("_")}


def summarize(events: dict, asof, cfg: BuyHoldConfig = DEFAULT) -> dict[str, dict]:
    """asof 날짜(인덱스에 있어야 함) 기준 종목별 표식. 표식 없는 종목은 넣지 않는다."""
    codes = [k for k in FLAGS if k in events]
    idx = events[codes[0]].index
    pos = idx.get_loc(pd.Timestamp(asof))
    lo = max(0, pos - cfg.window + 1)
    win = idx[lo:pos + 1]
    vals = {k: v.iloc[pos] for k, v in events["_values"].items()}
    out: dict[str, dict] = {}
    for code in codes:
        E = events[code].iloc[lo:pos + 1]
        hit = E.any(axis=0)
        for tk in hit[hit].index:
            col = E[tk].to_numpy()
            j = int(np.flatnonzero(col)[-1])               # 창 안 마지막 사건
            d = len(win) - 1 - j
            name, grade, _defn, _why = FLAGS[code]
            item = out.setdefault(str(tk), {"flags": []})
            item["flags"].append({"code": code, "name": name, "grade": grade,
                                  "event_date": win[j].strftime("%Y-%m-%d"), "d": d, "left": cfg.window - 1 - d})
    for tk, item in out.items():
        item["flags"].sort(key=lambda f: (-GRADE_ORDER[f["grade"]], f["d"]))
        item["grade"] = item["flags"][0]["grade"]
        item["values"] = {k: (None if pd.isna(v.get(tk, np.nan)) else round(float(v.get(tk)), 4)) for k, v in vals.items()}
    return out
