# -*- coding: utf-8 -*-
"""통일장 시장 층 재료 — LLV 에서 읽는다 (LLV 가 데이터 정본, 여기는 읽기만).

  코스피 200 시가·종가 : LLV data/ohlcv/tickers/KOSPI200.parquet   (그날 행 = 19:00·20:30 kis_update, 다음 날 08:01 KRX 가 덮어씀)
  KRX 중형 TMI 종가    : LLV data/ohlcv/tickers/KRX_TMI_MID.parquet (08:01 daily_update — 다음 날 확정)
  브레드스 비율        : LLV data/market_breadth.parquet Source=WIDE — **와이드버스 개별 종목** (v1.1, 2026-12-10 케인)
                         확정(close, 패널 종가 · 08:01) 이력 + 판정일만 잠정(sig, 15:33 정규장 종가 · 19:00)
                         기간 = LLV 패널 기간(2023-01-02~). 전 종목 KIS·KRX 등락 수는 v1.1 부터 판정에 쓰지 않는다.

판정일(as_of) 값이 아직 없을 때 (19:10 잠정 판정의 정상 상태)
  브레드스 : 와이드버스 확정 없음 → 와이드버스 잠정(sig) → 그것도 없으면 결측 = 전날 상태 유지
  TMI      : 결측 = 그날 200일선 상태를 전날 그대로 둔다 (judge.ma_state 가 결측일을 '유지' 로 처리)
⚠ **판정일이 아닌 날의 결측은 사고다** — 200일선 창 안에 하루라도 빠지면 그 뒤 199일 동안 이평이 비어
  상태가 조용히 얼어붙는다. load_inputs 가 찾아 InputGapError 로 멈춘다 (배치 실패로 드러나게).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

LLV_ROOT = Path(__file__).resolve().parents[2] / "LongLiveVault"
# 브레드스 원천 (v1.1, 2026-12-10 케인 — 판정 재료가 와이드버스를 벗어나지 않게). 정의는 LLV market_breadth 머리말.
BREADTH_SOURCE = "WIDE"
BREADTH_CONFIRMED = "close"   # 패널 종가 전일 대비 (08:01 KRX 확정 패널)
BREADTH_PROVISIONAL = "sig"   # 판정일 종가 = 15:33 스냅샷 정규장 종가 (19:00 kis_update)
SRC_CONFIRMED = "와이드버스 확정"
GAP_LOOKBACK = 260            # 결측 검사 창 (거래일) — 200일선 + 여유


class InputGapError(RuntimeError):
    """판정일이 아닌 날에 재료가 빠졌다 — 판정을 멈춘다."""


@dataclass
class Inputs:
    as_of: pd.Timestamp
    k_open: pd.Series
    k_close: pd.Series
    tmi: pd.Series
    ratio: pd.Series
    source: dict = field(default_factory=dict)     # 판정일 재료의 출처·잠정 여부


def _llv(root: Optional[Path]) -> Path:
    root = Path(root) if root else LLV_ROOT
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _index(root: Path, name: str) -> pd.DataFrame:
    d = pd.read_parquet(root / "data" / "ohlcv" / "tickers" / f"{name}.parquet")
    d["Date"] = pd.to_datetime(d["Date"])
    return d.drop_duplicates("Date", keep="last").set_index("Date").sort_index()


def load_inputs(as_of=None, root: Optional[Path] = None, breadth_path: Optional[Path] = None,
                k200_extra: Optional[pd.DataFrame] = None) -> Inputs:
    """as_of(기본 = 코스피 200 마지막 날)까지의 재료를 읽는다. 판정일 값의 출처는 Inputs.source 에 남긴다.

    k200_extra: [Date, Open, Close] 잠정 행 — LLV 에 아직 없는 날(예: 15:10 섹터 게이지의 오늘)을 메모리에서만 얹는다.
      같은 날짜가 LLV 에 있으면 LLV 값을 쓴다. 기본 None = 종전 동작 (2026-12-21 케인 — 게이지 v3).
    """
    root = _llv(root)
    from stolab_data import market_breadth as mb

    K, T = _index(root, "KOSPI200"), _index(root, "KRX_TMI_MID")
    src: dict = {"k200": "LLV KOSPI200"}
    if k200_extra is not None and len(k200_extra):
        x = k200_extra.copy(); x["Date"] = pd.to_datetime(x["Date"])
        x = x.drop_duplicates("Date", keep="last").set_index("Date").sort_index()
        x = x.loc[~x.index.isin(K.index), ["Open", "Close"]]
        if len(x):
            K = pd.concat([K, x]).sort_index()
            src["k200"] = "LLV KOSPI200 + 잠정 " + ",".join(f"{d:%Y-%m-%d}" for d in x.index)
    day = pd.Timestamp(as_of) if as_of is not None else K.index.max()
    if day not in K.index:
        raise InputGapError(f"코스피 200 {day:%Y-%m-%d} 행 없음 — kis_update(19:00) 전이거나 휴장일")
    K, T = K.loc[:day], T.loc[:day]

    # 판정일이 아닌 날의 결측 검사 (200일선이 얼어붙는 사고 방지)
    past = K.index[K.index < day][-GAP_LOOKBACK:]
    bad_k = past[K.loc[past, ["Open", "Close"]].isna().any(axis=1).to_numpy()]
    miss_t = past.difference(T.dropna(subset=["Close"]).index)
    if len(bad_k) or len(miss_t):
        raise InputGapError(f"재료 결측 — 코스피 200 {[d.strftime('%Y-%m-%d') for d in bad_k[:5]]} · "
                            f"중형 TMI {[d.strftime('%Y-%m-%d') for d in miss_t[:5]]} (총 {len(bad_k)}·{len(miss_t)}일). "
                            f"LLV backfill_krx_tmi_mid.py --resume 또는 daily_update {{날짜}} 로 메울 것")
    src["tmi"] = "KRX 확정" if day in T.index and pd.notna(T.loc[day, "Close"]) else "그날 없음 — 200일선 상태 전날 유지(잠정)"

    # 브레드스 — 와이드버스 확정 이력 + 판정일만 와이드버스 잠정 (v1.1)
    bdf = mb.load_breadth(Path(breadth_path) if breadth_path else root / "data" / "market_breadth.parquet")
    conf = mb.ratio_series(bdf, BREADTH_SOURCE, BREADTH_CONFIRMED).loc[:day]
    ratio = conf[conf.index < day]
    if day in conf.index:
        ratio = conf; src["breadth"] = SRC_CONFIRMED
    else:
        sig = mb.ratio_series(bdf, BREADTH_SOURCE, BREADTH_PROVISIONAL)
        if day in sig.index:
            ratio = pd.concat([ratio, sig.loc[[day]]]); src["breadth"] = "와이드버스 잠정 (15:33 정규장 종가)"
        else:
            src["breadth"] = "와이드버스 그날 없음 — 브레드스 상태 전날 유지(잠정)"
    src["breadth_from"] = None if conf.empty else conf.index.min().strftime("%Y-%m-%d")
    recent = past[-250:]
    if not conf.empty:
        recent = recent[recent >= conf.index.min()]
    src["breadth_gaps_250d"] = [d.strftime("%Y-%m-%d") for d in recent.difference(conf.index)]
    src["provisional"] = not (src["tmi"] == "KRX 확정" and src["breadth"] == SRC_CONFIRMED)
    return Inputs(day, K["Open"].astype(float), K["Close"].astype(float), T["Close"].astype(float), ratio, src)
