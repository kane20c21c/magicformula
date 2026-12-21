# -*- coding: utf-8 -*-
"""
tests/test_mop_gauge_v3.py — 섹터 게이지 v3 전환 (2026-12-21 케인) 회귀 테스트
================================================================================
지키는 것:
  1) market_layer.load_inputs(k200_extra=...) — LLV 에 없는 날의 코스피200 잠정 행을 메모리에서 얹고,
     LLV 에 있는 날은 LLV 값을 쓴다. 인자를 안 주면 종전처럼 그날 행이 없을 때 InputGapError.
  2) gauge_breadth_track.step_state — 브레드스 한 걸음이 market_layer.judge 전체 계산과 같은 ⑦·⑤ 를 낸다.
  3) model.fit_predict(return_models=True) + predict_models — 저장한 모델로 다시 낸 점수가 원래 점수와 같다.
  4) features_v3.market_frame(breadth_carry=True) 의 채움 규칙 — 그날 값만, 직전 유효값으로.
LLV 운영 데이터·네트워크 없이 돈다 (임시 폴더).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_HERE = Path(__file__).resolve().parent
_MF = _HERE.parent
for p in (_MF, _MF / "mop_model" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import config as cfg  # noqa: E402
sys.path.insert(0, cfg.LLV_PATH)
from market_layer import judge  # noqa: E402
from market_layer.config import DEFAULT  # noqa: E402
from market_layer.inputs import InputGapError, load_inputs  # noqa: E402
from stolab_data import market_breadth as mb  # noqa: E402


def _days(n=400, start="2024-01-02"):
    return pd.bdate_range(start, periods=n)


def _fake_llv(tmp: Path, days, drop_last=True):
    """임시 LLV 루트 — KOSPI200·중형 TMI·와이드버스 브레드스. drop_last 면 마지막 날 KOSPI200·브레드스 없음 (15:10 상태)."""
    rng = np.random.default_rng(7)
    k = 300 * np.exp(np.cumsum(rng.normal(0, 0.012, len(days))))
    o = k * np.exp(rng.normal(0, 0.004, len(days)))
    t = 1000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
    tk = tmp / "data" / "ohlcv" / "tickers"; tk.mkdir(parents=True)
    kd = pd.DataFrame({"Date": days, "Open": o, "Close": k})
    (kd.iloc[:-1] if drop_last else kd).to_parquet(tk / "KOSPI200.parquet")
    pd.DataFrame({"Date": days[:-1], "Close": t[:-1]}).to_parquet(tk / "KRX_TMI_MID.parquet")
    adv = rng.integers(80, 300, len(days)); dec = 380 - adv
    bd = days[:-1] if drop_last else days
    rows = pd.DataFrame({"Date": bd, "Market": mb.WIDE_MARKET, "Source": mb.SOURCE_WIDE, "Phase": "close",
                         "Adv": adv[:len(bd)], "Uplm": pd.NA, "Flat": 0, "Dec": dec[:len(bd)], "Lslm": pd.NA,
                         "Total": 380, "IndexClose": np.nan, "IndexOpen": np.nan, "CollectedAt": "t"})
    bp = tmp / "data" / "market_breadth.parquet"
    mb.save_breadth(rows, bp)
    return kd, bp


def test_load_inputs_k200_extra(tmp_path):
    days = _days()
    kd, bp = _fake_llv(tmp_path, days)
    today = days[-1]
    with pytest.raises(InputGapError):                          # 종전 동작 그대로
        load_inputs(str(today.date()), root=tmp_path, breadth_path=bp)
    extra = pd.DataFrame({"Date": [today], "Open": [kd.Open.iloc[-1]], "Close": [kd.Close.iloc[-1]]})
    inp = load_inputs(str(today.date()), root=tmp_path, breadth_path=bp, k200_extra=extra)
    assert inp.k_close.index[-1] == today and inp.k_close.iloc[-1] == pytest.approx(kd.Close.iloc[-1])
    assert "잠정" in inp.source["k200"] and "그날 없음" in inp.source["breadth"]
    # LLV 에 이미 있는 날짜는 LLV 값 우선
    prev = days[-2]
    bogus = pd.DataFrame({"Date": [prev], "Open": [1.0], "Close": [1.0]})
    inp2 = load_inputs(str(prev.date()), root=tmp_path, breadth_path=bp, k200_extra=bogus)
    assert inp2.k_close.iloc[-1] == pytest.approx(kd.Close.iloc[-2]) and inp2.source["k200"] == "LLV KOSPI200"


def test_step_state_matches_judge(tmp_path):
    import gauge_breadth_track as GBT
    days = _days()
    _, bp = _fake_llv(tmp_path, days, drop_last=False)
    inp = load_inputs(str(days[-1].date()), root=tmp_path, breadth_path=bp)
    J = judge(inp.k_open, inp.k_close, inp.tmi, inp.ratio)
    checked = 0
    for i in range(260, len(J)):
        d, p = J.index[i], J.index[i - 1]
        st = GBT.step_state(J.at[d, "breadth_value"], bool(J.at[p, "breadth"]), bool(J.at[p, "mode"]),
                            bool(J.at[d, "gate_window"]), bool(J.at[d, "c2"]), DEFAULT.breadth_band)
        assert st["breadth"] == bool(J.at[d, "breadth"])
        assert st["p7"] == bool(J.at[d, "p7"]) and st["p5"] == bool(J.at[d, "p5"])
        checked += 1
    assert checked > 100
    # 값이 비면 상태 유지
    st = GBT.step_state(np.nan, True, False, True, True, 0.05)
    assert st == {"breadth": True, "mode": False, "p7": True, "p5": True}


@pytest.mark.parametrize("ens", [False, True])
def test_predict_models_reproduces(ens):
    pytest.importorskip("lightgbm")
    if ens:
        pytest.importorskip("catboost")
    from model import fit_predict, predict_models
    rng = np.random.default_rng(1)
    n_d, n_t = 120, 40
    d = pd.DataFrame({"Date": np.repeat(pd.bdate_range("2025-01-02", periods=n_d), n_t),
                      "Ticker": np.tile([f"{i:06d}" for i in range(n_t)], n_d)})
    cols = ["a", "b", "c"]
    for c in cols:
        d[c] = rng.normal(size=len(d))
    d["y_rel"] = (d.a + rng.normal(scale=2, size=len(d)) > 0).astype(float)
    last = d.Date.max()
    tr, sc = d[d.Date < last], d[d.Date == last].copy()
    s, meta, models = fit_predict(tr, sc, cols, "y_rel", ens, return_meta=True, return_models=True)
    assert np.allclose(predict_models(models, sc, cols).values, s.values)
    assert isinstance(fit_predict(tr, sc, cols, "y_rel", ens), pd.Series)        # 종전 반환 그대로
    assert len(fit_predict(tr, sc, cols, "y_rel", ens, return_meta=True)) == 2


def test_gauge_email_has_model_and_track():
    from gauge_notify import build_gauge_email
    doc = {"as_of": "2026-12-22", "price_time": "15:10", "universe_count": 250, "variant": "v3",
           "features": "BG1MDpc 99", "market_today": {"source": "KIS 코스피200 잠정"}, "sets": [],
           "breadth_track_prev": {"date": "2026-12-21", "bv_used": 0.01, "bv_actual": 0.02, "bv_diff": 0.01,
                                  "p7_flip": False, "p5_flip": False, "top10_same": 10, "max_set": "반도체",
                                  "max_wp_diff_pp": 0.3, "mean_abs_wp_diff_pp": 0.1}}
    _, html = build_gauge_email(doc)
    assert "모델 v3" in html and "m_breadth 대체 추적" in html and "반도체" in html and "16:20" not in html


def test_market_label_reflects_actual_source():
    """2026-12-21 미니 스모크(16:35) — LLV 에 그날 코스피200·잠정 브레드스가 이미 있는데 '전날 값' 으로 찍힌 버그."""
    import run_gauge as RG
    at_1510 = {"inputs_source": {"k200": "LLV KOSPI200 + 잠정 2026-12-22", "tmi": "그날 없음 — 200일선 상태 전날 유지(잠정)",
                                 "breadth": "와이드버스 그날 없음 — 브레드스 상태 전날 유지(잠정)"},
               "breadth_carried_from": "2026-12-21"}
    lab = RG._market_label(at_1510, 813.95)
    assert "KIS 코스피200 813.95 잠정" in lab and "m_breadth 전날(2026-12-21) 값" in lab
    at_1635 = {"inputs_source": {"k200": "LLV KOSPI200", "tmi": "그날 없음 — 200일선 상태 전날 유지(잠정)",
                                 "breadth": "와이드버스 잠정 (15:33 정규장 종가)"}, "breadth_carried_from": None}
    lab = RG._market_label(at_1635, 813.95)
    assert "LLV 그날 행" in lab and "와이드버스 잠정" in lab and "전날(" not in lab and "KIS" not in lab
