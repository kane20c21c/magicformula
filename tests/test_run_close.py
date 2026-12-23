"""유데이 UD4 신호(run_close) — 오늘 행 재료: 스냅샷 reg(가격 J·거래량 UN) + 15:35 수급, 수급 부족이면 중단."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "mop_model" / "src"
sys.path.insert(0, str(SRC))
import run_close as RC  # noqa: E402

D = pd.Timestamp("2026-12-21")


def _hist():
    return pd.DataFrame([{"Date": pd.Timestamp("2026-12-18"), "Ticker": t, "Name": n} for t, n in [("000001", "가"), ("000002", "나")]])


def _snap(tmp_path):
    rows = []
    for t, px in [("000001", 100.0), ("000002", 50.0)]:
        for mk, p, v in [("J", px, 70), ("UN", px + 1, 90)]:
            rows.append({"Date": "2026-12-21", "Ticker": t, "Phase": "reg", "Market": mk, "Price": p,
                         "Open": px - 1, "High": px + 2, "Low": px - 3, "Volume": v, "Amount": v * px})
    p = tmp_path / "snap.parquet"; pd.DataFrame(rows).to_parquet(p); return str(p)


def _sup(tickers):
    return pd.DataFrame([{"Date": D, "Ticker": t, "Inst_Net": 1e8, "Foreign_Net": -2e8, "Retail_Net": 1e8} for t in tickers])


def test_today_rows_price_J_volume_UN_supply(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "get_close_supply", lambda d: _sup(["000001", "000002"]))
    rows, meta = RC.today_rows(_hist(), D, snapshot=_snap(tmp_path), wait_sec=0)
    r = rows.set_index("Ticker")
    assert r.loc["000001", "Close"] == 100.0 and r.loc["000001", "Volume"] == 90 and r.loc["000001", "Name"] == "가"
    assert r.loc["000002", "Foreign_Net"] == -2e8 and np.isnan(r.loc["000001", "MarketCap"])
    assert meta["supply_cover"] == 1.0 and list(rows.columns) == RC.PX_BASE


def test_today_rows_stops_without_supply(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "get_close_supply", lambda d: _sup(["000001"]))      # 50% < 80%
    with pytest.raises(SystemExit):
        RC.today_rows(_hist(), D, snapshot=_snap(tmp_path), wait_sec=0)


def test_today_rows_stops_without_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "get_close_supply", lambda d: _sup(["000001", "000002"]))
    with pytest.raises(SystemExit):
        RC.today_rows(_hist(), pd.Timestamp("2026-12-22"), snapshot=_snap(tmp_path), wait_sec=0)


def test_nan_alerts_only_above_training_gap():
    tr = pd.DataFrame({"a": [1, np.nan, 1, np.nan], "b": [1, 1, 1, 1], "c": [1, 1, 1, 1]})      # a 학습 50% 빔 (구조적)
    td = pd.DataFrame({"a": [np.nan, 1], "b": [np.nan, np.nan], "c": [1, np.nan]})              # a 50% · b 100% · c 50%
    al = RC.nan_alerts(tr, td, ["a", "b", "c"])
    assert set(al) == {"b", "c"} and al["b"] == {"today": 1.0, "train": 0.0}                   # a 는 평소만큼 비어 경고 없음
    assert RC.nan_alerts(tr, td, ["a"], gap=0.0) == {"a": {"today": 0.5, "train": 0.5}}


# ── 시장 피처 경고 (2026-12-23 케인 — m_drv_speed 헛경고) ────────────────────────────
def _mk(n, **v):
    return pd.DataFrame({k: [x] * n for k, x in v.items()})


MK_OK = dict(m_p7=1.0, m_breadth=0.1, m_drv_len=3.0, m_drv_size=0.05, m_drv_speed=0.4, m_drv_gap=0.2)


def test_market_drive_first_day_is_not_alert():
    tr = pd.concat([_mk(2, **MK_OK), _mk(2, **{**MK_OK, "m_drv_len": -1.0, "m_drv_speed": np.nan})])      # 학습 50% 빔
    td = _mk(3, **{**MK_OK, "m_drv_len": -1.0, "m_drv_size": -0.027, "m_drv_speed": np.nan})             # 12-22 반전일
    assert RC.nan_alerts(tr, td, list(MK_OK)) == {}


def test_market_drive_speed_missing_mid_drive_is_alert():
    tr = _mk(4, **MK_OK)
    td = _mk(3, **{**MK_OK, "m_drv_speed": np.nan})                                                       # 3일째인데 비었다
    assert RC.nan_alerts(tr, td, list(MK_OK)) == {"m_drv_speed": {"today": 1.0, "train": 0.0}}


def test_market_row_missing_alerts_all_drive_cols():
    tr = _mk(4, **MK_OK)
    td = _mk(3, **{**MK_OK, "m_drv_len": np.nan, "m_drv_size": np.nan, "m_drv_speed": np.nan, "m_drv_gap": np.nan})
    assert set(RC.nan_alerts(tr, td, list(MK_OK))) == {"m_drv_len", "m_drv_size", "m_drv_speed", "m_drv_gap"}


def test_market_flat_day_gap_is_not_alert_but_breadth_is():
    tr = _mk(4, **MK_OK)
    td = _mk(3, **{**MK_OK, "m_drv_len": 0.0, "m_drv_size": 0.0, "m_drv_speed": np.nan, "m_drv_gap": np.nan,
                   "m_breadth": np.nan})
    assert RC.nan_alerts(tr, td, list(MK_OK)) == {"m_breadth": {"today": 1.0, "train": 0.0}}


def test_stock_feature_rule_unchanged_next_to_market():
    tr = pd.concat([_mk(2, sdrv_speed=1.0, **MK_OK), _mk(2, sdrv_speed=np.nan, **MK_OK)])
    td = pd.DataFrame({"sdrv_speed": [np.nan, 1.0, np.nan, 1.0], **{k: [v] * 4 for k, v in MK_OK.items()}})
    assert RC.nan_alerts(tr, td, ["sdrv_speed"] + list(MK_OK)) == {}
