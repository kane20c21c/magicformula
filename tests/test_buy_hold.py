# -*- coding: utf-8 -*-
"""신규 매수 보류 표식 회귀 테스트 — 합성 시계열로 정의·창(5거래일)·요약 형식을 고정한다. 연구 대조는 korean_mkt_study/golden_state/s34_ops_parity.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from buy_hold import DEFAULT, FLAGS, compute_events, on_frames, summarize  # noqa: E402

N = 320


def _frame(cols: dict, n=N):
    idx = pd.bdate_range("2025-01-01", periods=n)
    C = pd.DataFrame({k: v for k, v in cols.items()}, index=idx)
    H = C * 1.005
    V = pd.DataFrame(1_000_000.0, index=idx, columns=C.columns)
    U = pd.DataFrame(True, index=idx, columns=C.columns)
    return C, H, V, U


def _flat(n=N, base=10000.0, seed=0):
    rng = np.random.default_rng(seed)
    return base * np.cumprod(1 + rng.normal(0, 0.002, n))


def test_surge_10_and_30_and_window():
    a = _flat(); b = _flat(seed=1)
    a[300:] = a[299] * np.array([1.03, 1.06, 1.09, 1.12] + [1.12] * (N - 304))       # 5일 +12% → S10 (303일째 처음 ≥10%)
    b[300:] = b[299] * np.array([1.08, 1.16, 1.24, 1.33] + [1.33] * (N - 304))       # +33% → S30
    C, H, V, U = _frame({"A": a, "B": b})
    ev = compute_events(C, H, V, U)
    assert ev["S10"]["A"].iloc[303] and not ev["S30"]["A"].iloc[303]
    assert ev["S30"]["B"].iloc[303] and not ev["S10"]["B"].iloc[303]
    on = on_frames(ev)["S30"]["B"]
    first = int(np.flatnonzero(ev["S30"]["B"].to_numpy())[-1])               # 마지막 사건일
    assert on.iloc[first: first + DEFAULT.window].all() and not on.iloc[first + DEFAULT.window]
    s = summarize(ev, C.index[first + 2])
    f = next(x for x in s["B"]["flags"] if x["code"] == "S30")
    assert f["d"] == 2 and f["left"] == DEFAULT.window - 3 and s["B"]["grade"] == "보류(강)"


def test_first_day_flags_fire_once():
    a = _flat()
    a[300:] = a[299] * np.linspace(0.97, 0.70, N - 300)                       # 꾸준한 하락 → DD15·DC2060·INV·LOW52 첫날만
    C, H, V, U = _frame({"A": a})
    ev = compute_events(C, H, V, U)
    for code in ["DD15", "DC2060", "INV", "LOW52"]:
        assert ev[code]["A"].sum() >= 1, code
        assert not (ev[code]["A"] & ev[code]["A"].shift(1, fill_value=False)).any(), code   # 연속 이틀 사건 없음


def test_rsi70_first_cross_and_bb_states():
    a = _flat()
    a[300:] = a[299] * np.cumprod(np.full(N - 300, 1.02))                     # 연속 상승 → RSI 70 돌파·BB 상단
    C, H, V, U = _frame({"A": a})
    ev = compute_events(C, H, V, U)
    assert ev["RSI70"]["A"].sum() >= 1 and ev["BBUP"]["A"].iloc[300:].any()
    assert not ev["BBLOW"]["A"].iloc[305:].any()


def test_volume_rank_flags_inside_universe():
    cols, vols = {}, {}
    for i in range(30):
        c = _flat(seed=i); c[280:] = c[279] * np.cumprod(np.full(N - 280, 1 + 0.001 * i))   # i 가 클수록 20일 수익 큼
        cols[f"T{i:02d}"] = c
    C, H, V, U = _frame(cols)
    for i in range(30):
        V[f"T{i:02d}"] = 1_000_000.0 * (3.0 if i % 3 == 0 else 1.0) ** (np.arange(N) >= N - 5)   # i%3==0 은 최근 5일 거래량 3배
    ev = compute_events(C, H, V, U)
    last = C.index[-1]
    rising = [f"T{i:02d}" for i in range(21, 30)]                              # 상위 30%
    vr = [t for t in rising if ev["VOLRISE"].loc[last, t]]
    qt = [t for t in rising if ev["QUIET"].loc[last, t]]
    assert set(vr) == {"T21", "T24", "T27"}
    assert qt and not set(qt) & set(vr)
    assert not ev["VOLRISE"].loc[last, [f"T{i:02d}" for i in range(0, 20)]].any()


def test_summary_grade_order_and_values():
    a = _flat()
    a[300:] = a[299] * np.array([1.08, 1.16, 1.24, 1.33] + [1.33] * (N - 304))
    C, H, V, U = _frame({"A": a})
    ev = compute_events(C, H, V, U)
    s = summarize(ev, C.index[304])
    g = [f["grade"] for f in s["A"]["flags"]]
    assert g[0] == "보류(강)" and all(x in ("보류(강)", "보류", "주의", "참고") for x in g)
    assert set(s["A"]["values"]) == {"r5", "r20", "v560", "dd20", "rsi", "bbz"}
    assert set(FLAGS) >= {f["code"] for f in s["A"]["flags"]}


def test_ops_script_on_llv_panel_if_present():
    panel = ROOT.parent / "LongLiveVault" / "data" / "ohlcv" / "panel.parquet"
    if not panel.exists():
        pytest.skip("LLV 패널 없음")
    sys.path.insert(0, str(ROOT / "scripts"))
    import buy_hold_signal as S
    out = S.build()
    assert len(out["covered_tickers"]) == out["covered"]
    assert out["covered"] > 100 and set(out["counts"]) == {"보류(강)", "보류", "주의", "참고"}
    for it in list(out["items"].values())[:20]:
        assert it["flags"] and all(0 <= f["d"] < DEFAULT.window for f in it["flags"])


def test_ops_code_does_not_read_research_folder():
    for f in list((ROOT / "buy_hold").glob("*.py")) + [ROOT / "scripts" / "buy_hold_signal.py"]:
        assert "korean_mkt_study" not in f.read_text(encoding="utf-8").split('"""', 2)[-1], f
