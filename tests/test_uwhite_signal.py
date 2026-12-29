# -*- coding: utf-8 -*-
"""
tests/test_uwhite_signal.py — 유화이트 신호 (run_daily --target y_d20 = UW1 · --target r_p20 = UW2) 회귀 테스트
================================================================================================================
대상: mop_model/src/uwhite.py (라벨·목표·후보군·피처 F0), run_daily.py 의 프로필·경로.
전부 LLV/KIS 무관 — 합성 프레임. 모델 학습은 하지 않는다 (학습 경로의 재현은 experiments/white2_repro_check.py 가 실자료로 본다).

지키는 것 (2026-12-29 케인 — 화이트포트 운영 모델 UW1 전환):
  1) 운영 uwhite.py 의 라벨·목표·장중 변동이 연구(experiments/white2_walkforward*.py)와 같다
  2) 피처 F0 = CHAMPION_V2 − close_idx 3 + 장중 5 = 148 · 사후 피처가 들어오면 멈춘다
  3) 그날 통계는 그날 행 안에서 · 미래 행을 바꿔도 오늘 후보군은 그대로
  4) UW1·UW2 는 각자 폴더로만 쓰고, 직전 모델(y_intra → signals_white)·데이포트 프로필은 그대로다
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_MOP = Path(__file__).resolve().parent.parent / "mop_model"
for p in (_MOP / "src", _MOP / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

UW = pytest.importorskip("uwhite")            # lightgbm 없는 환경이면 건너뜀 (model import)


def _px(n_days=60, n_tk=12, seed=0, halt=None):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-05", periods=n_days)
    rows = []
    for t in range(n_tk):
        px, vol = 10000.0, 0.008 + 0.004 * t                 # 종목마다 장중 변동이 다르다
        for i, d in enumerate(days):
            o = px * (1 + rng.normal(0, 0.01)); c = o * (1 + rng.normal(0, vol))
            h = max(o, c) * (1 + abs(rng.normal(0, 0.004))); lo = min(o, c) * (1 - abs(rng.normal(0, 0.004)))
            v = 1000.0
            if halt and (t, i) in halt:                       # 거래정지일: 시가 0 · 거래량 0
                o, h, lo, v = 0.0, 0.0, 0.0, 0.0
            rows.append(dict(Date=d, Ticker=f"{t:06d}", Open=o, High=h, Low=lo, Close=c, Volume=v, YZ_20=vol))
            px = c
    return pd.DataFrame(rows)


class TestMatchesResearch:
    def test_label_I_equals_research(self):
        w1 = pytest.importorskip("white2_walkforward")
        px = _px(halt={(3, 20), (5, 41)})
        a = UW.raw_labels(px).sort_values(["Date", "Ticker"]).reset_index(drop=True)
        b = w1.labels(px).sort_values(["Date", "Ticker"]).reset_index(drop=True)
        pd.testing.assert_series_equal(a.I, b.I, check_names=False)
        assert a.I.notna().sum() > 0

    def test_intraday_vol_equals_research(self):
        w3 = pytest.importorskip("white2_walkforward_v3")
        px = _px(halt={(2, 30)})
        a = UW.raw_labels(px).sort_values(["Date", "Ticker"]).reset_index(drop=True)
        b = w3.intraday_vol(px).sort_values(["Date", "Ticker"]).reset_index(drop=True)
        pd.testing.assert_series_equal(a.s_in, b.s_in, check_names=False)
        assert (UW.KYZ, UW.NV, UW.CLIP, UW.DELTA) == (w3.KYZ, w3.NV, w3.CLIP, w3.DELTA)

    def test_targets_equal_research(self):
        w1 = pytest.importorskip("white2_walkforward")
        px = _px()
        lab = UW.raw_labels(px)
        mine = UW.add_targets(lab.copy())
        ref = w1.add_targets(w1.labels(px))
        m = mine.merge(ref[["Date", "Ticker", "D20"]], on=["Date", "Ticker"])
        pd.testing.assert_series_equal(m[UW.UW1], m.D20, check_names=False)
        ok = m.dropna(subset=["I"])
        assert np.allclose(ok[UW.UW2], ok.I.clip(-10, 10))
        vp = lab.groupby("Date").s_in.rank(pct=True)
        pd.testing.assert_series_equal(mine.vp, vp, check_names=False)


class TestDefinitions:
    def test_label_needs_next_trading_day_open_and_volume(self):
        px = _px(n_days=30, n_tk=3, halt={(1, 10)})
        lab = UW.raw_labels(px)
        days = np.sort(px.Date.unique())
        row = lab[(lab.Ticker == "000001") & (lab.Date == days[9])]          # 다음 날이 거래정지 → 라벨 없음
        assert row.I.isna().all()
        assert lab[lab.Date == days[-1]].I.isna().all()                       # 마지막 날은 다음 날이 없다
        gap = px[~((px.Ticker == "000002") & (px.Date == days[15]))]          # 한 종목의 하루가 통째로 빠짐
        lab2 = UW.raw_labels(gap)
        assert lab2[(lab2.Ticker == "000002") & (lab2.Date == days[14])].I.isna().all()   # 다음 행이 다음 거래일이 아니다

    def test_d20_is_top_fifth_of_the_day(self):
        d = UW.add_targets(UW.raw_labels(_px(n_tk=20)))
        ok = d.dropna(subset=[UW.UW1])
        assert set(ok[UW.UW1].unique()) == {0.0, 1.0}
        assert (ok.groupby("Date")[UW.UW1].sum() == 4).all()                 # 20종목 × 20%
        top = ok[ok[UW.UW1] == 1].groupby("Date").I.min(); rest = ok[ok[UW.UW1] == 0].groupby("Date").I.max()
        assert (top > rest).all()

    def test_pool_is_top_fifth_by_intraday_vol_and_ignores_future(self):
        px = _px(n_tk=20)
        d = UW.add_targets(UW.raw_labels(px))
        days = np.sort(px.Date.unique())
        today = d[d.Date == days[-1]]
        pool = UW.pool(today)
        assert len(pool) == 4 and pool.s_in.min() > today[~today.index.isin(pool.index)].s_in.max()
        assert today.I.isna().all() and today.vp.notna().all()                # 오늘 라벨은 없어도 후보군은 정해진다
        cut = px[px.Date <= days[-6]]                                         # 뒤 5일을 지워도 그날 후보군은 같다
        d2 = UW.add_targets(UW.raw_labels(cut))
        a = set(UW.pool(d[d.Date == days[-6]]).Ticker); b = set(UW.pool(d2[d2.Date == days[-6]]).Ticker)
        assert a == b and len(a) == 4

    def test_s_in_needs_full_window(self):
        lab = UW.raw_labels(_px(n_days=25, n_tk=2))
        n = lab.sort_values(["Ticker", "Date"]).groupby("Ticker").s_in.apply(lambda s: s.notna().sum())
        assert (n == 25 - UW.NV + 1).all()


class TestF0:
    def test_f0_is_148_and_has_no_posthoc(self):
        import os
        import config as cfg
        if not os.path.exists(cfg.COLS_JSON):
            pytest.skip("cols.json 없음 (build 산출물 — build_features 를 돈 기계에서만)")
        cols_all = json.load(open(cfg.COLS_JSON, encoding="utf-8"))
        cols = UW.f0_cols(cols_all)
        assert len(cols) == UW.N_F0 == 148 and len(set(cols)) == 148
        assert not [c for c in cols if c in UW.BANNED or "wy_" in c or "close_idx" in c]
        assert not [c for c in cols if "vol_idx" in c and not c.endswith("_c")]   # vol_idx 는 인과 치환(_c)만 남는다
        import intra
        assert cols[-5:] == list(intra.INTRA_COLS)

    def test_f0_matches_research_selection(self):
        w1 = pytest.importorskip("white2_walkforward")
        assert UW.BANNED == w1.BANNED

    def test_banned_feature_stops(self):
        base = [f"f{i}" for i in range(143)]
        with pytest.raises(SystemExit):
            UW.f0_cols({"CHAMPION_V2": base[:142] + ["wy_phase"]})
        with pytest.raises(SystemExit):
            UW.f0_cols({"CHAMPION_V2": base[:100]})                          # 개수가 다르면 멈춘다
        ok = UW.f0_cols({"CHAMPION_V2": base + ["close_idx", "xs_close_idx", "s1_close_idx"]})
        assert len(ok) == 148 and "close_idx" not in ok

    def test_missing_feature_in_frame_stops(self):
        base = [f"f{i}" for i in range(143)]
        d = pd.DataFrame({c: [0.0] for c in base[:10]})
        with pytest.raises(SystemExit):
            UW.f0_cols({"CHAMPION_V2": base}, d)


class TestRunDailyProfiles:
    def test_uw_profiles_have_own_dirs(self):
        rd = pytest.importorskip("run_daily")
        import config as cfg
        p1, p2 = rd.PROFILES[UW.UW1], rd.PROFILES[UW.UW2]
        assert p1["signal_dir"].endswith("signals_uw1") and p2["signal_dir"].endswith("signals_uw2")
        assert (p1["strategy_id"], p1["model_version"], p1["top_k"]) == ("uw1_d20_top10", "uw1-d20-f0", 10)
        assert (p2["strategy_id"], p2["model_version"], p2["top_k"]) == ("uw2_p20_top10", "uw2-p20reg-f0", 10)
        dirs = {p["signal_dir"] for p in rd.PROFILES.values()}
        assert len(dirs) == len(rd.PROFILES) and cfg.SIGNAL_DIR in dirs      # 폴더가 겹치지 않는다

    def test_legacy_white_and_dayport_unchanged(self):
        rd = pytest.importorskip("run_daily")
        import config as cfg
        w = rd.PROFILES["y_intra"]
        assert w["signal_dir"].endswith("signals_white") and w["strategy_id"] == "white_ml_top10"
        d = rd.PROFILES[cfg.TARGET]
        assert (d["signal_dir"], d["top_k"], d["strategy_id"]) == (cfg.SIGNAL_DIR, cfg.TOP_K, cfg.STRATEGY_ID)
        assert rd.resolve_profile("y_intra")["cols_key"] != UW.COLS_KEY

    def test_resolve_profile_and_port_version(self):
        rd = pytest.importorskip("run_daily")
        for t, ver in ((UW.UW1, "UW1"), (UW.UW2, "UW2")):
            prof = rd.resolve_profile(t)
            assert prof["cols_key"] == UW.COLS_KEY and rd.port_version(t, "v1") == ver
            with pytest.raises(SystemExit):
                rd.resolve_profile(t, "v2")                                   # 변형은 데이포트 전용

    def test_signal_branches_on_uw_targets(self):
        src = (_MOP / "src" / "run_daily.py").read_text(encoding="utf-8")
        assert "UW.prepare(d, cols_all)" in src and "UW.pool(d)" in src and "UW.fit_predict_reg" in src
