"""테느포트 운영 코드 (케인 2026-12-07) — 피처 규칙·모델 점수·한 방향 원칙. 합성 자료 + 커밋된 분기 모델만 쓴다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tene import features as TF, model as TM  # noqa: E402


def test_no_research_imports():
    """운영 코드는 연구 폴더를 읽지 않는다 (한 방향 원칙)."""
    for f in list((ROOT / "tene").glob("*.py")) + [ROOT / "scripts" / "tene_signal.py"]:
        assert "korean_mkt_study" not in f.read_text(encoding="utf-8"), f


def test_monthly_to_daily_lag_and_ffill_limit():
    w = pd.DataFrame({"A": [1.0, 2.0]}, index=pd.PeriodIndex(["2026-01", "2026-02"], freq="M"))
    d = pd.bdate_range("2026-02-02", "2026-07-31")
    out = TF.monthly_to_daily(w, d, ["A"])
    assert out.loc["2026-02-02", "A"] == 1.0 and out.loc["2026-03-02", "A"] == 2.0     # 다음 달부터
    assert out.loc["2026-06-01", "A"] == 2.0 and pd.isna(out.loc["2026-07-01", "A"])   # 2월 라벨을 5월까지 이어 씀 → 6월 사용, 7월 결측
    fr = TF.monthly_to_daily(w, d, ["A"], transform=lambda x: x.diff(1))
    assert fr.loc["2026-03-02", "A"] == 1.0


def test_dart_monthly_april_label_and_prev_report_assets():
    da = pd.DataFrame({"Ticker": ["005930"] * 3, "FY": [2023, 2024, 2025],
                       "OpIncome": [6.0, 32.0, 44.0], "Equity": [360.0, 400.0, 440.0],
                       "Assets": [450.0, 500.0, 550.0], "AssetsPrev": [440.0, 455.0, 514.0]})
    months = pd.period_range("2025-03", "2026-04", freq="M")
    O, G = TF.dart_monthly(da, months)
    assert O.loc[pd.Period("2025-03", "M"), "005930"] == pytest.approx(6 / 360)        # 3월 = 전전년도
    assert O.loc[pd.Period("2025-04", "M"), "005930"] == pytest.approx(32 / 400)       # 4월부터 FY2024
    assert G.loc[pd.Period("2026-04", "M"), "005930"] == pytest.approx(550 / 500 - 1)  # 분모 = 전년 보고서 자산(AssetsPrev 아님)


def test_sector_by_year_smallest_and_skip():
    m = pd.DataFrame({"snap": ["20251230"] * 4, "market": "KOSPI", "code": ["1027", "1005", "1999", "1999"],
                      "name": ["제조", "음식료", "큰업종", "큰업종"], "ticker": ["000001", "000001", "000001", "000002"]})
    s = TF.sector_by_year(m).set_index("ticker")
    assert s.at["000001", "sector"] == "음식료" and s.at["000001", "year"] == 2026   # 제조(1027) 제외 · 가장 작은 업종


def test_model_score_with_committed_quarter():
    meta = TM.pick_version("2026-12-04")
    assert meta["version"] == "tene_2026Q4" and meta["features"] == TF.FEATURES
    rng = np.random.default_rng(0)
    F = pd.DataFrame(rng.random((40, len(TF.FEATURES))), columns=TF.FEATURES)
    F["per0"] = (F["per0"] > 0.9).astype(float)
    F.insert(0, "ticker", [f"{i:06d}" for i in range(40)]); F.insert(0, "date", pd.Timestamp("2026-12-04"))
    S = TM.score(F, meta=meta)
    assert S.ENS.between(0, 1).all() and S.attrs["model_version"] == "tene_2026Q4"
    S2 = TM.score(F, meta=meta)
    assert (S.ENS == S2.ENS).all()
    with pytest.raises(FileNotFoundError):
        TM.pick_version("2026-09-30")                                               # 첫 분기 모델 전
