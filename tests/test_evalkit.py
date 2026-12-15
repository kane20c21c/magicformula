"""evalkit 테스트 — korean_mkt_study/evalkit (DSR · 시도 기록부).

2026-12-14 원본 13개 + 2026-12-15 보완 테스트 (분산 0 열 · V 민감도 · SR0 하한 · 기록부 직렬화·git 위치).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

KMS = Path(__file__).resolve().parents[1] / "korean_mkt_study"
sys.path.insert(0, str(KMS))
import evalkit.deflated_sharpe as d  # noqa: E402
from evalkit.deflated_sharpe import (deflated_sharpe, dsr_from_trials, effective_n_trials,  # noqa: E402
                             expected_max_sharpe, min_track_record_length,
                             probabilistic_sharpe, sharpe_ratio, skew_kurt)
from evalkit.trial_ledger import TrialLedger  # noqa: E402


def test_paper_numeric_example():
    """Bailey·López de Prado(2014) 수치 예: 연 SR 2.5, T=1250, N=100, V=0.5(연), γ3=−3, γ4=10
    → SR0 ≈ 0.1132(일), DSR ≈ 0.9004. (연환산 계수 250)"""
    sr = 2.5 / math.sqrt(250)
    V = 0.5 / 250
    assert expected_max_sharpe(100, V) == pytest.approx(0.1132, abs=5e-4)
    assert deflated_sharpe(sr, 1250, 100, V, -3, 10) == pytest.approx(0.9004, abs=5e-4)


def test_psr_half_at_threshold():
    assert probabilistic_sharpe(0.1, 0.1, 500) == pytest.approx(0.5)


def test_psr_falls_with_negative_skew_and_fat_tails():
    base = probabilistic_sharpe(0.08, 0.0, 300, 0.0, 3.0)
    assert probabilistic_sharpe(0.08, 0.0, 300, -2.0, 3.0) < base
    assert probabilistic_sharpe(0.08, 0.0, 300, 0.0, 12.0) < base


def test_expected_max_matches_simulation():
    """참 샤프 0 인 독립 전략 N 개의 최대 샤프 평균 ≈ 공식."""
    rng = np.random.default_rng(0)
    N, T, reps = 50, 1000, 300
    maxes, var_list = [], []
    for _ in range(reps):
        R = rng.standard_normal((T, N))
        srs = R.mean(0) / R.std(0, ddof=1)
        maxes.append(srs.max()); var_list.append(srs.var(ddof=1))
    formula = expected_max_sharpe(N, float(np.mean(var_list)))
    assert np.mean(maxes) == pytest.approx(formula, rel=0.05)


def test_expected_max_edge():
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert expected_max_sharpe(10, 0.0) == 0.0
    assert expected_max_sharpe(100, 0.01) > expected_max_sharpe(10, 0.01)


def test_skew_kurt_normal():
    r = np.random.default_rng(1).standard_normal(200_000)
    g3, g4 = skew_kurt(r)
    assert g3 == pytest.approx(0.0, abs=0.03)
    assert g4 == pytest.approx(3.0, abs=0.05)


def test_effective_n():
    rng = np.random.default_rng(2)
    base = rng.standard_normal((2000, 1))
    same = np.repeat(base, 10, axis=1) + 1e-6 * rng.standard_normal((2000, 10))
    indep = rng.standard_normal((2000, 10))
    for m in ("eigen", "avg_corr"):
        assert effective_n_trials(same, m) == pytest.approx(1.0, abs=0.05)
        assert effective_n_trials(indep, m) == pytest.approx(10.0, rel=0.1)


def test_noise_winner_is_deflated():
    """잡음 전략 40개 중 최고를 고르면 PSR(0) 은 높아 보여도 DSR 은 낮아야 한다."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(0, 0.01, (750, 40)), columns=[f"v{i}" for i in range(40)])
    best = df.apply(lambda c: sharpe_ratio(c)).idxmax()
    rep = dsr_from_trials(df, best)
    assert rep.psr0 > rep.dsr
    assert rep.dsr < 0.95


def test_real_edge_survives():
    """참 샤프 연 3 짜리 하나 + 잡음 9개, 5년 → DSR 높게 남아야 한다.
    (연 2·4년이면 실현 샤프 1.5 에서 DSR 0.87 — 시도 10개만으로도 0.95 를 못 넘는다)"""
    rng = np.random.default_rng(4)
    T = 1250
    cols = {f"noise{i}": rng.normal(0, 0.01, T) for i in range(9)}
    cols["edge"] = rng.normal(3.0 / math.sqrt(252) * 0.01, 0.01, T)
    rep = dsr_from_trials(pd.DataFrame(cols), "edge")
    assert rep.dsr > 0.95


def test_extra_trials_lower_dsr():
    rng = np.random.default_rng(5)
    df = pd.DataFrame(rng.normal(0.0006, 0.01, (750, 5)), columns=list("abcde"))
    a = dsr_from_trials(df, "a").dsr
    b = dsr_from_trials(df, "a", extra_trials=30).dsr
    assert b <= a


def test_min_trl():
    sr = 0.1
    n = min_track_record_length(sr, 0.0)
    assert probabilistic_sharpe(sr, 0.0, int(math.ceil(n))) >= 0.95 - 1e-9
    assert min_track_record_length(0.0, 0.1) == float("inf")


def test_ledger_roundtrip(tmp_path):
    led = TrialLedger(tmp_path / "ledger.jsonl")
    idx = pd.bdate_range("2024-01-01", periods=300)
    eq = pd.Series(1e8 * np.cumprod(1 + np.random.default_rng(6).normal(0.0005, 0.01, 300)), index=idx)
    led.record_equity(equity=eq, family="swing.exit", study="K1", variant="a",
                      params={"stop_mode": "close"}, window=("2024-01-01", "2025-02-23"),
                      universe="swing44", returns_dir=tmp_path / "ret", git="test")
    led.record_equity(equity=eq * 1.0, family="swing.exit", study="K1", variant="a", git="test")  # 재실행
    led.log(family="swing.exit", study="K1", variant="b", git="test", note="노트에만 남은 변형")
    led.log(family="day.hurdle", study="WP3", variant="x", git="test")
    assert led.count("swing.exit") == 2
    assert led.count("swing.exit", unique_variants=False) == 3
    r0 = led.rows("swing.exit")[0]
    assert r0["n_obs"] == 299 and r0["sr"] is not None and Path(r0["returns_path"]).exists()
    assert not led.table("swing.exit").empty


def test_dsr_paired():
    """기준안 대비 꾸준히 일 2bp 나은 변형 → 차이 시계열 DSR 이 높게 나와야 하고,
    기준안과 같은 잡음만 더한 변형들 중 최고는 낮게 나와야 한다."""
    from evalkit.deflated_sharpe import dsr_paired
    rng = np.random.default_rng(7)
    T = 700
    base = rng.normal(0.0005, 0.012, T)
    cols = {"base": base}
    for i in range(10):
        cols[f"n{i}"] = base + rng.normal(0, 0.002, T)
    cols["better"] = base + 0.0004 + rng.normal(0, 0.002, T)
    df = pd.DataFrame(cols)
    good = dsr_paired(df, "better", "base")
    assert good.dsr > 0.95 and good.n_trials_raw == 11
    noise_best = df.drop(columns=["base", "better"]).sub(df["base"], axis=0).apply(sharpe_ratio).idxmax()
    bad = dsr_paired(df.drop(columns=["better"]), noise_best, "base")
    assert bad.dsr < 0.95


# ── 2026-12-15 보완: DSR ──────────────────────────────────────────────────

def _paired_frame(with_clone=True, n=500, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.normal(0, 0.01, n)
    cols = {"base": b,
            "win": b + rng.normal(0.0003, 0.002, n),
            "mid": b + rng.normal(0.0001, 0.002, n),
            "lose": b + rng.normal(-0.0001, 0.002, n)}
    if with_clone:
        cols["clone"] = b.copy()  # 기준안과 똑같은 변형 → 차이 0
    return pd.DataFrame(cols)


def test_zero_variance_column_is_dropped_not_crash():
    rep = d.dsr_paired(_paired_frame(), "win", "base")
    assert rep.dropped == ("clone",)
    assert rep.n_curves == 3                 # win · mid · lose
    assert rep.n_trials_raw == 4             # 뺀 clone 도 시도 수에는 센다
    assert 0.0 <= rep.dsr <= 1.0
    assert "clone" in rep.summary()


def test_dropping_clone_does_not_change_dsr():
    a = d.dsr_paired(_paired_frame(with_clone=True), "win", "base")
    b = d.dsr_paired(_paired_frame(with_clone=False), "win", "base")
    assert a.dsr == pytest.approx(b.dsr)
    assert a.n_trials_eff == pytest.approx(b.n_trials_eff)


def test_effective_n_ignores_constant_column():
    df = _paired_frame()
    diff = df.drop(columns=["base"]).sub(df["base"], axis=0)
    n = d.effective_n_trials(diff.to_numpy(), "eigen")
    assert np.isfinite(n) and 1.0 <= n <= 3.0


def test_chosen_with_zero_difference_raises():
    with pytest.raises(ValueError):
        d.dsr_paired(_paired_frame(), "clone", "base")


def test_var_sr_override_and_grid():
    rep = d.dsr_paired(_paired_frame(), "win", "base")
    g = d.dsr_grid(rep, var_mult=(1, 2, 4))
    assert list(g.columns) == ["V×1", "V×2", "V×4"]
    assert g.iloc[0]["V×1"] == pytest.approx(rep.dsr)
    # V 를 키우면 SR0 가 커지고 DSR 은 작아진다 (단조)
    row = g.iloc[1]
    assert row["V×1"] >= row["V×2"] >= row["V×4"]
    sr0 = g.attrs["sr0_annual"]
    assert sr0["V×1"][1] <= sr0["V×4"][1]
    pd.concat([g, g])  # attrs 가 dict 라 concat 이 깨지지 않아야 한다
    # var_sr 직접 지정 = 그리드의 같은 칸
    rep4 = d.dsr_paired(_paired_frame(), "win", "base", var_sr=rep.var_sr * 4)
    assert rep4.var_sr_source == "given"
    assert rep4.dsr == pytest.approx(
        d.probabilistic_sharpe(rep.sr, d.expected_max_sharpe(rep.n_trials_eff, rep.var_sr * 4),
                               rep.n_obs, rep.skew, rep.kurt))


def test_small_curve_count_is_flagged():
    rep = d.dsr_paired(_paired_frame(), "win", "base")
    assert "⚠" in rep.summary()


def test_equity_to_returns():
    eq = pd.DataFrame({"a": [1.0, 1.1, 1.21], "b": [1.0, 1.0, 0.9]},
                      index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]))
    r = d.equity_to_returns(eq)
    assert len(r) == 2
    assert r["a"].tolist() == pytest.approx([0.1, 0.1])
    assert r["b"].tolist() == pytest.approx([0.0, -0.1])


def test_sr0_never_negative_for_small_n():
    assert d.expected_max_sharpe(1.01, 0.01) == 0.0   # 근사식 그대로면 음수
    for n in np.linspace(1.01, 3.0, 50):
        assert d.expected_max_sharpe(float(n), 0.01) >= 0.0
    assert d.expected_max_sharpe(2.5, 0.01) > 0.0


# ── 2026-12-15 보완: 기록부 ───────────────────────────────────────────────

def test_ledger_serializes_numpy_params(tmp_path):
    led = TrialLedger(tmp_path / "ledger.jsonl")
    row = led.log(family="swing.exit", study="K1", variant="arr", git="test",
                  params={"cuts": np.array([0.03, 0.05]), "on": np.bool_(True), "dir": tmp_path},
                  window=(pd.Timestamp("2024-01-02"), pd.Timestamp("2026-08-31")))
    back = led.rows("swing.exit")[0]
    assert back["params"]["cuts"] == [0.03, 0.05] and back["params"]["on"] is True
    assert back["window"] == ["2024-01-02T00:00:00", "2026-08-31T00:00:00"]
    assert row["variant"] == "arr"


def test_ledger_git_follows_script_folder(tmp_path, monkeypatch):
    import evalkit.trial_ledger as tl
    seen = []
    monkeypatch.setattr(tl, "_git_head", lambda cwd=None: seen.append(cwd) or "abc1234")
    script = tmp_path / "study" / "run.py"
    script.parent.mkdir(); script.write_text("# 연구 스크립트\n", encoding="utf-8")
    led = TrialLedger(tmp_path / "ledger.jsonl")
    assert led.log(family="f", study="s", variant="v", script=str(script))["git"] == "abc1234"
    assert seen[-1] == script.parent.resolve()          # 스크립트 폴더 저장소
    led.log(family="f", study="s", variant="w", git_cwd=tmp_path)
    assert seen[-1] == tmp_path                          # script 없으면 git_cwd
    assert led.log(family="f", study="s", variant="x", git="given")["git"] == "given"
    assert len(seen) == 2                                # git 을 주면 조회 안 함


def test_package_import():
    import evalkit
    import evalkit.deflated_sharpe as mod
    assert hasattr(evalkit, "TrialLedger") and hasattr(evalkit, "dsr_paired")
    assert callable(mod.deflated_sharpe) and hasattr(mod, "dsr_grid")   # 하위 모듈이 함수에 가려지지 않음
