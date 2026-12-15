"""deflated_sharpe.py — 여러 변형을 시도해 고른 전략의 샤프를 '시도 수'만큼 깎아 보는 계산.

근거
  Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for
  Selection Bias, Backtest Overfitting and Non-Normality. Journal of Portfolio Management
  40(5), 94–107. (SSRN 2460551)

  - PSR(SR*) = Φ( (SR̂ − SR*) · √(T−1) / √(1 − γ3·SR̂ + (γ4 − 1)/4 · SR̂²) )
      SR̂ : 관측 샤프 (기간 단위 그대로 — 일간 수익률이면 일간 샤프, 연환산 아님)
      T  : 수익률 관측 수
      γ3 : 왜도,  γ4 : 첨도 (정규분포 = 3 인 '원 첨도'. 초과첨도 아님)
  - SR0 = E[max SR] ≈ √V · ( (1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) )
      N : 독립 시도 수,  V : 시도들 샤프의 분산 (같은 기간 단위),  γ : 오일러–마스케로니 상수
  - DSR = PSR(SR0)  → "이 샤프가 N번 시도 중 최대값이 운으로 나온 수준을 넘을 확률"

주의
  - N 은 '독립' 시도 수다. 케인 연구처럼 변형끼리 수익률이 강하게 겹치면 실제 독립 시도는
    더 적다 → effective_n_trials() 로 추정한다 (원 논문은 군집화를 권함, 여기서는 단순 추정 2종).
  - 연환산 샤프를 넣으면 안 된다. sharpe_ratio() 는 기간 단위 그대로 돌려준다.
  - V(시도들 샤프의 분산)는 곡선이 있는 변형에서만 나온다. 곡선이 몇 개뿐이면 V 가 작게 잡혀
    SR0 가 0 근처로 내려가고 DSR ≈ PSR(0) 이 된다 → dsr_grid() 로 V 를 바꿔 본 표를 함께 보고한다.
  - 수익률이 전혀 움직이지 않는 열(규칙 비교에서 기준안과 똑같은 변형 등)은 상관·샤프가 정의되지
    않으므로 자동으로 빼고 DSRReport.dropped 에 이름을 남긴다. (2026-12-15 보완)

의존성: numpy (정규분포는 표준 라이브러리 statistics.NormalDist). dsr_from_trials 의 DataFrame 입력과
dsr_paired · dsr_grid · equity_to_returns 는 pandas 도 필요.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Iterable, Optional, Sequence

import numpy as np

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


# ────────────────────────────────────────────────────────────────────────────
# 기초 통계
# ────────────────────────────────────────────────────────────────────────────

def _clean(returns: Iterable[float]) -> np.ndarray:
    r = np.asarray(list(returns) if not isinstance(returns, np.ndarray) else returns, dtype=float)
    return r[np.isfinite(r)]


def sharpe_ratio(returns: Iterable[float]) -> float:
    """기간 단위 샤프 (무위험수익 0 가정). 일간 수익률 → 일간 샤프."""
    r = _clean(returns)
    if r.size < 2:
        return float("nan")
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else float("nan")


def skew_kurt(returns: Iterable[float]) -> tuple[float, float]:
    """(왜도 γ3, 원 첨도 γ4). 정규분포면 (0, 3)."""
    r = _clean(returns)
    if r.size < 4:
        return float("nan"), float("nan")
    d = r - r.mean()
    m2 = np.mean(d ** 2)
    if m2 == 0:
        return float("nan"), float("nan")
    return float(np.mean(d ** 3) / m2 ** 1.5), float(np.mean(d ** 4) / m2 ** 2)


def annualize_sr(sr_period: float, periods_per_year: int = 252) -> float:
    """보고용 연환산. DSR 계산에는 쓰지 않는다."""
    return sr_period * math.sqrt(periods_per_year)


# ────────────────────────────────────────────────────────────────────────────
# PSR · 기대 최대 샤프 · DSR
# ────────────────────────────────────────────────────────────────────────────

def probabilistic_sharpe(sr: float, sr_star: float, n_obs: int,
                         skew: float = 0.0, kurt: float = 3.0) -> float:
    """PSR: 관측 샤프 sr 의 참값이 기준 sr_star 보다 클 확률."""
    if n_obs < 2 or not np.isfinite(sr):
        return float("nan")
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom <= 0:
        return float("nan")
    z = (sr - sr_star) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    return _N.cdf(z)


def expected_max_sharpe(n_trials: float, var_sr: float) -> float:
    """N 개 독립 시도(참 샤프 0)에서 기대되는 최대 샤프 SR0 (기간 단위)."""
    if n_trials <= 1 or var_sr <= 0:
        return 0.0
    q1 = _N.inv_cdf(1.0 - 1.0 / n_trials)
    q2 = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    # N < 2 근처에선 근사식이 음수를 낸다. 참 샤프 0 인 시도들의 기대 최대값은 0 아래일 수 없으므로 0 으로 막는다.
    # (2026-12-15 케인 결정)
    return max(0.0, math.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * q1 + EULER_GAMMA * q2))


def deflated_sharpe(sr: float, n_obs: int, n_trials: float, var_sr: float,
                    skew: float = 0.0, kurt: float = 3.0) -> float:
    """DSR = PSR(SR0). 0.95 이상이면 '시도 수를 감안해도 유의' 로 읽는 것이 원 논문 관례."""
    return probabilistic_sharpe(sr, expected_max_sharpe(n_trials, var_sr), n_obs, skew, kurt)


def min_track_record_length(sr: float, sr_star: float, skew: float = 0.0,
                            kurt: float = 3.0, prob: float = 0.95) -> float:
    """PSR(sr_star) ≥ prob 가 되려면 필요한 관측 수 (Bailey·López de Prado 2012 MinTRL)."""
    if sr <= sr_star:
        return float("inf")
    z = _N.inv_cdf(prob)
    return 1.0 + (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2) * (z / (sr - sr_star)) ** 2


# ────────────────────────────────────────────────────────────────────────────
# 독립 시도 수 추정
# ────────────────────────────────────────────────────────────────────────────

def effective_n_trials(returns_matrix: np.ndarray, method: str = "eigen") -> float:
    """변형별 수익률(열 = 변형, 행 = 날짜)에서 '독립 시도 수'를 추정.

    method
      "avg_corr" : N_eff = ρ̄ + (1 − ρ̄)·N   (평균 상관으로 보간. ρ̄=0 → N, ρ̄=1 → 1)
      "eigen"    : 상관행렬 고유값의 참여비 (Σλ)² / Σλ²  — 군집화 없이 쓰는 근사
    둘 다 원 논문의 군집화(ONC) 대신 쓰는 단순 근사다. 결과는 두 값을 같이 보고 보수적으로(작게) 읽는다.
    """
    X = np.asarray(returns_matrix, dtype=float)
    X = X[np.all(np.isfinite(X), axis=1)]
    if X.shape[0] >= 2:  # 분산 0 인 열은 상관이 정의되지 않음 → 뺀다
        X = X[:, X.std(axis=0, ddof=1) > 0]
    n = X.shape[1]
    if n <= 1:
        return float(n)
    C = np.corrcoef(X, rowvar=False)
    if method == "avg_corr":
        rho = (C.sum() - n) / (n * (n - 1))
        rho = min(max(rho, 0.0), 1.0)
        return float(rho + (1.0 - rho) * n)
    if method == "eigen":
        lam = np.clip(np.linalg.eigvalsh(C), 0.0, None)
        return float(lam.sum() ** 2 / (lam ** 2).sum())
    raise ValueError(method)


# ────────────────────────────────────────────────────────────────────────────
# 한 번에: 시도들의 수익률 → 채택 변형의 DSR 보고
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class DSRReport:
    chosen: str
    n_obs: int
    sr: float                 # 기간 단위
    sr_annual: float
    skew: float
    kurt: float
    n_trials_raw: int
    n_trials_eff: float
    var_sr: float
    sr0: float                # 기간 단위
    sr0_annual: float
    psr0: float               # PSR(0): 시도 수 무시, 0 보다 클 확률
    dsr: float                # 시도 수 반영
    dsr_raw_n: float          # 독립 가정(N = 원 시도 수)일 때 — 가장 보수적
    n_curves: int = 0         # V 와 N_eff 를 계산한 곡선 수 (뺀 열 제외)
    dropped: tuple = ()       # 분산 0 이라 뺀 변형 이름
    var_sr_source: str = "curves"  # "curves" 또는 "given"(var_sr 직접 지정)

    def summary(self) -> str:
        s = (f"[{self.chosen}] T={self.n_obs} SR연={self.sr_annual:.2f} "
             f"왜도={self.skew:.2f} 첨도={self.kurt:.2f} | 시도 {self.n_trials_raw}개 "
             f"(독립 추정 {self.n_trials_eff:.1f}) SR0연={self.sr0_annual:.2f} | "
             f"PSR(0)={self.psr0:.3f}  DSR={self.dsr:.3f}  (N 원값이면 {self.dsr_raw_n:.3f})")
        if self.var_sr_source == "given":
            s += " | V 직접 지정"
        elif self.n_curves < 5:
            s += f" | ⚠ V 를 곡선 {self.n_curves}개로 추정 — dsr_grid 로 민감도 확인"
        if self.dropped:
            s += f" | 뺀 열(분산 0): {', '.join(map(str, self.dropped))}"
        return s


def dsr_from_trials(returns_by_variant: "dict[str, Sequence[float]] | object",
                    chosen: str, periods_per_year: int = 252,
                    n_eff_method: str = "eigen",
                    extra_trials: int = 0,
                    var_sr: Optional[float] = None) -> DSRReport:
    """변형별 수익률 시계열(같은 날짜축)에서 채택 변형 chosen 의 DSR 을 계산.

    returns_by_variant : {변형 이름: 일간 수익률} 또는 pandas DataFrame (열 = 변형)
    extra_trials       : 수익률은 없지만 시도했던 변형 수 (노트에만 남은 것). 독립으로 보고 더한다.
    var_sr             : 시도들 샤프 분산(기간 단위)을 직접 줄 때. None 이면 곡선에서 추정.
    분산 0 인 열은 빼고(dropped) 계산한다. chosen 이 분산 0 이면 ValueError.
    """
    try:  # pandas DataFrame 이면 그대로
        import pandas as pd
        df = returns_by_variant if isinstance(returns_by_variant, pd.DataFrame) \
            else pd.DataFrame({k: pd.Series(np.asarray(v, dtype=float)) for k, v in returns_by_variant.items()})
        df = df.dropna(how="any")
        mat = df.to_numpy()
        names = list(df.columns)
    except ImportError:  # pragma: no cover
        names = list(returns_by_variant.keys())
        mat = np.column_stack([np.asarray(returns_by_variant[k], dtype=float) for k in names])
        mat = mat[np.all(np.isfinite(mat), axis=1)]

    if chosen not in names:
        raise KeyError(chosen)
    if mat.shape[0] < 2:
        raise ValueError("공통 관측이 2개 미만")
    keep = mat.std(axis=0, ddof=1) > 0
    dropped = tuple(n for n, k in zip(names, keep) if not k)
    if chosen in dropped:
        raise ValueError(f"{chosen}: 수익률(차이)이 전 구간 0 — 비교할 것이 없음")
    names = [n for n, k in zip(names, keep) if k]
    mat = mat[:, keep]
    srs = np.array([sharpe_ratio(mat[:, j]) for j in range(mat.shape[1])])
    if var_sr is None:
        var_sr = float(np.nanvar(srs, ddof=1)) if len(srs) > 1 else 0.0
        v_src = "curves"
    else:
        var_sr = float(var_sr)
        v_src = "given"
    j = names.index(chosen)
    r = mat[:, j]
    sr = float(srs[j])
    g3, g4 = skew_kurt(r)
    n_raw = len(names) + len(dropped) + extra_trials
    n_eff = effective_n_trials(mat, n_eff_method) + extra_trials
    sr0 = expected_max_sharpe(n_eff, var_sr)
    k = math.sqrt(periods_per_year)
    return DSRReport(
        chosen=chosen, n_obs=len(r), sr=sr, sr_annual=sr * k, skew=g3, kurt=g4,
        n_trials_raw=n_raw, n_trials_eff=n_eff, var_sr=var_sr, sr0=sr0, sr0_annual=sr0 * k,
        psr0=probabilistic_sharpe(sr, 0.0, len(r), g3, g4),
        dsr=probabilistic_sharpe(sr, sr0, len(r), g3, g4),
        dsr_raw_n=deflated_sharpe(sr, len(r), n_raw, var_sr, g3, g4),
        n_curves=len(names), dropped=dropped, var_sr_source=v_src,
    )


def dsr_paired(returns_by_variant, chosen: str, baseline: str,
               periods_per_year: int = 252, n_eff_method: str = "eigen",
               extra_trials: int = 0, var_sr: Optional[float] = None) -> DSRReport:
    """규칙 비교용: '채택안이 기준안(현행)보다 나은가'에 DSR 을 건다.

    각 변형의 (변형 − baseline) 일간 수익률 차이를 새 시계열로 보고, 그 위에서 dsr_from_trials 를 돌린다.
    baseline 자신(차이 0)은 시도에서 뺀다. 케인 연구의 '짝지은 무작위 띠'와 같은 발상.
    """
    import pandas as pd
    df = returns_by_variant if isinstance(returns_by_variant, pd.DataFrame) \
        else pd.DataFrame({k: pd.Series(np.asarray(v, dtype=float)) for k, v in returns_by_variant.items()})
    df = df.dropna(how="any")
    if baseline not in df.columns:
        raise KeyError(baseline)
    diff = df.drop(columns=[baseline]).sub(df[baseline], axis=0)
    rep = dsr_from_trials(diff, chosen, periods_per_year, n_eff_method, extra_trials, var_sr)
    rep.chosen = f"{chosen} − {baseline}"
    return rep


# ────────────────────────────────────────────────────────────────────────────
# 민감도 표 · 자산곡선 변환 (2026-12-15 보완)
# ────────────────────────────────────────────────────────────────────────────

def dsr_grid(report: DSRReport, n_list: Sequence[float] = (),
             var_mult: Sequence[float] = (1, 2, 4),
             periods_per_year: int = 252):
    """같은 채택안(report)에 대해 N 과 V 를 바꿔 DSR 을 다시 계산한 표 (pandas DataFrame).

    n_list   : 시도 수 후보. 비우면 (독립 추정, 원값) 두 개.
    var_mult : report.var_sr 에 곱할 배수. 곡선이 적어 V 가 작게 잡혔을 때의 민감도용.
    행 = N, 열 = 'V×배수', 값 = DSR. SR0(연)는 .attrs['sr0_annual'] = {열: [N 순서 값]} (일반 dict —
    DataFrame 을 attrs 에 두면 pd.concat 이 attrs 비교에서 깨진다, pandas 2.3 확인)
    """
    import pandas as pd
    ns = list(n_list) or [report.n_trials_eff, float(report.n_trials_raw)]  # 반올림하지 않음 (DSR 이 N 에 민감)
    k = math.sqrt(periods_per_year)
    dsr, sr0 = {}, {}
    for m in var_mult:
        v = report.var_sr * m
        col = f"V×{m:g}"
        dsr[col] = [probabilistic_sharpe(report.sr, expected_max_sharpe(n, v), report.n_obs,
                                         report.skew, report.kurt) for n in ns]
        sr0[col] = [expected_max_sharpe(n, v) * k for n in ns]
    idx = pd.Index(ns, name="N")
    out = pd.DataFrame(dsr, index=idx)
    out.attrs["sr0_annual"] = {k: [float(x) for x in v] for k, v in sr0.items()}
    return out


def equity_to_returns(equity):
    """자산곡선(DataFrame, 열 = 변형) → 기간 수익률. 첫 행(NaN)은 버린다."""
    return equity.astype(float).pct_change().iloc[1:]
