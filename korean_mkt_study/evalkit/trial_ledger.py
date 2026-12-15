"""trial_ledger.py — 백테스트 '시도 기록부'. 돌린 변형을 빠짐없이 한 줄씩 쌓는다.

왜: 규칙 하나를 채택하기까지 몇 개의 변형을 돌렸는지가 남지 않으면, 채택안의 성과에서
    '여러 번 고른 운' 몫을 깎을 수 없다 (Deflated Sharpe 의 N). 노트에는 이긴 변형 위주로 남는다.

형식: JSON Lines (한 줄 = 한 시도), 추가만 하고 고치지 않는다.
  ts        기록 시각 (KST ISO)
  family    규칙 계열 — 같은 질문을 두고 경쟁한 변형들의 묶음 (예: "swing.exit")
  study     연구 회차 (예: "K1-2026-10-26")
  variant   변형 이름 (예: "v1237-high-close_confirm_next_open")
  params    변형 파라미터 dict
  window    [시작일, 종료일]
  universe  유니버스 이름
  metrics   총수익·샤프·MDD·거래수 등 dict (자유)
  n_obs, sr, skew, kurt   일간 수익률 통계 (DSR 재료, record_equity 가 채움)
  returns_path            일간 수익률 저장 위치 (있으면 나중에 상관·DSR 재계산 가능)
  script, git             재현 정보
  note                    한 줄 메모

사용 예
  from trial_ledger import TrialLedger
  led = TrialLedger("out/trial_ledger.jsonl")
  led.record_equity(family="swing.exit", study="K1-2026-10-26", variant="v1238",
                    params={"stop_mode": "close"}, equity=res["equity"], window=("2024-01-02", "2026-08-31"),
                    universe="swing44", returns_dir="out/trial_returns")
  led.count("swing.exit")            # 지금까지 이 계열에서 돌린 시도 수

git 해시: 주지 않으면 script 가 있는 폴더의 저장소 HEAD, script 가 없으면 git_cwd(없으면 현재 폴더).
  → SP 연구 스크립트가 부르면 SP 커밋이 찍힌다 (재현에 필요한 것이 그 스크립트의 커밋이므로).

2026-12-15 저장소 반영 시 수정: 패키지 상대 import · numpy 배열/불리언 직렬화 · git 해시 위치.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

try:  # MF korean_mkt_study/evalkit 패키지 안
    from .deflated_sharpe import sharpe_ratio, skew_kurt
except ImportError:  # 파일 하나만 복사해 쓸 때
    from deflated_sharpe import sharpe_ratio, skew_kurt

KST = timezone(timedelta(hours=9))


def _git_head(cwd: Optional[Path] = None) -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if hasattr(x, "isoformat"):
        return x.isoformat()
    if isinstance(x, Path):
        return str(x)
    return x


@dataclass
class TrialLedger:
    path: Path

    def __post_init__(self):
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ── 쓰기 ────────────────────────────────────────────────────────────
    def log(self, *, family: str, study: str, variant: str, params: dict | None = None,
            window: Iterable | None = None, universe: str | None = None,
            metrics: dict | None = None, n_obs: int | None = None, sr: float | None = None,
            skew: float | None = None, kurt: float | None = None,
            returns_path: str | None = None, script: str | None = None,
            git: str | None = None, note: str | None = None,
            git_cwd: str | Path | None = None) -> dict:
        if git is None:
            if script and Path(script).exists():
                git_cwd = Path(script).resolve().parent
            git = _git_head(Path(git_cwd) if git_cwd else None)
        row = {
            "ts": datetime.now(KST).isoformat(timespec="seconds"),
            "family": family, "study": study, "variant": variant,
            "params": params or {}, "window": list(window) if window else None,
            "universe": universe, "metrics": metrics or {},
            "n_obs": n_obs, "sr": sr, "skew": skew, "kurt": kurt,
            "returns_path": returns_path, "script": script,
            "git": git, "note": note,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
        return row

    def record_equity(self, *, equity, family: str, study: str, variant: str,
                      returns_dir: str | Path | None = None, **kw) -> dict:
        """자산곡선(pandas Series, 날짜 인덱스)에서 일간 수익률 통계를 계산해 기록.
        returns_dir 를 주면 수익률을 parquet(없으면 csv)로 저장하고 경로를 남긴다."""
        import pandas as pd
        eq = pd.Series(equity).astype(float).dropna()
        r = eq.pct_change().dropna()
        g3, g4 = skew_kurt(r.to_numpy())
        rpath = None
        if returns_dir is not None:
            d = Path(returns_dir); d.mkdir(parents=True, exist_ok=True)
            safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{study}__{variant}")
            try:
                rpath = d / f"{safe}.parquet"; r.rename("ret").to_frame().to_parquet(rpath)
            except Exception:
                rpath = d / f"{safe}.csv"; r.rename("ret").to_csv(rpath)
            rpath = str(rpath)
        metrics = dict(kw.pop("metrics", {}) or {})
        metrics.setdefault("total_return", float(eq.iloc[-1] / eq.iloc[0] - 1.0) if len(eq) > 1 else None)
        metrics.setdefault("mdd", float((eq / eq.cummax() - 1.0).min()) if len(eq) > 1 else None)
        return self.log(family=family, study=study, variant=variant, metrics=metrics,
                        n_obs=int(len(r)), sr=sharpe_ratio(r.to_numpy()), skew=g3, kurt=g4,
                        returns_path=rpath, **kw)

    # ── 읽기 ────────────────────────────────────────────────────────────
    def rows(self, family: str | None = None, study: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if family and r.get("family") != family:
                    continue
                if study and r.get("study") != study:
                    continue
                out.append(r)
        return out

    def count(self, family: str, study: str | None = None, unique_variants: bool = True) -> int:
        """시도 수. unique_variants=True 면 같은 (study, variant) 재실행은 1회로 센다."""
        rs = self.rows(family, study)
        if unique_variants:
            return len({(r["study"], r["variant"]) for r in rs})
        return len(rs)

    def table(self, family: str | None = None):
        """pandas DataFrame 으로 (metrics 는 펼침)."""
        import pandas as pd
        rs = self.rows(family)
        if not rs:
            return pd.DataFrame()
        df = pd.json_normalize(rs)
        return df
