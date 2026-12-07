"""테느포트 모델 — 저장된 분기 모델 4개로 점수(ENS)를 낸다 (케인 2026-12-07).

모델 = tene/models/tene_<YYYY>Q<n>/ (연구 xs_horizon/train_tene_models.py 가 만들어 커밋 — 운영은 이 폴더만 읽는다).
ENS = 4개 모델 예측의 같은 날 백분위 평균. 쓸 모델 = as_of 날짜에 적용되는 가장 늦은 분기 (meta.fs ≤ as_of).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent / "models"


def list_versions() -> list[dict]:
    out = []
    for d in sorted(MODELS_DIR.glob("tene_*Q*")):
        f = d / "meta.json"
        if f.exists():
            m = json.loads(f.read_text(encoding="utf-8"))
            m["_dir"] = d
            out.append(m)
    return sorted(out, key=lambda m: m["fs"])


def pick_version(as_of) -> dict:
    day = str(pd.Timestamp(as_of).date())
    vs = [m for m in list_versions() if m["fs"] <= day]
    if not vs:
        raise FileNotFoundError(f"{day} 에 쓸 테느포트 모델 없음 ({MODELS_DIR})")
    return vs[-1]


def load(meta: dict) -> dict[str, lgb.Booster]:
    return {k: lgb.Booster(model_file=str(Path(meta["_dir"]) / f"{k}.txt")) for k in meta["models"]}


def score(F: pd.DataFrame, as_of=None, meta: Optional[dict] = None) -> pd.DataFrame:
    """F = tene.features.build 결과 (date · ticker · 피처). 반환 = F 에 모델별 예측·ENS 를 붙인 표."""
    meta = meta or pick_version(as_of if as_of is not None else F["date"].max())
    feats = meta["features"]
    missing = [c for c in feats if c not in F.columns]
    if missing:
        raise ValueError(f"피처 없음: {missing}")
    out = F[["date", "ticker"]].copy()
    X = F[feats].astype("float64")
    for k, b in load(meta).items():
        out[k] = b.predict(X)
        out[k + "_p"] = out.groupby("date")[k].rank(pct=True)
    out["ENS"] = out[[k + "_p" for k in meta["models"]]].mean(axis=1)
    out.attrs["model_version"] = meta["version"]
    return out


__all__ = ["list_versions", "pick_version", "load", "score", "MODELS_DIR"]
