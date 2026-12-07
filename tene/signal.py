"""테느포트 일일 신호 — t 장 마감(20:30 LLV 확정) 피처 → 분기 모델 ENS → 거래대금 상위 300 ∩ 유니버스 안 순위 (케인 2026-12-07).

매매 규칙(10/30)은 가상포트(SP)가 적용한다 — 여기서는 순위만 낸다:
  다음 거래일 09:00 시가에 순위 ≤ 10 중 미보유 종목을 사고, 보유 중 순위 > 30(또는 목록 밖) 종목을 판다.
모집단 = LLV groups/top300 (적용일 기준) · 고르는 범위 = 그중 LLV 유니버스(적용일 기준) 멤버.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import features as TF
from . import model as TM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "output" / "signals_tene"
N_BUY, N_KEEP = 10, 30
RULE = f"거래대금 상위 300 ∩ 유니버스 안 순위 — 다음 거래일 시가: 순위 ≤ {N_BUY} 매수(미보유) · 순위 > {N_KEEP} 매도"


def _tg():
    if str(TF.LLV_ROOT) not in sys.path:
        sys.path.insert(0, str(TF.LLV_ROOT))
    from stolab_data import ticker_groups
    return ticker_groups


def _names(tickers, day: pd.Timestamp) -> dict:
    p = pd.read_parquet(TF.DATA / "ohlcv" / "panel.parquet", columns=["Date", "Ticker", "Name"],
                        filters=[("Date", ">=", day - pd.Timedelta(days=10)), ("Date", "<=", day)])
    p["Ticker"] = p.Ticker.astype(str).str.zfill(6)
    return p.dropna(subset=["Name"]).sort_values("Date").groupby("Ticker").Name.last().reindex(list(tickers)).fillna("").to_dict()


def build_signal(day) -> dict:
    day = pd.Timestamp(day).normalize()
    tg = _tg()
    top = tg.get_group("top300", day)
    uni = tg.get_universe(day)
    if top is None:
        raise RuntimeError(f"{day.date()} 에 적용되는 거래대금 상위 300 명단 없음 (LLV groups/top300_*)")
    if uni is None:
        raise RuntimeError(f"{day.date()} 에 적용되는 유니버스 명단 없음 (LLV groups/universe_*)")
    mem300, memu = set(top["members"]), set(uni["members"])
    F = TF.build(end=day, members={day: mem300}, out_dates=[day])
    if F.empty:
        raise RuntimeError(f"{day.date()} 피처 행 없음 — 패널에 그날 행이 있는가")
    meta = TM.pick_version(day)
    S = TM.score(F, meta=meta).merge(F[["date", "ticker", "sector", "market"]], on=["date", "ticker"])
    E = S[S.ticker.isin(memu)].sort_values("ENS", ascending=False).reset_index(drop=True)
    E["rank"] = range(1, len(E) + 1)
    nm = _names(E.ticker, day)
    rows = [{"rank": int(r.rank), "ticker": r.ticker, "name": nm.get(r.ticker, ""), "sector": r.sector if isinstance(r.sector, str) else "",
             "market": r.market if isinstance(r.market, str) else "", "ens": round(float(r.ENS), 6)} for r in E.itertuples()]
    missing = sorted(mem300 - set(F.ticker))
    return {
        "kind": "tene_signal", "date": str(day.date()), "rule": RULE, "n_buy": N_BUY, "n_keep": N_KEEP,
        "model_version": meta["version"], "model_fs": meta["fs"], "model_train_end": meta["train_end"],
        "top300_effective": top.get("effective_date"), "universe_effective": uni.get("effective_date"),
        "universe_rule": uni.get("rule_version", "v1"),
        "n_top300": len(mem300), "n_scored": int(len(F)), "n_pickable": len(rows),
        "top300_without_features": missing,          # 와이드버스 밖(편입 전)·거래정지·최근 가격제한 밖 — 백분위 기준 집합에서 빠짐
        "top10": [r["ticker"] for r in rows[:N_BUY]],
        "ranks": rows,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def save(sig: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"{sig['date'].replace('-', '')}.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sig, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)
    return p


def load(day) -> dict | None:
    p = OUT_DIR / f"{pd.Timestamp(day).strftime('%Y%m%d')}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


__all__ = ["build_signal", "save", "load", "OUT_DIR", "N_BUY", "N_KEEP", "RULE"]
