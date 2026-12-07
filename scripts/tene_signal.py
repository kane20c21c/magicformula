#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/tene_signal.py — 테느포트 일일 신호. 팩트 체인 14단계 (20:30 LLV 확정 뒤, 평일 — 케인 2026-12-07).

    python3 scripts/tene_signal.py              # 오늘 (휴장·패널 미갱신이면 건너뜀, exit 0)
    python3 scripts/tene_signal.py 20261204     # 특정 날짜 (가드 생략)
    python3 scripts/tene_signal.py --dry-run    # 저장 없이 상위 15 출력

입력 = LLV 패널·month_end·dart_annual·krx_sector_members·issue_status·groups (읽기 전용) + tene/models 분기 모델.
출력 = output/signals_tene/YYYYMMDD.json — 고를 수 있는 종목 전부의 순위·ENS (매매는 SP 테느포트 가상포트가 다음 날 시가에).
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from tene import features as TF, signal as TS  # noqa: E402

KST = timezone(timedelta(hours=9))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("date", nargs="?")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.date:
        day = pd.Timestamp(a.date)
    else:
        today = pd.Timestamp(datetime.now(KST).date())
        last = pd.read_parquet(TF.DATA / "ohlcv" / "tickers" / "KOSPI200.parquet", columns=["Date"]).Date.max()
        if pd.Timestamp(last).normalize() != today:
            print(f"오늘({today.date()}) 지수 행 없음(마지막 {pd.Timestamp(last).date()}) — 휴장 또는 LLV 미갱신, 건너뜀")
            return 0
        day = today
    sig = TS.build_signal(day)
    print(f"[테느포트] {sig['date']} · 모델 {sig['model_version']} (학습 끝 {sig['model_train_end']}) · "
          f"상위 300 {sig['n_top300']} 중 피처 {sig['n_scored']} · 고를 수 있음 {sig['n_pickable']} (유니버스 {sig['universe_rule']})")
    if sig["top300_without_features"]:
        print(f"  ⚠ 피처 없는 상위 300 종목 {len(sig['top300_without_features'])}: {sig['top300_without_features'][:15]}")
    for r in sig["ranks"][:15]:
        print(f"  {r['rank']:>2} {r['ticker']} {r['name']:<14} {r['sector']:<14} ENS {r['ens']:.3f}")
    if not a.dry_run:
        print("→", TS.save(sig))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
