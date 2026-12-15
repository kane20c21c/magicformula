#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/market_layer_signal.py — 통일장 시장 층 판정 (⑦ 운영 후보 · ⑤ 그림자, 2026-11-10 케인).

    python3 scripts/market_layer_signal.py              # LLV 코스피 200 마지막 날 기준 (휴장 가드)
    python3 scripts/market_layer_signal.py 20261109     # 특정 날짜
    python3 scripts/market_layer_signal.py --dry-run    # 저장 없이 출력만
    python3 scripts/market_layer_signal.py --confirm    # 아침 확정 배치 (08:08) — 확정 재료를 기다리다(마감 08:55) 없으면 쓰지 않고 exit 1

단계는 재료가 정한다 — 판정일의 TMI·브레드스가 모두 확정이면 '확정', 하나라도 잠정이면 '잠정'.
  19:10 저녁 판정  : 브레드스 = 와이드버스 잠정(15:33 정규장 종가), TMI = 전날 200일선 상태 유지 → 잠정
  다음 날 아침 재판정: 08:01 LLV 가 KRX 확정치(TMI·패널)와 와이드버스 확정 등락 수를 채운 뒤 → 확정
브레드스 = 와이드버스 개별 종목 (v1.1, 2026-12-10 케인 — LLV market_breadth Source=WIDE).
출력 = output/market_layer/YYYYMMDD.json
실행 = SP 저녁 체인 12단계(잠정) · 08:08 com.stolab.magicformula-market-layer-confirm(--confirm, 확정)
  아침 확정은 2026-12-15 08:40 → 08:08 (케인 — "아침 시장 판단은 빠를수록 좋다"). LLV 아침 단계가 끝나는 시각이
  KRX 응답에 따라 08:05~08:30 으로 흔들려서, 재료가 확정될 때까지 1분 간격으로 다시 읽는다 (마감 08:55 — 09:10 유스윙 전).
  환경변수 MARKET_LAYER_CONFIRM_UNTIL (HH:MM, 기본 08:55) · MARKET_LAYER_CONFIRM_POLL_SEC (기본 60).
소비자 = SP 유스윙포트(app/uswing — 다음 거래일 09:10 게이트) · 알림도 SP 가 보낸다.
재료 결측(판정일 아닌 날) = InputGapError → exit 1 (배치 실패로 드러나게).
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from market_layer import DEFAULT, judge                                   # noqa: E402
from market_layer.inputs import InputGapError, load_inputs               # noqa: E402

OUT_DIR = PROJECT_ROOT / "output" / "market_layer"
NAMES = {"p7": "⑦ C2+갭쇼크 (운영 후보)", "p5": "⑤ 갭쇼크·브레드스·평소보유 (그림자)"}


def _lab(v: bool) -> str:
    return "보유" if bool(v) else "현금"


def build_block(inp, d: pd.DataFrame) -> dict:
    day = inp.as_of
    row, prev = d.loc[day], d.loc[:day].iloc[-2]
    k, ko = float(inp.k_close.loc[day]), float(inp.k_open.loc[day])
    kp = float(inp.k_close.loc[:day].iloc[-2])
    tmi = inp.tmi.loc[day] if day in inp.tmi.index else None
    ratio = inp.ratio.loc[day] if day in inp.ratio.index else None
    tail = d.loc[:day].tail(10)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "states": {k_: _lab(row[k_]) for k_ in ("p7", "p5")},
        "prev_states": {k_: _lab(prev[k_]) for k_ in ("p7", "p5")},
        "changed": {k_: bool(row[k_] != prev[k_]) for k_ in ("p7", "p5")},
        "components": {"breadth": "상승" if row.breadth else "하락",
                       "breadth_value": None if pd.isna(row.breadth_value) else round(float(row.breadth_value), 4),
                       "breadth_band": DEFAULT.breadth_band, "c2": "보유" if row.c2 else "퇴출",
                       "gate_window": bool(row.gate_window), "shock_today": bool(row.shock), "gate_mode": bool(row["mode"])},
        "inputs": {"k200_open": round(ko, 2), "k200_close": round(k, 2), "k200_ret_pct": round((k / kp - 1) * 100, 2),
                   "k200_gap_pct": round((ko / kp - 1) * 100, 2),
                   "tmi_close": None if tmi is None or pd.isna(tmi) else round(float(tmi), 2),
                   "breadth_ratio": None if ratio is None else round(float(ratio), 4)},
        "source": inp.source,
        "recent": [{"date": t.strftime("%Y-%m-%d"), "p7": _lab(r.p7), "p5": _lab(r.p5), "breadth_value":
                    None if pd.isna(r.breadth_value) else round(float(r.breadth_value), 4)} for t, r in tail.iterrows()],
    }


CONFIRM_UNTIL = os.getenv("MARKET_LAYER_CONFIRM_UNTIL", "08:55")
CONFIRM_POLL_SEC = float(os.getenv("MARKET_LAYER_CONFIRM_POLL_SEC", "60"))


def wait_confirmed(target, until: str = None, poll: float = None, now_fn=datetime.now, sleep=time.sleep):
    """확정 재료(TMI·와이드버스 확정 브레드스)가 들어올 때까지 다시 읽는다 — (재료, 기다린 초).

    마감(until, 오늘 HH:MM)이 지나면 마지막으로 읽은 재료를 그대로 돌려준다 (호출부가 잠정이면 쓰지 않고 exit 1).
    InputGapError(지난 날 결측)는 기다려도 풀리지 않으므로 그대로 올린다.
    """
    until = until or CONFIRM_UNTIL
    poll = CONFIRM_POLL_SEC if poll is None else poll
    hh, mm = (int(x) for x in until.split(":"))
    waited = 0.0
    while True:
        inp = load_inputs(target)
        if not inp.source["provisional"]:
            return inp, waited
        now = now_fn()
        if now >= now.replace(hour=hh, minute=mm, second=0, microsecond=0):
            return inp, waited
        if waited == 0:
            print(f"… 확정 재료 기다림 (마감 {until}, {poll:.0f}초 간격) — 브레드스: {inp.source['breadth']} · TMI: {inp.source['tmi']}",
                  flush=True)
        sleep(poll)
        waited += poll


def merge_file(path: Path, stage: str, block: dict, as_of: str) -> dict:
    """같은 날 파일에 단계별 블록을 넣는다 — 잠정은 잠정 칸, 확정은 확정 칸. 둘 다 있으면 같은지 기록."""
    out = {"version": DEFAULT.version, "as_of": as_of, "provisional": None, "confirmed": None, "provisional_matches_confirmed": None}
    if path.exists():
        try:
            out.update({k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if k in out})
        except Exception:                                          # noqa: BLE001 — 깨진 파일은 새로 쓴다
            pass
    out["version"] = DEFAULT.version
    out[stage] = block
    if out["provisional"] and out["confirmed"]:
        out["provisional_matches_confirmed"] = out["provisional"]["states"] == out["confirmed"]["states"]
    return out


def main(argv: list[str]) -> int:
    args = [a for a in argv if not a.startswith("--")]; flags = {a for a in argv if a.startswith("--")}
    target = args[0] if args else None
    if target is None:
        try:
            sys.path.insert(0, str(PROJECT_ROOT.parent / "LongLiveVault"))
            from stolab_data.trading_calendar import is_trading_day
            if not is_trading_day(date.today()):
                print(f"⏸ {date.today()} 휴장일 — 시장 층 판정 skip"); return 0
        except Exception as e:                                     # noqa: BLE001
            print(f"⚠ 거래일 캘린더 확인 실패({e}) — 가드 없이 진행")
    waited = 0.0
    try:
        if "--confirm" in flags:
            inp, waited = wait_confirmed(target)
        else:
            inp = load_inputs(target)
    except InputGapError as e:
        print(f"✗ 판정 보류 — {e}"); return 1
    stage = "provisional" if inp.source["provisional"] else "confirmed"
    if "--confirm" in flags and stage != "confirmed":
        # 아침 확정 배치(08:08, 마감까지 대기) — 확정 재료가 끝내 없으면 쓰지 않는다. 덮으면 19:10 잠정 블록이 아침 잠정으로 바뀐다.
        print(f"✗ {inp.as_of:%Y-%m-%d} 확정 재료 아직 없음 ({waited:.0f}초 기다림, 마감 {CONFIRM_UNTIL}) — "
              f"브레드스: {inp.source['breadth']} · TMI: {inp.source['tmi']} (LLV 08:01 daily_update 확인)")
        return 1
    if waited:
        print(f"✓ 확정 재료 도착 — {waited:.0f}초 기다림")
    d = judge(inp.k_open, inp.k_close, inp.tmi, inp.ratio)
    block = build_block(inp, d)
    as_of = inp.as_of.strftime("%Y-%m-%d")
    print(f"통일장 시장 층 {DEFAULT.version} · {as_of} · {'잠정' if stage == 'provisional' else '확정'}")
    for k_, nm in NAMES.items():
        ch = " ← 바뀜" if block["changed"][k_] else ""
        print(f"  {nm}: {block['states'][k_]} (전날 {block['prev_states'][k_]}){ch}")
    c = block["components"]
    print(f"  브레드스 {c['breadth']} ({c['breadth_value']} / ±{c['breadth_band']}) · C2 {c['c2']} · 관문 창 {c['gate_window']}"
          f" · 오늘 쇼크 {c['shock_today']} · 관문 모드 {c['gate_mode']}")
    print(f"  재료: {inp.source['breadth']} · TMI {inp.source['tmi']}")
    if "--dry-run" in flags:
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{inp.as_of:%Y%m%d}.json"
    out = merge_file(path, stage, block, as_of)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); tmp.replace(path)
    print(f"저장: {path}" + ("" if out["provisional_matches_confirmed"] is None
                              else f" · 잠정=확정 {out['provisional_matches_confirmed']}"))
    if stage == "confirmed":
        # 확정 판정 뒤 국면 라벨 표(regime_history.parquet)도 같은 재료로 갱신한다 (2026-11-10 케인).
        # 판정 파일은 이미 저장됐으므로 표 갱신 실패는 경고만 — 유스윙포트 게이트를 막지 않는다.
        try:
            from market_layer.history import update_history
            m = update_history()
            print(f"국면 라벨 표 갱신: {m['first_date']}~{m['as_of']} {m['rows']}일 · 최신 {m['latest']['regime']}")
        except Exception as e:                                     # noqa: BLE001
            print(f"⚠ 국면 라벨 표 갱신 실패 — {type(e).__name__}: {e} (scripts/market_layer_history.py 로 다시)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
