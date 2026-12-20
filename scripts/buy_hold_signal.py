#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/buy_hold_signal.py — 신규 매수 보류 표식 일일 산출. 팩트 체인 2단계 (20:30 LLV 확정 뒤, 평일 — 옛 황금률 확정판 자리).

    python3 scripts/buy_hold_signal.py              # 패널 마지막 날짜 기준 (휴장 가드)
    python3 scripts/buy_hold_signal.py 20261218     # 특정 날짜 (가드 생략)
    python3 scripts/buy_hold_signal.py --dry-run    # 저장 없이 요약만

입력 = LLV data/ohlcv/panel.parquet (Close·High·Volume, 20:30 확정) 에서 ETF 섹터 제외 · 순위 기준집합 = LLV 유니버스(점검일 기준).
출력 = output/buy_hold/YYYYMMDD.json — 표식이 하나라도 있는 종목만 items 에 (없으면 표식 없음). 메일 없음 (소비자 = SP 선별기·테제·다각도 분석).
정의·근거 = buy_hold/config.py · README.md.
"""
from __future__ import annotations
import json, logging, sys
from datetime import date, datetime
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]; STOLAB_ROOT = PROJECT_ROOT.parent
for p in (PROJECT_ROOT, STOLAB_ROOT / "LongLiveVault"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
from buy_hold import DEFAULT, FLAGS, GRADE_ORDER, compute_events, summarize   # noqa: E402
PANEL = STOLAB_ROOT / "LongLiveVault" / "data" / "ohlcv" / "panel.parquet"
OUT_DIR = PROJECT_ROOT / "output" / "buy_hold"
log = logging.getLogger("buy_hold_signal")


def load_panel(asof=None) -> pd.DataFrame:
    p = pd.read_parquet(PANEL, columns=["Date", "Ticker", "Name", "Close", "High", "Volume"])
    p["Ticker"] = p["Ticker"].astype(str).str.zfill(6); p["Date"] = pd.to_datetime(p["Date"])
    try:
        from stolab_data.core_tickers import TICKER_LIST
        from stolab_data.extend_tickers import EXTEND_LIST
        etf = {t for t, _n, sec in list(TICKER_LIST) + list(EXTEND_LIST) if sec in DEFAULT.exclude_sectors}
    except Exception as e:                                                   # noqa: BLE001
        log.warning("섹터 목록 로드 실패(%s) — 알려진 ETF 2종만 제외", e); etf = {"102110", "252650"}
    p = p[~p["Ticker"].isin(etf)]
    if asof is not None:
        p = p[p["Date"] <= pd.Timestamp(asof)]
    days = sorted(p["Date"].unique())[-DEFAULT.history:]
    return p[p["Date"].isin(days)]


def universe_mask(dates: pd.DatetimeIndex, tickers: pd.Index) -> tuple[pd.DataFrame, str]:
    """날짜별 유니버스 소속 (점검일 기준 — 그날 종가로 확정된 명단을 그날부터)."""
    U = pd.DataFrame(False, index=dates, columns=tickers)
    try:
        from stolab_data import ticker_groups as TG
        docs = sorted(TG.list_docs("universe"), key=lambda d: str(d.get("check_date") or d.get("base_date") or ""))
    except Exception as e:                                                   # noqa: BLE001
        log.warning("유니버스 명단 로드 실패(%s) — 패널 전 종목을 기준집합으로", e); docs = []
    note = "LLV 유니버스(점검일 기준)"
    if not docs:
        U[:] = True; return U, "명단 없음 → 패널 전 종목"
    for i, d in enumerate(docs):
        start = pd.Timestamp(str(d.get("check_date") or d.get("base_date"))[:10])
        end = pd.Timestamp(str(docs[i + 1].get("check_date") or docs[i + 1].get("base_date"))[:10]) if i + 1 < len(docs) else None
        rows = (dates >= start) & ((dates < end) if end is not None else True)
        mem = [t for t in TG._members_of(d) if t in U.columns]
        U.loc[rows, mem] = True
    first = pd.Timestamp(str(docs[0].get("check_date") or docs[0].get("base_date"))[:10])
    if (dates < first).any():                                                # 첫 명단 이전 = 첫 명단으로 채움 (워밍업 구간)
        U.loc[dates < first, [t for t in TG._members_of(docs[0]) if t in U.columns]] = True
        note += f" · {first.date()} 이전은 첫 명단"
    return U, note


def build(asof=None) -> dict:
    p = load_panel(asof)
    piv = lambda c: p.pivot(index="Date", columns="Ticker", values=c).sort_index()  # noqa: E731
    C, H, V = piv("Close"), piv("High"), piv("Volume")
    U, unote = universe_mask(C.index, C.columns)
    ev = compute_events(C, H, V, U)
    day = C.index[-1]
    items = summarize(ev, day)
    names = p[p["Date"] == day].set_index("Ticker")["Name"].to_dict()
    in_u = U.loc[day]
    for tk, it in items.items():
        it["name"] = names.get(tk, ""); it["in_universe"] = bool(in_u.get(tk, False))
    covered = int(C.loc[day].notna().sum())
    counts = {g: sum(1 for it in items.values() if it["grade"] == g) for g in GRADE_ORDER}
    return {"version": DEFAULT.version, "as_of": day.strftime("%Y-%m-%d"), "generated_at": datetime.now().isoformat(timespec="seconds"),
            "window": DEFAULT.window, "universe": {"note": unote, "n": int(in_u.sum())}, "covered": covered,
            "covered_tickers": sorted(C.columns[C.loc[day].notna()].tolist()),
            "flags_def": {k: {"name": v[0], "grade": v[1], "definition": v[2], "evidence": v[3]} for k, v in FLAGS.items()},
            "counts": counts, "items": dict(sorted(items.items(), key=lambda kv: (-GRADE_ORDER[kv[1]["grade"]], kv[0])))}


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = [a for a in argv if not a.startswith("--")]; flags = {a for a in argv if a.startswith("--")}
    target = args[0] if args else None
    if target is None:
        try:
            from stolab_data.trading_calendar import is_trading_day
            if not is_trading_day(date.today()):
                print(f"⏸ {date.today()} 휴장일 — 매수 보류 표식 skip"); return 0
        except Exception as e:                                               # noqa: BLE001
            print(f"⚠ 거래일 캘린더 확인 실패({e}) — 가드 없이 진행")
    out = build(target)
    if target is None and out["as_of"] != date.today().isoformat():
        print(f"⚠ 패널 마지막 날짜 {out['as_of']} ≠ 오늘 {date.today()} — LLV 20:30 확정 전일 수 있다 (그대로 진행)")
    print(f"매수 보류 표식 {out['version']} · {out['as_of']} · 대상 {out['covered']}종목 · 유니버스 {out['universe']['n']} ({out['universe']['note']})")
    print("등급별:", out["counts"])
    by = {}
    for it in out["items"].values():
        for f in it["flags"]:
            by[f["code"]] = by.get(f["code"], 0) + 1
    print("표식별:", {k: by.get(k, 0) for k in FLAGS})
    if "--dry-run" in flags:
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{out['as_of'].replace('-', '')}.json"
    tmp = path.with_suffix(".json.tmp"); tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); tmp.replace(path)
    print(f"저장: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
