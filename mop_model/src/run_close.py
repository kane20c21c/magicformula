# -*- coding: utf-8 -*-
"""
run_close.py — 유데이 UD4 신호: v3 를 **15:3x 정규장 재료**로 계산 (2026-12-21 케인)
==================================================================================
UD4 = 이 신호의 상위 10 (p ≥ 0.925) 을 시간외 종가(15:40~16:00 = 정규장 종가)에 사서 다음 날 시가에 판다.
SP 유데이 그림자 UD4 가 읽는다 (게이트 없음). 근거: SP reports/uday_tune (Q1~Q4, 2026-12-21).

19:10 run_daily --variant v3 와 같은 모델·같은 피처(BG1MDpc 99)·같은 유니버스(day_universe) — 다른 것은 오늘 행 재료뿐:
  가격 OHLC  = 15:33 애프터 스냅샷 reg/J (= KRX 공식 정규장 종가)   ← 19:10 은 애프터 진행 중 가격이 섞인 KIS 일봉
  거래량·대금 = 15:33 reg/UN (정규장까지)                              ← 19:10 은 19:00 까지 누적
  당일 수급   = 15:37 LLV close_supply (정규장 순매수 금액)            ← 19:10 과 같은 값
  시장 층     = LLV KOSPI200 오늘 행(15:37 upsert) · 브레드스 잠정치(15:37) · TMI 전날 — 19:10 과 같은 원천
과거 이력은 LLV 저장값 그대로 (학습 데이터 = run_daily 와 같다). 오늘 행의 지표만 LLV 공식(compute_indicators_frame)으로 계산한다.
운영 산출물(build/·output/signals*)은 건드리지 않는다 — output/signals_v3_close 에만 쓴다.

사용:
  python3 run_close.py                          # 운영 (launchd 15:39 — LLV 15:37 수급 파일을 최대 6분 기다린다)
  python3 run_close.py --date 2026-12-18 --snapshot <스냅샷.parquet> --supply-from-panel --no-wait --signal-dir /tmp/x
                                                # 과거 날짜 재현 (수급 = 패널 저장값)
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg
import features_v3 as F3
from build_panel import build_panel
from build_features import build_features
from model import fit_predict
import day_universe as DU
from run_daily import resolve_profile, _num

KST = timezone(timedelta(hours=9))
sys.path.insert(0, cfg.LLV_PATH)
from stolab_data.data_service import compute_indicators_frame, get_close_supply  # noqa: E402
from stolab_data import is_trading_day  # noqa: E402
from stolab_data import aftermarket_store as AMS  # noqa: E402

SIGNAL_DIR = os.path.join(cfg.BASE_DIR, "output", "signals_v3_close")
PX_BASE = ["Date", "Ticker", "Name", "Open", "High", "Low", "Close", "Volume", "Amount",
           "MarketCap", "ListShrs", "Inst_Net", "Foreign_Net", "Retail_Net"]
SUPPLY = ["Inst_Net", "Foreign_Net", "Retail_Net"]
MIN_BAR_COVER = 0.8
MIN_SUPPLY_COVER = 0.8
NAN_ALERT_GAP = 0.20        # 오늘 빈 비율이 학습 기간보다 이만큼(20%p) 이상 높은 피처만 경고 — 구조적으로 비는 피처(sdrv_speed ~54%)는 걸리지 않게


def _market_nan_expected(today: pd.DataFrame, c: str) -> bool:
    """시장 드라이브 피처가 정의상 비는 날인가 (features_v3.drive_cols — 코스피200 한 줄 값).
    m_drv_speed = 드라이브 2일째부터만 값 (|m_drv_len| < 2 = 방향이 바뀐 첫날 · 보합) ·
    m_drv_gap = 보합(len 0)이거나 누적 로그수익 |log(1+size)| ≤ 1e-4 이면 빈다. 그 밖의 시장 피처는 늘 값이 있어야 한다."""
    if c not in ("m_drv_speed", "m_drv_gap") or "m_drv_len" not in today.columns:
        return False
    ln = pd.to_numeric(today["m_drv_len"], errors="coerce")
    if ln.isna().any():                                   # 시장 행 자체가 없다 → 정의상 빈 게 아니다
        return False
    if c == "m_drv_speed":
        return bool((ln.abs() < 2).all())
    sz = pd.to_numeric(today.get("m_drv_size"), errors="coerce") if "m_drv_size" in today.columns else None
    if (ln == 0).all():
        return True
    return sz is not None and sz.notna().all() and bool((np.log1p(sz).abs() <= 1e-4).all())


def nan_alerts(train: pd.DataFrame, today: pd.DataFrame, cols, gap: float = NAN_ALERT_GAP) -> dict:
    """{피처: {"today": 오늘 빈 비율, "train": 학습 기간 빈 비율}} — 재료가 빠진 것으로 보이는 피처만.
    UD4 는 오늘 행을 15:3x 재료로 따로 만들기 때문에 재료가 빠지는 사고(예: 수급 통째 누락)를 여기서 잡는다. SP /uday 표에 ⚠ 로 보인다.
      · 종목 피처: 오늘 빈 비율이 학습 기간보다 gap 이상 높을 때 (구조적으로 비는 sdrv_speed ~54% 는 안 걸린다)
      · 시장 피처(features_v3.MCOL — 그날 모든 종목이 같은 값이라 하루 빈 비율이 0% 아니면 100%): 오늘 값이 비었고
        그날 정의상 비는 날이 아닐 때 (2026-12-23 케인 — 코스피200 방향이 바뀐 첫날마다 m_drv_speed 가 100% 로 헛경고였다)."""
    mset = set(F3.MCOL)
    out = {}
    for c in cols:
        td, tr = float(today[c].isna().mean()), float(train[c].isna().mean())
        if c in mset:
            if td > 0 and not _market_nan_expected(today, c):
                out[c] = {"today": round(td, 3), "train": round(tr, 3)}
        elif td - tr >= gap:
            out[c] = {"today": round(td, 3), "train": round(tr, 3)}
    return out


def _wait_supply(today, wait_sec):
    t_end = time.time() + wait_sec
    while True:
        s = get_close_supply(today)
        if not s.empty or time.time() >= t_end:
            return s
        time.sleep(10)


def today_rows(px_hist, today, snapshot=None, supply_from_panel=False, wait_sec=300):
    """오늘 행 [PX_BASE] — 정규장 일봉(15:33 스냅샷) + 당일 수급. (rows, 재료 메타)"""
    bar = AMS.get_regular_session_bar(today.strftime("%Y%m%d"), path=Path(snapshot) if snapshot else None)
    if bar.empty:
        raise SystemExit(f"[close] {today.date()} 15:33 스냅샷(reg) 없음 — 중단")
    bar["Ticker"] = bar.Ticker.astype(str).str.zfill(6)
    names = px_hist.sort_values("Date").groupby("Ticker").Name.last()
    eligible = sorted(px_hist.Ticker.unique())
    bar = bar[bar.Ticker.isin(eligible)].copy()
    if len(bar) < MIN_BAR_COVER * len(eligible):
        raise SystemExit(f"[close] 스냅샷 부족 {len(bar)}/{len(eligible)} — 중단")
    bar["Date"] = today
    bar["Name"] = bar.Ticker.map(names)
    bar["MarketCap"] = np.nan; bar["ListShrs"] = np.nan        # build_panel 이 ListShrs ffill × Close 로 채운다
    if supply_from_panel:                                         # 과거 날짜 재현 전용 — 그날 패널 저장값
        sup = pd.read_parquet(cfg.CORE, columns=["Date", "Ticker"] + SUPPLY)
        sup = pd.concat([sup, pd.read_parquet(cfg.EXTEND, columns=["Date", "Ticker"] + SUPPLY)])
        sup = sup[pd.to_datetime(sup.Date) == today]
    else:
        sup = _wait_supply(today, wait_sec)
    sup = sup.assign(Ticker=sup.Ticker.astype(str).str.zfill(6)).drop_duplicates("Ticker", keep="last").set_index("Ticker")
    for c in SUPPLY:
        bar[c] = bar.Ticker.map(sup[c]) if c in sup.columns else np.nan
    cover = float(bar[SUPPLY].notna().any(axis=1).mean())
    meta = {"bar_n": int(len(bar)), "eligible_n": len(eligible), "supply_cover": round(cover, 4),
            "supply_source": "panel(재현)" if supply_from_panel else "LLV close_supply 15:37"}
    if cover < MIN_SUPPLY_COVER:
        raise SystemExit(f"[close] 당일 수급 {cover*100:.1f}% — 기준 {MIN_SUPPLY_COVER*100:.0f}% 미만, 중단 (수급 없는 신호는 내지 않는다)")
    return bar[PX_BASE], meta


def close_signal(today=None, use_ensemble=True, save=True, signal_dir=None, snapshot=None,
                 supply_from_panel=False, wait_sec=300):
    t0 = time.time()
    today = pd.Timestamp(today) if today else pd.Timestamp(datetime.now(KST).date())
    if not is_trading_day(today.date()):
        print(f"[close] {today.date()} 휴장일 — 종료"); return None
    prof = resolve_profile(cfg.TARGET, "v3")

    # 1) LLV 이력 (오늘 이후 행 제거 — 과거 날짜 재현에서도 그날 정보만)
    px = pd.concat([pd.read_parquet(cfg.CORE), pd.read_parquet(cfg.EXTEND)], ignore_index=True)
    px["Ticker"] = px.Ticker.astype(str).str.zfill(6); px["Date"] = pd.to_datetime(px.Date)
    px = px[px.Date < today].copy()

    # 2) 오늘 행 + 지표 (오늘 행만 채택 — 이력은 LLV 저장값)
    tr, rmeta = today_rows(px, today, snapshot, supply_from_panel, wait_sec)
    base = pd.concat([px.reindex(columns=PX_BASE), tr], ignore_index=True)
    calc = compute_indicators_frame(base)
    trow = calc[pd.to_datetime(calc.Date) == today]
    allpx = pd.concat([px, trow], ignore_index=True)
    print(f"[close] 오늘 행 {len(trow)}종목 · 수급 {rmeta['supply_cover']*100:.1f}% · {time.time()-t0:.0f}초")

    # 3) 패널 → 피처 → v3 (시장·YZ 는 LLV 원천을 읽는 _llv_px 에 오늘 행을 얹어 준다 — 19:10 에는 LLV 에 오늘 행이 있다)
    orig = F3._llv_px
    def _llv_px_today(cols):
        a = orig(cols); a = a[a.Date < today]
        b = trow.reindex(columns=cols).copy(); b["Date"] = pd.to_datetime(b.Date); b["Ticker"] = b.Ticker.astype(str).str.zfill(6)
        return pd.concat([a, b], ignore_index=True).drop_duplicates(["Date", "Ticker"], keep="last")
    F3._llv_px = _llv_px_today
    try:
        panel = build_panel(px=allpx, save=False, day_universe=True, today=today)
        feat = build_features(panel_df=panel, save=False)
        tdays = sorted(set(pd.to_datetime(px.Date.unique())) | {today})
        cal = F3.calendar_frame(feat.Date.unique(), trading_days=tdays)
        d = F3.add_v3(feat, as_of=today, cal=cal)
    finally:
        F3._llv_px = orig
    cols = F3.v3_cols(json.load(open(cfg.COLS_JSON)))
    lack = [c for c in cols if c not in d.columns]
    if lack:
        raise SystemExit(f"[close] 피처 누락 {lack[:5]}")

    # 4) 학습(어제까지) + 오늘 점수 — run_daily.signal 과 같은 함수
    days = np.sort(d.Date.unique()); prior = days[days < np.datetime64(today)]
    train = d[d.Date <= prior[-1]]; score = d[d.Date == np.datetime64(today)].copy()
    if score.empty:
        raise SystemExit(f"[close] {today.date()} 점수 행 없음")
    scores, meta = fit_predict(train, score, cols, cfg.TARGET, use_ensemble, return_meta=True)
    score["p"] = scores.values
    score = score.sort_values("p", ascending=False).reset_index(drop=True)
    score["rank"] = np.arange(1, len(score) + 1)
    meta["elapsed_sec"] = round(time.time() - t0, 1)
    alerts = nan_alerts(train, score, cols)

    doc = {
        "schema_version": cfg.SCHEMA_VERSION,
        "strategy_id": prof["strategy_id"] + "_close",
        "model_version": prof["model_version"] + "+close",
        "target": cfg.TARGET, "variant": "v3_close",
        "as_of": str(today.date()),
        "generated_at": datetime.now(KST).isoformat(timespec="seconds"),
        "top_k": int(prof["top_k"]), "universe_count": int(len(score)),
        "port_version": cfg.DAY_PORT_VERSION,
        "universe_rule": DU.RULE_ID if str(today.date()) >= DU.ACTIVE_FROM else "LLV 멤버 전체 (규칙 적용 전)",
        "inputs": {**rmeta, "price": "15:33 reg/J (정규장 종가)", "volume": "15:33 reg/UN",
                   "feature_nan_alerts": alerts, "nan_alert_gap": NAN_ALERT_GAP},
        "train_meta": meta,
        "ranking": [{"rank": int(r["rank"]), "ticker": str(r["Ticker"]), "name": r["Name"], "sector_top": r["sector_top"],
                     "close": _num(r["Close"]), "p": round(float(r["p"]), 6), "is_halt": bool(r["is_halt"])}
                    for _, r in score.iterrows()],
    }
    if save:
        out_dir = signal_dir or SIGNAL_DIR
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, f"signal_{today.date()}.json")
        for p in (out, os.path.join(out_dir, "signal_latest.json")):
            with open(p, "w", encoding="utf-8") as f:
                json.dump(doc, f, ensure_ascii=False, indent=1)
        print(f"[close] → {out}")
    print(f"\n=== {today.date()} UD4 신호 (v3 · 15:3x 정규장 재료) ===")
    for r in doc["ranking"][:10]:
        print(f"{r['rank']:>3} {str(r['name'])[:14]:<14} {str(r['sector_top'])[:10]:<10} {r['close'] or 0:>10,.0f} {r['p']:>7.3f}")
    if alerts:
        print(f"⚠ 학습 기간보다 {NAN_ALERT_GAP*100:.0f}%p 이상 더 빈 피처 (오늘 / 학습): "
              + ", ".join(f"{c} {v['today']*100:.0f}% / {v['train']*100:.0f}%" for c, v in alerts.items()))
    print(f"소요 {meta['elapsed_sec']}초 / 학습 {meta.get('train_rows'):,}행")
    return doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--lgbm-only", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--signal-dir", default=None)
    ap.add_argument("--snapshot", default=None, help="애프터 스냅샷 parquet (기본 LLV 정본) — 재현·테스트용")
    ap.add_argument("--supply-from-panel", action="store_true", help="당일 수급을 패널 저장값으로 (과거 날짜 재현 전용)")
    ap.add_argument("--no-wait", action="store_true", help="LLV 수급 파일을 기다리지 않음")
    a = ap.parse_args()
    close_signal(a.date, use_ensemble=not a.lgbm_only, save=not a.no_save, signal_dir=a.signal_dir,
                 snapshot=a.snapshot, supply_from_panel=a.supply_from_panel, wait_sec=0 if a.no_wait else 360)


if __name__ == "__main__":
    main()
