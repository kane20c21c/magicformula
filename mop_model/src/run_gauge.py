# -*- coding: utf-8 -*-
"""
run_gauge.py — 15:10 잠정 섹터 오버나이트 게이지 (Kane 지시 2026-07-30)
========================================================================
장 마감 전(15:10) 현재가를 **임시 종가**로 주입해 MOp 챔피언 모델을 그대로
돌리고, Kane 지정 섹터 세트(gauge_config.SECTOR_SETS)별로 갭1(익일시가/당일종가)
상대 상승확률의 **지정 가중평균**(Kane 고정가중)을 계산해 15:15 메일+푸시로 보고한다.

파이프라인 (전부 인메모리 — 운영 산출물 무오염):
  1) LLV core+extend 로드, 당일 행 제거 (있다면)
  2) KIS 잠정 스냅샷 (data_service.fetch_today_ohlcv_snapshot, ~195종목 ≈ 80초)
  3) LLV 지표 37컬럼 재계산 (data_service.compute_indicators_frame, ≈ 10초)
  4) build_panel(px=..., save=False) → build_features(panel_df=..., save=False)
  5) v3 피처 → 학습(어제까지) → 당일 잠정 행 스코어 (run_daily --variant v3 와 같은 피처·목표·모델)
  6) 세트별 지정 가중평균 p → output/gauge/gauge_YYYY-MM-DD.json + 메일/푸시

⚠ 잠정치 한계 (설계 전제 — Kane 인지):
  - 15:10 가격은 동시호가(15:20~15:30) 미반영. 거래량도 당일 누적 중간값.
  - 모델은 확정 종가로 학습됐으므로 이 확률은 잠정 게이지다.
  - **정본 신호는 19:10 run_daily --variant v3** (유데이 UD1) — 매수 판단은 그쪽이 소유.
  - p 는 절대확률이 아니라 유니버스 내 상대 백분위 (0.5 = 시장 중앙).

⚠ 2026-12-21 케인 — **데이포트 v3 모델(BG1MDpc 99, 19:10 유데이 UD1 과 같은 피처)로 점수를 낸다** (종전 v1 CHAMPION 148).
  v3 의 오늘 행 재료 중 15:10 에 LLV 에 없는 것은 메모리에서만 채운다 (run_close.py UD4 와 같은 방식):
    YZ_20·60      — 15:10 스냅샷으로 다시 계산한 오늘 값
    휴장 달력 2   — 오늘을 넣은 거래일 목록
    시장 10       — 15:10 KIS 코스피200 지수를 오늘 잠정 행으로 얹어 ⑦·⑤·C2·관문·코스피 드라이브 계산 (케인 (가)).
                    중형 TMI 와 브레드스 비율은 오늘 값이 없어 상태를 전날대로 잇고,
                    m_breadth 값은 전날 값으로 채운다 (케인 (가-1)) — 영향은 gauge_breadth_track 이 날마다 잰다.
                    코스피200 조회가 실패하면 시장 10 전체를 전날 값 그대로 쓴다 (doc market_today.source 에 표시).
    m_rv18        — 15:10 스냅샷의 오늘 시가로 어제 밤 갭까지 (스냅샷은 유니버스만 — 19:10 은 와이드버스 전체 평균)

⚠ 2026-12-17 케인 — **유니버스 기준으로 학습·판정한다** (종전 와이드버스 전체).
  스냅샷은 오늘의 유니버스 멤버만 받고, build_panel(day_universe=True, today=…) 로
  19시 데이포트 v1 과 같은 멤버십(LLV ticker_groups 규칙)으로 거른다.
  세트 종목이 유니버스 밖이면 그 종목은 빠지고 가중치는 남은 종목에 재분배된다
  (JSON set_members_outside_universe 에 기록).

사용:
  python3 run_gauge.py                     # 운영 (launchd 15:10)
  python3 run_gauge.py --no-notify         # 계산만 (테스트)
  python3 run_gauge.py --date 2026-07-30   # 날짜 지정 (장후 검증용)
  python3 run_gauge.py --lgbm-only         # 속도 (CatBoost 생략)
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd

import config as cfg
import gauge_config as gcfg
from build_panel import build_panel
from build_features import build_features
from model import fit_predict

KST = timezone(timedelta(hours=9))

# LLV 진입점 (data_service 단일 진입점 원칙)
sys.path.insert(0, cfg.LLV_PATH)
from stolab_data.data_service import (      # noqa: E402
    fetch_today_ohlcv_snapshot, compute_indicators_frame,
)
from stolab_data import is_trading_day      # noqa: E402

GAUGE_DIR = os.path.join(cfg.BASE_DIR, "output", "gauge")

# 잠정 스냅샷 입력 컬럼 (지표는 전량 재계산하므로 제외하고 넘긴다)
_PX_BASE_COLS = ["Date", "Ticker", "Name", "Open", "High", "Low", "Close",
                 "Volume", "Amount", "MarketCap", "ListShrs",
                 "Inst_Net", "Foreign_Net", "Retail_Net"]


def _num(x):
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def _load_universe():
    """core+extend 이력 + 유니버스 티커 목록 (ETF/우선주 제외) + 이름 정본."""
    from classification import load_classification       # LLV 분류 + sector_overrides.json (2026-11-03)
    j = load_classification()
    sec = {t: v["sector"] for t, v in j.items()}
    names = {t: v["name"] for t, v in j.items()}
    core = pd.read_parquet(cfg.CORE)
    ext = pd.read_parquet(cfg.EXTEND)
    px = pd.concat([core, ext], ignore_index=True)
    px["Ticker"] = px.Ticker.astype(str).str.zfill(6)
    tickers = sorted(t for t in px.Ticker.unique()
                     if sec.get(t) and sec[t] not in cfg.DROP_SUBSECTORS)
    return px, tickers, names


def _k200_now(today):
    """15:10 KIS 코스피200 현재 지수 → [Date, Open, Close] 1행. 실패하면 None."""
    try:
        from stolab_data.kis_fetcher import fetch_index_today
        k = fetch_index_today("KOSPI200")
    except Exception as e:
        print(f"[gauge] ⚠ 코스피200 조회 실패: {type(e).__name__}: {e}")
        return None
    if k is None or k.empty:
        return None
    o, c = _num(k.iloc[0].get("Open")), _num(k.iloc[0].get("Close"))
    if not o or not c:
        return None
    return pd.DataFrame({"Date": [today], "Open": [o], "Close": [c]})


def _market_label(attrs: dict, k200_now: float) -> str:
    """시장 10 의 실제 재료 출처 문구 — market_frame 이 남긴 attrs 로 만든다 (고정 문구 금지: 16:35 처럼
    LLV 에 그날 코스피200·잠정 브레드스가 이미 있는 시각엔 15:10 과 출처가 다르다)."""
    src = attrs.get("inputs_source") or {}
    k = src.get("k200", "")
    parts = [f"KIS 코스피200 {k200_now:,.2f} 잠정" if "잠정" in k else "코스피200 LLV 그날 행"]
    carried = attrs.get("breadth_carried_from")
    parts.append(f"m_breadth 전날({carried}) 값 · 브레드스 상태 전날 유지" if carried
                 else f"브레드스 {src.get('breadth', '—')}")
    parts.append(f"중형TMI {src.get('tmi', '—')}")
    return " · ".join(parts)


def _market_today(F3, today, trow, k200=None):
    """(시장 10 프레임, 출처 문구). 코스피200 잠정 행으로 오늘 판정 — 실패하면 전날 값을 오늘에 그대로."""
    k200 = k200 if k200 is not None else _k200_now(today)
    if k200 is not None:
        try:
            pxx = trow[["Date", "Ticker", "Name", "Open", "Close"]].assign(Date=today)
            mk = F3.market_frame(today, k200_extra=k200, px_extra=pxx, breadth_carry=True)
            if today in mk.index:
                return mk, _market_label(mk.attrs, float(k200.Close.iloc[0]))
        except Exception as e:
            print(f"[gauge] ⚠ 오늘 시장 판정 실패 — 전날 값 사용: {type(e).__name__}: {e}")
    from stolab_data.trading_calendar import get_recent_trading_days
    prev = pd.Timestamp(get_recent_trading_days(today.date(), 1)[0])
    mk = F3.market_frame(prev)
    mk.loc[today] = mk.loc[prev]
    return mk, f"시장 10 전날({prev.date()}) 값 그대로 (코스피200 15:10 조회·판정 실패)"


def gauge(today=None, use_ensemble=True, notify=True, save=True,
          sleep_sec=None):
    t0 = time.time()
    now = datetime.now(KST)
    today = pd.Timestamp(today) if today else pd.Timestamp(now.date())

    if not is_trading_day(today.date()):
        print(f"[gauge] {today.date()} 휴장일 — 종료")
        return None

    # 0) 지난 날짜의 m_breadth 대체 영향 추적 (2026-12-21 케인 — 실패해도 게이지는 계속)
    track_prev = None
    try:
        import gauge_breadth_track as GBT
        GBT.track_pending(before=today)
        track_prev = GBT.last_summary(before=today)
    except Exception as e:
        print(f"[gauge] ⚠ m_breadth 추적 실패 (게이지는 계속): {type(e).__name__}: {e}")

    # 1) 이력 로드 + 당일 행 제거 (재실행/장후 테스트 멱등성)
    px, eligible, names = _load_universe()
    px = px[px.Date != np.datetime64(today)].copy()

    # 1-1) 오늘의 유니버스 (2026-12-17 케인 — 데이포트와 같은 유니버스로 학습·판정).
    #      스냅샷 대상만 여기서 정한다. 행별 멤버십 정본은 아래 build_panel(day_universe=True).
    from day_universe import status_table, ACTIVE_FROM
    from gauge_core import members_on
    S_univ, _ = status_table(px[px.Ticker.isin(eligible)])
    universe = members_on(S_univ, eligible, today, ACTIVE_FROM)
    print(f"[gauge] 이력 {len(px):,}행, 와이드버스 {len(eligible)} → 유니버스 {len(universe)}종목")
    set_tickers = {str(t).zfill(6) for spec in gcfg.SECTOR_SETS.values() for t in spec}
    outside = [{"ticker": t, "name": names.get(t, t)}
               for t in sorted(set_tickers - set(universe))]
    if outside:
        print(f"[gauge] ⚠ 세트 종목 중 유니버스 밖 {len(outside)}종목 (집계 제외·가중치 재분배): "
              + ", ".join(f"{o['name']}({o['ticker']})" for o in outside))

    # 2) 잠정 스냅샷
    price_time = datetime.now(KST).strftime("%H:%M")
    snap = fetch_today_ohlcv_snapshot(
        universe, sleep_sec=sleep_sec or gcfg.SNAPSHOT_SLEEP_SEC)
    snap = snap[snap.Date == np.datetime64(today)].copy()   # 휴장/지연 행 방어
    if len(snap) < len(universe) * 0.5:
        raise SystemExit(f"[gauge] 스냅샷 부족 ({len(snap)}/{len(universe)}) — 중단")
    snap["Ticker"] = snap.Ticker.astype(str).str.zfill(6)
    snap["Amount"] = snap.Close * snap.Volume
    missing = sorted(set(universe) - set(snap.Ticker))
    if missing:
        print(f"[gauge] 스냅샷 누락 {len(missing)}종목: {missing[:10]}")
    print(f"[gauge] 스냅샷 {len(snap)}종목 ({price_time} 기준, "
          f"{time.time()-t0:.0f}초 경과)")

    # 3) 병합 + 지표 재계산 (LLV 정본 로직 위임)
    for c in _PX_BASE_COLS:
        if c not in px.columns:
            px[c] = np.nan
        if c not in snap.columns:
            snap[c] = np.nan
    allpx = pd.concat([px[_PX_BASE_COLS], snap[_PX_BASE_COLS]],
                      ignore_index=True)
    # pandas 3.x: groupby.apply 가 그룹 컬럼(Ticker)을 제외하므로 백업 후 복원
    allpx["_tk"] = allpx["Ticker"]
    allpx = compute_indicators_frame(allpx)
    if "Ticker" not in allpx.columns:
        allpx = allpx.rename(columns={"_tk": "Ticker"})
    else:
        allpx = allpx.drop(columns=["_tk"])
    # Wyckoff 위임 검증 — hillstorm 실패 시 조용히 None 폴백되므로 여기서 확인
    wy_ratio = allpx.Wyckoff_Label.notna().mean()
    if wy_ratio < 0.5:
        print(f"[gauge] ⚠ Wyckoff 라벨 채움 {wy_ratio:.0%} — hillstorm 위임 실패 의심")
    print(f"[gauge] 지표 재계산 완료 (Wyckoff {wy_ratio:.0%}, "
          f"{time.time()-t0:.0f}초 경과)")

    # 4) 패널 → 피처 (인메모리)
    # 2026-12-17 케인: 유니버스 기준 (종전 day_universe=False — 와이드버스 전체로 학습·판정했다).
    #   19시 run_daily 와 같은 멤버십 → 횡단면 피처·y_rel 이 유니버스 안에서 계산된다.
    panel = build_panel(px=allpx, save=False, day_universe=True, today=today)
    feat = build_features(panel_df=panel, save=False)

    # 4-1) v3 피처 (2026-12-21 케인) — 오늘 행 재료는 메모리에서만 얹는다
    import features_v3 as F3
    trow = allpx[pd.to_datetime(allpx.Date) == np.datetime64(today)].copy()
    trow["Ticker"] = trow.Ticker.astype(str).str.zfill(6)
    yz = F3._llv_px(["Date", "Ticker"] + F3.YZ)
    yz = pd.concat([yz[yz.Date < today], trow[["Date", "Ticker"] + F3.YZ].assign(Date=today)],
                   ignore_index=True)
    tdays = sorted(set(pd.to_datetime(px.Date.unique())) | {today})
    cal = F3.calendar_frame(feat.Date.unique(), trading_days=tdays)
    mk, market_src = _market_today(F3, today, trow)
    d = F3.add_v3(feat, as_of=today, market=mk, yz=yz, cal=cal)
    cols = F3.v3_cols(json.load(open(cfg.COLS_JSON)))
    lack = [c for c in cols if c not in d.columns]
    if lack:
        raise SystemExit(f"[gauge] v3 피처 누락 {lack[:5]}")
    feat = d
    market_today = {"source": market_src,
                    **{c: _num(mk.at[today, c]) if today in mk.index else None for c in F3.MCOL}}
    print(f"[gauge] v3 피처 {len(cols)}개 · 시장 {market_src} "
          f"({time.time()-t0:.0f}초 경과)")

    # 5) 학습(어제까지) + 당일 잠정 스코어
    days = np.sort(feat.Date.unique())
    prior = days[days < np.datetime64(today)]
    if len(prior) == 0:
        raise SystemExit(f"[gauge] {today.date()} 이전 거래일 없음")
    train = feat[feat.Date <= prior[-1]]
    score = feat[feat.Date == np.datetime64(today)].copy()
    if score.empty:
        raise SystemExit(f"[gauge] {today.date()} 스코어 행 없음")
    scores, meta, models = fit_predict(train, score, cols, cfg.TARGET,
                                       use_ensemble, return_meta=True, return_models=True)
    score["p"] = scores.values
    score = score.sort_values("p", ascending=False).reset_index(drop=True)
    score["rank"] = np.arange(1, len(score) + 1)
    meta["elapsed_sec"] = round(time.time() - t0, 1)

    # 시총 (패널 재구성값: ListShrs × 잠정 종가)
    mcap = panel[panel.Date == np.datetime64(today)].set_index("Ticker").MarketCap

    # 6) 세트별 지정 가중평균 (순수 로직 — gauge_core, 테스트 대상)
    from gauge_core import aggregate_sets
    sets_out = aggregate_sets(score.set_index("Ticker"), mcap,
                              gcfg.SECTOR_SETS, names)

    doc = {
        "schema_version": "gauge-1.1",
        "strategy_id": "mop_sector_gauge",
        "model_version": cfg.MODEL_VERSION + "+v3",
        "variant": "v3",
        "features": f"BG1MDpc {len(cols)} (19:10 유데이 UD1 과 같은 피처)",
        "market_today": market_today,
        "breadth_track_prev": track_prev,
        "as_of": str(today.date()),
        "generated_at": datetime.now(KST).isoformat(timespec="seconds"),
        "provisional": True,
        "price_time": price_time,
        "universe_count": int(len(score)),
        "universe_rule": "day_universe (build_panel membership_mask — 19시 데이포트와 같은 멤버십, 2026-12-17~)",
        "set_members_outside_universe": outside,
        "snapshot_missing": missing,
        "train_meta": meta,
        "sets": sets_out,
    }

    if save:
        try:   # m_breadth 대체 추적용 저장 (실패해도 게이지는 계속)
            import gauge_breadth_track as GBT
            keep = ["Ticker", "Name", "rank", "Close", "is_halt", "p"] + cols
            rows = score[[c for c in dict.fromkeys(keep) if c in score.columns]].copy()
            rows["MarketCap"] = rows.Ticker.map(mcap).astype(float)
            GBT.save_inputs(today, models, rows, cols, market_today)
        except Exception as e:
            print(f"[gauge] ⚠ 추적 저장 실패 (게이지는 계속): {type(e).__name__}: {e}")
        os.makedirs(GAUGE_DIR, exist_ok=True)
        out = os.path.join(GAUGE_DIR, f"gauge_{today.date()}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
        with open(os.path.join(GAUGE_DIR, "gauge_latest.json"), "w",
                  encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
        print(f"[gauge] → {out}")

    print(f"\n=== {today.date()} 섹터 오버나이트 게이지 ({price_time} 잠정) ===")
    for s in sets_out:
        wp = f"{s['weighted_p']*100:.1f}%" if s["weighted_p"] is not None else "—"
        print(f"{s['name']:<12} 가중 {wp:>7}  ({s['n_scored']}/{s['n_members']}종목)")
    print(f"\n[v3] 소요 {meta['elapsed_sec']}초 / 학습 {meta.get('train_rows'):,}행 "
          f"/ 앙상블 {meta.get('ensemble')}")

    if notify:
        try:
            from gauge_notify import (build_gauge_email, build_gauge_push,
                                      send_email, send_push)
            subj, html = build_gauge_email(doc)
            send_email(subj, html)
            title, msg = build_gauge_push(doc)
            send_push(title, msg)
        except Exception as e:   # fail-safe — 통지 실패해도 JSON 은 남는다
            print(f"[gauge] 통지 실패 (JSON 저장은 완료): {e}")

    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--lgbm-only", action="store_true")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--sleep", type=float, default=None,
                    help="스냅샷 종목 간 대기(초) — 기본 gauge_config.SNAPSHOT_SLEEP_SEC")
    a = ap.parse_args()
    gauge(today=a.date, use_ensemble=not a.lgbm_only,
          notify=not a.no_notify, save=not a.no_save, sleep_sec=a.sleep)
