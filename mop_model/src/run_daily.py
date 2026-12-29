# -*- coding: utf-8 -*-
"""
run_daily.py — 운영: 오늘의 매수 신호 생성 → 신호 JSON 산출

실행 시각: 거래일 16:20 (LLV 16:00 종가 배치 이후). launchd
           com.kane.magicformula-mop-signal 이 호출.

파이프라인:
  1) --rebuild 이면 build_panel → build_features 재실행 (LLV parquet 직결)
  2) '오늘까지 라벨 확정된 전 데이터'로 재학습 (워크포워드)
  3) 전 종목 점수 산출 → output/signals/signal_YYYY-MM-DD.json

라벨 타이밍(누출 방지): 오늘(t) 종가 시점에 라벨 확정된 마지막 feature-date =
직전 거래일. 따라서 train = Date <= 직전거래일, score = Date == 오늘.

★ 신호 JSON 에는 Top5 가 아니라 **전 종목 순위**를 싣는다.
  소비자(StockPortfolio app/paper_day)가 NXT 미거래 종목을 건너뛰고
  차순위로 충원해야 하기 때문 (Kane 확정 2026-07-27).

사용:
  python3 run_daily.py --rebuild --variant v2   # 운영 (데이터 재생성 포함, 2026-12-22~)
  python3 run_daily.py                    # 기존 features 로 신호만
  python3 run_daily.py --date 2026-07-24
  python3 run_daily.py --lgbm-only        # 속도(단독)
  python3 run_daily.py --target y_intra --signal-dir output/signals_white   # 화이트포트 (2026-09-15)

★ 데이 유니버스 v1.2.2.5 (U7, 2026-11-16~): --rebuild 의 build_panel(today) 가 day_universe 규칙
  (LLV 멤버 ∩ 20일 평균 거래대금 50억, 2회 연속 미달 편출)으로 종목을 거른다. 신호일 < 11-16 이면 거르지 않음.

★ 운영 v2(--variant v2 — 2026-10-29 그림자로 시작, **2026-12-22 케인 운영 전환**): 데이포트 타깃 그대로, 피처만
  cols.json 의 CHAMPION_V2(146 = wy 2개 제거 + vol_idx 3종 인과 치환)로 학습해
  output/signals_v2 에만 쓴다. SP 데이포트(v2.2.2.5)·그림자 R9·UD0·UD0_1 이 읽는다.
  python3 run_daily.py --rebuild --variant v2      # 저녁 체인 2단계 (panel·features 재생성 포함)

★ 직전 v1(옵션 없음 = --variant v1, CHAMPION 148): 2026-12-22 부터 그림자(R5~R8) 전용 — 저녁 체인 11단계(맨 끝, 실패 WARN).
  사후 값(wy_phase·wy_label·vol_idx)이 들어 있어 운영에 쓰지 않는다. R5~R8 판정(60거래일)이 끝나면 생산을 멈춘다.
  ⚠ 기본값을 v1 로 두는 이유: 화이트포트(--target y_intra)가 variant v1 프로필을 쓴다.

★ 그림자 v3(--variant v3, 2026-11-17 케인 — 데이포트 2.0 후보 BG1MDpc 99): 정리 BASE 41 + 대섹터 순위 41 + 시장 10 + 요일 + 휴장 달력 2
  + 종목 드라이브 4. cols.json 에 없고 features_v3.add_v3 가 신호 때 메모리에서 붙인다. output/signals_v3 에만 쓴다. 데이 그림자 R11.
  python3 run_daily.py --variant v3

★ 그림자 v4(--variant v4, 2026-11-20 케인 — 데이포트 2.0 A3): v3 피처(BG1MDpc 99) 그대로, 학습 목표만 '그날 갭 상위 10%'(y_top10).
  output/signals_v4 에만 쓴다. 데이 그림자 R12(19:10 게이트 — 종가 이후 +0.3% 넘게 오르면 매수 포기)가 읽는다.
  python3 run_daily.py --variant v4

★ 유화이트(2026-12-29 케인 — 화이트포트 운영 모델 교체): 피처 F0 148(CHAMPION_V2 − close_idx 3 + 장중 5) · 라벨은 원자료에서 (uwhite.py).
  python3 run_daily.py --target y_d20     # UW1 = 그날 장중 수익 상위 20% 분류 → output/signals_uw1 (화이트포트·쪼인트 낮 다리가 읽는다)
  python3 run_daily.py --target r_p20     # UW2 = 장중 변동 상위 20% 안 수익률 회귀 → output/signals_uw2 (그림자)
  통일장 ⑦ 게이트·쇼크일 중단은 StockPortfolio 가 건다. 아래 y_intra 는 직전 모델 — 그림자 비교용으로 계속 만든다.

★ 화이트 직전 모델(--target y_intra): 같은 features.parquet 에 intra.py 의 타깃·5피처를 얹어
  "익일 시가→종가가 그날 중앙값보다 큰가" 를 학습한다. 신호는 별도 디렉터리에만 쓴다 —
  데이포트 경로(output/signals_v2 · 직전 v1 output/signals)는 건드리지 않는다.
"""
import argparse, json, os, time
from datetime import datetime, timezone, timedelta

import numpy as np, pandas as pd
import config as cfg
from model import fit_predict
import intra
import uwhite as UW          # 유화이트 UW1·UW2 (2026-12-29 케인 — 화이트포트 운영 모델 교체)
import day_universe as DU          # 데이 유니버스 규칙 표기 (v1.2.2.5, U7)

KST = timezone(timedelta(hours=9))


def _num(x):
    """JSON 직렬화 가능한 값으로 (NaN → None)."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


# 타깃별 신호 프로필 — 데이포트(y_rel)는 기존 상수 그대로, 화이트포트(y_intra)만 추가.
PROFILES = {
    cfg.TARGET: dict(name="데이 포트", top_k=cfg.TOP_K, strategy_id=cfg.STRATEGY_ID,
                     model_version=cfg.MODEL_VERSION, signal_dir=cfg.SIGNAL_DIR),
    intra.TARGET_INTRA: dict(name="화이트 포트 (직전 모델 — 그림자용)", top_k=10, strategy_id="white_ml_top10",
                             model_version="intra_plus-v1", signal_dir=cfg.SIGNAL_DIR + "_white"),
    # 유화이트 (2026-12-29 케인): UW1 = 화이트포트 운영 모델 · UW2 = 그림자. 피처는 uwhite.f0_cols (variant 와 무관).
    UW.UW1: dict(name="유화이트 UW1 (화이트 포트 운영)", top_k=10, strategy_id="uw1_d20_top10",
                 model_version="uw1-d20-f0", signal_dir=cfg.SIGNAL_DIR + "_uw1"),
    UW.UW2: dict(name="유화이트 UW2 (그림자)", top_k=10, strategy_id="uw2_p20_top10",
                 model_version="uw2-p20reg-f0", signal_dir=cfg.SIGNAL_DIR + "_uw2"),
}


# 피처 변형 — v2 = **운영** CHAMPION_V2(146, 2026-12-22~) · v1 = 직전 CHAMPION(148, 그림자용). v2 이상은 데이포트 타깃 전용.
# v3 = 데이포트 2.0 후보 BG1MDpc(99, 2026-11-17 케인 — 요일 + 휴장 달력 2) — cols.json 에 없고 features_v3 가 신호 때 메모리에서 붙인다.
V3_KEY = "BG1MDpc"
VARIANTS = {"v1": "CHAMPION", "v2": "CHAMPION_V2", "v3": V3_KEY, "v4": V3_KEY}
# v4 = 2.0 후보 A3 (2026-11-20 케인 — 데이 그림자 R12): 피처는 v3(BG1MDpc 99) 그대로, 학습 목표만 그날 갭 상위 10% (features_v3.add_top10_target).
#      신호 JSON 의 p 는 v3 와 같은 방식(그날 백분위)이라 R12 의 rank·p 컷을 그대로 쓴다.
TRAIN_TARGET_OF = {"v4": "y_top10"}


def resolve_profile(target=None, variant="v1"):
    """(target, variant) → 신호 프로필 dict (cols_key 포함). v1 은 PROFILES 그대로."""
    target = target or cfg.TARGET
    variant = variant or "v1"
    if target not in PROFILES:
        raise SystemExit(f"--target {target}: 지원 안 함 ({', '.join(PROFILES)})")
    if variant not in VARIANTS:
        raise SystemExit(f"--variant {variant}: 지원 안 함 ({', '.join(VARIANTS)})")
    prof = dict(PROFILES[target], cols_key=VARIANTS[variant], variant=variant)
    if variant != "v1":
        if target != cfg.TARGET:
            raise SystemExit(f"--variant {variant} 는 데이포트 타깃({cfg.TARGET}) 전용")
        prof.update(name=prof["name"] + (" (운영 v2)" if variant == "v2" else f" (그림자 {variant})"),
                    strategy_id=prof["strategy_id"] + f"_{variant}",
                    model_version=prof["model_version"] + f"+{variant}",
                    signal_dir=prof["signal_dir"] + f"_{variant}")
    elif target == cfg.TARGET:
        prof["name"] += " (직전 v1 — 그림자용)"
    if target in UW.TARGETS:
        prof["cols_key"] = UW.COLS_KEY               # CHAMPION_V2 − close_idx 3 + 장중 5 = 148 (uwhite.f0_cols)
    return prof


def port_version(target, variant):
    """신호 JSON 의 port_version — 직전 모델 v1 데이 신호만 옛 버전, 나머지는 운영 데이포트 버전."""
    if target in UW.TARGETS:
        return UW.PORT_VERSION[target]
    return cfg.DAY_PORT_VERSION_V1 if (target == cfg.TARGET and variant == "v1") else cfg.DAY_PORT_VERSION


def signal(today=None, use_ensemble=True, target=None, top_k=None,
           rebuild=False, save=True, signal_dir=None, variant="v1"):
    target = target or cfg.TARGET
    prof = resolve_profile(target, variant)
    top_k = top_k or prof["top_k"]
    signal_dir = signal_dir or prof["signal_dir"]
    if not os.path.isabs(signal_dir):            # CLI 상대경로는 mop_model 기준 (launchd cwd 무관)
        signal_dir = os.path.join(cfg.BASE_DIR, signal_dir)
    t0 = time.time()

    if rebuild:
        from build_panel import build_panel
        from build_features import build_features
        build_panel(today=today)          # 데이 유니버스 규칙(11-16~) 기준일 = 신호일
        build_features()

    d = pd.read_parquet(cfg.FEATURES).sort_values(["Date", "Ticker"]).reset_index(drop=True)
    cols_all = json.load(open(cfg.COLS_JSON))
    if target in UW.TARGETS:
        d, cols = UW.prepare(d, cols_all)                # 장중 피처 · 원자료 라벨 · 목표 · F0 148
    elif prof["cols_key"] == V3_KEY:
        import features_v3 as F3
        d = F3.add_v3(d, as_of=today or d.Date.max())
        cols = F3.v3_cols(cols_all)
        if prof["variant"] in TRAIN_TARGET_OF:
            d = F3.add_top10_target(d)
    else:
        if prof["cols_key"] not in cols_all:
            raise SystemExit(f"cols.json 에 {prof['cols_key']} 없음 — build_features 재실행 필요 (--rebuild)")
        cols = cols_all[prof["cols_key"]]
    lack = [c for c in cols if c not in d.columns]
    if lack:
        raise SystemExit(f"features.parquet 에 피처 누락 {lack[:5]} — build_features 재실행 필요 (--rebuild)")
    if target == intra.TARGET_INTRA:
        d, cols = intra.prepare_intra(d, cols)
    if target == UW.UW2:
        d = UW.pool(d)                                   # 장중 변동 상위 20% 안에서만 배우고 고른다
    days = np.sort(d.Date.unique())
    today = pd.Timestamp(today) if today else pd.Timestamp(days[-1])
    prior = days[days < np.datetime64(today)]
    if len(prior) == 0:
        raise SystemExit(f"{today.date()} 이전 거래일이 없음 — 학습 불가")
    prev = prior[-1]

    train = d[d.Date <= prev]
    score_df = d[d.Date == np.datetime64(today)].copy()
    if score_df.empty:
        raise SystemExit(f"{today.date()} 데이터 없음 — LLV 종가 배치 완료 여부 확인")

    train_target = TRAIN_TARGET_OF.get(prof["variant"], target)   # v4 만 y_top10 — 나머지는 프로필 타깃 그대로
    if target == UW.UW2:
        scores, meta = UW.fit_predict_reg(train, score_df, cols, use_ensemble, return_meta=True)
    else:
        scores, meta = fit_predict(train, score_df, cols, train_target, use_ensemble, return_meta=True)
    score_df["p"] = scores.values
    score_df = score_df.sort_values("p", ascending=False).reset_index(drop=True)
    score_df["rank"] = np.arange(1, len(score_df) + 1)
    meta["elapsed_sec"] = round(time.time() - t0, 1)

    ranking = [{
        "rank": int(r["rank"]),
        "ticker": str(r["Ticker"]),
        "name": r["Name"],
        "sector_top": r["sector_top"],
        "close": _num(r["Close"]),
        "p": round(float(r["p"]), 6),
        "is_halt": bool(r["is_halt"]),
    } for _, r in score_df.iterrows()]

    doc = {
        "schema_version": cfg.SCHEMA_VERSION,
        "strategy_id": prof["strategy_id"],
        "model_version": prof["model_version"],
        "target": train_target,
        "variant": prof["variant"],
        "as_of": str(today.date()),
        "generated_at": datetime.now(KST).isoformat(timespec="seconds"),
        "top_k": int(top_k),
        "universe_count": int(len(ranking)),
        "port_version": port_version(target, prof["variant"]),
        "universe_rule": DU.RULE_ID if str(today.date()) >= DU.ACTIVE_FROM else "LLV 멤버 전체 (규칙 적용 전)",
        "train_meta": meta,
        "ranking": ranking,
    }
    if target == UW.UW2:
        doc["pool"] = {"rule": f"신호일 장중 변동(YZ {UW.NV}일의 장중 몫) 백분위 > {UW.POOL_PCT}", "count": int(len(ranking))}

    if save:
        os.makedirs(signal_dir, exist_ok=True)
        out = os.path.join(signal_dir, f"signal_{today.date()}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
        latest = os.path.join(signal_dir, "signal_latest.json")
        with open(latest, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
        print(f"[signal] → {out}")

    print(f"\n=== {today.date()} 매수 신호 (Top{top_k}) — {prof['name']} ===")
    print(f"{'순위':>3} {'종목':<14} {'섹터':<10} {'종가':>10} {'점수':>7}")
    for r in ranking[:top_k]:
        cl = f"{r['close']:,.0f}" if r["close"] is not None else "-"
        print(f"{r['rank']:>3} {str(r['name'])[:14]:<14} {str(r['sector_top'])[:10]:<10} {cl:>10} {r['p']:>7.3f}")
    print(f"\n학습: {meta.get('train_first_date')}~{meta.get('train_last_date')} "
          f"{meta.get('train_rows'):,}행 / 피처 {meta.get('n_features')} / "
          f"앙상블 {meta.get('ensemble')} / {meta.get('elapsed_sec')}초")
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--lgbm-only", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="panel/features 재생성 후 신호")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--target", default=None,
                    help="y_rel(기본, 데이포트) | y_d20(유화이트 UW1 = 화이트포트 운영) | r_p20(UW2 그림자) | y_intra(화이트 직전 모델 — 그림자)")
    ap.add_argument("--signal-dir", default=None, help="신호 JSON 디렉터리 (기본: 타깃별 프로필)")
    ap.add_argument("--variant", default="v1", choices=sorted(VARIANTS),
                    help="v1 = 직전 CHAMPION(기본값, 그림자용) | v2 = 운영 CHAMPION_V2 → output/signals_v2 | v3 = 2.0 후보 BG1MDpc(99) → output/signals_v3 | v4 = v3 피처 + 목표 상위 10%% (A3) → output/signals_v4")
    a = ap.parse_args()

    # 날짜 미지정(정규 배치)일 때만 휴장일 체크 — --date 지정은 테스트/재실행용이므로 통과
    #
    # ⚠ LLV 를 sys.path 에 넣어주는 게 핵심이다 (2026-08-18 수정).
    #   이 배치는 mop_model/.venv 로 도는데 거기엔 stolab_data 가 설치돼 있지 않다.
    #   그래서 도입(2026-08-17) 이후 매 실행마다 ModuleNotFoundError → except 로
    #   빠져 "계속 진행" 했고, 가드가 한 번도 작동한 적이 없었다.
    #   경로 정본은 config.LLV_PATH (환경변수 LLV_PATH 로 덮어쓸 수 있음).
    if a.date is None:
        import sys as _sys
        try:
            import config as _cfg
            if _cfg.LLV_PATH not in _sys.path:
                _sys.path.insert(0, _cfg.LLV_PATH)
            from stolab_data import is_trading_day
            _today = datetime.now(tz=KST).date()
            if not is_trading_day(_today):
                print(f"[mop-signal] {_today} 휴장일 — 종료")
                _sys.exit(0)
            print(f"[mop-signal] {_today} 거래일 — 계속")
        except Exception as _e:
            # ⚠ fail-open 이다 (거래일에 배치를 막지 않는 게 우선). 대신 실패를 눈에
            #   띄게 남긴다 — 종전엔 조용히 지나가 가드가 죽은 걸 아무도 몰랐다.
            print(f"[mop-signal] ⚠️ 휴장일 체크 실패({type(_e).__name__}: {_e}) "
                  f"— 가드 없이 계속 진행", file=_sys.stderr)

    signal(today=a.date, use_ensemble=not a.lgbm_only, target=a.target,
           rebuild=a.rebuild, save=not a.no_save, signal_dir=a.signal_dir, variant=a.variant)
