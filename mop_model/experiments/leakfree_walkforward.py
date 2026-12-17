# -*- coding: utf-8 -*-
"""
leakfree_walkforward.py — 화이트·데이 v1 의 '사후 국면' 누출 재검정 (검증 전용, 운영 아님 · 케인 2026-12-17 "진행해줘")

배경 (2026-12-17 클로이 — 종목 선별 능력 분석):
  · 화이트 연구 IC 0.127 (intraday_eval intra_plus, 2024-09~2026-09-10) → 운영 63일 IC 0.038 (09-11~12-15).
  · 화이트·데이 v1 피처(CHAMPION)에 wy_phase·wy_label·vol_idx 가 있다. 저장 Wyckoff_Phase 는 전 구간 Viterbi = 사후 값
    (WP9-1·HillStorm G5). 다음 날 장중 초과수익: 저장 Uptrend−Downtrend 0.36%p vs D0 0.05%p (2024-09~2026-09).
  · 운영 신호일에 보이는 값 ≈ D0 → feature_attrib 재현: 신호일 wy_phase 를 D0 로 바꾸면 화이트 순위 상관 0.83→0.96, 0.75→0.94.
  · 데이포트는 WP9-1(10-29) 에서 v2(CHAMPION_V2 = − wy_label·wy_phase·vol_idx 계열 + vol_idx_c 계열) 로 이미 뺐다. 화이트·운영 v1 은 그대로.

가설 (모델 학습은 묶음마다 한 번, 점수는 두 방식):
  white_v1      : CHAMPION + 장중 5 · y_intra · 점수일 저장값      (= 연구 intra_plus 재현, 누출 포함)
  white_v1_live : 같은 모델 · 점수일 wy_phase 만 D0                 (= 운영이 실제로 겪는 것)
  white_v2      : CHAMPION_V2 + 장중 5 · y_intra                    (= 누출 없는 화이트)
  day_v1 / day_v1_live / day_v2 : 데이포트 y_rel 로 같은 세 가지 (day_v2 = 연구 cur 과 같은 피처)

설정: 학습·앙상블은 운영 model 설정 그대로(LGBM + CatBoost, 그날 안 백분위 평균), intraday_eval 처럼 5거래일마다 재학습.
      피처는 지금 와이드버스로 한 번 만든다(build_panel today=END, U7 시점별 멤버십) — 가설끼리 같은 자료라 비교는 공정하다.
      기간 2024-09-02 ~ 2026-12-15 (연구 491일 + 운영 기간).

사전 등록 판정 (화이트, 결과 보고 바꾸지 않는다 — 케인 확인 대기):
  ① white_v2 일별 IC 평균 ≥ 0.08 (intraday_eval ① 과 같은 선)
  ② white_v2 rank≤10 익일 장중 평균 − 왕복비용 0.30% > 0 (운영 화이트 비용 가정)
  ③ white_v1_live 의 운영 기간(2026-09-11~) IC 가 운영 실측 0.038 근처(±0.04)면 누출 설명이 맞다
  ①② 둘 다 → 화이트 v2 피처 교체 후보 · 하나라도 미달 → 화이트 모델 재설계 또는 종료 판단

산출: build/leakfree/{hyp}.parquet (Date·Ticker·p·rank·Gap_T1·intra_T1) · feat.parquet(캐시) · 끊기면 이어서(묶음 단위)

사용 (에어, mop_model/ 에서):
  python3 experiments/leakfree_walkforward.py --smoke                 # 묶음 하나 · LGBM 만 · 저장 안 함
  caffeinate -i nohup python3 experiments/leakfree_walkforward.py --threads 8 > build/leakfree.log 2>&1 &
  (--only white 또는 --only day 로 한쪽만)
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import config as cfg                     # noqa: E402
import intra                             # noqa: E402
from model import _valid_split          # noqa: E402
import lightgbm as lgb                   # noqa: E402

OUT = os.environ.get("LEAKFREE_OUT") or os.path.join(cfg.OUT_DIR, "leakfree")
START, END, EVERY = "2024-09-02", "2026-12-15", 5
PH = {"Downtrend": 0, "Base": 1, "Range": 2, "Uptrend": 3}


def features():
    fo = os.path.join(OUT, "feat.parquet")
    if os.path.exists(fo):
        return pd.read_parquet(fo)
    from build_panel import build_panel
    from build_features import build_features
    d = build_features(panel_df=build_panel(save=False, today=END), save=False)
    d.to_parquet(fo, index=False)
    return d


def fit_score(train, blocks, cols, target, use_cat):
    """한 번 학습 → blocks(이름→X) 마다 그날 안 백분위 평균 점수."""
    TRf, VAf = _valid_split(train)
    m = lgb.LGBMClassifier(**cfg.LGBM_PARAMS)
    m.fit(TRf[cols], TRf[target], eval_set=[(VAf[cols], VAf[target])], eval_metric="auc",
          callbacks=[lgb.early_stopping(cfg.LGBM_EARLY_STOP, verbose=False)])
    cb = None
    if use_cat:
        from catboost import CatBoostClassifier
        cb = CatBoostClassifier(early_stopping_rounds=cfg.CAT_EARLY_STOP, **cfg.CAT_PARAMS)
        cb.fit(TRf[cols].fillna(cfg.CAT_NAN), TRf[target], eval_set=(VAf[cols].fillna(cfg.CAT_NAN), VAf[target]), verbose=False)
    out = {}
    for name, (X, dates) in blocks.items():
        s = pd.Series(m.predict_proba(X[cols])[:, 1], index=X.index).groupby(dates).rank(pct=True)
        if cb is not None:
            s2 = pd.Series(cb.predict_proba(X[cols].fillna(cfg.CAT_NAN))[:, 1], index=X.index).groupby(dates).rank(pct=True)
            s = (s + s2) / 2.0
        out[name] = s
    return out, dict(train_rows=len(train), lgb_iter=int(m.best_iteration_ or 0), lgb_auc=round(float(m.best_score_["valid_0"]["auc"]), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="white,day")
    ap.add_argument("--start", default=START); ap.add_argument("--end", default=END)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, default=None, help="LGBM n_jobs · CatBoost thread_count (기본 config 4)")
    a = ap.parse_args()
    if a.threads:
        cfg.LGBM_PARAMS["n_jobs"] = a.threads; cfg.CAT_PARAMS["thread_count"] = a.threads
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    base = features(); base["Date"] = pd.to_datetime(base.Date); base["Ticker"] = base.Ticker.astype(str).str.zfill(6)
    lp = pd.concat([pd.read_parquet(cfg.CORE, columns=["Date", "Ticker", "Wyckoff_Phase_D0"]),
                    pd.read_parquet(cfg.EXTEND, columns=["Date", "Ticker", "Wyckoff_Phase_D0"])])
    lp["Date"] = pd.to_datetime(lp.Date); lp["Ticker"] = lp.Ticker.astype(str).str.zfill(6)
    base = base.merge(lp.assign(wy_phase_d0=lp.Wyckoff_Phase_D0.map(PH))[["Date", "Ticker", "wy_phase_d0"]], on=["Date", "Ticker"], how="left")
    cols_all = json.load(open(cfg.COLS_JSON))
    print(f"피처 준비 {time.time()-t0:.0f}초 · {len(base):,}행 · D0 결손 {base.wy_phase_d0.isna().mean():.3f}", flush=True)
    for port in a.only.split(","):
        if port == "white":
            d, c1 = intra.prepare_intra(base.copy(), cols_all["CHAMPION"]); c2 = list(cols_all["CHAMPION_V2"]) + intra.INTRA_COLS
            target, ret = intra.TARGET_INTRA, "intra_T1"
        else:
            d, c1, c2 = base.copy(), list(cols_all["CHAMPION"]), list(cols_all["CHAMPION_V2"])
            target, ret = cfg.TARGET, "Gap_T1"
        d = d.sort_values(["Date", "Ticker"]).reset_index(drop=True)
        alld = np.sort(d.Date.unique()); prv = {alld[i]: alld[i - 1] for i in range(1, len(alld))}
        days = [x for x in alld if pd.Timestamp(a.start) <= x <= pd.Timestamp(a.end)]
        blocks = [days[i:i + EVERY] for i in range(0, len(days), EVERY)]
        if a.smoke:
            blocks = blocks[-1:]
        files = {h: os.path.join(OUT, f"{port}_{h}.parquet") for h in ["v1", "v1_live", "v2"]}
        done = set(pd.read_parquet(files["v2"]).Date.unique()) if os.path.exists(files["v2"]) and not a.smoke else set()
        acc = {h: [pd.read_parquet(f)] if os.path.exists(f) and not a.smoke else [] for h, f in files.items()}
        print(f"[{port}] 스코어일 {len(days)} · 재학습 {len(blocks)}회 · 피처 v1 {len(c1)} / v2 {len(c2)} · 끝난 날 {len(done)}", flush=True)
        for bi, blk in enumerate(blocks):
            if blk[0] in done:
                continue
            tb = time.time()
            train = d[d.Date <= prv[blk[0]]].dropna(subset=[target])
            sc = d[d.Date.isin(blk)]
            X_live = sc.copy(); X_live["wy_phase"] = X_live.wy_phase_d0
            s1, m1 = fit_score(train, {"v1": (sc, sc.Date), "v1_live": (X_live, sc.Date)}, c1, target, not a.smoke)
            s2, m2 = fit_score(train, {"v2": (sc, sc.Date)}, c2, target, not a.smoke)
            for h, s in {**s1, **s2}.items():
                r = sc[["Date", "Ticker", "sector_top", "Gap_T1", "intra_T1" if port == "white" else "Gap_T1", target]].loc[:, lambda x: ~x.columns.duplicated()].copy()
                r["p"] = s.values; r["rank"] = r.groupby("Date").p.rank(ascending=False, method="first").astype(int)
                acc[h].append(r)
            ic = {h: round(np.nanmean([pd.Series(s[sc.Date == t].values).corr(pd.Series(sc.loc[sc.Date == t, ret].values), method="spearman")
                                        for t in blk]), 3) for h, s in {**s1, **s2}.items()}
            print(f"  [{port} {bi+1}/{len(blocks)}] {pd.Timestamp(blk[0]).date()} train={m1['train_rows']:,} auc v1 {m1['lgb_auc']} v2 {m2['lgb_auc']} · IC {ic} · {time.time()-tb:.0f}초 · 누적 {(time.time()-t0)/60:.0f}분", flush=True)
            if not a.smoke and (bi % 4 == 3 or bi == len(blocks) - 1):
                for h, f in files.items():
                    pd.concat(acc[h]).drop_duplicates(["Date", "Ticker"]).to_parquet(f, index=False)
        if not a.smoke:
            for h, f in files.items():
                if acc[h]:
                    pd.concat(acc[h]).drop_duplicates(["Date", "Ticker"]).to_parquet(f, index=False)
    print(f"끝 · {(time.time()-t0)/60:.0f}분", flush=True)


if __name__ == "__main__":
    main()
