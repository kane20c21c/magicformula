# -*- coding: utf-8 -*-
"""
uwhite.py — 유화이트(U White) 목표·후보군. run_daily.py --target y_d20 (UW1) · --target r_p20 (UW2) 가 사용.

2026-12-29 케인: 화이트포트 운영 모델을 UW1 로 교체, UW2·현행은 그림자.
  UW1 = v1 (라) — "다음 날 장중 수익(시가→종가)이 그날 유니버스 상위 20% 에 드는가" 분류 · 유니버스 전체로 학습 · 전체에서 고른다.
  UW2 = v3 P20 — 신호일 장중 변동(YZ 20일의 장중 몫) 상위 20% 안에서 다음 날 장중 수익률(±10% 자름)을 Huber(δ=5) 로 회귀 · 그 안에서 고른다.
  통일장 ⑦ 게이트·쇼크일 중단·체결은 StockPortfolio 가 한다 (여기는 순위만 낸다).
연구 = experiments/white2_walkforward.py (v1) · white2_walkforward_v3.py (v3). 운영 코드가 연구와 어긋나지 않게 tests/test_uwhite_signal.py 가 두 구현을 대조한다.
⚠ 사전 등록 v1·v3 판정은 둘 다 '불통과' 였다 — 케인 결정으로 운영 전환, 판정은 그림자 추적 (볼트 2026-12-29 결정 노트).

연구와 같게 지키는 것:
  · 피처 F0 148 = CHAMPION_V2(146) − close_idx 3종 + 장중 5개. 사후 값(wy_*·vol_idx·close_idx) 이 들어오면 멈춘다.
  · 라벨 I 는 **유니버스 구성원을 거르기 전** 원자료(LLV core+extend)에서 만든다 — features.parquet 의 Gap_T1·C2C_T1 로 만들면
    점검일 편출 종목의 라벨이 재편입일 수익이 된다 (white2 2단계 사실 조사 §8).
  · 그날 통계(상위 20% · 장중 변동 백분위)는 신호일 구성원 안에서.
"""
import numpy as np, pandas as pd
import config as cfg
import intra
from model import _valid_split

UW1, UW2 = "y_d20", "r_p20"
TARGETS = (UW1, UW2)
COLS_KEY = "F0_UW"                      # cols.json 에 없는 이름 — f0_cols 가 CHAMPION_V2 에서 만든다
N_F0 = 148
BANNED = ["wy_phase", "wy_label", "vol_idx", "xs_vol_idx", "s1_vol_idx", "close_idx", "xs_close_idx", "s1_close_idx"]
TOP_PCT = 0.8                           # UW1: 그날 I 백분위 > 0.8 = 상위 20%
POOL_PCT = 0.8                          # UW2: 장중 변동 백분위 > 0.8 = 상위 20% 후보군
CLIP, DELTA = 10.0, 5.0                 # UW2: 목표 자르기 ±% · Huber δ(%)
KYZ, NV = 0.1390443, 20                 # YZ k · 창 (LLV indicator_calculator 와 같다)
PORT_VERSION = {UW1: "UW1", UW2: "UW2"}


def raw_px():
    px = pd.concat([pd.read_parquet(cfg.CORE), pd.read_parquet(cfg.EXTEND)], ignore_index=True)
    px["Ticker"] = px.Ticker.astype(str).str.zfill(6)
    px["Date"] = pd.to_datetime(px.Date)
    return px


def raw_labels(px):
    """원자료에서 다음 거래일 장중 수익 I(%) 와 신호일 장중 변동 s_in(%). 구성원 거르기 전."""
    p = px[["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]].sort_values(["Ticker", "Date"]).reset_index(drop=True)
    dates = np.sort(p.Date.unique())
    nd = dict(zip(dates[:-1], dates[1:]))
    g = p.groupby("Ticker")
    nxd, nxo, nxc, nxv = g.Date.shift(-1), g.Open.shift(-1), g.Close.shift(-1), g.Volume.shift(-1)
    ok = (nxd == p.Date.map(nd)) & (nxo > 0) & (nxv > 0)          # 다음 행이 다음 거래일이고 시가·거래량이 있을 때만
    p["I"] = np.where(ok, nxc / nxo - 1.0, np.nan) * 100.0
    okv = (p.Open > 0) & (p.High > 0) & (p.Low > 0)
    O, H, L, C = [p[c].where(okv) for c in ("Open", "High", "Low", "Close")]
    p["_c"] = np.log(C / O)
    u, dn = np.log(H / O), np.log(L / O)
    p["_rs"] = u * (u - p._c) + dn * (dn - p._c)
    g = p.groupby("Ticker")
    v = KYZ * g._c.transform(lambda s: s.rolling(NV, min_periods=NV).var()) + (1 - KYZ) * g._rs.transform(lambda s: s.rolling(NV, min_periods=NV).mean())
    p["s_in"] = np.sqrt(v.clip(lower=0)) * 100.0
    return p[["Date", "Ticker", "I", "s_in"]]


def f0_cols(cols_all, d=None):
    cols = [x for x in cols_all["CHAMPION_V2"] if "close_idx" not in x] + list(intra.INTRA_COLS)
    bad = [x for x in cols if x in BANNED or "wy_" in x]
    if bad:
        raise SystemExit(f"유화이트 피처에 금지 피처가 있다: {bad}")
    if len(cols) != N_F0 or len(set(cols)) != N_F0:
        raise SystemExit(f"유화이트 피처 개수 {len(cols)} — 연구의 F0 는 {N_F0}개 (cols.json CHAMPION_V2 가 바뀌었는지 확인)")
    if d is not None:
        lack = [c for c in cols if c not in d.columns]
        if lack:
            raise SystemExit(f"features 에 피처 누락 {lack[:5]} — build_features 재실행 필요 (--rebuild)")
    return cols


def add_targets(d):
    """d 에 I · s_in 이 붙어 있어야 한다. 그날 통계는 그날 행(= 신호일 구성원) 안에서."""
    v = d.I.notna()
    pct = d[v].groupby("Date").I.rank(pct=True).reindex(d.index)
    d[UW1] = np.where(v, (pct > TOP_PCT).astype(float), np.nan)
    d["vp"] = d.groupby("Date").s_in.rank(pct=True)              # 라벨을 보지 않는다
    d[UW2] = d.I.clip(-CLIP, CLIP)
    return d


def prepare(d, cols_all, px=None):
    """features 프레임 → (장중 피처·라벨·목표가 붙은 프레임, F0 피처 목록). Date·Ticker 정렬."""
    d = intra.add_intra_feats(d)
    d["Date"] = pd.to_datetime(d.Date)
    d["Ticker"] = d.Ticker.astype(str).str.zfill(6)
    d = d.drop(columns=[c for c in ("I", "s_in", "vp", UW1, UW2) if c in d.columns])
    d = d.merge(raw_labels(raw_px() if px is None else px), on=["Date", "Ticker"], how="left")
    d = add_targets(d).sort_values(["Date", "Ticker"]).reset_index(drop=True)
    return d, f0_cols(cols_all, d)


def pool(d):
    """UW2 후보군 — 신호일 장중 변동 상위 20%."""
    return d[d.vp > POOL_PCT]


def fit_predict_reg(train_df, score_df, cols, use_ensemble=True, return_meta=False):
    """UW2 회귀 — model.fit_predict 와 같은 틀에서 분류기를 회귀기로, 손실을 Huber(δ) 로만 바꾼다. 점수 = 두 학습기 예측값의 순위 평균."""
    import lightgbm as lgb
    tr = train_df.dropna(subset=[UW2])
    TRf, VAf = _valid_split(tr)
    meta = {"train_rows": int(len(tr)),
            "train_first_date": str(pd.Timestamp(tr.Date.min()).date()) if len(tr) else None,
            "train_last_date": str(pd.Timestamp(tr.Date.max()).date()) if len(tr) else None,
            "n_features": int(len(cols)), "target": UW2, "loss": f"huber(delta={DELTA})", "clip_pct": CLIP, "ensemble": False}
    m = lgb.LGBMRegressor(**{**cfg.LGBM_PARAMS, "objective": "huber", "alpha": DELTA})
    m.fit(TRf[cols], TRf[UW2], eval_set=[(VAf[cols], VAf[UW2])], eval_metric="huber",
          callbacks=[lgb.early_stopping(cfg.LGBM_EARLY_STOP, verbose=False)])
    p_lgb = pd.Series(m.predict(score_df[cols]), index=score_df.index)
    meta["lgbm_best_iter"] = int(m.best_iteration_ or 0)
    s = p_lgb.rank(pct=True)
    if use_ensemble:
        try:
            from catboost import CatBoostRegressor
        except Exception:                                   # noqa: BLE001 — catboost 없는 환경은 LGBM 단독 (model.py 와 같은 정책)
            CatBoostRegressor = None
        if CatBoostRegressor is not None:
            hub = f"Huber:delta={DELTA}"
            cb = CatBoostRegressor(early_stopping_rounds=cfg.CAT_EARLY_STOP, **{**cfg.CAT_PARAMS, "loss_function": hub, "eval_metric": hub})
            cb.fit(TRf[cols].fillna(cfg.CAT_NAN), TRf[UW2], eval_set=(VAf[cols].fillna(cfg.CAT_NAN), VAf[UW2]), verbose=False)
            p_cat = pd.Series(cb.predict(score_df[cols].fillna(cfg.CAT_NAN)), index=score_df.index)
            meta["cat_best_iter"] = int(cb.get_best_iteration() or 0)
            meta["ensemble"] = True
            s = (s + p_cat.rank(pct=True)) / 2.0
    return (s, meta) if return_meta else s
