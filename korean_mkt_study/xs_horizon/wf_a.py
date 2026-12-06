# -*- coding: utf-8 -*-
"""xs_horizon/wf_a.py — A 단계 Walk-Forward: 길이별 폴드 안 피쳐 선택 + 모델 탐색 (케인 2026-12-06).

    cd korean_mkt_study && python3 xs_horizon/wf_a.py --h 10 [--threads 3]

패널 = out/uni_a (build_panel.py --univ uni_a): 학습 = 거래대금 허들 통과 전 종목, 피쳐 = 그날 유니버스 분포 위치, 고르기 = 유니버스.
타깃 = T3k_h (코스피200 기준 베타 잔차의 같은 날 순위). 개발 구간만: 학습 4년, 검증 폴드 2019H1 ~ 2023H2 (6개월 × 10), h+2 거래일 비움.

폴드마다 (학습 구간 안에서만 — 검증 구간을 보지 않는다):
  1차 거르기: 유니버스 학습 행에서 피쳐별 일별 IC(타깃 순위와) → |평균| ≥ 0.01 그리고 학습 연도의 75% 이상에서 같은 부호.
  2차 빼기  : 학습 앞 90% 로 LGB 회귀 → 뒤 10%(h+2 비움) 유니버스 행에서 퍼뮤테이션 IC 하락 ≤ 0 인 피쳐 뺌 (최소 5개 남김).
  모델 (같은 피쳐로): LGB 회귀 · LGB LambdaRank(타깃 5분위 등급) · LGB 상위 20% 분류 · Ridge · ExtraTrees(행 25%) ·
                     MLP(64-32, 행 30%) · CatBoost 회귀.
산출: out/uni_a/wfa_preds_{h}.parquet (검증 폴드의 유니버스 행만) · wfa_sel_{h}.csv (폴드별 남은 피쳐·IC·퍼뮤테이션)
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "uni_a"
DEV_END = pd.Timestamp("2023-12-31")
FOLDS = pd.date_range("2019-01-01", "2023-07-01", freq="6MS")
TRAIN_YEARS = 4
IC_MIN, SIGN_SHARE, MIN_KEEP = 0.01, 0.75, 5
LGB_BASE = dict(learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=1.0, n_estimators=2000, verbose=-1, random_state=42)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def daily_ic(df, cols, y):
    """일별 상관 (피쳐 백분위 vs 타깃 순위 — 둘 다 순위형이라 스피어만 근사). 결측은 그날 평균으로."""
    X = df[cols].astype("float64"); d = df["date"]
    X = X.fillna(X.groupby(d).transform("mean"))
    Xc = X - X.groupby(d).transform("mean"); yc = df[y] - df[y].groupby(d).transform("mean")
    num = Xc.mul(yc, axis=0).groupby(d).sum()
    den = np.sqrt((Xc ** 2).groupby(d).sum().mul((yc ** 2).groupby(d).sum(), axis=0))
    return num / den.replace(0, np.nan)


def ic_of(df, score, y):
    s = daily_ic(df.assign(_s=score), ["_s"], y)["_s"]
    return s.mean()


def select(Tr, feats, y, h, threads):
    U = Tr[Tr["in_uni"]]
    ic = daily_ic(U, feats, y)
    mean = ic.mean()
    yr = ic.groupby(ic.index.year).mean()
    share = (np.sign(yr) == np.sign(mean)).mean()
    keep1 = [f for f in feats if abs(mean[f]) >= IC_MIN and share[f] >= SIGN_SHARE]
    if len(keep1) < MIN_KEEP:
        keep1 = list(mean.abs().sort_values(ascending=False).index[:MIN_KEEP])
    dates = np.array(sorted(Tr["date"].unique()))
    cut = dates[int(len(dates) * 0.9)]; cut_lo = dates[max(0, int(len(dates) * 0.9) - (h + 2))]
    A, B = Tr[Tr["date"] < cut_lo], Tr[Tr["date"] >= cut]
    m = lgb.LGBMRegressor(objective="regression", n_jobs=threads, **LGB_BASE)
    m.fit(A[keep1], A[y], eval_set=[(B[keep1], B[y])], callbacks=[lgb.early_stopping(80, verbose=False)])
    Bu = B[B["in_uni"]]
    base = ic_of(Bu, m.predict(Bu[keep1]), y)
    rng = np.random.default_rng(0); drop = {}
    for f in keep1:
        Xp = Bu[keep1].copy(); Xp[f] = rng.permutation(Xp[f].to_numpy())
        drop[f] = base - ic_of(Bu, m.predict(Xp), y)
    keep2 = [f for f in keep1 if drop[f] > 0]
    if len(keep2) < MIN_KEEP:
        keep2 = sorted(keep1, key=lambda f: -drop[f])[:MIN_KEEP]
    rec = pd.DataFrame({"ic": mean, "sign_share": share}).assign(stage1=lambda d: d.index.isin(keep1))
    rec["perm_drop"] = pd.Series(drop); rec["kept"] = rec.index.isin(keep2)
    return keep2, rec, (A, B)


def fit_predict(Tr, AB, V, fs, y, threads):
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.neural_network import MLPRegressor
    from catboost import CatBoostRegressor
    A, B = AB; out = {}
    es = [lgb.early_stopping(80, verbose=False)]
    # LGB 회귀
    m = lgb.LGBMRegressor(objective="regression", n_jobs=threads, **LGB_BASE)
    m.fit(A[fs], A[y], eval_set=[(B[fs], B[y])], callbacks=es); out["LGB_reg"] = m.predict(V[fs])
    # LGB LambdaRank — 그날이 한 질의, 등급 = 타깃 5분위
    As, Bs = A.sort_values("date"), B.sort_values("date")
    ga, gb = As.groupby("date").size().to_numpy(), Bs.groupby("date").size().to_numpy()
    la, lb = np.minimum((As[y] * 5).astype(int), 4), np.minimum((Bs[y] * 5).astype(int), 4)
    m = lgb.LGBMRanker(objective="lambdarank", n_jobs=threads, **{**LGB_BASE, "min_child_samples": 200})
    m.fit(As[fs], la, group=ga, eval_set=[(Bs[fs], lb)], eval_group=[gb], eval_at=[20], callbacks=es)
    out["LGB_rank"] = m.predict(V[fs])
    # LGB 상위 20% 분류
    m = lgb.LGBMClassifier(objective="binary", n_jobs=threads, **LGB_BASE)
    m.fit(A[fs], (A[y] >= 0.8).astype(int), eval_set=[(B[fs], (B[y] >= 0.8).astype(int))], callbacks=es)
    out["LGB_top20"] = m.predict_proba(V[fs])[:, 1]
    # 선형 · 나무 · 신경망 (결측 = 0.5, 표준화)
    Xt = Tr[fs].fillna(0.5).to_numpy(np.float32); Xv = V[fs].fillna(0.5).to_numpy(np.float32)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6; Zt, Zv = (Xt - mu) / sd, (Xv - mu) / sd
    yt = Tr[y].to_numpy(np.float32)
    out["Ridge"] = Ridge(alpha=10.0).fit(Zt, yt).predict(Zv)
    rs = np.random.default_rng(1)
    i25 = rs.random(len(Zt)) < 0.25
    et = ExtraTreesRegressor(n_estimators=200, min_samples_leaf=300, max_features=0.5, n_jobs=threads, random_state=0)
    out["ExtraTrees"] = et.fit(Xt[i25], yt[i25]).predict(Xv)
    i30 = rs.random(len(Zt)) < 0.30
    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=4096, learning_rate_init=1e-3, max_iter=30,
                       early_stopping=True, n_iter_no_change=4, random_state=0)
    out["MLP"] = mlp.fit(Zt[i30], yt[i30]).predict(Zv)
    cb = CatBoostRegressor(iterations=1500, depth=6, learning_rate=0.05, loss_function="RMSE", thread_count=threads,
                           random_seed=0, verbose=False, od_type="Iter", od_wait=80)
    cb.fit(A[fs].to_numpy(np.float32), A[y].to_numpy(np.float32), eval_set=(B[fs].to_numpy(np.float32), B[y].to_numpy(np.float32)))
    out["CatBoost"] = cb.predict(Xv)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--h", type=int, required=True); ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--folds", nargs="*", default=None, help="참고 구간: 검증 폴드 시작일들")
    ap.add_argument("--fold-months", type=int, default=6); ap.add_argument("--eval-end", default=None); ap.add_argument("--tag", default="")
    a = ap.parse_args(); h, th = a.h, a.threads; y = f"T3k_{h}"
    global FOLDS
    if a.folds:
        FOLDS = pd.DatetimeIndex(pd.to_datetime(a.folds))
    end = pd.Timestamp(a.eval_end) if a.eval_end else DEV_END
    sfx = f"_{a.tag}" if a.tag else ""
    feats = json.load(open(OUT / "features.json"))["all"]
    P = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker", "in_uni", f"R{h}", f"T1_{h}", y] + feats)
    P = P[P["date"] <= end]
    dates = np.array(sorted(P["date"].unique()))
    preds, sels = [], []
    for fs0 in FOLDS:
        fe = fs0 + pd.DateOffset(months=a.fold_months) - pd.Timedelta(days=1)
        vi = (dates >= np.datetime64(fs0)) & (dates <= np.datetime64(fe))
        if end == DEV_END:
            vi &= dates <= dates[-(h + 2)]      # 개발: 라벨이 개발 구간 끝을 넘는 날은 뺀다
        first = np.argmax(vi); tr_end = dates[first - (h + 2)]
        tr_start = np.datetime64(fs0 - pd.DateOffset(years=TRAIN_YEARS))
        Tr = P[(P["date"] >= tr_start) & (P["date"] <= tr_end) & P[y].notna()]      # 학습 라벨은 tr_end + h+1 시가까지 — 검증 시작 전
        V = P[P["date"].isin(dates[vi]) & P["in_uni"]].copy()
        t0 = time.time()
        fs, rec, AB = select(Tr, feats, y, h, th)
        rec["fold"] = str(fs0.date())[:7]; sels.append(rec.reset_index(names="feature"))
        out = fit_predict(Tr, AB, V, fs, y, th)
        o = V[["date", "ticker", f"R{h}", f"T1_{h}", y]].copy()
        for k, v in out.items():
            o[k] = v
        o["fold"] = str(fs0.date())[:7]; o["n_feat"] = len(fs); preds.append(o)
        log(f"h={h} {fs0.date()} · 학습 {len(Tr):,}행 · 피쳐 {len(feats)}→{int(rec['stage1'].sum())}→{len(fs)} · {time.time() - t0:.0f}초")
        pd.concat(preds).to_parquet(OUT / f"wfa_preds_{h}{sfx}.parquet", index=False)
        pd.concat(sels).to_csv(OUT / f"wfa_sel_{h}{sfx}.csv", index=False)
    log("끝")


if __name__ == "__main__":
    main()
