# -*- coding: utf-8 -*-
"""
white2_walkforward_v3.py — 화이트포트 재설계 사전 등록 v3: 고변동 후보군 안에서 수익률 크기를 맞힌다 (검증 전용 · 운영 아님)

사전 등록 = experiments/white2_prereg_v3.md. ⚠ 아래 상수는 사전 등록 값이다 — 결과를 보고 바꾸지 않는다.
v1 과 같은 틀(피처 F0 148 · 5거래일 재학습 · 점수일 558일 · 운영 LGBM + CatBoost 설정)에서 두 가지를 바꾼다.
  ① 목표 = 다음 날 장중 수익률 I(%) 의 크기 — ±10% 에서 자르고 Huber(δ=5) 회귀. 예측값 높은 순 상위 10.
  ② 후보군 = 신호일 장중 변동(YZ 20일의 장중 몫 √V_장중) 이 그날 유니버스 상위 20%.
변형: P20 = 상위 20% 안에서 배우고 그 안에서 고른다 (본 안)
      P40 = 상위 40% 로 배우고 상위 20% 안에서 고른다
      U   = 유니버스 전체로 배우고 전체에서 고른다 (대조군 — 선택 대상 아님)
장중 변동은 구성원 거르기 전 원자료에서 롤링으로 만든다 (white2_s5·s7 과 같은 식).

사용 (에어, mop_model/ 에서):
  python3 experiments/white2_walkforward_v3.py --smoke        # 마지막 묶음 하나 · LGBM 만 · build/white2/smoke/
  python3 experiments/white2_walkforward_v3.py --check        # 장중 변동의 과거 값 불변 · s7 과 대조 (학습 없음)
  caffeinate -i nohup python3 experiments/white2_walkforward_v3.py --threads 8 > build/white2_wf3.log 2>&1 &
  python3 experiments/white2_walkforward_v3.py --eval         # 전체 실행이 끝난 뒤 한 번
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import config as cfg                     # noqa: E402
import white2_walkforward as w1          # noqa: E402
from model import _valid_split          # noqa: E402

OUT, START, END, EVERY, COST, K = w1.OUT, w1.START, w1.END, w1.EVERY, w1.COST, w1.K
M1_MIN, T_MIN, M4_FROM = w1.M1_MIN, w1.T_MIN, w1.M4_FROM
COST2 = 0.23                              # 함께 표기 (판정은 COST 0.30)
CLIP, DELTA = 10.0, 5.0                   # 목표 자르기 ±% · Huber δ (%)
KYZ, NV = 0.1390443, 20                   # YZ k · 창 (LLV indicator_calculator 와 같다)
POOL = {"P20": 0.8, "P40": 0.6, "U": None}   # 학습 후보군: 장중 변동 백분위 > 값
PICK = {"P20": 0.8, "P40": 0.8, "U": None}   # 고르는 후보군
CANDS = ["P20", "P40"]
SEED_FROM = "2026-11-26"                  # 이 가설을 낳은 한 달(매수일 11-27~12-24)의 신호일 시작 — 이 뒤를 뺀 값을 함께 보고
KEEP = w1.KEEP + ["s_in", "vp", "R"]


def intraday_vol(px):
    p = px[["Date", "Ticker", "Open", "High", "Low", "Close"]].sort_values(["Ticker", "Date"]).reset_index(drop=True)
    ok = (p.Open > 0) & (p.High > 0) & (p.Low > 0)
    O, H, L, C = [p[c].where(ok) for c in ("Open", "High", "Low", "Close")]
    p["_c"] = np.log(C / O)
    u, dn = np.log(H / O), np.log(L / O)
    p["_rs"] = u * (u - p._c) + dn * (dn - p._c)
    g = p.groupby("Ticker")
    v = KYZ * g._c.transform(lambda s: s.rolling(NV, min_periods=NV).var()) + (1 - KYZ) * g._rs.transform(lambda s: s.rolling(NV, min_periods=NV).mean())
    p["s_in"] = np.sqrt(v.clip(lower=0)) * 100.0
    return p[["Date", "Ticker", "s_in"]]


def prepare():
    d, cols = w1.prepare()
    d = d.merge(intraday_vol(w1.raw_px()), on=["Date", "Ticker"], how="left").sort_values(["Date", "Ticker"]).reset_index(drop=True)
    d["vp"] = d.groupby("Date").s_in.rank(pct=True)          # 신호일 구성원 안 백분위 — 라벨을 보지 않는다
    d["R"] = d.I.clip(-CLIP, CLIP)
    return d, cols


def fit_score(train, score, cols, use_cat):
    """v1 fit_score 와 같은 틀 — 분류기를 회귀기로, 손실을 Huber(δ) 로만 바꾼다. 점수 = 그날 점수 대상 안 백분위 평균."""
    import lightgbm as lgb
    TRf, VAf = _valid_split(train)
    m = lgb.LGBMRegressor(**{**cfg.LGBM_PARAMS, "objective": "huber", "alpha": DELTA})
    m.fit(TRf[cols], TRf.R, eval_set=[(VAf[cols], VAf.R)], eval_metric="huber", callbacks=[lgb.early_stopping(cfg.LGBM_EARLY_STOP, verbose=False)])
    s = pd.Series(m.predict(score[cols]), index=score.index).groupby(score.Date).rank(pct=True)
    it = {"lgb": int(m.best_iteration_ or 0)}
    if use_cat:
        from catboost import CatBoostRegressor
        hub = f"Huber:delta={DELTA}"
        cb = CatBoostRegressor(early_stopping_rounds=cfg.CAT_EARLY_STOP, **{**cfg.CAT_PARAMS, "loss_function": hub, "eval_metric": hub})
        cb.fit(TRf[cols].fillna(cfg.CAT_NAN), TRf.R, eval_set=(VAf[cols].fillna(cfg.CAT_NAN), VAf.R), verbose=False)
        s2 = pd.Series(cb.predict(score[cols].fillna(cfg.CAT_NAN)), index=score.index).groupby(score.Date).rank(pct=True)
        s = (s + s2) / 2.0
        it["cat"] = int(cb.get_best_iteration() or 0)
    return s, dict(rows=len(train), it=it)


def run(a):
    t0 = time.time()
    if a.threads:
        cfg.LGBM_PARAMS["n_jobs"] = a.threads
        cfg.CAT_PARAMS["thread_count"] = a.threads
    d, cols = prepare()
    out = os.path.join(OUT, "smoke") if a.smoke else OUT
    os.makedirs(out, exist_ok=True)
    alld = np.sort(d.Date.unique())
    prv = {alld[i]: alld[i - 1] for i in range(1, len(alld))}
    days = [x for x in alld if pd.Timestamp(START) <= x <= pd.Timestamp(END)]
    blocks = [days[i:i + EVERY] for i in range(0, len(days), EVERY)]
    if a.smoke:
        blocks = blocks[-1:]
    files = {v: os.path.join(out, f"wf3_{v}.parquet") for v in POOL}
    resume = (not a.smoke) and all(os.path.exists(f) for f in files.values())
    acc = {v: [pd.read_parquet(f)] if resume else [] for v, f in files.items()}
    done = set.intersection(*[set(acc[v][0].Date.unique()) for v in POOL]) if resume else set()
    sub = d[(d.Date >= START) & (d.Date <= END)]
    print(f"준비 {time.time()-t0:.0f}초 · 행 {len(d):,} · 점수일 {len(days)} · 재학습 {len(blocks)}회 · 피처 {len(cols)} · 장중 변동 결측 {d.s_in.isna().mean()*100:.1f}%"
          f" · 하루 후보 상위 20% {(sub.vp > 0.8).sum()/len(days):.0f} · 상위 40% {(sub.vp > 0.6).sum()/len(days):.0f} · 전체 {len(sub)/len(days):.0f} · 끝난 날 {len(done)}", flush=True)

    def save():
        for v, f in files.items():
            pd.concat(acc[v]).drop_duplicates(["Date", "Ticker"], keep="last").to_parquet(f, index=False)

    for bi, blk in enumerate(blocks):
        if all(x in done for x in blk):
            continue
        tb = time.time()
        info = {}
        for v, cut in POOL.items():
            use = d if cut is None else d[d.vp > cut]
            train = use[use.Date <= prv[blk[0]]].dropna(subset=["R"])
            score = use[use.Date.isin(blk)]
            s, m = fit_score(train, score, cols, not a.smoke)
            r = score[KEEP].copy()
            r["p"] = s.to_numpy()
            acc[v].append(r)
            info[v] = f"{m['rows']:,}행 it{m['it']}"
        print(f"  [{bi+1}/{len(blocks)}] {pd.Timestamp(blk[0]).date()} · {info} · {time.time()-tb:.0f}초 · 누적 {(time.time()-t0)/60:.0f}분", flush=True)
        if bi % 4 == 3 or bi == len(blocks) - 1:
            save()
    save()
    print(f"끝 · {(time.time()-t0)/60:.0f}분 → {out}", flush=True)


def evaluate(a):
    """사전 등록 v3 §6~§8. 지표 정의는 v1 §8 그대로 (기준선·I/σ 는 유니버스 전체에서). 라벨 없는 종목은 순위에서 뺀다."""
    dirp = os.path.join(OUT, "smoke") if a.smoke else OUT
    fr = {v: pd.read_parquet(os.path.join(dirp, f"wf3_{v}.parquet")) for v in POOL}
    ts = w1.tstat
    x = fr["U"]
    x = x[x.I.notna() & (x.Date >= START) & (x.Date <= END)].copy()
    x["vq"] = np.ceil(x.groupby("Date").YZ_20.rank(pct=True) * 5).clip(1, 5)
    ew, zall = x.groupby("Date").I.mean(), x.groupby("Date").z.mean()
    lowv = x.dropna(subset=["YZ_20"]).sort_values(["Date", "YZ_20"]).groupby("Date").head(K).groupby("Date").I.mean()
    idup = (x.dropna(subset=["b_idup20"]).sort_values(["Date", "b_idup20", "b_id20"], ascending=[True, False, False]).groupby("Date").head(K).groupby("Date").I.mean())
    hv10 = x.dropna(subset=["s_in"]).sort_values(["Date", "s_in"], ascending=[True, False]).groupby("Date").head(K).groupby("Date").I.mean()
    pool = x[x.vp > 0.8].groupby("Date").I.mean()
    print(f"평가 {dirp} · 거래일 {x.Date.nunique()} ({x.Date.min().date()}~{x.Date.max().date()}) · 유니버스 하루 {len(x)/x.Date.nunique():.0f} · 상위 20% 후보 하루 {(x.vp > 0.8).sum()/x.Date.nunique():.0f}")
    print(f"기준선 %/일(비용 전): 동일가중 {ew.mean():+.3f} · 저변동 10 {lowv.mean():+.3f} · 장중 양의 날 상위 10 {idup.mean():+.3f} · 장중 변동 상위 10 {hv10.mean():+.3f} · 상위 20% 후보 평균 {pool.mean():+.3f}")
    d20 = None
    f = os.path.join(OUT, "wf_D20.parquet")
    if os.path.exists(f):
        y = pd.read_parquet(f)
        y = y[y.I.notna() & (y.Date >= START) & (y.Date <= END)].copy()
        y["rk"] = y.groupby("Date").p.rank(ascending=False, method="first")
        d20 = set(zip(y[y.rk <= K].Date, y[y.rk <= K].Ticker))
    spec = [(v, v, PICK[v]) for v in POOL] + [("U→상위20%", "U", 0.8)]          # 마지막 = 전체로 배운 점수를 상위 20% 안에서 (함께 보고)
    rows, extra, qrows = [], [], []
    for name, src, cut in spec:
        y = fr[src]
        y = y[y.I.notna() & (y.Date >= START) & (y.Date <= END)].copy()
        if cut is not None:
            y = y[y.vp > cut]
        y["rk"] = y.groupby("Date").p.rank(ascending=False, method="first")
        y = y.merge(x[["Date", "Ticker", "vq"]], on=["Date", "Ticker"], how="left")
        top = y[y.rk <= K]
        dI, dz = top.groupby("Date").I.mean(), top.groupby("Date").z.mean()
        m2a, m2b, m3 = dI - lowv, dI - idup, dz - zall
        late = dI[dI.index >= pd.Timestamp(M4_FROM)]
        M1, M4 = dI.mean() - COST, late.mean() - COST
        c1 = M1 >= M1_MIN
        c2 = (m2a.mean() > 0 and ts(m2a) >= T_MIN and m2b.mean() > 0 and ts(m2b) >= T_MIN)
        c3 = (m3.mean() > 0 and ts(m3) >= T_MIN)
        c4 = M4 > 0
        rows.append({"변형": name, "일수": len(dI), "M1 비용(0.30) 뒤": M1, "M1 t": ts(dI - COST), "M2a 대 저변동": m2a.mean(), "M2a t": ts(m2a), "M2b 대 양의날": m2b.mean(), "M2b t": ts(m2b),
                     "M3 I/σ 초과": m3.mean(), "M3 t": ts(m3), "M4 2026-07~": M4, "M4 일수": len(late), "조건1": c1, "조건2": c2, "조건3": c3, "조건4": c4,
                     "통과": bool(c1 and c2 and c3 and c4) if name in CANDS else "대조·참고"})
        ic = y.groupby("Date").apply(lambda g: g.p.corr(g.I, method="spearman"))
        srt = dI.sort_values(ascending=False)
        k10 = int(round(len(srt) * 0.10))
        ok = ew.reindex(dI.index).notna()
        sl, ic0 = np.polyfit(ew.reindex(dI.index)[ok], dI[ok], 1)
        tk = set(zip(top.Date, top.Ticker))
        extra.append({"변형": name, "비용 전": dI.mean(), "비용 0.23 뒤": dI.mean() - COST2, "0.23 뒤 t": ts(dI - COST2), "M1 (~11-25 신호일만)": dI[dI.index < pd.Timestamp(SEED_FROM)].mean() - COST, "IC(고르는 후보 안)": ic.mean(),
                      "대 장중 변동 상위 10": (dI - hv10).mean(), "t ": ts(dI - hv10), "대 상위 20% 후보 평균": (dI - pool).mean(), "t  ": ts(dI - pool),
                      "대 동일가중": (dI - ew).mean(), "t   ": ts(dI - ew), "플러스인 날 %": (dI > 0).mean() * 100, "0.30 넘긴 날 %": (dI > COST).mean() * 100,
                      "일별 σ": dI.std(), "최악일": dI.min(), "좋은 10% 날 빼면": srt.iloc[k10:].mean(), "절편": ic0, "기울기(대 유니버스 낮)": sl,
                      "변동성 1~2분위 %": (top.vq <= 2).mean() * 100, "변동성 5분위 %": (top.vq == 5).mean() * 100, "평균 장중 변동": top.s_in.mean(),
                      "v1 (라) 와 겹침/일": (len(tk & d20) / max(len(dI), 1)) if d20 else np.nan})
        q = (dI - COST).groupby(dI.index.year.astype(str) + "Q" + dI.index.quarter.astype(str)).mean()
        qrows.append(q.rename(name))
    R, E, Q = pd.DataFrame(rows), pd.DataFrame(extra), pd.concat(qrows, axis=1)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 50)
    for nm, df, idx in [("eval3_select 선택 규칙 (§6)", R, False), ("eval3_extra 함께 보고 (§7)", E, False), ("eval3_quarter 분기별 M1", Q, True)]:
        print("\n" + "=" * 8, nm)
        print(df.round(3).to_string(index=idx))
        df.to_csv(os.path.join(dirp, nm.split(" ")[0] + ".csv"), index=idx)
    ok = R[R["통과"] == True]                                   # noqa: E712
    if a.smoke:
        print("\n(스모크 — 숫자는 의미 없다. 코드가 도는지만 본다.)")
    elif len(ok):
        print(f"\n→ 선택: {ok.sort_values('M1 비용(0.30) 뒤', ascending=False).iloc[0]['변형']} (통과 {list(ok['변형'])}) — 다음 = 그림자 60거래일")
    else:
        print("\n→ 네 조건을 모두 넘은 변형 없음 — 그림자 없이 결과만 보고한다 (사전 등록 v3 §8)")


def check(a):
    """장중 변동: 자료를 CAUSAL_CUT 에서 잘라 만든 값과 전체로 만든 값이 같은가 · s7 의 '장중 변동 상위 10' 과 같은가. 학습 없음."""
    full, cut = intraday_vol(w1.raw_px()), intraday_vol(w1.raw_px(w1.CAUSAL_CUT))
    m = cut.merge(full, on=["Date", "Ticker"], suffixes=("_c", "_f"))
    diff = ~((m.s_in_c.isna() & m.s_in_f.isna()) | np.isclose(m.s_in_c, m.s_in_f, rtol=1e-9, atol=1e-12, equal_nan=True))
    print(f"장중 변동 과거 값: 비교 {len(m):,}행 · 다른 행 {int(diff.sum())}")
    d, cols = prepare()
    y = d[d.I.notna() & d.s_in.notna()]
    hv = y.sort_values(["Date", "s_in"], ascending=[True, False]).groupby("Date").head(K).groupby("Date").I.mean()
    s7 = pd.read_csv(os.path.join(OUT, "s7_daily.csv"), parse_dates=[0], index_col=0).top10
    dates = np.sort(d.Date.unique())
    nd = dict(zip(dates[:-1], dates[1:]))
    hv.index = hv.index.map(nd)
    j = pd.concat([hv.rename("v3"), s7.rename("s7")], axis=1).dropna()
    print(f"장중 변동 상위 10 의 다음 날 I — s7 과 겹치는 {len(j)}일: 평균 v3 {j.v3.mean():+.3f} · s7 {j.s7.mean():+.3f} · 상관 {j.v3.corr(j.s7):.4f} · 같은 값인 날 {(np.isclose(j.v3, j.s7, atol=1e-6)).mean()*100:.1f}%")
    sub = d[(d.Date >= START) & (d.Date <= END)]
    p20 = sub[sub.vp > 0.8]
    print(f"점수일 구간 하루 후보: 전체 {len(sub)/sub.Date.nunique():.0f} · 상위 40% {(sub.vp > 0.6).sum()/sub.Date.nunique():.0f} · 상위 20% {len(p20)/sub.Date.nunique():.0f}"
          f" · 상위 20% 중 라벨 있는 행 {p20.I.notna().mean()*100:.1f}% · ±{CLIP:.0f}% 에서 잘린 행: 상위 20% {(p20.I.abs() > CLIP).mean()*100:.2f}% · 전체 {(sub.I.abs() > CLIP).mean()*100:.2f}%")
    print(f"상위 20% 후보의 I: 평균 {p20.I.mean():+.3f} · 표준편차 {p20.I.std():.2f} · |I| 중앙 {p20.I.abs().median():.2f} · 전체 유니버스 표준편차 {sub.I.std():.2f}")
    tr = d[(d.Date < START) & d.R.notna()]
    print(f"첫 재학습의 학습 행: 전체 {len(tr):,} · 상위 40% {(tr.vp > 0.6).sum():,} · 상위 20% {(tr.vp > 0.8).sum():,} · 피처 {len(cols)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    check(a) if a.check else evaluate(a) if a.eval else run(a)


if __name__ == "__main__":
    main()
