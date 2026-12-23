# -*- coding: utf-8 -*-
"""
white2_walkforward.py — 화이트포트 재설계 사전 등록 v1: 목표 비교 워크포워드 (검증 전용 · 운영 아님)

사전 등록 = experiments/white2_prereg_v1.md (케인 승인 2026-12-23 20:18, 커밋 e12d28f).
⚠ 아래 상수(구간·비용·목표·피처·선택 규칙)는 사전 등록 값이다 — 결과를 보고 바꾸지 않는다.

무엇을 하나:
  같은 피처 F0(148) · 같은 학습기(운영 설정 LightGBM + CatBoost, 그날 안 백분위 평균) · 5거래일 재학습으로
  학습 목표만 바꿔 네 번 학습한다 — A (I>0) · E (I/σ_i > 그날 중앙값) · D20 (그날 상위 20%) · CUR (그날 중앙값 초과, 대조군).
  I = 다음 거래일 종가/시가 − 1 (%). 라벨은 유니버스 구성원 거르기 '전' 원자료에서 만든다 (재편입일 라벨 방지).

산출: build/white2/wf_{목표}.parquet (Date·Ticker·I·z·σ_i·YZ_20·기준선 재료·목표 4개·p) · feat_{END}.parquet(캐시)
      --eval → build/white2/eval_*.csv + 선택 규칙 판정 출력

사용 (에어, mop_model/ 에서):
  python3 experiments/white2_walkforward.py --smoke                 # 마지막 묶음 하나 · LGBM 만 · build/white2/smoke/ 에 저장
  python3 experiments/white2_walkforward.py --causality             # 피처를 2026-06-30 기준으로 다시 만들어 과거 값 비교 (학습 없음)
  caffeinate -i nohup python3 experiments/white2_walkforward.py --threads 8 > build/white2_wf.log 2>&1 &
  python3 experiments/white2_walkforward.py --eval                  # 전체 실행이 끝난 뒤 한 번
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import config as cfg                     # noqa: E402
import intra                             # noqa: E402
from model import _valid_split          # noqa: E402

OUT = os.environ.get("WHITE2_OUT") or os.path.join(cfg.OUT_DIR, "white2")
START, END, EVERY = "2024-09-02", "2026-12-18", 5          # 점수일 (사전 등록 §7)
COST, K = 0.30, 10                                          # 왕복 비용 % · 상위 K (§3)
M1_MIN, T_MIN, M4_FROM = 0.15, 2.0, "2026-07-01"            # 선택 규칙 (§9)
TARGETS = ["A", "E", "D20", "CUR"]; CANDS = ["A", "E", "D20"]
BANNED = ["wy_phase", "wy_label", "vol_idx", "xs_vol_idx", "s1_vol_idx", "close_idx", "xs_close_idx", "s1_close_idx"]
CAUSAL_CUT = "2026-06-30"
BM = "102110"                                               # TIGER 200 — 쇼크일 참고 값용
KEEP = ["Date", "Ticker", "sector_top", "I", "z", "sig_i", "YZ_20", "b_id20", "b_idup20", "bm_gap_T1"] + TARGETS


def raw_px(cutoff=None):
    px = pd.concat([pd.read_parquet(cfg.CORE), pd.read_parquet(cfg.EXTEND)], ignore_index=True)
    px["Ticker"] = px.Ticker.astype(str).str.zfill(6); px["Date"] = pd.to_datetime(px.Date)
    return px[px.Date <= pd.Timestamp(cutoff)].copy() if cutoff else px


def labels(px):
    """구성원 거르기 전 원자료에서 라벨·σ_i·기준선 재료를 만든다 (§4)."""
    p = px[["Date", "Ticker", "Open", "Close", "Volume", "YZ_20"]].sort_values(["Ticker", "Date"]).reset_index(drop=True)
    dates = np.sort(p.Date.unique()); nd = dict(zip(dates[:-1], dates[1:]))
    g = p.groupby("Ticker")
    ok_o = p.Open > 0
    p["_id1"] = np.where(ok_o, p.Close / p.Open.where(ok_o) - 1.0, np.nan)
    p["sig_i"] = g._id1.transform(lambda s: s.rolling(20, min_periods=15).std())
    p["b_id20"] = g._id1.transform(lambda s: s.rolling(20, min_periods=15).mean())
    p["b_idup20"] = g._id1.transform(lambda s: (s > 0).astype(float).where(s.notna()).rolling(20, min_periods=15).mean())
    nxd, nxo, nxc, nxv = g.Date.shift(-1), g.Open.shift(-1), g.Close.shift(-1), g.Volume.shift(-1)
    ok = (nxd == p.Date.map(nd)) & (nxo > 0) & (nxv > 0)
    p["I"] = np.where(ok, nxc / nxo - 1.0, np.nan) * 100.0
    bm = p[p.Ticker == BM]
    gap = pd.Series(np.where(ok[bm.index], nxo[bm.index] / bm.Close - 1.0, np.nan) * 100.0, index=bm.Date.to_numpy())
    p["bm_gap_T1"] = p.Date.map(gap)
    return p[["Date", "Ticker", "I", "sig_i", "b_id20", "b_idup20", "YZ_20", "bm_gap_T1"]]


def features(px, today, name):
    fo = os.path.join(OUT, name)
    if os.path.exists(fo):
        return pd.read_parquet(fo)
    from build_panel import build_panel
    from build_features import build_features
    d = build_features(panel_df=build_panel(px=px, save=False, today=today), save=False)
    d = intra.add_intra_feats(d)
    d["Date"] = pd.to_datetime(d.Date); d["Ticker"] = d.Ticker.astype(str).str.zfill(6)
    d.to_parquet(fo, index=False)
    return d


def f0_cols(d):
    c = json.load(open(cfg.COLS_JSON))["CHAMPION_V2"]
    cols = [x for x in c if "close_idx" not in x] + list(intra.INTRA_COLS)
    bad = [x for x in cols if x in BANNED or x.startswith("wy_") or "wy_" in x]
    assert not bad, f"금지 피처가 F0 에 있다: {bad}"
    miss = [x for x in cols if x not in d.columns]
    assert not miss, f"피처 열 없음: {miss}"
    assert len(cols) == 148 and len(set(cols)) == 148, f"F0 개수 {len(cols)} (사전 등록 148)"
    return cols


def add_targets(d):
    """그날 통계는 라벨 있는 후보군(= 신호일 구성원 행) 안에서 (§5)."""
    d = d.copy()
    d["z"] = d.I / (d.sig_i.where(d.sig_i > 0) * 100.0)
    v = d.I.notna()
    med = d[v].groupby("Date").I.transform("median").reindex(d.index)
    pct = d[v].groupby("Date").I.rank(pct=True).reindex(d.index)
    vz = v & d.z.notna()
    zmed = d[vz].groupby("Date").z.transform("median").reindex(d.index)
    d["A"] = np.where(v, (d.I > 0).astype(float), np.nan)
    d["CUR"] = np.where(v, (d.I > med).astype(float), np.nan)
    d["D20"] = np.where(v, (pct > 0.8).astype(float), np.nan)
    d["E"] = np.where(vz, (d.z > zmed).astype(float), np.nan)
    return d


def fit_score(train, sc, cols, target, use_cat):
    """leakfree_walkforward.fit_score 와 같은 학습·앙상블 (운영 model 설정)."""
    import lightgbm as lgb
    TRf, VAf = _valid_split(train)
    m = lgb.LGBMClassifier(**cfg.LGBM_PARAMS)
    m.fit(TRf[cols], TRf[target], eval_set=[(VAf[cols], VAf[target])], eval_metric="auc",
          callbacks=[lgb.early_stopping(cfg.LGBM_EARLY_STOP, verbose=False)])
    s = pd.Series(m.predict_proba(sc[cols])[:, 1], index=sc.index).groupby(sc.Date).rank(pct=True)
    if use_cat:
        from catboost import CatBoostClassifier
        cb = CatBoostClassifier(early_stopping_rounds=cfg.CAT_EARLY_STOP, **cfg.CAT_PARAMS)
        cb.fit(TRf[cols].fillna(cfg.CAT_NAN), TRf[target], eval_set=(VAf[cols].fillna(cfg.CAT_NAN), VAf[target]), verbose=False)
        s2 = pd.Series(cb.predict_proba(sc[cols].fillna(cfg.CAT_NAN))[:, 1], index=sc.index).groupby(sc.Date).rank(pct=True)
        s = (s + s2) / 2.0
    return s, dict(rows=len(train), auc=round(float(m.best_score_["valid_0"]["auc"]), 4), it=int(m.best_iteration_ or 0))


def prepare():
    os.makedirs(OUT, exist_ok=True)
    px = raw_px()
    d = features(px, END, f"feat_{END}.parquet")
    d = d.merge(labels(px), on=["Date", "Ticker"], how="left")
    d = add_targets(d).sort_values(["Date", "Ticker"]).reset_index(drop=True)
    return d, f0_cols(d)


def run(a):
    t0 = time.time()
    if a.threads:
        cfg.LGBM_PARAMS["n_jobs"] = a.threads; cfg.CAT_PARAMS["thread_count"] = a.threads
    d, cols = prepare()
    out = os.path.join(OUT, "smoke") if a.smoke else OUT
    os.makedirs(out, exist_ok=True)
    alld = np.sort(d.Date.unique()); prv = {alld[i]: alld[i - 1] for i in range(1, len(alld))}
    days = [x for x in alld if pd.Timestamp(START) <= x <= pd.Timestamp(END)]
    blocks = [days[i:i + EVERY] for i in range(0, len(days), EVERY)]
    if a.smoke:
        blocks = blocks[-1:]
    files = {t: os.path.join(out, f"wf_{t}.parquet") for t in TARGETS}
    resume = (not a.smoke) and all(os.path.exists(f) for f in files.values())
    acc = {t: [pd.read_parquet(f)] if resume else [] for t, f in files.items()}
    done = set.intersection(*[set(acc[t][0].Date.unique()) for t in TARGETS]) if resume else set()
    print(f"준비 {time.time()-t0:.0f}초 · 행 {len(d):,} · 점수일 {len(days)} ({pd.Timestamp(days[0]).date()}~{pd.Timestamp(days[-1]).date()})"
          f" · 재학습 {len(blocks)}회 · 피처 {len(cols)} · 끝난 날 {len(done)}", flush=True)

    def save():
        for t, f in files.items():
            pd.concat(acc[t]).drop_duplicates(["Date", "Ticker"], keep="last").to_parquet(f, index=False)

    for bi, blk in enumerate(blocks):
        if all(x in done for x in blk):
            continue
        tb = time.time(); sc = d[d.Date.isin(blk)]; info = {}
        for t in TARGETS:
            train = d[d.Date <= prv[blk[0]]].dropna(subset=[t])
            s, m = fit_score(train, sc, cols, t, not a.smoke)
            r = sc[KEEP].copy(); r["p"] = s.to_numpy()
            acc[t].append(r); info[t] = m["auc"]
        print(f"  [{bi+1}/{len(blocks)}] {pd.Timestamp(blk[0]).date()} 학습 {m['rows']:,}행 · AUC {info} · {time.time()-tb:.0f}초 · 누적 {(time.time()-t0)/60:.0f}분", flush=True)
        if bi % 4 == 3 or bi == len(blocks) - 1:
            save()
    save()
    print(f"끝 · {(time.time()-t0)/60:.0f}분 → {out}", flush=True)


def tstat(s):
    s = pd.Series(s).dropna()
    return float(s.mean() / s.std(ddof=1) * np.sqrt(len(s))) if len(s) > 2 and s.std(ddof=1) > 0 else np.nan


def evaluate(a):
    """사전 등록 §8~§11. 표본 = 거래일. 라벨 없는 종목은 순위에서 뺀다 (§3)."""
    dirp = os.path.join(OUT, "smoke") if a.smoke else OUT
    fr = {t: pd.read_parquet(os.path.join(dirp, f"wf_{t}.parquet")) for t in TARGETS}
    x = fr["CUR"]; x = x[x.I.notna() & (x.Date >= START) & (x.Date <= END)].copy()
    x["vq"] = np.ceil(x.groupby("Date").YZ_20.rank(pct=True) * 5).clip(1, 5)
    ew, zall = x.groupby("Date").I.mean(), x.groupby("Date").z.mean()
    lowv = x.dropna(subset=["YZ_20"]).sort_values(["Date", "YZ_20"]).groupby("Date").head(K).groupby("Date").I.mean()
    idup = (x.dropna(subset=["b_idup20"]).sort_values(["Date", "b_idup20", "b_id20"], ascending=[True, False, False])
            .groupby("Date").head(K).groupby("Date").I.mean())
    shock = x.groupby("Date").bm_gap_T1.first() <= -2.0
    print(f"평가 {dirp} · 거래일 {x.Date.nunique()} ({x.Date.min().date()}~{x.Date.max().date()}) · 후보군 하루 평균 {len(x)/x.Date.nunique():.0f}종목"
          f" · 쇼크일(TIGER200 시가갭 ≤ −2%) {int(shock.sum())}일")
    print(f"기준선 %/일: 동일가중 {ew.mean():+.3f} · 저변동 10 {lowv.mean():+.3f} · 장중 양의 날 상위 10 {idup.mean():+.3f}")
    rows, extra, tops, qrows = [], [], {}, []
    for t in TARGETS:
        y = fr[t]; y = y[y.I.notna() & (y.Date >= START) & (y.Date <= END)].copy()
        y["rk"] = y.groupby("Date").p.rank(ascending=False, method="first")
        y = y.merge(x[["Date", "Ticker", "vq"]], on=["Date", "Ticker"], how="left")
        top = y[y.rk <= K]; tops[t] = set(zip(top.Date, top.Ticker))
        dI, dz = top.groupby("Date").I.mean(), top.groupby("Date").z.mean()
        m2a, m2b, m3 = dI - lowv, dI - idup, dz - zall
        late = dI[dI.index >= pd.Timestamp(M4_FROM)]
        M1, M4 = dI.mean() - COST, late.mean() - COST
        c1, c2 = M1 >= M1_MIN, (m2a.mean() > 0 and tstat(m2a) >= T_MIN and m2b.mean() > 0 and tstat(m2b) >= T_MIN)
        c3, c4 = (m3.mean() > 0 and tstat(m3) >= T_MIN), M4 > 0
        rows.append({"목표": t, "일수": len(dI), "M1 비용 뒤": M1, "M1 t": tstat(dI - COST), "M2a 대 저변동": m2a.mean(), "M2a t": tstat(m2a),
                     "M2b 대 양의날": m2b.mean(), "M2b t": tstat(m2b), "M3 I/σ 초과": m3.mean(), "M3 t": tstat(m3),
                     "M4 2026-07~": M4, "M4 일수": len(late), "조건1": c1, "조건2": c2, "조건3": c3, "조건4": c4,
                     "통과": bool(c1 and c2 and c3 and c4) if t in CANDS else "대조군"})
        ic = y.groupby("Date").apply(lambda g: g.p.corr(g.I, method="spearman"))
        e = {"목표": t, "IC": ic.mean(), "비용 전": dI.mean(), "초과(대 동일가중)": (dI - ew).mean(), "초과 t": tstat(dI - ew),
             "플러스인 날 %": (dI > 0).mean() * 100, "최악일": dI.min(), "일별 σ": dI.std(),
             "쇼크일 제외 M1": dI[~shock.reindex(dI.index).fillna(False)].mean() - COST,
             "변동성 1~2분위 %": (top.vq <= 2).mean() * 100, "변동성 4~5분위 %": (top.vq >= 4).mean() * 100}
        for u in TARGETS:
            e[u + " 적중"] = top[u].mean() * 100; e[u + " 기저"] = y[u].mean() * 100
        extra.append(e)
        q = (dI - COST).groupby(dI.index.year.astype(str) + "Q" + dI.index.quarter.astype(str)).mean()
        qrows.append(q.rename(t))
    R, E, Q = pd.DataFrame(rows), pd.DataFrame(extra), pd.concat(qrows, axis=1)
    ov = pd.DataFrame([[len(tops[i] & tops[j]) / max(len(tops[i]), 1) * K for j in TARGETS] for i in TARGETS], index=TARGETS, columns=TARGETS)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for nm, df, idx in [("eval_select 선택 규칙 (§9)", R, False), ("eval_extra 함께 보고 (§11)", E, False),
                        ("eval_quarter 분기별 M1", Q, True), ("eval_overlap 상위 10 겹침(종목 수/일)", ov, True)]:
        print("\n" + "=" * 8, nm); print(df.round(3).to_string(index=idx))
        df.to_csv(os.path.join(dirp, nm.split(" ")[0] + ".csv"), index=idx)
    ok = R[(R["통과"] == True)]                                   # noqa: E712
    if a.smoke:
        print("\n(스모크 — 숫자는 의미 없다. 코드가 도는지만 본다.)")
    elif len(ok):
        print(f"\n→ 선택: {ok.sort_values('M1 비용 뒤', ascending=False).iloc[0]['목표']} (통과 {list(ok['목표'])}) — 다음 = 그림자 60거래일 (§10)")
    else:
        print("\n→ 네 조건을 모두 넘은 후보 없음 — 그림자 없이 결과만 보고하고 피처 단계를 다시 사전 등록한다 (§9)")


def causality(a):
    """피처를 CAUSAL_CUT 까지만 있는 자료로 다시 만들어, 그날 이전 값이 전체 자료로 만든 값과 같은지 본다 (§12). 학습 없음."""
    os.makedirs(OUT, exist_ok=True)
    full = features(raw_px(), END, f"feat_{END}.parquet")
    # today 는 END 그대로 — build_panel 은 today 가 유니버스 규칙 적용일(ACTIVE_FROM) 전이면 구성원을 거르지 않는다.
    # 자료만 CAUSAL_CUT 에서 자르고 구성원 규칙은 똑같이 걸어야 같은 후보군끼리 비교가 된다.
    cut = features(raw_px(CAUSAL_CUT), END, f"feat_cut_{CAUSAL_CUT}.parquet")
    cols = f0_cols(full)
    m = cut.merge(full, on=["Date", "Ticker"], how="outer", suffixes=("_c", "_f"), indicator=True)
    m = m[m.Date <= pd.Timestamp(CAUSAL_CUT)]
    print(f"행: 둘 다 {int((m._merge == 'both').sum()):,} · 잘라 만든 쪽만 {int((m._merge == 'left_only').sum()):,} · 전체 쪽만 {int((m._merge == 'right_only').sum()):,}")
    b = m[m._merge == "both"]; res = []
    for c in cols:
        x, y = b[c + "_c"].astype(float), b[c + "_f"].astype(float)
        same = (x.isna() & y.isna()) | (np.isclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True))
        res.append({"피처": c, "다른 행": int((~same).sum()), "다른 비율 %": (~same).mean() * 100,
                    "최대 차이": float((x - y).abs().max()) if (~same).any() else 0.0})
    r = pd.DataFrame(res).sort_values("다른 행", ascending=False)
    r.to_csv(os.path.join(OUT, "causality.csv"), index=False)
    print(f"피처 {len(cols)}개 중 과거 값이 달라진 피처 {int((r['다른 행'] > 0).sum())}개")
    print(r[r["다른 행"] > 0].head(40).round(6).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--eval", action="store_true")
    ap.add_argument("--causality", action="store_true")
    ap.add_argument("--threads", type=int, default=None, help="LGBM n_jobs · CatBoost thread_count (기본 config 4)")
    a = ap.parse_args()
    if a.causality:
        causality(a)
    elif a.eval:
        evaluate(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
