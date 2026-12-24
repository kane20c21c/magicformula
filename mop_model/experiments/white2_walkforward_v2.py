# -*- coding: utf-8 -*-
"""
white2_walkforward_v2.py — 화이트포트 재설계 사전 등록 v2: 일봉 장중 피처 사다리 (검증 전용 · 운영 아님)

사전 등록 = experiments/white2_prereg_v2.md. ⚠ 아래 상수는 사전 등록 값이다 — 결과를 보고 바꾸지 않는다.
v1(목표 비교)과 같은 틀 — 목표는 E(I/σ_i > 그날 중앙값) 하나로 고정하고 피처만 바꾼다.
  F0 = v1 의 148개 (기준 — v1 결과 build/white2/wf_E.parquet 을 그대로 쓴다, 다시 돌리지 않는다)
  F1 = F0 + p_clv20 (20일 평균 마감 위치)        F2 = F0 + m_idup60 (60일 장중 양의 날 비율)
  F3 = F0 + m_id60 (60일 평균 장중 수익)         F4 = F0 + 셋 모두
새 피처는 구성원 거르기 전 원자료에서 만든다 (white2_s3_feature_facts.py 와 같은 정의 · 롤링만).

사용 (에어, mop_model/ 에서):
  python3 experiments/white2_walkforward_v2.py --smoke
  python3 experiments/white2_walkforward_v2.py --causality
  caffeinate -i nohup python3 experiments/white2_walkforward_v2.py --threads 8 > build/white2_wf2.log 2>&1 &
  python3 experiments/white2_walkforward_v2.py --eval
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import config as cfg                     # noqa: E402
import white2_walkforward as w1          # noqa: E402

OUT, START, END, EVERY, COST, K = w1.OUT, w1.START, w1.END, w1.EVERY, w1.COST, w1.K
M1_MIN, T_MIN, M4_FROM = w1.M1_MIN, w1.T_MIN, w1.M4_FROM
TARGET = "E"
NEW = ["p_clv20", "m_idup60", "m_id60"]
VARIANTS = {"F1": ["p_clv20"], "F2": ["m_idup60"], "F3": ["m_id60"], "F4": list(NEW)}
KEEP = w1.KEEP + NEW


def new_feats(px):
    p = px[["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]].sort_values(["Ticker", "Date"]).reset_index(drop=True)
    ok = (p.Open > 0) & (p.High > 0) & (p.Low > 0) & (p.Volume > 0)
    O, H, L, C = [p[c].where(ok) for c in ("Open", "High", "Low", "Close")]
    p["_id1"] = C / O - 1.0
    hl = (H - L).where((H - L) > 0)
    p["_clv"] = (C - L) / hl
    p["_up"] = (p._id1 > 0).astype(float).where(p._id1.notna())
    g = p.groupby("Ticker")
    p["p_clv20"] = g._clv.transform(lambda s: s.rolling(20, min_periods=15).mean())
    p["m_idup60"] = g._up.transform(lambda s: s.rolling(60, min_periods=40).mean())
    p["m_id60"] = g._id1.transform(lambda s: s.rolling(60, min_periods=40).mean())
    return p[["Date", "Ticker"] + NEW]


def prepare():
    d, cols = w1.prepare()
    d = d.merge(new_feats(w1.raw_px()), on=["Date", "Ticker"], how="left").sort_values(["Date", "Ticker"]).reset_index(drop=True)
    return d, cols


def run(a):
    t0 = time.time()
    if a.threads:
        cfg.LGBM_PARAMS["n_jobs"] = a.threads; cfg.CAT_PARAMS["thread_count"] = a.threads
    d, f0 = prepare()
    out = os.path.join(OUT, "smoke") if a.smoke else OUT
    os.makedirs(out, exist_ok=True)
    alld = np.sort(d.Date.unique()); prv = {alld[i]: alld[i - 1] for i in range(1, len(alld))}
    days = [x for x in alld if pd.Timestamp(START) <= x <= pd.Timestamp(END)]
    blocks = [days[i:i + EVERY] for i in range(0, len(days), EVERY)]
    if a.smoke:
        blocks = blocks[-1:]
    files = {v: os.path.join(out, f"wf2_{v}.parquet") for v in VARIANTS}
    resume = (not a.smoke) and all(os.path.exists(f) for f in files.values())
    acc = {v: [pd.read_parquet(f)] if resume else [] for v, f in files.items()}
    done = set.intersection(*[set(acc[v][0].Date.unique()) for v in VARIANTS]) if resume else set()
    print(f"준비 {time.time()-t0:.0f}초 · 행 {len(d):,} · 점수일 {len(days)} · 재학습 {len(blocks)}회 · 목표 {TARGET} · F0 {len(f0)} · "
          f"새 피처 결측 {dict((c, round(float(d[c].isna().mean()*100), 1)) for c in NEW)} · 끝난 날 {len(done)}", flush=True)

    def save():
        for v, f in files.items():
            pd.concat(acc[v]).drop_duplicates(["Date", "Ticker"], keep="last").to_parquet(f, index=False)

    for bi, blk in enumerate(blocks):
        if all(x in done for x in blk):
            continue
        tb = time.time(); sc = d[d.Date.isin(blk)]; info = {}
        train = d[d.Date <= prv[blk[0]]].dropna(subset=[TARGET])
        for v, extra in VARIANTS.items():
            s, m = w1.fit_score(train, sc, f0 + extra, TARGET, not a.smoke)
            r = sc[KEEP].copy(); r["p"] = s.to_numpy()
            acc[v].append(r); info[v] = m["auc"]
        print(f"  [{bi+1}/{len(blocks)}] {pd.Timestamp(blk[0]).date()} 학습 {len(train):,}행 · AUC {info} · {time.time()-tb:.0f}초 · 누적 {(time.time()-t0)/60:.0f}분", flush=True)
        if bi % 4 == 3 or bi == len(blocks) - 1:
            save()
    save()
    print(f"끝 · {(time.time()-t0)/60:.0f}분 → {out}", flush=True)


def evaluate(a):
    dirp = os.path.join(OUT, "smoke") if a.smoke else OUT
    fr = {"F0": pd.read_parquet(os.path.join(dirp if os.path.exists(os.path.join(dirp, "wf_E.parquet")) else OUT, "wf_E.parquet"))}
    for v in VARIANTS:
        fr[v] = pd.read_parquet(os.path.join(dirp, f"wf2_{v}.parquet"))
    days = set.intersection(*[set(f.Date.unique()) for f in fr.values()])
    x = fr["F0"]; x = x[x.I.notna() & x.Date.isin(days) & (x.Date >= START) & (x.Date <= END)].copy()
    x["vq"] = np.ceil(x.groupby("Date").YZ_20.rank(pct=True) * 5).clip(1, 5)
    ew, zall = x.groupby("Date").I.mean(), x.groupby("Date").z.mean()
    lowv = x.dropna(subset=["YZ_20"]).sort_values(["Date", "YZ_20"]).groupby("Date").head(K).groupby("Date").I.mean()
    idup = (x.dropna(subset=["b_idup20"]).sort_values(["Date", "b_idup20", "b_id20"], ascending=[True, False, False])
            .groupby("Date").head(K).groupby("Date").I.mean())
    print(f"평가 {dirp} · 거래일 {x.Date.nunique()} ({x.Date.min().date()}~{x.Date.max().date()}) · 목표 {TARGET}")
    rows, base, tops = [], None, {}
    for v, y in fr.items():
        y = y[y.I.notna() & y.Date.isin(days) & (y.Date >= START) & (y.Date <= END)].copy()
        y["rk"] = y.groupby("Date").p.rank(ascending=False, method="first")
        y = y.merge(x[["Date", "Ticker", "vq"]], on=["Date", "Ticker"], how="left")
        top = y[y.rk <= K]; tops[v] = set(zip(top.Date, top.Ticker))
        dI, dz = top.groupby("Date").I.mean(), top.groupby("Date").z.mean()
        if v == "F0":
            base = dI
        m2a, m2b, m3 = dI - lowv, dI - idup, dz - zall
        late = dI[dI.index >= pd.Timestamp(M4_FROM)]
        M1, M4 = dI.mean() - COST, late.mean() - COST
        c1 = M1 >= M1_MIN; c2 = (m2a.mean() > 0 and w1.tstat(m2a) >= T_MIN and m2b.mean() > 0 and w1.tstat(m2b) >= T_MIN)
        c3 = (m3.mean() > 0 and w1.tstat(m3) >= T_MIN); c4 = M4 > 0
        ic = y.groupby("Date").apply(lambda g: g.p.corr(g.I, method="spearman"))
        rows.append({"변형": v, "피처": "F0" if v == "F0" else "F0+" + "+".join(VARIANTS[v]), "M1 비용 뒤": M1, "M1 t": w1.tstat(dI - COST),
                     "대 F0 (같은 날)": (dI - base).mean(), "대 F0 t": w1.tstat(dI - base) if v != "F0" else np.nan,
                     "M2a": m2a.mean(), "M2a t": w1.tstat(m2a), "M2b": m2b.mean(), "M2b t": w1.tstat(m2b), "M3": m3.mean(), "M3 t": w1.tstat(m3),
                     "M4 2026-07~": M4, "IC": ic.mean(), "E 적중": top.E.mean() * 100, "변동성 1~2분위 %": (top.vq <= 2).mean() * 100,
                     "F0 와 겹침/일": len(tops[v] & tops["F0"]) / max(len(tops["F0"]), 1) * K,
                     "조건1": c1, "조건2": c2, "조건3": c3, "조건4": c4, "통과": "기준" if v == "F0" else bool(c1 and c2 and c3 and c4)})
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print(R.round(3).to_string(index=False)); R.to_csv(os.path.join(dirp, "eval2_select.csv"), index=False)
    ok = R[R["통과"] == True]                                   # noqa: E712
    if a.smoke:
        print("\n(스모크 — 숫자는 의미 없다.)")
    elif len(ok):
        print(f"\n→ 선택: {ok.sort_values('M1 비용 뒤', ascending=False).iloc[0]['변형']} (통과 {list(ok['변형'])}) — 다음 = 그림자 60거래일")
    else:
        print("\n→ 네 조건을 모두 넘은 변형 없음 — 일봉 피처 사다리는 여기서 닫는다 (사전 등록 v2 §6)")


def causality(a):
    full, cut = new_feats(w1.raw_px()), new_feats(w1.raw_px(w1.CAUSAL_CUT))
    m = cut.merge(full, on=["Date", "Ticker"], suffixes=("_c", "_f"))
    for c in NEW:
        x, y = m[c + "_c"], m[c + "_f"]
        diff = ~((x.isna() & y.isna()) | np.isclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True))
        print(f"{c}: 비교 {len(m):,}행 · 다른 행 {int(diff.sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--eval", action="store_true"); ap.add_argument("--causality", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    causality(a) if a.causality else evaluate(a) if a.eval else run(a)


if __name__ == "__main__":
    main()
