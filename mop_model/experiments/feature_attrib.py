# -*- coding: utf-8 -*-
"""
feature_attrib.py — 데이 v1 · 유데이 v3 · 화이트 모델의 피처 기여도(SHAP), 운영과 같은 워크포워드 (검증 전용, 운영 아님)

케인 2026-12-17: "실제와 동일하게 walk forward 방식으로".
  운영 run_daily.signal() 과 같은 규칙으로 날마다 처음부터 학습한다 —
    학습 = 신호일 직전 거래일까지 라벨 확정분 · 조기종료 valid = 학습 구간 최근 15% · LGBM + CatBoost · 그날 안 백분위 평균 앙상블.
  모델 파일은 운영에서도 저장하지 않으므로(model.py 머리 주석) 기여도를 보려면 다시 학습해야 한다.

기여도:
  LGBM  = booster.predict(pred_contrib=True)   (로짓 단위)
  Cat   = get_feature_importance(type="ShapValues")
  앙상블 = 두 모델 각각을 "그날 점수 마진의 표준편차" 로 나눠 같은 눈금으로 맞춘 뒤 평균 (운영 앙상블이 순위 평균이라 원 단위를 더할 수 없다).

멤버십 재현 (2026-12-17 21:10 고침): 신호 날짜마다 **그때 LLV 에 있던 종목만으로** 패널·피처를 다시 만든다.
  그때 종목 = 저장된 신호 파일(signals·signals_white·signals_v2·v3·v4)에 처음 나온 날 ≤ 신호일 인 종목 + ETF·우선주(패널이 스스로 뺀다).
  종목 집합이 같은 신호일끼리 묶어 한 번만 만든다 (build/attrib2/feat_*.parquet 캐시). build_panel today = 그 묶음의 마지막 신호일
  → U7 유니버스(11-16~)·유니버스 v2(12-14~) 적용 여부도 운영과 같다.
  ⚠ 한계: U7 로 한 번도 신호에 안 나온 저유동 종목은 빠진다 · 그 뒤 LLV 에서 빠진 종목(001720·085620)은 자료가 없어 못 넣는다.
  첫 시험(21:07)에서 9-11 화이트가 334종목(운영 203)으로 계산돼 상위 10 겹침 3/10 이 나온 것이 계기.

그날 wy_phase (2026-12-17 21:30): 저장된 Wyckoff_Phase 는 전 구간 Viterbi = 사후 값이라(WP9-1·HillStorm G5) 신호일 행에
  그대로 쓰면 운영 당시(그날까지 자료로 낸 값)와 다르다. 점수 매기는 날의 wy_phase 만 LLV Wyckoff_Phase_D0(전진 패스 = 그날
  Viterbi 의 마지막 상태)로 바꾼다. 학습 행은 운영 학습과 같게 저장값 그대로. 끄려면 --stored-phase.

재현 확인: 날마다 다시 만든 순위를 저장된 신호 JSON(output/signals*/signal_{날짜}.json)과 대조해
  상위 10 겹침·전체 순위 상관을 recon.csv 에 남긴다. 피처가 운영 당시와 조금 달라질 수 있다
  (features 재생성 시점 · v3 시장 피처는 당시 19:10 잠정 브레드스, 지금은 확정치).

산출 (build/attrib2/ — git 밖):
  {variant}/{날짜}.parquet  : Date·Ticker·rank·p·rank_saved + shap_{피처} (앙상블 표준화 값)
  {variant}/imp_{날짜}.csv   : 피처별 mean|SHAP| (lgb·cat·ens)
  recon.csv                  : 날짜·variant 별 재현도

사용 (에어, mop_model/ 에서):
  python3 experiments/feature_attrib.py --smoke                      # 묶음 첫날 하루 · LGBM만 (cols.json 은 --rebuild 로 한 번 만들어 둔다)
  caffeinate -i nohup python3 experiments/feature_attrib.py > build/attrib.log 2>&1 &
     기본 = v1·v3: 2026-11-17 ~ 2026-12-15 (v3 운영 기간) · white: 2026-09-11 ~ 2026-12-15
     끊기면 그대로 다시 실행 — 끝난 날짜는 건너뛴다.
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
import config as cfg                     # noqa: E402
import intra                             # noqa: E402
from model import _valid_split          # noqa: E402
import lightgbm as lgb                   # noqa: E402

OUT = os.environ.get("ATTRIB_OUT") or os.path.join(cfg.OUT_DIR, "attrib2")   # 시험용 다른 폴더
SIG_DIRS = ["signals", "signals_white", "signals_v2", "signals_v3", "signals_v4"]
VAR = {   # variant → (타깃, cols.json 키 또는 v3, 저장 신호 폴더, 기본 기간)
    "v1":    (cfg.TARGET,        "CHAMPION", "signals",       ("2026-11-17", "2026-12-15")),
    "v3":    (cfg.TARGET,        "v3",       "signals_v3",    ("2026-11-17", "2026-12-15")),
    "white": (intra.TARGET_INTRA, "CHAMPION", "signals_white", ("2026-09-11", "2026-12-15")),
}


def first_seen():
    """종목 → 저장 신호 파일에 처음 나온 날."""
    fs = {}
    for sd in SIG_DIRS:
        for f in sorted(glob.glob(os.path.join(cfg.BASE_DIR, "output", sd, "signal_20*.json"))):
            day = pd.Timestamp(os.path.basename(f)[7:17])
            for r in json.load(open(f))["ranking"]:
                t = str(r["ticker"]).zfill(6)
                if t not in fs or day < fs[t]:
                    fs[t] = day
    return fs


def regime_features(members, today, tag):
    """그때 종목만으로 build_panel(today)·build_features — 메모리 실행 후 캐시."""
    fo = os.path.join(OUT, f"feat_{tag}.parquet")
    if os.path.exists(fo):
        return pd.read_parquet(fo)
    from build_panel import build_panel
    from build_features import build_features
    core = pd.read_parquet(cfg.CORE); ext = pd.read_parquet(cfg.EXTEND)
    px = pd.concat([core, ext], ignore_index=True)
    px["Ticker"] = px.Ticker.astype(str).str.zfill(6)
    px = px[px.Ticker.isin(members)]
    pan = build_panel(px=px, save=False, today=str(today.date()))
    d = build_features(panel_df=pan, save=False)
    d.to_parquet(fo, index=False)
    return d


def prepare(variant, d, as_of):
    target, key, _, _ = VAR[variant]
    d = d.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    cols_all = json.load(open(cfg.COLS_JSON))
    if key == "v3":
        import features_v3 as F3
        d = F3.add_v3(d, as_of=as_of)
        cols = F3.v3_cols(cols_all)
    else:
        cols = list(cols_all[key])
    if target == intra.TARGET_INTRA:
        d, cols = intra.prepare_intra(d, cols)
    lack = [c for c in cols if c not in d.columns]
    if lack:
        raise SystemExit(f"[{variant}] 피처 누락 {lack[:5]}")
    return d, cols, target


def saved_rank(variant, day):
    f = os.path.join(cfg.BASE_DIR, "output", VAR[variant][2], f"signal_{day.date()}.json")
    if not os.path.exists(f):
        return None
    return {str(r["ticker"]).zfill(6): r["rank"] for r in json.load(open(f))["ranking"]}


def one_day(d, cols, target, day, use_cat=True, live_phase=None):
    days = np.sort(d.Date.unique())
    prior = days[days < np.datetime64(day)]
    train = d[d.Date <= prior[-1]].dropna(subset=[target])
    sc = d[d.Date == np.datetime64(day)].copy()
    TRf, VAf = _valid_split(train)
    m = lgb.LGBMClassifier(**cfg.LGBM_PARAMS)
    m.fit(TRf[cols], TRf[target], eval_set=[(VAf[cols], VAf[target])], eval_metric="auc",
          callbacks=[lgb.early_stopping(cfg.LGBM_EARLY_STOP, verbose=False)])
    X = sc[cols].copy()
    if live_phase is not None and "wy_phase" in cols:
        lp = live_phase[live_phase.Date == np.datetime64(day)].set_index("Ticker").wy_phase_d0
        X["wy_phase"] = sc.Ticker.astype(str).str.zfill(6).map(lp).values
    p_lgb = m.predict_proba(X)[:, 1]
    sh_l = m.booster_.predict(X, num_iteration=m.best_iteration_, pred_contrib=True)   # (n, k+1)
    r = pd.Series(p_lgb, index=sc.index).rank(pct=True)
    zl = sh_l[:, :-1] / (sh_l.sum(1).std() or 1.0)
    if use_cat:
        from catboost import CatBoostClassifier, Pool
        cb = CatBoostClassifier(early_stopping_rounds=cfg.CAT_EARLY_STOP, **cfg.CAT_PARAMS)
        cb.fit(TRf[cols].fillna(cfg.CAT_NAN), TRf[target],
               eval_set=(VAf[cols].fillna(cfg.CAT_NAN), VAf[target]), verbose=False)
        Xc = X.fillna(cfg.CAT_NAN)
        p_cat = cb.predict_proba(Xc)[:, 1]
        sh_c = cb.get_feature_importance(Pool(Xc), type="ShapValues")
        zc = sh_c[:, :-1] / (sh_c.sum(1).std() or 1.0)
        r = (r + pd.Series(p_cat, index=sc.index).rank(pct=True)) / 2.0
        ens = (zl + zc) / 2.0
    else:
        sh_c = np.full_like(sh_l, np.nan); ens = zl
    sc["p"] = r.values
    sc["rank"] = sc.p.rank(ascending=False, method="first").astype(int)
    out = pd.DataFrame(ens, columns=["shap_" + c for c in cols], index=sc.index)
    out.insert(0, "Date", sc.Date.values); out.insert(1, "Ticker", sc.Ticker.astype(str).str.zfill(6).values)
    out.insert(2, "rank", sc["rank"].values); out.insert(3, "p", sc.p.values)
    imp = pd.DataFrame({"feature": cols, "lgb": np.abs(sh_l[:, :-1]).mean(0), "cat": np.abs(sh_c[:, :-1]).mean(0),
                        "ens": np.abs(ens).mean(0)})
    meta = dict(train_rows=len(train), lgb_iter=int(m.best_iteration_ or 0))
    return out, imp, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="v1,v3,white")
    ap.add_argument("--start", default=None); ap.add_argument("--end", default=None)
    ap.add_argument("--rebuild", action="store_true", help="build_panel/build_features 재생성 (end 기준)")
    ap.add_argument("--stored-phase", action="store_true", help="신호일 wy_phase 도 저장값(사후) 그대로")
    ap.add_argument("--smoke", action="store_true", help="variant 마다 첫 날짜 하루 · LGBM 만 · 저장 안 함")
    a = ap.parse_args()
    if a.rebuild:
        from build_panel import build_panel
        from build_features import build_features
        end = a.end or max(v[3][1] for v in VAR.values())
        build_panel(today=end); build_features()
    os.makedirs(OUT, exist_ok=True)
    recon_f = os.path.join(OUT, "recon.csv")
    core_all = pd.concat([pd.read_parquet(cfg.CORE, columns=["Ticker"]), pd.read_parquet(cfg.EXTEND, columns=["Ticker"])])
    all_t = set(core_all.Ticker.astype(str).str.zfill(6))
    from classification import load_classification
    always = {v["ticker"] for v in load_classification().values() if v["sector"] in cfg.DROP_SUBSECTORS}
    fs = first_seen()
    live_phase = None
    if not a.stored_phase:
        lp = pd.concat([pd.read_parquet(cfg.CORE, columns=["Date", "Ticker", "Wyckoff_Phase_D0"]),
                        pd.read_parquet(cfg.EXTEND, columns=["Date", "Ticker", "Wyckoff_Phase_D0"])])
        lp["Ticker"] = lp.Ticker.astype(str).str.zfill(6); lp["Date"] = pd.to_datetime(lp.Date)
        lp["wy_phase_d0"] = lp.Wyckoff_Phase_D0.map({"Downtrend": 0, "Base": 1, "Range": 2, "Uptrend": 3})
        live_phase = lp[lp.Date >= pd.Timestamp("2026-07-01")][["Date", "Ticker", "wy_phase_d0"]]
    jobs = []      # (날짜, variant)
    for v in a.variants.split(","):
        s_, e_ = a.start or VAR[v][3][0], a.end or VAR[v][3][1]
        for f in sorted(glob.glob(os.path.join(cfg.BASE_DIR, "output", VAR[v][2], "signal_20*.json"))):
            day = pd.Timestamp(os.path.basename(f)[7:17])
            if pd.Timestamp(s_) <= day <= pd.Timestamp(e_):
                jobs.append((day, v))
    mem = lambda day: frozenset((t for t, d0 in fs.items() if d0 <= day and t in all_t)) | frozenset(always & all_t)
    groups = {}
    for day, v in sorted(jobs):
        groups.setdefault(mem(day), []).append((day, v))
    print(f"작업 {len(jobs)}건 · 종목 묶음 {len(groups)}개", flush=True)
    for gi, (members, js) in enumerate(sorted(groups.items(), key=lambda kv: min(x[0] for x in kv[1]))):
        last = max(x[0] for x in js)
        tag = f"{min(x[0] for x in js).date()}_{last.date()}_{len(members)}"
        t0 = time.time()
        base = regime_features(members, last, tag)
        print(f"[묶음 {gi+1}/{len(groups)}] {tag} · 종목 {len(members)} · 피처 {time.time()-t0:.0f}초", flush=True)
        for v in sorted({x[1] for x in js}):
            days = sorted(x[0] for x in js if x[1] == v)
            if a.smoke:
                days = days[:1]
            todo = [x for x in days if a.smoke or not os.path.exists(os.path.join(OUT, v, f"{x.date()}.parquet"))]
            if not todo:
                continue
            d, cols, target = prepare(v, base, last)
            os.makedirs(os.path.join(OUT, v), exist_ok=True)
            for day in todo:
                t1 = time.time()
                out, imp, meta = one_day(d, cols, target, day, use_cat=not a.smoke, live_phase=live_phase)
                sv = saved_rank(v, day)
                out["rank_saved"] = out.Ticker.map(sv)
                top_r = set(out.Ticker[out["rank"] <= 10]); top_s = {k for k, r in sv.items() if r <= 10}
                both = out.dropna(subset=["rank_saved"])
                rho = both["rank"].corr(both.rank_saved, method="spearman")
                rec = dict(variant=v, date=str(day.date()), group=tag, n=len(out), n_saved=len(sv),
                           top10_overlap=len(top_r & top_s), rank_corr=round(rho, 4), sec=round(time.time() - t1, 1), **meta)
                print("  ", rec, flush=True)
                if a.smoke:
                    continue
                out.to_parquet(os.path.join(OUT, v, f"{day.date()}.parquet"), index=False)
                imp.to_csv(os.path.join(OUT, v, f"imp_{day.date()}.csv"), index=False)
                pd.DataFrame([rec]).to_csv(recon_f, mode="a", header=not os.path.exists(recon_f), index=False)
        if a.smoke and gi >= 1:
            break
    print("끝", flush=True)


if __name__ == "__main__":
    main()
