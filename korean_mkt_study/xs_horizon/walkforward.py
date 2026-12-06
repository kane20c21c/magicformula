# -*- coding: utf-8 -*-
"""xs_horizon/walkforward.py — 2단계 기준선 Walk-Forward (개발 구간 2015~2023 만).

    cd korean_mkt_study && python3 xs_horizon/walkforward.py [--h 5 10] [--targets T1 T2 T3]

설계 = PLAN.md §5·§6·§8.
- 검증 폴드: 2019H1 ~ 2023H2 (6개월 × 10). 학습 = 폴드 시작 4년 전 ~ 폴드 시작 (h+2) 거래일 전
  (라벨이 t+1+h 시가까지 보므로 그만큼 비운다).
- 모델: 기준선 3 (단기 반전 = 1−r5, 모멘텀 = r20, 저변동 = 1−vol) · Ridge · LightGBM(회귀, 고정 보수값,
  학습 구간 마지막 10% 날짜로 조기 종료 — 그 사이도 h+2 거래일 비움).
- 타깃 3종(T1 순위 · T2 섹터 잔차 · T3 베타 잔차)으로 각각 학습. 평가는 모두 같은 잣대:
  · IC = 점수 vs T1(원수익 순위) 일별 상관 · 자기 타깃 IC 도 함께
  · 상위 20 동일가중 평균 수익 − U300 동일가중 평균 (매일 새로 고르는 코호트, h일 보유) — '평균' 기준
  · 10분위 평균 수익 Q10−Q1
  · 비용: 코호트마다 왕복 0.23% / 0.43% (버퍼 없음 — 버퍼는 3단계)
  · t값: 겹치지 않는 코호트(h 거래일마다)로
산출 (git 밖): out/wf_preds_{h}.parquet · out/wf_report.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DEV_END = pd.Timestamp("2023-12-31")
EVAL_END = DEV_END                 # 4단계: --eval-end 로 확인 구간 끝 (기본 = 개발 구간 끝)
FOLD_MONTHS = 6                    # 4단계: --fold-months (② (a) 고정 15, (b) 분기 3)
FOLD_FIRST = {4: "2019-01-01", 3: "2018-01-01"}      # 학습 3년판은 2018H1 부터 검증 (3단계 — 중소형 우위 2018 포함)
FOLD_STARTS = pd.date_range("2019-01-01", "2023-07-01", freq="6MS")
TRAIN_YEARS = 4
TARGETS_ALL = ("T1", "T2", "T3", "T3k")
TOP_N = 20
COSTS = (0.0023, 0.0043)
LGB_PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_child_samples=500,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                  n_estimators=2000, verbose=-1, random_state=42, n_jobs=8)
EARLY_STOP = 80
RIDGE_ALPHA = 10.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def baselines(D: pd.DataFrame, h: int) -> dict:
    vol = "vol10" if h == 5 else "vol20"
    return {"B_reversal": 1 - D["r5"], "B_momentum": D["r20"], "B_lowvol": 1 - D[vol]}


def run_h(P: pd.DataFrame, h: int, feats: list[str], targets: list[str]) -> pd.DataFrame:
    dates = np.array(sorted(P["date"].unique()))
    preds = []
    for fs in FOLD_STARTS:
        fe = fs + pd.DateOffset(months=FOLD_MONTHS) - pd.Timedelta(days=1)
        vi = (dates >= np.datetime64(fs)) & (dates <= np.datetime64(min(fe, EVAL_END)))
        if EVAL_END == DEV_END:
            vi &= dates <= dates[-(h + 2)]
        # ↑ 라벨(t+1+h 시가)이 개발 구간 끝을 넘는 날은 평가에서 뺀다 — 확인 구간 가격을 보지 않게
        if not vi.any():
            continue
        first = np.argmax(vi)
        tr_end = dates[first - (h + 2)]
        tr_start = np.datetime64(fs - pd.DateOffset(years=TRAIN_YEARS))
        V = P[P["date"].isin(dates[vi])]
        out = V[["date", "ticker", f"R{h}"] + [f"{t}_{h}" for t in TARGETS_ALL]].copy()
        for k, s in baselines(V, h).items():
            out[k] = s.values
        Tr = P[(P["date"] >= tr_start) & (P["date"] <= tr_end)]
        tdates = np.array(sorted(Tr["date"].unique()))
        cut = tdates[int(len(tdates) * 0.9)]
        cut_lo = tdates[max(0, int(len(tdates) * 0.9) - (h + 2))]
        for t in targets:
            y = f"{t}_{h}"
            T = Tr[Tr[y].notna()]
            # Ridge
            X = T[feats].fillna(0.5).to_numpy(np.float32)
            rg = Ridge(alpha=RIDGE_ALPHA).fit(X, T[y].to_numpy(np.float32))
            out[f"Ridge_{t}"] = rg.predict(V[feats].fillna(0.5).to_numpy(np.float32))
            # LightGBM
            A = T[T["date"] < cut_lo]
            B = T[T["date"] >= cut]
            m = lgb.LGBMRegressor(**LGB_PARAMS)
            m.fit(A[feats], A[y], eval_set=[(B[feats], B[y])],
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
            out[f"LGB_{t}"] = m.predict(V[feats])
            log(f"  h={h} {fs.date()} {t} · 학습 {len(T):,}행 · LGB 나무 {m.best_iteration_}")
        out["fold"] = str(fs.date())[:7]
        preds.append(out)
    return pd.concat(preds, ignore_index=True)


def daily_corr(df: pd.DataFrame, a: str, b: str) -> pd.Series:
    def f(g):
        x, y = g[a].to_numpy(float), g[b].to_numpy(float)
        ok = ~(np.isnan(x) | np.isnan(y))
        if ok.sum() < 30 or np.std(x[ok]) == 0:
            return np.nan
        return np.corrcoef(pd.Series(x[ok]).rank(), y[ok])[0, 1]
    return df.groupby("date").apply(f)


def evaluate(Pr: pd.DataFrame, h: int, models: list[str]) -> pd.DataFrame:
    Pr = Pr[Pr[f"R{h}"].notna()]
    R = f"R{h}"
    rows = []
    udates = np.array(sorted(Pr["date"].unique()))
    nonover = set(udates[::h])
    for mdl in models:
        ic = daily_corr(Pr, mdl, f"T1_{h}")
        own_t = mdl.split("_")[-1] if mdl.split("_")[-1] in TARGETS_ALL else None
        ic_own = daily_corr(Pr, mdl, f"{own_t}_{h}") if own_t and own_t != "T1" else ic
        g = Pr.groupby("date")
        bench = g[R].mean()
        top = Pr.assign(_r=Pr.groupby("date")[mdl].rank(ascending=False, method="first"))
        top = top[top["_r"] <= TOP_N].groupby("date")[R].mean()
        exc = (top - bench).dropna()
        dec = Pr.assign(_d=g[mdl].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False)))
        qs = dec.groupby(["date", "_d"])[R].mean().unstack()
        spread = (qs[9] - qs[0]).mean()
        e_no = exc[exc.index.isin(nonover)]
        fold = Pr[["date", "fold"]].drop_duplicates().set_index("date")["fold"]
        ic_f = ic.groupby(fold.reindex(ic.index)).mean()
        ex_f = exc.groupby(fold.reindex(exc.index)).mean()
        ann = 252 / h
        rows.append({
            "모델": mdl, "IC(T1)": ic.mean(), "ICIR": ic.mean() / ic.std(), "자기타깃IC": ic_own.mean(),
            "IC>0 폴드": f"{int((ic_f > 0).sum())}/{len(ic_f)}",
            "상위20 초과(연, 비용전)": exc.mean() * ann,
            "순(0.23%)": (exc.mean() - COSTS[0]) * ann, "순(0.43%)": (exc.mean() - COSTS[1]) * ann,
            "초과>0 폴드": f"{int((ex_f > 0).sum())}/{len(ex_f)}",
            "t(겹침없음)": e_no.mean() / e_no.std() * np.sqrt(len(e_no)),
            f"Q10−Q1({h}일)": spread,
            "_ic_year": ic.groupby(ic.index.year).mean(), "_ex_year": exc.groupby(exc.index.year).mean() * ann,
        })
    return pd.DataFrame(rows)


def fmt_table(E: pd.DataFrame) -> list[str]:
    cols = ["모델", "IC(T1)", "ICIR", "자기타깃IC", "IC>0 폴드", "상위20 초과(연, 비용전)", "순(0.23%)", "순(0.43%)",
            "초과>0 폴드", "t(겹침없음)", [c for c in E.columns if c.startswith("Q10")][0]]
    lines = ["| " + " | ".join(cols) + " |", "|---|" + "---:|" * (len(cols) - 1)]
    for _, r in E.iterrows():
        v = []
        for c in cols:
            x = r[c]
            if c in ("IC(T1)", "자기타깃IC"):
                v.append(f"{x:+.4f}")
            elif c in ("ICIR", "t(겹침없음)"):
                v.append(f"{x:+.2f}")
            elif isinstance(x, float):
                v.append(f"{x * 100:+.1f}%")
            else:
                v.append(str(x))
        lines.append("| " + " | ".join(v) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", nargs="+", type=int, default=[5, 10])
    ap.add_argument("--targets", nargs="+", default=list(TARGETS_ALL))
    ap.add_argument("--train-years", type=int, default=4, choices=[3, 4])
    ap.add_argument("--drop-groups", nargs="*", default=[], help="가지치기: 이 피쳐 묶음을 빼고 학습 (price flow fund sector)")
    ap.add_argument("--folds", nargs="*", default=None, help="4단계: 검증 폴드 시작일들 (YYYY-MM-DD)")
    ap.add_argument("--fold-months", type=int, default=6)
    ap.add_argument("--eval-end", default=None, help="4단계: 평가 끝 (기본 개발 구간 끝 2023-12-31)")
    ap.add_argument("--tag", default=None, help="4단계: 산출 파일 이름표")
    ap.add_argument("--univ", default="u300", help="5단계 ③: m3f30 → out/m3f30/ 패널을 읽고 거기에 쓴다")
    a = ap.parse_args()
    global FOLD_STARTS, TRAIN_YEARS, EVAL_END, FOLD_MONTHS, OUT
    if a.univ != "u300":
        OUT = HERE / "out" / a.univ
    TRAIN_YEARS = a.train_years
    FOLD_MONTHS = a.fold_months
    if a.folds:
        FOLD_STARTS = pd.DatetimeIndex(pd.to_datetime(a.folds))
    else:
        FOLD_STARTS = pd.date_range(FOLD_FIRST[a.train_years], "2023-07-01", freq="6MS")
    if a.eval_end:
        EVAL_END = pd.Timestamp(a.eval_end)
    tag = f"y{a.train_years}" + ("" if not a.drop_groups else "_no_" + "_".join(sorted(a.drop_groups)))
    if a.tag:
        tag = f"{a.tag}_y{a.train_years}"
    P = pd.read_parquet(OUT / "panel.parquet")
    P = P[P["date"] <= EVAL_END + pd.Timedelta(days=40)]      # 학습 라벨이 2023 말을 넘지 않게 아래에서 자름
    fj = json.load(open(OUT / "features.json"))
    rep = [f"# xs_horizon Walk-Forward [{tag}] (개발 구간 {FOLD_STARTS[0].year}~2023 검증)",
           f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 폴드 6개월 × {len(FOLD_STARTS)} · 학습 {TRAIN_YEARS}년 롤링 · 상위 {TOP_N} 동일가중", ""]
    for h in a.h:
        feats = [f for k_, g in fj[str(h)].items() if k_ not in a.drop_groups for f in g]
        Ph = P[P["date"] <= EVAL_END]
        log(f"h={h} 피쳐 {len(feats)}개")
        Pr = run_h(Ph, h, feats, a.targets)
        Pr.to_parquet(OUT / f"wf_preds_{h}_{tag}.parquet", index=False)
        models = ["B_reversal", "B_momentum", "B_lowvol"] + [f"{m}_{t}" for m in ("Ridge", "LGB") for t in a.targets]
        E = evaluate(Pr, h, models)
        rep += [f"## {h}일 모델 (피쳐 {len(feats)}개)", ""] + fmt_table(E) + [""]
        yrs = sorted(E.iloc[0]["_ic_year"].index)
        rep += [f"### {h}일 — 연도별 IC(T1) / 상위20 초과(연, 비용전)", "| 모델 | " + " | ".join(str(y) for y in yrs) + " |",
                "|---|" + "---:|" * len(yrs)]
        for _, r in E.iterrows():
            rep.append(f"| {r['모델']} | " + " | ".join(f"{r['_ic_year'][y]:+.3f} / {r['_ex_year'][y] * 100:+.0f}%" for y in yrs) + " |")
        rep += [""]
    rep += ["메모: 비용은 코호트마다 왕복 전액 (매일 1/h 트랜치 = 회전 252/h 회/년). 버퍼·MDD 는 3단계.",
            "t 값은 h 거래일마다 겹치지 않는 코호트만으로 계산."]
    (OUT / f"wf_report_{tag}.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
