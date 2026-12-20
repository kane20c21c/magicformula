"""golden_state/s27_compact_model.py — 1단계: 살아남은 후보 피처로 만든 압축 모델 vs 23개 · YZ 단독 · 운영 v3 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s27_compact_model.py

후보 6개 (케인 지정): 20일 고점 대비(tr_dd20) · 갭 비중(60일) · 갭 증가(va_gap, −) · 보험+사모 5일 순매수/거래대금 ·
                     외국인 5일 참여 비중 · 외국인 5일 순매수/거래대금(−).
비교 모델: C6 = 후보 6 · C6+R = 후보 6 + 최근 5·14일 수익(반전 통제 변수) · A23 = s6 이론 변수 23개 · YZ = YZ 수준 단독 · v3 = 운영 점수.
학습 = s7 과 같은 워크포워드 (시험 연도 2019~2026, 직전 4년 학습, RidgeCV). 표준화 = 날마다 순위 → 정규 점수 (결측 0).
목표 = t+1 시가 → t+1+h 시가 상대수익(%), 그날 1·99% 로 자름. 로그(L) 와 산술(A) 둘 다 따로 학습·평가.
평가: 시험 예측의 일별 순위 IC (t = 겹치지 않는 날) · 예측 상위 10% − 그날 평균 · 연도별 IC.
산출: out/s27/s27_report.md · preds.parquet (2·3단계에서 재사용)
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from s24_flow_share import KMS, OUT, base, stack, yz_k  # noqa: F401
from s7_ridge import daily_ic, daily_z, nonover, tstat
from s6_theory_panel import FEATS

sys.path.insert(0, str(KMS))
OUT27 = OUT / "s27"
TEST_YEARS = range(2019, 2027)
CAND = {"tr_dd20": "20일 고점 대비", "gs60": "갭 비중", "va_gap": "갭 증가", "ntIS5": "보험+사모 순매수", "sF5": "외국인 참여 비중", "ntF5": "외국인 순매수"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def extra():
    B = base(); M, O, H, L, halt = B["M"], B["O"], B["H"], B["L"], B["halt"]
    idx, cols = M.index, M.columns
    gap, intra = B["gap"], B["intra"]
    lu = np.log(H / O).where(~halt); ld = np.log(L / O).where(~halt); rs = lu * (lu - intra) + ld * (ld - intra); k = yz_k(60)
    vo = gap.rolling(60, min_periods=60).var(ddof=1); vi = k * intra.rolling(60, min_periods=60).var(ddof=1) + (1 - k) * rs.rolling(60, min_periods=60).mean()
    X = {"gs60": vo / (vo + vi.clip(lower=0))}
    g = pd.read_parquet(KMS / "data_2015" / "investor_gross.parquet")
    piv = lambda c: g.pivot_table(index="date", columns="ticker", values=c).reindex(index=idx, columns=cols)  # noqa: E731
    s5 = lambda Z: Z.rolling(5, min_periods=5).sum()  # noqa: E731
    T5 = s5(piv("매수_전체"))
    ib = s5(piv("매수_보험").fillna(0) + piv("매수_사모").fillna(0)); is_ = s5(piv("매도_보험").fillna(0) + piv("매도_사모").fillna(0))
    fb = s5(piv("매수_외국인").fillna(0) + piv("매수_기타외국인").fillna(0)); fs = s5(piv("매도_외국인").fillna(0) + piv("매도_기타외국인").fillna(0))
    X["ntIS5"] = (ib - is_) / T5; X["sF5"] = (fb + fs) / (2 * T5); X["ntF5"] = (fb - fs) / T5
    lo = np.log(O.where((O > 0) & ~halt))
    for h in (5, 10):
        a = np.expm1(lo.shift(-(1 + h)) - lo.shift(-1)); X[f"a{h}"] = a.sub(a.where(M).mean(axis=1), axis=0)
    E = pd.DataFrame({kk: stack(v.replace([np.inf, -np.inf], np.nan)) for kk, v in X.items()})
    E.index.names = ["date", "ticker"]
    return E.reset_index()


def wf(d, zf, yc, h, dates):
    out, cf = [], []
    for Y in TEST_YEARS:
        te = (d["year"] == Y) & d[yc].notna()
        if te.sum() == 0:
            continue
        end = dates[dates.searchsorted(pd.Timestamp(f"{Y}-01-01")) - 1 - h]
        tr = (d["date"] >= pd.Timestamp(f"{Y - 4}-01-01")) & (d["date"] <= end) & d[yc].notna()
        m = RidgeCV(alphas=np.logspace(1, 6, 11)).fit(d.loc[tr, zf].to_numpy(), d.loc[tr, yc].to_numpy())
        out.append(pd.DataFrame({"idx": d.index[te], "pred": m.predict(d.loc[te, zf].to_numpy()), "Y": Y}))
        cf.append(pd.Series(m.coef_, index=[c[2:] for c in zf], name=Y))
    return pd.concat(out).set_index("idx")["pred"], pd.DataFrame(cf)


def top_spread(d, pc, yc, h):
    t = d[["date", pc, yc]].dropna()
    q = t.groupby("date")[pc].rank(pct=True)
    s = t[q >= 0.9].groupby("date")[yc].mean() - t.groupby("date")[yc].mean()
    s = s.dropna(); x = nonover(s, h)
    return s.mean(), tstat(x)


def main():
    OUT27.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(OUT / "s6" / "panel.parquet")
    E = extra(); log("추가 피처", len(E))
    d = d.merge(E, on=["date", "ticker"], how="left")
    for h in (5, 10):
        for src, dst in [(f"y{h}", f"L{h}"), (f"a{h}", f"A{h}")]:
            g = d.groupby("date")[src]
            d[dst] = d[src].clip(g.transform(lambda s: s.quantile(.01)), g.transform(lambda s: s.quantile(.99))) * 100
    feats23 = list(FEATS)
    allz = sorted(set(feats23 + list(CAND) + ["mo_r5", "b_r20", "m0_v3"]))
    Z = daily_z(d, allz)
    for c in allz:
        d["z_" + c] = Z[c].to_numpy()
    log("표준화")
    models = {"C6 후보 6": list(CAND), "C6+R 후보 6 + 최근 5·20일 수익": list(CAND) + ["mo_r5", "b_r20"],
              "A23 이론 23개": feats23, "YZ 수준 단독": ["va_yzlvl"]}
    dates = pd.DatetimeIndex(np.sort(d["date"].unique()))
    P = d[["date", "ticker", "year", "L5", "L10", "A5", "A10", "z_m0_v3"]].copy()
    cfs = {}
    for mn, fs in models.items():
        for yc in ["L5", "L10", "A5", "A10"]:
            h = int(yc[1:])
            p, cf = wf(d, ["z_" + f for f in fs], yc, h, dates)
            P[f"{mn[:3].strip()}|{yc}"] = p.reindex(d.index).to_numpy(); cfs[(mn, yc)] = cf
            log(mn, yc)
    P.to_parquet(OUT27 / "preds.parquet", index=False)
    te = P[P["year"] >= 2019].copy()
    te["v3"] = te["z_m0_v3"]
    rep = ["# 1단계 — 후보 피처 압축 모델 (s27)", f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 시험 2019~2026 · 시험 행 {len(te):,}", "",
           "IC = 시험 예측과 실제 상대수익의 일별 순위상관 평균 (괄호 t, 겹치지 않는 날). 상위 10% = 예측 상위 10% − 그날 평균 (%).",
           "각 모델은 목표(L5·L10·A5·A10)마다 따로 학습. v3 = 운영 점수 그대로 (학습 없음, 그날 정규 점수).", "",
           "| 모델 | IC L5 | IC L10 | IC A5 | IC A10 | 상위10% L5 | 상위10% L10 | 상위10% A5 | 상위10% A10 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    keys = [(mn, mn[:3].strip()) for mn in models] + [("운영 v3 점수", "v3")]
    for mn, kk in keys:
        ics, tops = [], []
        for yc in ["L5", "L10", "A5", "A10"]:
            pc = "v3" if kk == "v3" else f"{kk}|{yc}"; h = int(yc[1:])
            ic = daily_ic(te, pc, yc); ics.append(f"{ic.mean():+.4f} ({tstat(nonover(ic, h)):+.1f})")
            m_, t_ = top_spread(te, pc, yc, h); tops.append(f"{m_:+.2f} ({t_:+.1f})")
        rep.append(f"| {mn} | " + " | ".join(ics + tops) + " |")
    rep += ["", "## 연도별 IC (10일 · 로그 / 산술)", "| 모델 | " + " | ".join(str(y) for y in TEST_YEARS) + " |", "|---|" + "---:|" * len(TEST_YEARS)]
    for mn, kk in keys:
        for yc in ["L10", "A10"]:
            pc = "v3" if kk == "v3" else f"{kk}|{yc}"
            ic = daily_ic(te, pc, yc); yr = ic.groupby(ic.index.year).mean()
            rep.append(f"| {mn} · {yc} | " + " | ".join(f"{yr.get(y, np.nan):+.3f}" for y in TEST_YEARS) + " |")
    rep += ["", "## 계수 (변수 1σ 당 %p, 폴드 8개 평균 · 괄호 = 부호가 평균과 같은 폴드 수)"]
    for mn in ["C6 후보 6", "C6+R 후보 6 + 최근 5·20일 수익"]:
        rep += [f"### {mn}", "| 변수 | L5 | L10 | A5 | A10 |", "|---|---:|---:|---:|---:|"]
        for f in models[mn]:
            cells = []
            for yc in ["L5", "L10", "A5", "A10"]:
                c = cfs[(mn, yc)][f]; cells.append(f"{c.mean():+.3f} ({int((np.sign(c) == np.sign(c.mean())).sum())}/{len(c)})")
            rep.append(f"| {CAND.get(f, {'mo_r5': '5일 수익', 'b_r20': '20일 수익'}.get(f, f))} | " + " | ".join(cells) + " |")
        rep.append("")
    rep += ["## 후보 피처끼리 순위상관 (날짜 평균)", "| | " + " | ".join(CAND.values()) + " |", "|---|" + "---:|" * len(CAND)]
    cm = d.groupby("year")[list(CAND)].corr(method="spearman").groupby(level=1).mean()
    for f in CAND:
        rep.append(f"| {CAND[f]} | " + " | ".join(f"{cm.loc[f, g]:+.2f}" for g in CAND) + " |")
    (OUT27 / "s27_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
