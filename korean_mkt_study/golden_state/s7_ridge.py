# -*- coding: utf-8 -*-
"""golden_state/s7_ridge.py — 나-2 ①: 이론 변수 → 5·10일 상대 로그수익 (단독 IC · 릿지 워크포워드) (케인 2026-12-18).

    cd korean_mkt_study && python3 golden_state/s6_theory_panel.py && python3 golden_state/s7_ridge.py

표준화: 변수마다 그날 멤버 안 순위 → 정규 점수 (결측 = 0). 목표 = 그날 1·99% 로 자른 상대 로그수익(%).
단독 IC: 날마다 스피어만 순위상관 → 평균. t 는 겹치지 않는 날(5일 목표는 5일마다, 10일은 10일마다)로만 계산.
  이론 부호와 같은 방향인지 · 12개 연도 중 이론 방향인 해 수.
릿지: 시험 연도 Y = 2019 … 2026, 학습 = Y−4 년 1월 ~ Y−1 년 말에서 목표 길이만큼 뺀 날. 알파 = 학습 안 RidgeCV(1e1~1e6).
  시험 성적: 예측의 일별 순위 IC · 예측 상위 10% − 그날 평균 (로그 %, 겹치지 않는 날 평균) · 기준점 m0_v3(운영 v3 점수)·b_r20(20일 수익) 과 같은 날 비교.
  계수: 폴드(시험 연도) 8개 평균과 이론 방향인 폴드 수 (단위 = 변수 1σ 당 목표 %p).
⑦ 국면별: 시험 예측 IC 를 보유/현금 날로 나눠서.
산출: golden_state/out/s7/s7_report.md · preds.parquet · coefs.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import RidgeCV

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s2_report import md  # noqa: E402
from s6_theory_panel import FEATS, AREA  # noqa: E402

OUT7 = OUT / "s7"
TEST_YEARS = range(2019, 2027)
KOR = {"tr_dv2": "정배열·크로스·기울기(Dv2)", "tr_r2": "추세 매끈함 R²", "tr_dd20": "20일 고점 대비", "mo_rsi": "RSI14",
       "mo_r5": "5일 수익(반전)", "mo_r60x": "60일 모멘텀(5일 제외)", "mo_sec": "섹터 안 상대강도", "vo_v5_60": "거래량 증가 5/60",
       "vo_updn": "상승일 거래량 우위", "vo_chaikin": "체이킨", "vo_obv": "OBV 상승", "vo_effort": "노력 대비 결과",
       "va_p52": "52주 위치", "va_bb": "BB 꺾임", "va_yz": "YZ 증가 10/60", "va_gap": "갭 변동 증가", "va_intra": "장중 변동 증가",
       "va_updn": "상승·하락 변동 비", "va_yzlvl": "YZ 수준(통제)", "fl_f5": "외국인 5일", "fl_f20": "외국인 20일",
       "fl_i5": "기관 5일", "fl_i20": "기관 20일", "m0_v3": "운영 v3 점수", "b_r20": "20일 수익"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def daily_z(d, cols):
    g = d.groupby("date")
    Z = pd.DataFrame(index=d.index)
    for c in cols:
        rk = g[c].rank(method="average"); n = g[c].transform("count")
        Z[c] = norm.ppf(((rk - 0.5) / n).clip(1e-4, 1 - 1e-4)).astype(float)
    return Z.fillna(0.0)


def daily_ic(d, x, y):
    t = d[["date", x, y]].dropna()
    rx = t.groupby("date")[x].rank(); ry = t.groupby("date")[y].rank()
    t = t.assign(rx=rx, ry=ry)
    return t.groupby("date").apply(lambda g: g["rx"].corr(g["ry"]) if len(g) > 20 else np.nan, include_groups=False).dropna()


def nonover(s, h):
    """겹치지 않는 날만 (h 거래일마다)."""
    return s.iloc[::h]


def tstat(s):
    return s.mean() / s.std(ddof=1) * np.sqrt(len(s)) if len(s) > 2 else np.nan


def main():
    OUT7.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(OUT / "s6" / "panel.parquet")
    feats = list(FEATS)
    for h in (5, 10):
        lo, hi = d.groupby("date")[f"y{h}"].transform(lambda s: s.quantile(.01)), d.groupby("date")[f"y{h}"].transform(lambda s: s.quantile(.99))
        d[f"yw{h}"] = d[f"y{h}"].clip(lo, hi) * 100
    log("표준화")
    Z = daily_z(d, feats + ["m0_v3", "b_r20"])
    for c in Z.columns:
        d["z_" + c] = Z[c].to_numpy()
    rep = ["# 나-2 ① — 이론 변수 → 5·10일 상대 로그수익 (s7)", f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 행 {len(d):,} · {d['date'].min().date()} ~ {d['date'].max().date()}", ""]

    # ── 단독 IC ──
    rows = []
    for c in feats + ["m0_v3", "b_r20"]:
        r = {"영역": AREA.get(c[:2], "기준"), "변수": KOR[c], "이론": {1: "+", -1: "−"}.get(FEATS.get(c, 0), "")}
        for h in (5, 10):
            ic = daily_ic(d, "z_" + c, f"yw{h}")
            yr = ic.groupby(ic.index.year).mean()
            sgn = FEATS.get(c, 1)
            r[f"IC{h} 평균"] = ic.mean(); r[f"t{h}"] = tstat(nonover(ic, h))
            r[f"이론방향 해{h}"] = f"{int((np.sign(yr) == sgn).sum())}/{len(yr)}"
        rows.append(r)
    t1 = pd.DataFrame(rows)
    rep += ["## 1. 변수 단독 IC (2015~2026 전체, 날마다 순위상관 평균)",
            "| 영역 | 변수 | 이론 | IC5 | t5 | 이론 방향 해(5일) | IC10 | t10 | 이론 방향 해(10일) |", "|---|---|:-:|---:|---:|:-:|---:|---:|:-:|"] + \
           [f"| {r['영역']} | {r['변수']} | {r['이론']} | {r['IC5 평균']:+.4f} | {r['t5']:+.2f} | {r['이론방향 해5']} | {r['IC10 평균']:+.4f} | {r['t10']:+.2f} | {r['이론방향 해10']} |" for _, r in t1.iterrows()] + [""]
    t1.to_csv(OUT7 / "single_ic.csv", index=False, encoding="utf-8-sig")

    # ── 릿지 워크포워드 ──
    dates = pd.DatetimeIndex(np.sort(d["date"].unique()))
    zf = ["z_" + c for c in feats]
    preds, coefs = [], []
    for h in (5, 10):
        yc = f"yw{h}"
        for Y in TEST_YEARS:
            te = (d["year"] == Y) & d[yc].notna()
            if te.sum() == 0:
                continue
            end = dates[dates.searchsorted(pd.Timestamp(f"{Y}-01-01")) - 1 - h]
            tr = (d["date"] >= pd.Timestamp(f"{Y - 4}-01-01")) & (d["date"] <= end) & d[yc].notna()
            m = RidgeCV(alphas=np.logspace(1, 6, 11)).fit(d.loc[tr, zf].to_numpy(), d.loc[tr, yc].to_numpy())
            p = m.predict(d.loc[te, zf].to_numpy())
            preds.append(pd.DataFrame({"date": d.loc[te, "date"].to_numpy(), "ticker": d.loc[te, "ticker"].to_numpy(), "h": h, "pred": p}))
            coefs.append(pd.Series(m.coef_, index=feats, name=(h, Y)))
            log(f"h={h} Y={Y} 학습 {tr.sum():,} 시험 {te.sum():,} α={m.alpha_:.0f}")
    P = pd.concat(preds)
    P.to_parquet(OUT7 / "preds.parquet", index=False)
    Cf = pd.DataFrame(coefs); Cf.to_csv(OUT7 / "coefs.csv", encoding="utf-8-sig")

    rep += ["## 2. 릿지 워크포워드 — 시험 구간 (2019~2026, 연도마다 직전 4년 학습)", ""]
    for h in (5, 10):
        q = d[["date", "ticker", "year", "p7", f"yw{h}", "z_m0_v3", "z_b_r20"]].merge(P[P["h"] == h][["date", "ticker", "pred"]], on=["date", "ticker"])
        q = q.dropna(subset=[f"yw{h}"])
        out = {}
        for nm, col in [("릿지(이론 변수 23)", "pred"), ("운영 v3 점수", "z_m0_v3"), ("20일 수익 하나", "z_b_r20")]:
            ic = daily_ic(q, col, f"yw{h}")
            top = q.assign(rk=q.groupby("date")[col].rank(pct=True)).groupby("date").apply(
                lambda g: g.loc[g["rk"] > 0.9, f"yw{h}"].mean() - g[f"yw{h}"].mean(), include_groups=False)
            yr = ic.groupby(ic.index.year).mean()
            out[nm] = {"IC 평균": ic.mean(), "t(겹침 없음)": tstat(nonover(ic, h)), "IC>0 연도": f"{int((yr > 0).sum())}/{len(yr)}",
                       "상위10% − 평균 (%p)": nonover(top, h).mean(), "그 t": tstat(nonover(top, h)),
                       "⑦보유 IC": ic[ic.index.isin(q.loc[q["p7"] == True, "date"])].mean(),   # noqa: E712
                       "⑦현금 IC": ic[ic.index.isin(q.loc[q["p7"] == False, "date"])].mean()}  # noqa: E712
            if nm.startswith("릿지"):
                yrs = yr
        o = pd.DataFrame(out).T
        rep += [f"### {h}일", "| 모델 | IC 평균 | t | IC>0 연도 | 상위10% − 평균(%p) | t | ⑦보유 IC | ⑦현금 IC |", "|---|---:|---:|:-:|---:|---:|---:|---:|"] + \
               [f"| {n} | {r['IC 평균']:+.4f} | {r['t(겹침 없음)']:+.2f} | {r['IC>0 연도']} | {r['상위10% − 평균 (%p)']:+.3f} | {r['그 t']:+.2f} | {r['⑦보유 IC']:+.4f} | {r['⑦현금 IC']:+.4f} |" for n, r in o.iterrows()] + \
               ["", "릿지 연도별 IC: " + " · ".join(f"{y} {v:+.3f}" for y, v in yrs.items()), ""]
        c = Cf.loc[[i for i in Cf.index if i[0] == h]]
        ct = pd.DataFrame({"영역": [AREA[f[:2]] for f in feats], "변수": [KOR[f] for f in feats], "이론": ["+" if FEATS[f] > 0 else "−" for f in feats],
                           "계수 평균(%p/σ)": c.mean().to_numpy(), "이론 방향 폴드": [f"{int((np.sign(c[f]) == FEATS[f]).sum())}/{len(c)}" for f in feats]})
        rep += [f"#### {h}일 릿지 계수 (변수 1σ 당 목표 %p, 폴드 평균)", "| 영역 | 변수 | 이론 | 계수 | 이론 방향 폴드 |", "|---|---|:-:|---:|:-:|"] + \
               [f"| {r['영역']} | {r['변수']} | {r['이론']} | {r['계수 평균(%p/σ)']:+.4f} | {r['이론 방향 폴드']} |" for _, r in ct.iterrows()] + [""]
    (OUT7 / "s7_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
