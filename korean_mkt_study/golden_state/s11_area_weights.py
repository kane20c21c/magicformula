# -*- coding: utf-8 -*-
"""golden_state/s11_area_weights.py — 영역별 가중치: 지난 움직임 설명 vs 앞으로 예측 (케인 2026-12-18).

    cd korean_mkt_study && python3 golden_state/s11_area_weights.py

s7(앞) · s9(지난) 과 같은 변수·표준화·워크포워드(2019~2026 시험, 직전 4년 학습). 영역 = 추세 · 모멘텀 · 거래량 ·
변동성(변화·위치) · 저변동성(YZ 수준만 따로) · 수급.  '지난' 쪽은 mo_r5 를 뺀다(목표 그 자체).
  기여 비중 = 시험 구간에서 cov(영역 부분합, 예측) / var(예측)  — 영역 부분합 = Σ(계수 × 변수). 합 100%.
  단독 IC   = 그 영역 변수만으로 같은 워크포워드.
  빼면 IC   = 그 영역만 빼고 같은 워크포워드 → 전체 대비 변화.
산출: golden_state/out/s11/s11_report.md
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s6_theory_panel import FEATS  # noqa: E402
from s7_ridge import daily_z, daily_ic, TEST_YEARS  # noqa: E402

OUT11 = OUT / "s11"
AREAS = {"추세": ["tr_dv2", "tr_r2", "tr_dd20"], "모멘텀": ["mo_rsi", "mo_r5", "mo_r60x", "mo_sec"],
         "거래량": ["vo_v5_60", "vo_updn", "vo_chaikin", "vo_obv", "vo_effort"],
         "변동성(변화·위치)": ["va_p52", "va_bb", "va_yz", "va_gap", "va_intra", "va_updn"], "저변동성(YZ 수준)": ["va_yzlvl"],
         "수급": ["fl_f5", "fl_f20", "fl_i5", "fl_i20"]}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run(d, feats, yc, h, dates, fwd):
    preds, parts = [], []
    for Y in TEST_YEARS:
        te = (d["year"] == Y) & d[yc].notna()
        end = dates[dates.searchsorted(pd.Timestamp(f"{Y}-01-01")) - 1 - (h if fwd else 0)]
        tr = (d["date"] >= pd.Timestamp(f"{Y - 4}-01-01")) & (d["date"] <= end) & d[yc].notna()
        cols = ["z_" + f for f in feats]
        m = RidgeCV(alphas=np.logspace(1, 6, 11)).fit(d.loc[tr, cols].to_numpy(), d.loc[tr, yc].to_numpy())
        Xt = d.loc[te, cols].to_numpy()
        p = m.predict(Xt)
        preds.append(pd.DataFrame({"date": d.loc[te, "date"].to_numpy(), "pred": p, "y": d.loc[te, yc].to_numpy()}))
        contrib = Xt * m.coef_
        parts.append({a: np.cov(contrib[:, [feats.index(f) for f in fs if f in feats]].sum(1), p)[0, 1] / p.var(ddof=1)
                      for a, fs in AREAS.items() if any(f in feats for f in fs)})
    P = pd.concat(preds)
    return daily_ic(P, "pred", "y").mean(), pd.DataFrame(parts).mean()


def main():
    OUT11.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(OUT / "s6" / "panel.parquet")
    B = base(); e = B["e"]; ix = pd.MultiIndex.from_frame(d[["date", "ticker"]])
    for h in (5, 10):
        lo = d.groupby("date")[f"y{h}"].transform(lambda s: s.quantile(.01)); hi = d.groupby("date")[f"y{h}"].transform(lambda s: s.quantile(.99))
        d[f"yw{h}"] = d[f"y{h}"].clip(lo, hi) * 100
        d[f"yb{h}"] = (e.rolling(h, min_periods=h).sum() * 100).stack(future_stack=True).reindex(ix).to_numpy()
    allf = list(FEATS)
    Z = daily_z(d, allf)
    for c in allf:
        d["z_" + c] = Z[c].to_numpy()
    dates = pd.DatetimeIndex(np.sort(d["date"].unique()))
    rep = ["# 영역별 가중치 — 지난 움직임 설명 vs 앞으로 예측 (s11)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "기여 비중 = 예측값 움직임 중 그 영역 몫 (합 100%, 서로 상쇄하면 음수도 나온다). '지난' 쪽은 5일 수익 변수를 뺐다.", ""]
    for fwd, lab in [(False, "지난"), (True, "앞으로")]:
        for h in (5, 10):
            yc = f"yw{h}" if fwd else f"yb{h}"
            feats = allf if fwd else [f for f in allf if f != "mo_r5"]
            ic_all, share = run(d, feats, yc, h, dates, fwd)
            rows = []
            for a, fs in AREAS.items():
                fa = [f for f in fs if f in feats]
                ic_a, _ = run(d, fa, yc, h, dates, fwd)
                ic_wo, _ = run(d, [f for f in feats if f not in fa], yc, h, dates, fwd)
                rows.append({"영역": a, "변수 수": len(fa), "기여 비중": share.get(a, np.nan) * 100, "단독 IC": ic_a, "빼면 IC 변화": ic_wo - ic_all})
                log(f"{lab} {h} {a}")
            t = pd.DataFrame(rows)
            rep += [f"## {lab} {h}일 — 전체 IC {ic_all:+.3f}", "| 영역 | 변수 수 | 기여 비중 | 단독 IC | 빼면 IC 변화 |", "|---|---:|---:|---:|---:|"] + \
                   [f"| {r['영역']} | {r['변수 수']} | {r['기여 비중']:+.0f}% | {r['단독 IC']:+.3f} | {r['빼면 IC 변화']:+.3f} |" for _, r in t.iterrows()] + [""]
    rep += ["참고: 운영 v3 가중치 = 추세 0 · 모멘텀 80 · 거래량 0 · 변동성 20 (수급 없음).", ""]
    (OUT11 / "s11_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
