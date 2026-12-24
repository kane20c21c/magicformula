# -*- coding: utf-8 -*-
"""
white2_s4b_prebuy_filter.py — 매수 직전 정보를 '빼는 장치'로 썼을 때 v1 모델 상위 10 이 어떻게 달라지나 (탐색 · 학습 없음 · 사전 등록 아님)

white2_s4 에서 프리장 정보는 '피할 종목'을 가리킨다 (프리장 거래대금·수익이 큰 종목의 장중이 약하다). 여기서는 v1 워크포워드 점수(wf_*.parquet)의
상위 10 을, 그날 프리장 지표 상위 20% 종목을 후보에서 뺀 뒤 다시 뽑은 상위 10 과 견준다. 프리장 요약이 있는 242일만.
⚠ 결과를 보고 고른 장치를 같은 구간에서 재는 탐색이다 — 판정 근거로 쓰지 않는다.
사용: python3 experiments/white2_s4b_prebuy_filter.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_s3_feature_facts as s3
OUT = s3.OUT; COST, K = 0.30, 10
r = pd.read_parquet(os.path.join(OUT, "s4_rows.parquet")); r["Ticker"] = r.Ticker.astype(str).str.zfill(6)
rows = []
for t in ["A", "E", "D20", "CUR"]:
    w = pd.read_parquet(os.path.join(OUT, f"wf_{t}.parquet")); w["Ticker"] = w.Ticker.astype(str).str.zfill(6)
    m = w[w.I.notna()].merge(r[["Date", "Ticker", "q_amt", "q_ret49z", "a_aft", "q_nbars"]], on=["Date", "Ticker"], how="left")
    m = m[m.Date.isin(m[m.q_amt.notna()].Date.unique())]
    for f in ["q_amt", "q_ret49z", "q_nbars", "a_aft"]:
        m["pr_" + f] = m.groupby("Date")[f].rank(pct=True)
    m["rk"] = m.groupby("Date").p.rank(ascending=False, method="first")
    top = m[m.rk <= K]; base = top.groupby("Date").I.mean()
    row = {"목표": t, "일수": len(base), "그대로 비용 뒤": base.mean() - COST}
    for f in ["q_amt", "q_ret49z", "q_nbars", "a_aft"]:
        hot = top["pr_" + f] > 0.8
        keep = m[~(m["pr_" + f] > 0.8)].copy(); keep["rk2"] = keep.groupby("Date").p.rank(ascending=False, method="first")
        alt = keep[keep.rk2 <= K].groupby("Date").I.mean()
        row.update({f + " 상위20% 비중": hot.mean() * 100, f + " 걸린 픽 I": top.I[hot].mean(), f + " 안 걸린 픽 I": top.I[~hot & top["pr_" + f].notna()].mean(),
                    f + " 빼고 다시 뽑기": alt.mean() - COST, f + " 차이 t": s3.tstat(alt - base)})
    rows.append(row)
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "s4b_filter.csv"), index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
for f in ["q_amt", "q_ret49z", "q_nbars", "a_aft"]:
    print("\n==", f); print(T[["목표", "일수", "그대로 비용 뒤"] + [c for c in T.columns if c.startswith(f)]].round(3).to_string(index=False))
