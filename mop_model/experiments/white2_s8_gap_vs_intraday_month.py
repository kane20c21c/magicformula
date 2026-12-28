# -*- coding: utf-8 -*-
"""
white2_s8_gap_vs_intraday_month.py — 유니버스 수익을 밤(전일 종가→시가 갭)과 낮(시가→종가 장중)으로 나눠 20일 묶음별로 (케인 2026-12-28)

질문: 장중에 오르는 달이 있고 갭으로 오르는 달이 있나. 유니버스 동일가중, 매일 그날 구성원(전날 기준)의 평균 갭·평균 장중.
사용: python3 experiments/white2_s8_gap_vs_intraday_month.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_s3_feature_facts as s3
from stolab_data import ticker_groups as tg
N = 20
px = pd.read_parquet(os.path.join(s3.LLV, "data", "ohlcv", "panel.parquet"), columns=["Date", "Ticker", "Open", "Close", "Volume", "Amount", "MarketCap"])
px["Ticker"] = px.Ticker.astype(str); px["Date"] = pd.to_datetime(px.Date)
px = px[px.Ticker.isin(tg.universe_eligible())].sort_values(["Ticker", "Date"]).reset_index(drop=True)
px["member"] = tg.membership_mask(px).to_numpy()
g = px.groupby("Ticker"); px["pc"] = g.Close.shift(1); px["pd_"] = g.Date.shift(1); px["mem_prev"] = g.member.shift(1)
dates = np.sort(px.Date.unique()); prev = dict(zip(dates[1:], dates[:-1]))
ok = (px.Open > 0) & (px.Volume > 0) & (px.pd_ == px.Date.map(prev)) & (px.mem_prev == True) & (px.Date >= "2023-03-03")
d = px[ok].copy(); d["G"] = (d.Open / d.pc - 1) * 100; d["I"] = (d.Close / d.Open - 1) * 100; d = d[d.G.abs() < 35]
day = d.groupby("Date").agg(gap=("G", "mean"), intra=("I", "mean")); day["tot"] = day.gap + day.intra
day.to_csv(os.path.join(s3.OUT, "s8_daily.csv"))
n = len(day); day["blk"] = (np.arange(n) + (N - n % N) % N) // N
B = day.groupby("blk").agg(시작=("gap", lambda s: s.index[0].date()), 끝=("gap", lambda s: s.index[-1].date()), 일수=("gap", "size"),
                           밤갭=("gap", "sum"), 낮장중=("intra", "sum"), 합=("tot", "sum"), 낮플러스일=("intra", lambda s: int((s > 0).sum())), 밤플러스일=("gap", lambda s: int((s > 0).sum())))
B = B[B["일수"] == N]
def kind(r):
    if r["밤갭"] > 0 and r["낮장중"] > 0: return "둘 다 오름"
    if r["밤갭"] > 0 and r["낮장중"] <= 0: return "갭으로 오르고 장중에 빠짐"
    if r["밤갭"] <= 0 and r["낮장중"] > 0: return "갭으로 빠지고 장중에 오름"
    return "둘 다 빠짐"
B["유형"] = B.apply(kind, axis=1)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 100)
print(f"전체 {n}일: 밤(갭) 일 평균 {day.gap.mean():+.3f}% · 낮(장중) 일 평균 {day.intra.mean():+.3f}% · 날 단위 상관 {day.gap.corr(day.intra):+.2f}")
print("\n== 20거래일 묶음 (합계 %, 최근 16개)"); print(B.tail(16).round(1).to_string(index=False))
print("\n유형별 묶음 수:", B["유형"].value_counts().to_dict())
print(f"묶음 {len(B)}개: 밤갭 합 평균 {B['밤갭'].mean():+.1f}% (플러스 {int((B['밤갭']>0).sum())}개) · 낮장중 합 평균 {B['낮장중'].mean():+.1f}% (플러스 {int((B['낮장중']>0).sum())}개) · 낮이 밤보다 큰 묶음 {int((B['낮장중']>B['밤갭']).sum())}개")
print(f"묶음 단위 상관(밤갭, 낮장중) {B['밤갭'].corr(B['낮장중']):+.2f} · 이어짐: 밤갭 {B['밤갭'].autocorr():+.2f} · 낮장중 {B['낮장중'].autocorr():+.2f} · (낮−밤) {(B['낮장중']-B['밤갭']).autocorr():+.2f}")
up = B[B["합"] > 0]; print(f"합이 플러스인 묶음 {len(up)}개: 그중 낮장중이 더 많이 번 묶음 {int((up['낮장중']>up['밤갭']).sum())}개 · 밤갭이 더 많이 번 묶음 {int((up['밤갭']>=up['낮장중']).sum())}개")
Y = day.groupby(day.index.year).agg(밤갭=("gap", "sum"), 낮장중=("intra", "sum"), 일수=("gap", "size")); print("\n== 해마다 (합계 %)"); print(Y.round(1).to_string())
