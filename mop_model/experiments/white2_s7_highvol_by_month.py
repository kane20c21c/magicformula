# -*- coding: utf-8 -*-
"""
white2_s7_highvol_by_month.py — 장중 변동이 큰 종목(전날 기준 상위 10 · 상위 20%)의 시가→종가 수익을 달별로 (학습 없음 · 케인 2026-12-28)

질문: 지난 1개월은 장중 변동이 큰 종목이 좋았다 — 그런 달이 얼마나 자주 있었고, 언제 그런가.
나누기 = 신호일(전날)까지의 20일 장중 변동(YZ 의 장중 몫)으로 그날 유니버스 안 순위 → 다음 날 I. 20거래일 묶음(끝에서부터)과 달력 월 둘 다.
사용: python3 experiments/white2_s7_highvol_by_month.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_s3_feature_facts as s3
from stolab_data import ticker_groups as tg
K, KYZ, N = 10, 0.1390443, 20
px = pd.read_parquet(os.path.join(s3.LLV, "data", "ohlcv", "panel.parquet"), columns=["Date", "Ticker", "Open", "High", "Low", "Close", "Volume", "Amount", "MarketCap"])
px["Ticker"] = px.Ticker.astype(str); px["Date"] = pd.to_datetime(px.Date)
px = px[px.Ticker.isin(tg.universe_eligible())].sort_values(["Ticker", "Date"]).reset_index(drop=True)
px["member"] = tg.membership_mask(px).to_numpy()
ok = (px.Open > 0) & (px.High > 0) & (px.Low > 0); O, H, L, C = [px[c].where(ok) for c in ("Open", "High", "Low", "Close")]
px["c"] = np.log(C / O); u, dn = np.log(H / O), np.log(L / O); px["rs"] = u * (u - px.c) + dn * (dn - px.c)
g = px.groupby("Ticker")
px["s_in"] = np.sqrt((KYZ * g.c.transform(lambda s: s.rolling(N, min_periods=N).var()) + (1 - KYZ) * g.rs.transform(lambda s: s.rolling(N, min_periods=N).mean())).clip(lower=0)) * 100
dates = np.sort(px.Date.unique()); nd = dict(zip(dates[:-1], dates[1:]))
nxd, nxo, nxc, nxv = g.Date.shift(-1), g.Open.shift(-1), g.Close.shift(-1), g.Volume.shift(-1)
okn = (nxd == px.Date.map(nd)) & (nxo > 0) & (nxv > 0)
px["I"] = np.where(okn, nxc / nxo - 1, np.nan) * 100; px["D"] = px.Date.map(nd)
d = px[px.member & px.I.notna() & px.s_in.notna() & (px.D >= "2023-03-02")].copy()
d["vp"] = d.groupby("D").s_in.rank(pct=True); d["rk"] = d.groupby("D").s_in.rank(ascending=False, method="first")
day = pd.DataFrame({"uni": d.groupby("D").I.mean(), "q5": d[d.vp > 0.8].groupby("D").I.mean(), "top10": d[d.rk <= K].groupby("D").I.mean(), "q1": d[d.vp <= 0.2].groupby("D").I.mean()})
day["ex10"] = day.top10 - day.uni; day["ex5"] = day.q5 - day.uni
day.to_csv(os.path.join(s3.OUT, "s7_daily.csv"))
n = len(day); day["blk"] = (np.arange(n) + (N - n % N) % N) // N           # 끝에서부터 20일 묶음
B = day.groupby("blk").agg(시작=("uni", lambda s: s.index[0].date()), 끝=("uni", lambda s: s.index[-1].date()), 일수=("uni", "size"), 유니버스=("uni", "mean"),
                           상위20pct=("q5", "mean"), 상위10=("top10", "mean"), 하위20pct=("q1", "mean"), 상위10플러스일=("top10", lambda s: (s > 0).mean() * 100))
B["상위10−유니버스"] = B["상위10"] - B["유니버스"]; B = B[B["일수"] == N]
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 100)
print("== 20거래일 묶음 (최근 16개)"); print(B.tail(16).round(2).to_string(index=False))
c23, c30 = B["상위10"] - 0.23, B["상위10"] - 0.30
print(f"\n20일 묶음 {len(B)}개: 상위10 평균 I 가 0.23% 넘은 묶음 {int((c23>0).sum())}개 ({(c23>0).mean()*100:.0f}%) · 0.30% 넘은 묶음 {int((c30>0).sum())}개 · 1% 넘은 묶음 {int((B['상위10']>1).sum())}개"
      f" · 중앙 {B['상위10'].median():+.2f} · 최고 {B['상위10'].max():+.2f} · 최저 {B['상위10'].min():+.2f}")
print(f"지난 묶음(상위10 {B['상위10'].iloc[-1]:+.2f}) 은 {len(B)}개 중 {int((B['상위10']>B['상위10'].iloc[-1]).sum())+1}번째로 높다 · 유니버스 평균({B['유니버스'].iloc[-1]:+.2f}) 은 {int((B['유니버스']>B['유니버스'].iloc[-1]).sum())+1}번째")
# 시장 장중 방향과의 관계
b, a = np.polyfit(day.uni, day.top10, 1); b5, a5 = np.polyfit(day.uni, day.q5, 1)
print(f"\n날 단위 ({n}일): 상위10 = {a:+.3f} + {b:.2f} × 유니버스 (상관 {day.top10.corr(day.uni):.2f}) · 상위20% = {a5:+.3f} + {b5:.2f} × 유니버스 (상관 {day.q5.corr(day.uni):.2f})")
up, dn_ = day[day.uni > 0], day[day.uni <= 0]
print(f"유니버스 장중 플러스인 날 {len(up)}일: 유니버스 {up.uni.mean():+.2f} · 상위10 {up.top10.mean():+.2f} · 하위20% {up.q1.mean():+.2f}  |  마이너스인 날 {len(dn_)}일: 유니버스 {dn_.uni.mean():+.2f} · 상위10 {dn_.top10.mean():+.2f} · 하위20% {dn_.q1.mean():+.2f}")
bb, ba = np.polyfit(B["유니버스"], B["상위10"], 1)
print(f"20일 묶음 단위: 상위10 = {ba:+.3f} + {bb:.2f} × 유니버스 (상관 {B['상위10'].corr(B['유니버스']):.2f})")
# 이어지나: 이번 묶음 → 다음 묶음
x = B[["상위10", "상위10−유니버스", "유니버스"]]
print(f"\n이어짐 (이번 20일 → 다음 20일 상관): 상위10 {x['상위10'].autocorr():+.2f} · 상위10−유니버스 {x['상위10−유니버스'].autocorr():+.2f} · 유니버스 {x['유니버스'].autocorr():+.2f}")
good = B["상위10"] > 0.23; nxt = B["상위10"].shift(-1)
print(f"상위10 이 0.23% 넘은 묶음 다음 묶음: 평균 {nxt[good].mean():+.2f} ({int(good[:-1].sum())}개, 그중 다시 넘음 {int((nxt[good]>0.23).sum())}) · 못 넘은 묶음 다음: 평균 {nxt[~good].mean():+.2f} ({int((~good[:-1]).sum())}개, 넘음 {int((nxt[~good]>0.23).sum())})")
# 하루 단위 이어짐: 어제 유니버스 장중 부호 → 오늘
day["uni_prev"] = day.uni.shift(1); day["u5"] = day.uni.rolling(5).mean().shift(1)
for nm, m in [("어제 유니버스 장중 > 0", day.uni_prev > 0), ("어제 ≤ 0", day.uni_prev <= 0), ("직전 5일 평균 > 0", day.u5 > 0), ("직전 5일 평균 ≤ 0", day.u5 <= 0)]:
    y = day[m]; print(f"{nm}: {len(y)}일 · 오늘 유니버스 {y.uni.mean():+.3f} · 상위10 {y.top10.mean():+.3f} · 상위10−0.23 t {s3.tstat(y.top10-0.23):.2f}")
Y = day.groupby(day.index.year).agg(유니버스=("uni", "mean"), 상위20pct=("q5", "mean"), 상위10=("top10", "mean"), 일수=("uni", "size"))
print("\n== 해마다"); print(Y.round(3).to_string())
