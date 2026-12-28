# -*- coding: utf-8 -*-
"""
white2_s5b_stock_table.py — 종목별 표: 최근 N거래일의 '자기 변동성 = 갭 변동 + 장중 변동'과 시가→종가 수익 (케인 2026-12-28)

YZ(N일) 식 그대로: σ² = V_갭 + V_장중,  V_장중 = k·Var(ln 종가/시가) + (1−k)·RS 평균.  같은 N일 동안의 시가→종가 수익 I 를 함께 적는다.
대상 = 마지막 날의 유니버스 구성원 중 N일 모두 거래된 종목. 정렬 = 장중 변동 큰 순. 비용 0.23%.
사용: python3 experiments/white2_s5b_stock_table.py [N=20] [끝날짜]  →  build/white2/s5_stock_month.csv
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_s3_feature_facts as s3
from stolab_data import ticker_groups as tg
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
COST = 0.23
px = pd.read_parquet(os.path.join(s3.LLV, "data", "ohlcv", "panel.parquet"), columns=["Date", "Ticker", "Name", "Open", "High", "Low", "Close", "Volume", "Amount", "MarketCap"])
px["Ticker"] = px.Ticker.astype(str); px["Date"] = pd.to_datetime(px.Date)
px = px[px.Ticker.isin(tg.universe_eligible())].sort_values(["Ticker", "Date"]).reset_index(drop=True)
px["member"] = tg.membership_mask(px).to_numpy()
end = pd.Timestamp(sys.argv[2]) if len(sys.argv) > 2 else px.Date.max()
days = np.sort(px.Date[px.Date <= end].unique())[-N:]
px["pc"] = px.groupby("Ticker").Close.shift(1)
w = px[px.Date.isin(days) & (px.Open > 0) & (px.Volume > 0)].copy()
last = set(px[(px.Date == days[-1]) & px.member].Ticker)
w = w[w.Ticker.isin(last)]
w["o"] = np.log(w.Open / w.pc); w["c"] = np.log(w.Close / w.Open); u, dn = np.log(w.High / w.Open), np.log(w.Low / w.Open)
w["rs"] = u * (u - w.c) + dn * (dn - w.c); w["I"] = (w.Close / w.Open - 1) * 100
k = 0.34 / (1.34 + (N + 1) / (N - 1))
g = w.groupby("Ticker")
T = pd.DataFrame({"종목": g.Name.last(), "일수": g.size(), "V_gap": g.o.var(), "V_c": g.c.var(), "V_rs": g.rs.mean(), "평균 I": g.I.mean(),
                  "넘은 날": g.I.apply(lambda s: int((s > COST).sum())), "누적 I": g.I.apply(lambda s: ((1 + s / 100).prod() - 1) * 100),
                  "최고일": g.I.max(), "최저일": g.I.min(), "거래대금(억)": g.Amount.mean() / 1e8})
T = T[T["일수"] == N].copy()
T["V_in"] = k * T.V_c + (1 - k) * T.V_rs
T["장중 변동"] = np.sqrt(T.V_in) * 100; T["갭 변동"] = np.sqrt(T.V_gap) * 100; T["전체 변동"] = np.sqrt(T.V_in + T.V_gap) * 100
T["장중 비중%"] = T.V_in / (T.V_in + T.V_gap) * 100
T["비용 뒤 평균"] = T["평균 I"] - COST; T["비용 뒤 누적"] = g.I.apply(lambda s: ((1 + (s - COST) / 100).prod() - 1) * 100).reindex(T.index)
T["섹터"] = [tg.sector_of(t, "sub") for t in T.index]
T = T.sort_values("장중 변동", ascending=False); T.insert(0, "순위", range(1, len(T) + 1))
cols = ["순위", "종목", "섹터", "장중 변동", "갭 변동", "전체 변동", "장중 비중%", "평균 I", "비용 뒤 평균", "넘은 날", "누적 I", "비용 뒤 누적", "최고일", "최저일", "거래대금(억)"]
T[cols].to_csv(os.path.join(s3.OUT, "s5_stock_month.csv"), encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100); pd.set_option("display.unicode.east_asian_width", True)
print(f"기간 {pd.Timestamp(days[0]).date()}~{pd.Timestamp(days[-1]).date()} ({N}일) · 대상 {len(T)}종목 · k={k:.4f}")
print(T[cols].head(40).round(2).to_string())
print("\n== 묶음 요약 (장중 변동 큰 순)")
rows = []
for nm, x in [("상위 10", T.head(10)), ("상위 20", T.head(20)), ("상위 30", T.head(30)), ("상위 50", T.head(50)), ("51~100위", T.iloc[50:100]), ("101위~", T.iloc[100:]), ("전체", T)]:
    rows.append({"묶음": nm, "종목": len(x), "장중 변동": x["장중 변동"].mean(), "갭 변동": x["갭 변동"].mean(), "장중 비중%": x["장중 비중%"].mean(), "평균 I": x["평균 I"].mean(),
                 "비용 뒤 평균": x["비용 뒤 평균"].mean(), "평균 I>0.23 인 종목%": (x["평균 I"] > COST).mean() * 100, "넘은 날(평균)": x["넘은 날"].mean(),
                 "비용 뒤 누적(평균)": x["비용 뒤 누적"].mean(), "비용 뒤 누적(중앙)": x["비용 뒤 누적"].median()})
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("\n장중 변동과 평균 I 의 순위 상관:", round(T["장중 변동"].corr(T["평균 I"], method="spearman"), 3), "· 장중 변동과 갭 변동:", round(T["장중 변동"].corr(T["갭 변동"], method="spearman"), 3))
print("상위 30 섹터:", T.head(30)["섹터"].value_counts().to_dict())
