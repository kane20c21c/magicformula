# -*- coding: utf-8 -*-
"""
white2_s5_yz_decomp.py — YZ 변동성을 갭 몫과 장중 몫으로 쪼개고, 장중 변동이 큰 종목의 시가→종가 수익을 본다 (학습 없음 · 케인 2026-12-28)

YZ(20일): σ² = V_갭 + k·V_시가→종가 + (1−k)·V_RS  (k = 0.1390443, LLV indicator_calculator 와 같은 식)
  갭 몫   V_갭 = ln(시가/전일 종가) 의 20일 분산
  장중 몫 V_장중 = k·(ln(종가/시가) 의 20일 분산) + (1−k)·(Rogers–Satchell 20일 평균)
  장중 변동 크기 = √V_장중 (일 %) · 장중 비중 = V_장중 ÷ σ²
나누기 = 신호일(전날)까지의 값으로 그날 유니버스 안 5분위 → 다음 날 시가→종가 수익 I. 비용 0.23%.
사용: python3 experiments/white2_s5_yz_decomp.py [시작일]   (기본 2026-11-27)
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_s3_feature_facts as s3
from stolab_data import ticker_groups as tg
COST, K, KYZ, N = 0.23, 10, 0.1390443, 20
FROM = sys.argv[1] if len(sys.argv) > 1 else "2026-11-27"
px = pd.read_parquet(os.path.join(s3.LLV, "data", "ohlcv", "panel.parquet"), columns=["Date", "Ticker", "Open", "High", "Low", "Close", "Volume", "Amount", "MarketCap", "YZ_20"])
px["Ticker"] = px.Ticker.astype(str); px["Date"] = pd.to_datetime(px.Date)
px = px[px.Ticker.isin(tg.universe_eligible())].sort_values(["Ticker", "Date"]).reset_index(drop=True)
px["member"] = tg.membership_mask(px).to_numpy()
ok = (px.Open > 0) & (px.High > 0) & (px.Low > 0)
O, H, L, C = [px[c].where(ok) for c in ("Open", "High", "Low", "Close")]
g = px.groupby("Ticker"); pc = g.Close.shift(1)
px["o"] = np.log(O / pc); px["c"] = np.log(C / O); u, dn = np.log(H / O), np.log(L / O)
px["rs"] = u * (u - px.c) + dn * (dn - px.c)
g = px.groupby("Ticker")
Vo = g.o.transform(lambda s: s.rolling(N, min_periods=N).var()); Vc = g.c.transform(lambda s: s.rolling(N, min_periods=N).var())
Vrs = g.rs.transform(lambda s: s.rolling(N, min_periods=N).mean())
px["V_gap"] = Vo; px["V_in"] = KYZ * Vc + (1 - KYZ) * Vrs; px["V_yz"] = px.V_gap + px.V_in
px["s_gap"] = np.sqrt(px.V_gap) * 100; px["s_in"] = np.sqrt(px.V_in.clip(lower=0)) * 100; px["s_yz"] = np.sqrt(px.V_yz.clip(lower=0)) * 100
px["share_in"] = px.V_in / px.V_yz.where(px.V_yz > 0)
chk = px[px.YZ_20.notna() & px.V_yz.notna()]
print(f"검산: 다시 계산한 YZ vs LLV YZ_20 — 상관 {np.corrcoef(chk.s_yz, chk.YZ_20*100)[0,1]:.4f} · 평균 비 {(chk.s_yz/(chk.YZ_20*100)).mean():.4f}")
dates = np.sort(px.Date.unique()); nd = dict(zip(dates[:-1], dates[1:]))
g = px.groupby("Ticker")
nxd, nxo, nxc, nxv = g.Date.shift(-1), g.Open.shift(-1), g.Close.shift(-1), g.Volume.shift(-1)
okn = (nxd == px.Date.map(nd)) & (nxo > 0) & (nxv > 0)
px["I"] = np.where(okn, nxc / nxo - 1, np.nan) * 100; px["D"] = px.Date.map(nd)
d = px[px.member & px.I.notna() & px.share_in.notna()].copy()


def table(x, key, label):
    x = x.copy(); x["q"] = np.ceil(x.groupby("D")[key].rank(pct=True) * 5).clip(1, 5).astype(int)
    ew = x.groupby("D").I.mean()
    rows = []
    for q, y in x.groupby("q"):
        dI = y.groupby("D").I.mean()
        rows.append({label: q, "종목/일": len(y) / y.D.nunique(), "장중 변동(일%)": y.s_in.mean(), "갭 변동(일%)": y.s_gap.mean(), "장중 비중%": y.share_in.mean() * 100,
                     "평균 I": dI.mean(), "비용 뒤": dI.mean() - COST, "대 유니버스": (dI - ew).mean(), "t": s3.tstat(dI - ew),
                     "0.23% 넘은 비율%": (y.I > COST).mean() * 100, "플러스인 날%": (dI > 0).mean() * 100, "일별 σ": dI.std()})
    top = x.sort_values(["D", key], ascending=[True, False]).groupby("D").head(K); dI = top.groupby("D").I.mean()
    rows.append({label: "상위 10", "종목/일": K, "장중 변동(일%)": top.s_in.mean(), "갭 변동(일%)": top.s_gap.mean(), "장중 비중%": top.share_in.mean() * 100,
                 "평균 I": dI.mean(), "비용 뒤": dI.mean() - COST, "대 유니버스": (dI - ew).mean(), "t": s3.tstat(dI - ew),
                 "0.23% 넘은 비율%": (top.I > COST).mean() * 100, "플러스인 날%": (dI > 0).mean() * 100, "일별 σ": dI.std()})
    return pd.DataFrame(rows)


pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
for nm, x in [(f"지난 1개월 (매수일 {FROM}~)", d[d.D >= FROM]), ("전체 2023-03~", d[d.D >= "2023-03-02"]), ("2025~26", d[d.D >= "2025-01-01"]), ("2023~24", d[(d.D >= "2023-03-02") & (d.D < "2025-01-01")])]:
    print(f"\n######## {nm} · 매수일 {x.D.nunique()}일 · 유니버스 평균 I {x.groupby('D').I.mean().mean():+.3f}%")
    for key, lab in [("s_in", "장중 변동 크기 5분위"), ("share_in", "장중 비중 5분위"), ("s_gap", "갭 변동 크기 5분위")]:
        if nm.startswith("20") and key == "s_gap":
            continue
        print(f"\n== {lab}"); print(table(x, key, lab).round(2).to_string(index=False))
# 장중 변동 크기 × 장중 비중 이중정렬 (지난 1개월)
x = d[d.D >= FROM].copy()
x["qa"] = np.ceil(x.groupby("D").s_yz.rank(pct=True) * 3).clip(1, 3).astype(int); x["qb"] = np.ceil(x.groupby(["D", "qa"]).share_in.rank(pct=True) * 3).clip(1, 3).astype(int)
print("\n== 지난 1개월: 전체 변동성(YZ) 3분위 × 그 안 장중 비중 3분위 — 평균 I (%)")
print(x.groupby(["D", "qa", "qb"]).I.mean().groupby(level=["qa", "qb"]).mean().unstack().round(2).to_string())
