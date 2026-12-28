# -*- coding: utf-8 -*-
"""
white2_s10_day_concentration.py — 화이트 손익이 어떤 날에 몰려 있나 (학습 없음 · 케인 2026-12-28)

① 날 단위 분포: 유니버스 낮·밤, 장중 변동 상위 10, v1 워크포워드 모델(현행·가·마·라) 상위 10 — 플러스인 날·비용 넘긴 날 비율, 좋은 날 5·10% 를 뺀 평균.
② 그날 유니버스 낮 평균 구간별 모델 상위 10 수익 · 회귀 (모델 상위 10 = 절편 + 기울기 × 유니버스 낮).
입력: build/white2/s7_daily.csv · s8_daily.csv (매수일 기준) · wf_{CUR,A,E,D20}.parquet (Date = 신호일 → 다음 거래일이 매수일).
⚠ 비용 전 수익. 비용은 COST(0.23%)로 따로 견준다 — 사전 등록 v1 의 비용은 0.30%.
사용: python3 experiments/white2_s10_day_concentration.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_s3_feature_facts as s3
COST, K = 0.23, 10
a = pd.read_csv(os.path.join(s3.OUT, "s8_daily.csv"), parse_dates=[0], index_col=0)
b = pd.read_csv(os.path.join(s3.OUT, "s7_daily.csv"), parse_dates=[0], index_col=0)


def conc(s, name):
    s = s.dropna(); n = len(s); srt = s.sort_values(ascending=False); k5, k10 = int(round(n * .05)), int(round(n * .10))
    return {"대상": name, "일수": n, "평균": s.mean(), "중앙": s.median(), "플러스%": (s > 0).mean() * 100, f"비용({COST}) 넘김%": (s > COST).mean() * 100,
            "+1% 넘김%": (s > 1).mean() * 100, "−1% 밑%": (s < -1).mean() * 100, "합": s.sum(), "좋은 5%일 합": srt.iloc[:k5].sum(), "좋은 10%일 합": srt.iloc[:k10].sum(),
            "좋은 5% 빼면": srt.iloc[k5:].mean(), "좋은 10% 빼면": srt.iloc[k10:].mean(), "나쁜 5% 빼면": srt.iloc[:-k5].mean(), "비용 뒤 합": (s - COST).sum()}


rows = [conc(a.intra, "유니버스 낮"), conc(a.gap, "유니버스 밤"), conc(b.top10, "장중 변동 상위 10")]
res = {}
for t in ["CUR", "A", "E", "D20"]:
    w = pd.read_parquet(os.path.join(s3.OUT, f"wf_{t}.parquet")).dropna(subset=["I"]).sort_values(["Date", "p"], ascending=[True, False])   # p = 모델 점수 (A·E·D20·CUR 열은 정답 라벨)
    res[t] = w.groupby("Date").head(K).groupby("Date").I.mean(); rows.append(conc(res[t], f"모델 {t} 상위 10"))
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40)
out = pd.DataFrame(rows); out.to_csv(os.path.join(s3.OUT, "s10_conc.csv"), index=False); print(out.round(2).to_string(index=False))

r = pd.DataFrame(res); r.index = pd.to_datetime(r.index)
u = a.intra.shift(-1).reindex(r.index)          # 신호일 → 다음 거래일(매수일)의 유니버스 낮
print(f"\n모델 {len(r)}일 ({r.index.min().date()}~{r.index.max().date()} 신호일) · (마) 와 그날 유니버스 낮 상관 {r.E.corr(u):.3f} (신호일 당일과는 {r.E.corr(a.intra.reindex(r.index)):.3f})")
g = pd.cut(u, [-99, -1, -0.3, 0, 0.3, 1, 99])
t = pd.DataFrame({"일수": u.groupby(g, observed=False).size(), "비율%": 100 * u.groupby(g, observed=False).size() / u.notna().sum(), "유니버스 낮": u.groupby(g, observed=False).mean()})
for m in r.columns:
    t[m] = r[m].groupby(g, observed=False).mean(); t[f"{m} 비용 넘김%"] = 100 * (r[m] > COST).groupby(g, observed=False).mean()
t.to_csv(os.path.join(s3.OUT, "s10_by_market.csv")); print(t.round(2).to_string())
ok = u.notna()
for m in r.columns:
    sl, ic = np.polyfit(u[ok], r[m][ok], 1)
    print(f"{m:4s} = {ic:+.3f} + {sl:.2f} × 유니버스 낮 · 오른 날 {r[m][u > 0].mean():+.3f} / 안 오른 날 {r[m][u <= 0].mean():+.3f} · 상관 {r[m].corr(u):.2f}")
