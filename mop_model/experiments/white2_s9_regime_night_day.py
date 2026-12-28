# -*- coding: utf-8 -*-
"""
white2_s9_regime_night_day.py — Current · Tide · Helm · 통일장 상태별 유니버스 밤(갭)·낮(장중) 수익 (학습 없음 · 케인 2026-12-28)

상태 = 전 거래일 t 의 값 (Current·Tide = RegimeHMM states_daily slow·fast · Helm = 통일장 ⑦ p7 · 통일장 = regime_history 의 브레드스·C2·2×2·⑤·관문).
결과 = 매수일 D 의 유니버스 평균 밤(t 종가→D 시가) · 낮(D 시가→종가) · 장중 변동 상위 10(전날 기준)의 낮 수익.
입력: build/white2/s8_daily.csv (밤·낮) · s7_daily.csv (장중 변동 상위 10) — white2_s7·s8 을 먼저 돌린다.
⚠ Current·Tide 는 2026-12-11 전까지 '기준 모델'(전 구간으로 학습)로 읽은 값이다 — 상태 정의에 뒷날 자료가 들어 있다. Helm·통일장은 2023-06-28 부터.
⚠ t 의 통일장 판정은 19:10 잠정 · 다음 날 08:08 확정 — 낮(D 시가 매수)에는 쓸 수 있지만 밤(t 종가 매수)에는 한 발 늦다.
사용: python3 experiments/white2_s9_regime_night_day.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_s3_feature_facts as s3
STOLAB = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
a = pd.read_csv(os.path.join(s3.OUT, "s8_daily.csv"), parse_dates=[0], index_col=0)
b = pd.read_csv(os.path.join(s3.OUT, "s7_daily.csv"), parse_dates=[0], index_col=0)
x = a.join(b[["top10", "q5", "q1"]], how="left"); x.index.name = "D"
x["t"] = [np.nan] + list(x.index[:-1]); x = x.dropna(subset=["t"])
h = pd.read_parquet(os.path.join(STOLAB, "RegimeHMM", "output", "states_daily.parquet"))[["slow", "slow_name", "fast", "fast_name"]]
r = pd.read_parquet(os.path.join(STOLAB, "MagicFormula", "output", "market_layer", "regime_history.parquet"))[["breadth", "c2", "regime", "p7", "p5", "shock", "gate_mode", "days_since_shock"]]
x = x.join(h, on="t").join(r, on="t")
x["Current"] = "C" + x.slow.astype("Int64").astype(str) + " " + x.slow_name.astype(str); x.loc[x.slow.isna(), "Current"] = np.nan
x["Tide"] = "T" + x.fast.astype("Int64").astype(str) + " " + x.fast_name.astype(str); x.loc[x.fast.isna(), "Tide"] = np.nan
x["Helm"] = x.p7.map({True: "상승", False: "하락"})
x["브레드스"] = x.breadth.map({True: "상승", False: "하락"}); x["C2"] = x.c2.map({True: "보유", False: "퇴출"})
x["⑤"] = x.p5.map({True: "보유", False: "현금"}); x["2×2"] = x.regime
x["관문"] = x.gate_mode.map({True: "관문 모드", False: "평소"})
x.to_csv(os.path.join(s3.OUT, "s9_days.csv"))


def tab(col, sub=None, order=None):
    y = x if sub is None else x[sub]
    y = y[y[col].notna()]
    rows = []
    for k, g in y.groupby(col):
        rows.append({col: k, "일수": len(g), "밤": g.gap.mean(), "밤 t": s3.tstat(g.gap), "낮": g.intra.mean(), "낮 t": s3.tstat(g.intra), "낮 플러스%": (g.intra > 0).mean() * 100,
                     "상위10 낮": g.top10.mean(), "상위10 t": s3.tstat(g.top10), "상위10−0.23": g.top10.mean() - 0.23, "상위10 플러스%": (g.top10 > 0).mean() * 100,
                     "상위10 일별σ": g.top10.std(), "23~24 낮": g.intra[g.index < "2025-01-01"].mean(), "25~26 낮": g.intra[g.index >= "2025-01-01"].mean(),
                     "23~24 상위10": g.top10[g.index < "2025-01-01"].mean(), "25~26 상위10": g.top10[g.index >= "2025-01-01"].mean(),
                     "23~24 일수": int((g.index < "2025-01-01").sum())})
    return pd.DataFrame(rows)


pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40)
print(f"매수일 {len(x)}일 ({x.index.min().date()}~{x.index.max().date()}) · 전체 밤 {x.gap.mean():+.3f} · 낮 {x.intra.mean():+.3f} · 상위10 낮 {x.top10.mean():+.3f}")
print(f"Current·Tide 있는 날 {int(x.Current.notna().sum())} (~{x.index[x.Current.notna()].max().date()}) · Helm·통일장 있는 날 {int(x.Helm.notna().sum())} ({x.index[x.Helm.notna()].min().date()}~)")
for c in ["Current", "Tide", "Helm", "브레드스", "C2", "2×2", "⑤", "관문"]:
    print(f"\n== {c}"); print(tab(c).round(2).to_string(index=False))
x["Helm×Current"] = np.where(x.Helm.notna() & x.Current.notna(), x.Helm + " · " + x.Current.astype(str).str[:2], None)
x["Helm×Tide"] = np.where(x.Helm.notna() & x.Tide.notna(), x.Helm + " · " + x.Tide.astype(str).str[:2], None)
for c in ["Helm×Current", "Helm×Tide"]:
    print(f"\n== {c}"); print(tab(c)[[c, "일수", "밤", "낮", "낮 t", "낮 플러스%", "상위10 낮", "상위10 t", "23~24 낮", "25~26 낮", "23~24 일수"]].round(2).to_string(index=False))
