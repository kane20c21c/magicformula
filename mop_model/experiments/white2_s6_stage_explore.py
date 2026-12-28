# -*- coding: utf-8 -*-
"""
white2_s6_stage_explore.py — '무대(장중 변동이 큰 종목) → 그 안에서 방향' 두 단계 구조 탐색 (학습 없음 · 사전 등록 아님 · 케인 2026-12-28)

v1 워크포워드 점수(wf_{A,E,D20,CUR}.parquet)를 그대로 쓰고, 후보군을 변동성 상위 묶음으로 좁힌 뒤 그 안에서 점수 상위 10 을 뽑는다.
⚠ 이미 본 구간에서 구조를 바꿔 보는 탐색이다 — 판정 근거가 아니라 다음 사전 등록의 방향을 정하는 재료.
사용: python3 experiments/white2_s6_stage_explore.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_walkforward as w1
OUT, K = w1.OUT, 10
fr = {t: pd.read_parquet(os.path.join(OUT, f"wf_{t}.parquet")) for t in ["A", "E", "D20", "CUR"]}
rows = []
for t, y in fr.items():
    y = y[y.I.notna()].copy()
    y["vp"] = y.groupby("Date").YZ_20.rank(pct=True)
    for nm, lo in [("전체", 0.0), ("변동성 상위 40%", 0.6), ("변동성 상위 20%", 0.8), ("변동성 상위 10%", 0.9)]:
        s = y[y.vp > lo].copy()
        s["rk"] = s.groupby("Date").p.rank(ascending=False, method="first")
        top = s[s.rk <= K]; dI = top.groupby("Date").I.mean(); ew = s.groupby("Date").I.mean()
        ic = s.groupby("Date").apply(lambda g: g.p.corr(g.I, method="spearman"))
        bot = s[s.groupby("Date").p.rank(ascending=True, method="first") <= K].groupby("Date").I.mean()
        h1, h2 = dI[dI.index < "2026-01-01"], dI[dI.index >= "2026-01-01"]
        late = dI[dI.index >= "2026-07-01"]
        rows.append({"목표": t, "후보군": nm, "종목/일": len(s) / s.Date.nunique(), "묶음 안 IC": ic.mean(), "IC t": w1.tstat(ic),
                     "상위10 비용 전": dI.mean(), "비용 0.30 뒤": dI.mean() - 0.30, "비용 0.23 뒤": dI.mean() - 0.23, "t(0.30)": w1.tstat(dI - 0.30),
                     "묶음 평균": ew.mean(), "묶음 대비": (dI - ew).mean(), "묶음 대비 t": w1.tstat(dI - ew), "하위10": bot.mean(),
                     "I>0 적중%": (top.I > 0).mean() * 100, "묶음 I>0%": (s.I > 0).mean() * 100, "일별 σ": dI.std(),
                     "~2025 비용 뒤": h1.mean() - 0.30, "2026 비용 뒤": h2.mean() - 0.30, "2026-07~ 비용 뒤": late.mean() - 0.30})
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "s6_stage.csv"), index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
print(T.round(3).to_string(index=False))
# 두 모델 결합: 위쪽 꼬리(D20) 점수 + 방향(E) 점수 평균
a = fr["D20"][["Date", "Ticker", "I", "YZ_20", "p"]].merge(fr["E"][["Date", "Ticker", "p"]], on=["Date", "Ticker"], suffixes=("_d", "_e"))
a = a[a.I.notna()]; a["p"] = (a.p_d + a.p_e) / 2
a["rk"] = a.groupby("Date").p.rank(ascending=False, method="first"); top = a[a.rk <= K]; dI = top.groupby("Date").I.mean()
a["vp"] = a.groupby("Date").YZ_20.rank(pct=True)
print(f"\n결합(D20 점수 + E 점수 평균) 상위10: 비용 전 {dI.mean():+.3f} · 0.30 뒤 {dI.mean()-0.30:+.3f} (t {w1.tstat(dI-0.30):.2f}) · 2026-07~ {dI[dI.index>='2026-07-01'].mean()-0.30:+.3f} · 픽의 변동성 백분위 평균 {a[a.rk<=K].vp.mean():.2f} · 일별 σ {dI.std():.2f}")
