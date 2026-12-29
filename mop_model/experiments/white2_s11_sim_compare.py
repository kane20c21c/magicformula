# -*- coding: utf-8 -*-
"""
white2_s11_sim_compare.py — 현행 목표 · v1 (라) · v3 P20 의 계좌 시뮬레이션 비교 (학습 없음 · 케인 2026-12-29)

이미 끝난 워크포워드 결과(wf_CUR · wf_D20 · wf3_P20)의 상위 10 을 날마다 시가 매수 → 종가 전량 매도했다고 보고 계좌 곡선을 만든다.
  고정 슬롯 = 날마다 200만 × 10 (운영 화이트 방식 — 손익을 다시 넣지 않는다) · 복리 = 날마다 총자산을 10등분.
  비용 = 0.23% (가상 화이트 원장의 수수료·세금 0.015 + 0.015 + 0.2) 와 0.30% (사전 등록 통과선) 둘 다. 손절 없음 · 쇼크일 중단 없음 · 슬리피지 0.
참고 줄: 유니버스 동일가중(모델 없음, 같은 비용) · 장중 변동 상위 10(모델 없음) · 운영 화이트 실제 원장(겹치는 구간만 — 모델·손절·쇼크일 규칙이 다르다).
⚠ 새 판정이 아니다 — 사전 등록 v1·v3 판정(둘 다 불통과)은 그대로이고, 같은 결과를 계좌 모양으로 다시 본 것.
사용: python3 experiments/white2_s11_sim_compare.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_s3_feature_facts as s3
OUT = s3.OUT
CAP, K, COSTS = 20_000_000, 10, (0.23, 0.30)
LEDGER = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "StockPortfolio", "data", "paper_white", "equity.csv")


def top10(path, pool=None):
    y = pd.read_parquet(os.path.join(OUT, path))
    y = y[y.I.notna()]
    if pool is not None:
        y = y[y.vp > pool]
    y = y.assign(rk=y.groupby("Date").p.rank(ascending=False, method="first"))
    return y[y.rk <= K].groupby("Date").I.mean()


u = pd.read_parquet(os.path.join(OUT, "wf3_U.parquet"))
u = u[u.I.notna()]
ser = {"현행 목표": top10("wf_CUR.parquet"), "v1 (라)": top10("wf_D20.parquet"), "v3 P20": top10("wf3_P20.parquet", 0.8),
       "유니버스 동일가중": u.groupby("Date").I.mean(),
       "장중 변동 상위 10": u.dropna(subset=["s_in"]).sort_values(["Date", "s_in"], ascending=[True, False]).groupby("Date").head(K).groupby("Date").I.mean()}
r = pd.DataFrame(ser).dropna()
a = pd.read_csv(os.path.join(OUT, "s8_daily.csv"), parse_dates=[0], index_col=0)
days = list(a.index); nxt = dict(zip(days[:-1], days[1:]))
r.index = [nxt[d] for d in r.index]          # 신호일 → 매수일
r.index.name = "매수일"
print(f"매수일 {len(r)}일 ({r.index.min().date()} ~ {r.index.max().date()}) · 시작 자본 {CAP:,}원 · 하루 10종목")


def stats(x, cost):
    n = x - cost
    fixed = CAP * n.cumsum() / 100.0                      # 고정 슬롯 누적 손익(원)
    eq = CAP * (1 + n / 100.0).cumprod()                  # 복리 총자산
    dd_f = (CAP + fixed) / (CAP + fixed).cummax() - 1
    dd = eq / eq.cummax() - 1
    tr = dd.idxmin(); pk = eq[:tr].idxmax()
    m = n.groupby(n.index.to_period("M")).sum()
    return {"비용": cost, "하루 평균": n.mean(), "일별 σ": n.std(), "플러스인 날 %": (n > 0).mean() * 100,
            "고정 슬롯 손익(만원)": fixed.iloc[-1] / 1e4, "고정 슬롯 %": n.sum(), "고정 슬롯 최대 낙폭 %": dd_f.min() * 100,
            "복리 끝 자산(만원)": eq.iloc[-1] / 1e4, "복리 %": (eq.iloc[-1] / CAP - 1) * 100, "복리 최대 낙폭 %": dd.min() * 100,
            "낙폭 고점": pk.date(), "낙폭 바닥": tr.date(), "최악일": n.min(), "최고일": n.max(),
            "플러스인 달": f"{int((m > 0).sum())}/{len(m)}", "최악 달 %": m.min(), "최고 달 %": m.max()}


pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
rows = []
for c in COSTS:
    for k in r.columns:
        rows.append({"대상": k, **stats(r[k], c)})
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, "s11_sim.csv"), index=False)
for c in COSTS:
    print(f"\n== 비용 {c}%"); print(S[S["비용"] == c].drop(columns="비용").round(2).to_string(index=False))
print("\n== 해마다 고정 슬롯 손익 % (비용 0.23)")
print((r - 0.23).groupby(r.index.year).sum().round(1).T.to_string())
print("\n== 해마다 매수일 수"); print(r.groupby(r.index.year).size().to_string())
cum = (r - 0.23).cumsum(); cum.to_csv(os.path.join(OUT, "s11_cum_fixed_023.csv"))
eq = CAP * (1 + (r - 0.23) / 100).cumprod(); eq.to_csv(os.path.join(OUT, "s11_equity_comp_023.csv"))
if os.path.exists(LEDGER):
    L = pd.read_csv(LEDGER, parse_dates=["date"]).set_index("date").total
    lo, hi = max(L.index.min(), r.index.min()), min(L.index.max(), r.index.max())
    w = r[(r.index > lo) & (r.index <= hi)]
    act = L[L.index <= hi].iloc[-1] / L.iloc[0] - 1
    print(f"\n== 운영 화이트 실제 원장과 겹치는 구간 (매수일 {w.index.min().date()} ~ {w.index.max().date()}, {len(w)}일) — 고정 슬롯 %, 비용 0.23")
    print(f"운영 화이트 실제 원장 {act*100:+.1f}% ({L.iloc[0]:,.0f} → {L[L.index <= hi].iloc[-1]:,.0f}원 · −3% 손절·쇼크일 중단·사후 값 피처 포함 모델)")
    print((w - 0.23).sum().round(1).to_string())
print("\n== 그림용: 5매수일마다 고정 슬롯 누적 % (비용 0.23)")
g = cum.iloc[::5]
if g.index[-1] != cum.index[-1]:
    g = pd.concat([g, cum.iloc[[-1]]])
print("dates=" + ",".join(d.strftime("%y-%m-%d") for d in g.index))
for k in ["현행 목표", "v1 (라)", "v3 P20", "유니버스 동일가중"]:
    print(k + "=" + ",".join(f"{v:.1f}" for v in g[k]))
