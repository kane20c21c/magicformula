# -*- coding: utf-8 -*-
"""
white2_s13_stop_level.py — 비상선 손절: 시가 대비 −5% 에 닿으면 정확히 −5% 에 판다고 볼 때 (학습 없음 · 케인 2026-12-29)

케인: "비상선이라는 개념에서 손절선을 5%로 옮기고, 정확히 5%에서 손절한다고 하면 어떻게 바뀌는지."
끝난 워크포워드 결과(wf_D20 · wf_CUR)의 상위 10 — 시가 매수 뒤 그날 저가가 시가 × (1 − 5%) 이하면 그 종목 수익 = −5.00%, 아니면 종가 수익.
견줌: 규칙 없음 · 투입 절반 · −3% (정확히 −3%) · −5% (정확히 −5%). 비용 0.23% · 0.30%.
⚠ '정확히 그 값에 체결'은 가정이다 (운영 화이트의 −3% 손절은 평균 −3.71% 에 체결됐다). 탐색이며 판정 아님.
사용: python3 experiments/white2_s13_stop_level.py [손절 %, 기본 5]
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_walkforward as w1
OUT = w1.OUT
K = 10
LV = -abs(float(sys.argv[1])) if len(sys.argv) > 1 else -5.0
LEVELS = [-3.0, LV]

px = w1.raw_px()
p = px[["Date", "Ticker", "Open", "Low"]].sort_values(["Ticker", "Date"]).reset_index(drop=True)
dates = np.sort(p.Date.unique())
nd = dict(zip(dates[:-1], dates[1:]))
g = p.groupby("Ticker")
nxd, nxo, nxl = g.Date.shift(-1), g.Open.shift(-1), g.Low.shift(-1)
ok = (nxd == p.Date.map(nd)) & (nxo > 0) & (nxl > 0)
p["lowret"] = np.where(ok, nxl / nxo - 1.0, np.nan) * 100.0
p["D"] = p.Date.map(nd)
aux = p[["Date", "Ticker", "D", "lowret"]]


def stats(n, label):
    cum = n.cumsum()
    ddp = (cum - cum.cummax()).min()
    eq = (1 + n / 100.0).cumprod()
    dd = eq / eq.cummax() - 1
    tr = dd.idxmin()
    pk = eq[:tr].idxmax()
    mo = n.groupby(n.index.to_period("M")).sum()
    return {"규칙": label, "하루 평균": n.mean(), "t": n.mean() / n.std() * np.sqrt(len(n)), "일별 σ": n.std(), "고정 슬롯 %": n.sum(), "고정 슬롯 낙폭 %p": ddp,
            "수익÷낙폭": n.sum() / abs(ddp), "복리 %": (eq.iloc[-1] - 1) * 100, "복리 최대 낙폭 %": dd.min() * 100, "낙폭 구간": f"{pk.date()}→{tr.date()}",
            "최악일": n.min(), "최악 달": mo.min(), "플러스인 달": f"{int((mo > 0).sum())}/{len(mo)}"}


pd.set_option("display.width", 320)
pd.set_option("display.max_columns", 40)
allrows = []
for name, path in [("v1 (라)", "wf_D20.parquet"), ("현행 목표", "wf_CUR.parquet")]:
    y = pd.read_parquet(os.path.join(OUT, path))
    y = y[y.I.notna()]
    y = y.assign(rk=y.groupby("Date").p.rank(ascending=False, method="first"))
    y = y[y.rk <= K][["Date", "Ticker", "I"]].merge(aux, on=["Date", "Ticker"], how="left")
    b = pd.DataFrame({"base": y.groupby("D").I.mean()})
    print(f"\n########## {name} — 매수일 {len(b)} ({b.index.min().date()} ~ {b.index.max().date()}) · 매수 {len(y):,}건")
    for lv in LEVELS:
        hit = y.lowret <= lv
        y[f"r{lv}"] = np.where(hit, lv, y.I)
        b[f"s{lv}"] = y.groupby("D")[f"r{lv}"].mean()
        h = y[hit]
        print(f"손절 {lv:.0f}%: 닿은 건 {len(h):,} ({len(h)/len(y)*100:.1f}%) · 하루 평균 {hit.groupby(y.D).sum().mean():.1f}종목 · 닿은 건을 종가까지 들었다면 평균 {h.I.mean():+.2f}%"
              f" (종가가 손절가 위로 돌아온 건 {(h.I > lv).mean()*100:.1f}% · 플러스로 끝난 건 {(h.I > 0).mean()*100:.1f}%) · 손절로 달라진 하루 평균 {(b[f's{lv}'] - b.base).mean():+.3f}%p")
        dif = b[f"s{lv}"] - b.base
        print(f"   손절이 도운 날 {int((dif > 0).sum())}일 (합 {dif[dif > 0].sum():+.1f}) · 해친 날 {int((dif < 0).sum())}일 (합 {dif[dif < 0].sum():+.1f}) · 같은 날 {int((dif == 0).sum())}일")
    for c in (0.23, 0.30):
        rows = [stats(b.base - c, "규칙 없음"), stats((b.base - c) * 0.5, "투입 절반")] + [stats(b[f"s{lv}"] - c, f"손절 {lv:.0f}% (정확히)") for lv in LEVELS]
        T = pd.DataFrame(rows)
        print(f"\n== {name} · 비용 {c}%")
        print(T.round(2).to_string(index=False))
        T.insert(0, "비용", c)
        T.insert(0, "모델", name)
        allrows.append(T)
    yr = pd.DataFrame({"규칙 없음": (b.base - 0.23).groupby(b.index.year).sum(), **{f"손절 {lv:.0f}%": (b[f"s{lv}"] - 0.23).groupby(b.index.year).sum() for lv in LEVELS}})
    print(f"\n== {name} · 해마다 고정 슬롯 % (비용 0.23)")
    print(yr.round(1).to_string())
    w = b.sort_values("base").head(10)
    print(f"\n{name} 최악 10일:")
    print(w.round(2).to_string())
pd.concat(allrows).to_csv(os.path.join(OUT, f"s13_stop_{abs(LV):.0f}.csv"), index=False)
