# -*- coding: utf-8 -*-
"""
white2_s14_unified_filter.py — 통일장 필터를 v1 (라) · v3 P20 · 현행 목표에 얹으면 Martin 이 좋아지나 (학습 없음 · 케인 2026-12-29)

끝난 워크포워드 결과의 상위 10 (시가 매수 → 종가 매도). 필터 = 신호일(매수 전날) 통일장 판정이 '보유'인 날만 매수, 아니면 쉰다 (수익 0 · 비용 0).
  ⑦ (Helm · 운영 후보 — 유스윙포트 게이트와 같은 판정) · ⑤ · C2 · 브레드스. 판정 = MagicFormula output/market_layer/regime_history.parquet (v1.1).
  판정은 전날 19:10 잠정 / 당일 08:40 확정 — 09:04 시가 매수 전에 알 수 있다. 값은 정의 그대로 쓰고 고르지 않는다 (실행 전 커밋).
지표 = korean_mkt_study/xs_horizon/sim_metrics.metrics 와 같은 식: CAGR · MDD · Ulcer(낙폭% 제곱평균의 제곱근) · Martin(CAGR% ÷ Ulcer). 복리, 252일.
⚠ regime_history 는 지금 정의·지금 와이드버스로 다시 계산한 이력이다(그날 실제로 나온 판정 기록이 아님). 판정기 자체가 이 구간을 포함해 연구됐다.
⚠ 탐색이며 판정 아님.
사용: python3 experiments/white2_s14_unified_filter.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_s3_feature_facts as s3
OUT = s3.OUT
K = 10
MF = os.path.dirname(os.path.dirname(HERE))
H = pd.read_parquet(os.path.join(MF, "output", "market_layer", "regime_history.parquet"))[["p7", "p5", "c2", "breadth", "regime"]]
FILTERS = {"⑦ (Helm)": "p7", "⑤": "p5", "C2": "c2", "브레드스": "breadth"}


def top10(path, pool=None):
    y = pd.read_parquet(os.path.join(OUT, path))
    y = y[y.I.notna()]
    if pool is not None:
        y = y[y.vp > pool]
    y = y.assign(rk=y.groupby("Date").p.rank(ascending=False, method="first"))
    return y[y.rk <= K].groupby("Date").I.mean()


def metrics(n):
    """n = 비용 뒤 일별 수익 (%). sim_metrics.metrics 와 같은 식."""
    r = n / 100.0
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(r)) - 1
    dd = eq / eq.cummax() - 1
    ulcer = np.sqrt(((dd * 100) ** 2).mean())
    return {"하루 평균": n.mean(), "CAGR %": cagr * 100, "MDD %": dd.min() * 100, "Ulcer": ulcer, "Martin": cagr * 100 / ulcer if ulcer > 0 else np.nan,
            "Sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan, "고정 슬롯 %": n.sum()}


def tdiff(a, b):
    a, b = a.dropna(), b.dropna()
    if len(a) < 3 or len(b) < 3:
        return np.nan
    return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))


a = pd.read_csv(os.path.join(OUT, "s8_daily.csv"), parse_dates=[0], index_col=0)
days = list(a.index)
nxt = dict(zip(days[:-1], days[1:]))
models = {"v1 (라)": top10("wf_D20.parquet"), "v3 P20": top10("wf3_P20.parquet", 0.8), "현행 목표": top10("wf_CUR.parquet")}
pd.set_option("display.width", 300)
pd.set_option("display.max_columns", 40)
sig = pd.DatetimeIndex(models["v1 (라)"].index)
st = H.reindex(sig)
print(f"신호일 {len(sig)}일 ({sig.min().date()} ~ {sig.max().date()}) · 판정 결측: " + " · ".join(f"{k} {int(st[c].isna().sum())}일" for k, c in FILTERS.items()))
print("보유인 날: " + " · ".join(f"{k} {int((st[c] == True).sum())}일 / 쉬는 날 {int((st[c] == False).sum())}일" for k, c in FILTERS.items()))   # noqa: E712
print("2×2 국면 날 수:", st.regime.value_counts(dropna=False).to_dict())
allrows = []
for name, s in models.items():
    on = {k: (st[c] == True).to_numpy() for k, c in FILTERS.items()}                      # noqa: E712
    b = pd.Series(s.to_numpy(), index=[nxt[d] for d in s.index])
    print(f"\n########## {name}")
    for k, m in on.items():
        x, y = b[m], b[~m]
        h1, h2 = b.index < "2026-01-01", b.index >= "2026-01-01"
        print(f"  {k:9s} 보유인 날 {m.sum():3d}일 평균 {x.mean():+.3f} · 쉬는 날 {(~m).sum():3d}일 평균 {y.mean():+.3f} · 차이 {x.mean()-y.mean():+.3f} (t {tdiff(x, y):.2f})"
              f" | ~2025: 보유 {b[m & h1].mean():+.3f} / 쉼 {b[~m & h1].mean():+.3f} ({int((~m & h1).sum())}일) · 2026: 보유 {b[m & h2].mean():+.3f} / 쉼 {b[~m & h2].mean():+.3f} ({int((~m & h2).sum())}일)")
    for c in (0.23, 0.30):
        rows = [{"규칙": "필터 없음", "매수일": len(b), **metrics(b - c)}, {"규칙": "투입 절반", "매수일": len(b), **metrics((b - c) * 0.5)}]
        for k, m in on.items():
            rows.append({"규칙": k + " 보유일만", "매수일": int(m.sum()), **metrics((b - c).where(m, 0.0))})
        T = pd.DataFrame(rows)
        print(f"\n== {name} · 비용 {c}%")
        print(T.round(2).to_string(index=False))
        T.insert(0, "비용", c)
        T.insert(0, "모델", name)
        allrows.append(T)
    m7 = on["⑦ (Helm)"]
    yr = pd.DataFrame({"필터 없음": (b - 0.23).groupby(b.index.year).sum(), "⑦ 보유일만": (b - 0.23).where(m7, 0.0).groupby(b.index.year).sum(),
                       "⑦ 쉬는 날 수": pd.Series(~m7, index=b.index).groupby(b.index.year).sum()})
    print(f"\n== {name} · 해마다 고정 슬롯 % (비용 0.23)")
    print(yr.round(1).to_string())
pd.concat(allrows).to_csv(os.path.join(OUT, "s14_unified_filter.csv"), index=False)
