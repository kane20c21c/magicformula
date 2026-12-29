# -*- coding: utf-8 -*-
"""
white2_s12_mdd_stop_shock.py — v1 (라) 의 낙폭을 줄이는 두 규칙: 종목별 −3% 손절 · 쇼크일 쉬기 (학습 없음 · 케인 2026-12-29 "2,3만 확인해 보자")

끝난 워크포워드 결과(wf_D20 · wf_CUR)의 상위 10 에 규칙을 얹어 다시 집계한다. 규칙 값은 **운영 화이트가 쓰는 값 그대로** — 결과를 보고 바꾸지 않는다.
  규칙 2 손절: 시가 매수 뒤 그날 저가가 시가 −3% 에 닿으면 그 종목을 판다 (닿았는지는 일봉 저가로 안다).
       체결가 두 가지 — 이상(정확히 −3.00%) · 현실(−3.71% = 운영 화이트 손절 체결 평균). 10분 감시 사이에 닿았다 되돌아온 경우는 일봉으로 알 수 없다(손절로 센다).
  규칙 3 쇼크일 쉬기: 그날 매수하지 않는다 (수익 0 · 비용 0).
       3a 옛 09:01 규칙(일봉으로 전 구간): TIGER200 시가 갭 ≤ −2% 이고 유니버스 중 시가 갭 ≤ −3% 인 종목 ≥ 25%.
       3b 지금 08:30 규칙(프리장 자료가 있는 2025-12-16 ~ 2026-12-15 만): 전일 시총 상위 50 가중 08:30 갭 ≤ −2% 이고 −3% 이하 종목 ≥ 15% (SP app/shockday 와 같은 식, |갭| > 30% 제외).
비용 0.23% (가상 화이트 원장) · 0.30% 함께. 기준 = 아무 규칙 없는 (라) · 투입을 절반으로 줄인 (라).
⚠ 새 판정이 아니다 (탐색). 같은 558일을 여러 번 본 뒤라 좋게 나와도 채택 근거는 앞으로의 그림자다.
사용: python3 experiments/white2_s12_mdd_stop_shock.py
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import white2_walkforward as w1
OUT = w1.OUT
K, STOP, FILL_REAL = 10, -3.0, -3.71
COSTS = (0.23, 0.30)
OLD_BM, OLD_N3 = -2.0, 25.0                      # 옛 09:01 규칙
NEW_BM, NEW_RATIO, NEW_STOCK, NEW_TOP, NEW_OUT = -2.0, 15.0, -3.0, 50, 30.0   # 08:30 규칙 (SP app/shockday/config.py)

px = w1.raw_px()
p = px[["Date", "Ticker", "Open", "Low", "Close", "Volume", "MarketCap"]].sort_values(["Ticker", "Date"]).reset_index(drop=True)
dates = np.sort(p.Date.unique())
nd = dict(zip(dates[:-1], dates[1:]))
g = p.groupby("Ticker")
nxd, nxo, nxl = g.Date.shift(-1), g.Open.shift(-1), g.Low.shift(-1)
ok = (nxd == p.Date.map(nd)) & (nxo > 0) & (nxl > 0)
p["lowret"] = np.where(ok, nxl / nxo - 1.0, np.nan) * 100.0          # 다음 날 저가 ÷ 시가 − 1
p["gap"] = np.where(ok & (p.Close > 0), nxo / p.Close - 1.0, np.nan) * 100.0
p["D"] = p.Date.map(nd)
aux = p[["Date", "Ticker", "D", "lowret", "gap", "Close", "MarketCap"]]

U = pd.read_parquet(os.path.join(OUT, "wf3_U.parquet"))[["Date", "Ticker", "I", "bm_gap_T1"]].merge(aux, on=["Date", "Ticker"], how="left")
# 3a 옛 규칙
v = U[U.gap.notna()]
day = pd.DataFrame({"bm": v.groupby("D").bm_gap_T1.first(), "n3": v.groupby("D").gap.apply(lambda s: (s <= -3.0).mean() * 100), "n": v.groupby("D").size()})
day["s3a"] = (day.bm <= OLD_BM) & (day.n3 >= OLD_N3)
# 3b 08:30 규칙
pb = pd.read_csv(os.path.join(OUT, "ext", "pre_bars.csv"), dtype={"ticker": str, "date": str})
pb["D"] = pd.to_datetime(pb.date)
pb["Ticker"] = pb.ticker.str.zfill(6)
m = U.merge(pb[["D", "Ticker", "p0830"]], on=["D", "Ticker"], how="inner")
m = m[(m.p0830 > 0) & (m.Close > 0)].copy()
m["g830"] = (m.p0830 / m.Close - 1.0) * 100.0
m = m[m.g830.abs() <= NEW_OUT]


def new_rule(x):
    top = x[x.MarketCap > 0].nlargest(NEW_TOP, "MarketCap")
    if len(top) < NEW_TOP:
        return pd.Series({"bm830": np.nan, "r830": np.nan, "n830": len(x)})
    w = top.MarketCap / top.MarketCap.sum()
    return pd.Series({"bm830": float((top.g830 * w).sum()), "r830": float((x.g830 <= NEW_STOCK).mean() * 100), "n830": len(x)})


d830 = m.groupby("D").apply(new_rule)
d830["s3b"] = (d830.bm830 <= NEW_BM) & (d830.r830 >= NEW_RATIO)
day = day.join(d830, how="left")


def picks(path):
    y = pd.read_parquet(os.path.join(OUT, path))
    y = y[y.I.notna()]
    y = y.assign(rk=y.groupby("Date").p.rank(ascending=False, method="first"))
    y = y[y.rk <= K][["Date", "Ticker", "I"]].merge(aux[["Date", "Ticker", "D", "lowret"]], on=["Date", "Ticker"], how="left")
    y["hit"] = y.lowret <= STOP
    y["r_ideal"] = np.where(y.hit, STOP, y.I)
    y["r_real"] = np.where(y.hit, FILL_REAL, y.I)
    return y


def stats(n, label):
    """n = 비용 뒤 일별 수익(%) — 쉰 날은 0."""
    cum = n.cumsum()
    ddp = (cum - cum.cummax()).min()                      # 고정 슬롯 낙폭 (자본 대비 %p)
    eq = (1 + n / 100.0).cumprod()
    mdd = (eq / eq.cummax() - 1).min() * 100
    mo = n.groupby(n.index.to_period("M")).sum()
    t = n.mean() / n.std() * np.sqrt(len(n))
    return {"규칙": label, "하루 평균": n.mean(), "t": t, "일별 σ": n.std(), "고정 슬롯 %": n.sum(), "고정 슬롯 낙폭 %p": ddp, "수익÷낙폭": n.sum() / abs(ddp) if ddp < 0 else np.nan,
            "복리 %": (eq.iloc[-1] - 1) * 100, "복리 최대 낙폭 %": mdd, "최악일": n.min(), "최악 달": mo.min(), "플러스인 달": f"{int((mo > 0).sum())}/{len(mo)}"}


pd.set_option("display.width", 320)
pd.set_option("display.max_columns", 40)
print(f"쇼크일: 옛 09:01 규칙 {int(day.s3a.sum())}일 / {len(day)}일 · 08:30 규칙 {int(day.s3b.fillna(False).sum())}일 / 자료 있는 {int(day.bm830.notna().sum())}일 ({day.index[day.bm830.notna()].min().date()} ~ {day.index[day.bm830.notna()].max().date()})")
res = {}
for name, path in [("v1 (라)", "wf_D20.parquet"), ("현행 목표", "wf_CUR.parquet")]:
    y = picks(path)
    b = pd.DataFrame({"base": y.groupby("D").I.mean(), "ideal": y.groupby("D").r_ideal.mean(), "real": y.groupby("D").r_real.mean()})
    b = b.join(day[["s3a", "s3b", "bm", "n3", "bm830", "r830"]], how="left")
    res[name] = b
    hit = y[y.hit]
    print(f"\n########## {name} — 매수일 {len(b)} ({b.index.min().date()} ~ {b.index.max().date()})")
    print(f"손절: 상위 10 매수 {len(y):,}건 중 −3% 닿은 건 {len(hit):,} ({len(hit)/len(y)*100:.1f}%) · 닿은 건을 종가까지 들었다면 평균 {hit.I.mean():+.2f}% (종가가 −3% 위로 돌아온 건 {(hit.I > STOP).mean()*100:.1f}% · −3.71% 위 {(hit.I > FILL_REAL).mean()*100:.1f}%)"
          f" · 안 닿은 건 평균 {y[~y.hit].I.mean():+.2f}% · 하루 평균 손절 {y.groupby('D').hit.sum().mean():.1f}종목")
    s3a = b.s3a.fillna(False)
    print(f"옛 규칙 쇼크일 {int(s3a.sum())}일: 그날 (기본) 평균 {b.base[s3a].mean():+.2f}% · 합 {b.base[s3a].sum():+.1f} · 플러스인 날 {int((b.base[s3a] > 0).sum())}일")
    print(b[s3a][["base", "ideal", "real", "bm", "n3"]].round(2).to_string())
    for c in COSTS:
        rows = [stats(b.base - c, "기본 (규칙 없음)"), stats((b.base - c) * 0.5, "투입 절반"),
                stats(b.ideal - c, "손절 −3% (이상 체결)"), stats(b.real - c, "손절 −3% (체결 −3.71%)"),
                stats((b.base - c).where(~s3a, 0.0), "쇼크일 쉬기 (옛 규칙)"),
                stats((b.real - c).where(~s3a, 0.0), "손절(−3.71%) + 쇼크일 쉬기")]
        T = pd.DataFrame(rows)
        print(f"\n== {name} · 비용 {c}% · 558일")
        print(T.round(2).to_string(index=False))
        T.insert(0, "비용", c); T.insert(0, "모델", name)
        res[name + f"_{c}"] = T
    w = b[b.bm830.notna()]
    s3b, s3a2 = w.s3b.fillna(False), w.s3a.fillna(False)
    print(f"\n== {name} · 08:30 규칙을 잴 수 있는 구간 {len(w)}일 ({w.index.min().date()} ~ {w.index.max().date()}) · 비용 0.23")
    print(f"08:30 쇼크일 {int(s3b.sum())}일 · 옛 규칙 {int(s3a2.sum())}일 · 둘 다 {int((s3b & s3a2).sum())}일")
    print(w[s3b | s3a2][["base", "real", "bm", "n3", "bm830", "r830", "s3a", "s3b"]].round(2).to_string())
    rows = [stats(w.base - 0.23, "기본"), stats(w.real - 0.23, "손절 −3% (체결 −3.71%)"), stats((w.base - 0.23).where(~s3a2, 0.0), "쇼크일 쉬기 (옛 규칙)"),
            stats((w.base - 0.23).where(~s3b, 0.0), "쇼크일 쉬기 (08:30 규칙)"), stats((w.real - 0.23).where(~s3b, 0.0), "손절(−3.71%) + 08:30 쇼크일 쉬기")]
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    worst = b.sort_values("base").head(10)
    print(f"\n{name} 최악 10일과 규칙:")
    print(worst[["base", "ideal", "real", "bm", "n3", "s3a", "bm830", "r830", "s3b"]].round(2).to_string())
pd.concat([v for k, v in res.items() if "_" in k]).to_csv(os.path.join(OUT, "s12_rules.csv"), index=False)
day.to_csv(os.path.join(OUT, "s12_shockdays.csv"))
