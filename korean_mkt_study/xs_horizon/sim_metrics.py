# -*- coding: utf-8 -*-
"""xs_horizon/sim_metrics.py — 2단계 예측을 계좌처럼 굴려 일별 곡선과 평가 지표를 낸다 (개발 검증 구간만).

    cd korean_mkt_study && python3 xs_horizon/sim_metrics.py

운용 (PLAN 의 A 방식, 버퍼 없음 — 버퍼는 3단계):
- 자금을 h 몫으로 나눈다. 매일 한 몫이 그날(t) 점수 상위 20 을 t+1 시가에 동일가중으로 사서 t+1+h 시가에 판다.
- 같은 몫이 바로 다시 사는 종목은 팔지 않는다(상계). 비용 = 바뀐 비율 × 왕복 비용, 그 몫의 첫날에.
- 몫 안에서는 사서 들고 있기(가중 표류). 포트 일수익 = Σ 몫 일수익 / h (몫 간 매일 재균형 근사).
- 가격: 시가→시가 수익. 정지·상폐 = 마지막 실제 거래 가격으로 멈춤. 고르는 범위 = 그날 라벨이 있는 U300 (2단계와 같음).
- 기준(벤치) = 전날 U300 거래 가능 종목 동일가중, 매일 재균형, 비용 없음.
- 기준 2 = 코스피200 (시가→시가, kospi200_daily). U300 동일가중은 이 구간 연 −7% 로 약해서 그것만 보면 과대평가된다.
- 처음 h 거래일(채우는 기간)은 지표에서 뺀다. 무위험 수익률 0.

지표 (일별 수익 r): CAGR · 연변동성 · Sharpe · Sortino(목표 0, 하방편차) · MDD · Calmar(CAGR/|MDD|) ·
Ulcer(낙폭% 제곱평균의 제곱근) · Martin(CAGR%/Ulcer) · Omega(0) · 일 승률 · 최악 달 · 연 교체율.
'초과' 는 일별 (포트 − 벤치) 를 하나의 수익 열로 보고 같은 지표를 낸다.
산출: out/report/*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import kms_data as K  # noqa: E402

OUT = HERE / "out"
REP = OUT / "report"
TOP = 20
COSTS = {"0.23%": 0.0023, "0.43%": 0.0043}
MODELS = ["B_reversal", "B_momentum", "B_lowvol", "Ridge_T1", "Ridge_T2", "Ridge_T3", "LGB_T1", "LGB_T2", "LGB_T3"]


def price_matrix():
    px = K.load("prices", columns=["open", "close", "volume"]).reset_index()
    px = px.drop_duplicates(["date", "ticker"], keep="last").set_index(["date", "ticker"])
    O = px["open"].unstack("ticker")
    C = px["close"].unstack("ticker")
    V = px["volume"].unstack("ticker")
    halt = V.isna() | (V <= 0)
    Cff = C.where(~halt).ffill()
    P = O.where(~halt & (O > 0)).fillna(Cff)            # 그날 시가, 없으면 마지막 실제 거래 종가
    oo = (P.shift(-1) / P - 1).fillna(0.0)               # d 시가 → d+1 시가
    return oo


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    n = len(r)
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (252 / n) - 1
    vol = r.std() * np.sqrt(252)
    down = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(252)
    dd = eq / eq.cummax() - 1
    mdd = dd.min()
    ulcer = np.sqrt(((dd * 100) ** 2).mean())
    mon = (1 + r).groupby(r.index.to_period("M")).prod() - 1
    return {"CAGR": cagr, "변동성": vol, "Sharpe": r.mean() / r.std() * np.sqrt(252),
            "Sortino": r.mean() * 252 / down if down > 0 else np.nan, "MDD": mdd,
            "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan, "Ulcer": ulcer,
            "Martin": cagr * 100 / ulcer if ulcer > 0 else np.nan,
            "Omega": r[r > 0].sum() / -r[r < 0].sum(), "일승률": (r > 0).mean(), "최악달": mon.min()}


def simulate(Pr: pd.DataFrame, oo: pd.DataFrame, h: int, model: str):
    days = oo.index
    pos = {d: i for i, d in enumerate(days)}
    col = {t: j for j, t in enumerate(oo.columns)}
    A = oo.to_numpy()
    sig = sorted(Pr["date"].unique())
    rk = Pr.groupby("date")[model].rank(ascending=False, method="first")
    picks = Pr[rk <= TOP].groupby("date")["ticker"].apply(list)
    gross = pd.Series(0.0, index=days)
    cost = {k: pd.Series(0.0, index=days) for k in COSTS}
    prev_by_slot: dict = {}
    fr = []
    for i, t in enumerate(sig):
        S = picks.get(t, [])
        if not S:
            continue
        e = pos[t] + 1
        if e + h > len(days):
            continue
        idx = [col[s] for s in S]
        seg = A[e:e + h][:, idx]
        val = np.cumprod(1 + seg, axis=0).mean(axis=1)
        rc = np.diff(np.concatenate([[1.0], val])) / np.concatenate([[1.0], val[:-1]])
        gross.iloc[e:e + h] += rc / h
        slot = i % h
        old = prev_by_slot.get(slot)
        f = 1.0 if old is None else len(set(S) - set(old)) / TOP
        prev_by_slot[slot] = S
        fr.append(f)
        for k, c in COSTS.items():
            cost[k].iloc[e] += f * c / h
    first = pos[sig[0]] + 1 + h
    last = pos[sig[-1]] + h
    rng = days[first:last + 1]
    return gross.loc[rng], {k: v.loc[rng] for k, v in cost.items()}, float(np.mean(fr))


def bench(P: pd.DataFrame, oo: pd.DataFrame) -> pd.Series:
    days = oo.index
    mem = P.groupby("date")["ticker"].apply(list)
    b = {}
    for i in range(len(days) - 1):
        t = days[i]
        if t in mem.index:
            b[days[i + 1]] = oo.loc[days[i + 1], mem[t]].mean()
    return pd.Series(b)


def main():
    REP.mkdir(parents=True, exist_ok=True)
    oo = price_matrix()
    P = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker"])
    P = P[P["date"] <= "2023-12-31"]
    B = bench(P, oo)
    k2 = K.load("kospi200_daily").reset_index()
    k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(oo.index)
    K200 = (ko.shift(-1) / ko - 1)
    rows, yrows, curves = [], [], []
    for h in (5, 10):
        Pr = pd.read_parquet(OUT / f"wf_preds_{h}.parquet")
        Pr = Pr[Pr[f"R{h}"].notna()]
        for m in MODELS:
            g, c, f = simulate(Pr, oo, h, m)
            b = B.reindex(g.index).fillna(0)
            series = {"비용전": g, **{f"순{k}": g - v for k, v in c.items()}}
            kb = K200.reindex(g.index).fillna(0)
            for lab, s in series.items():
                for kind, r in (("절대", s), ("초과", s - b), ("K200대비", s - kb)):
                    d = metrics(r)
                    d.update({"길이": h, "모델": m, "비용": lab, "구분": kind, "연교체율": f * 252 / h})
                    rows.append(d)
            s = series["순0.23%"]
            for y, ry in s.groupby(s.index.year):
                by = b.reindex(ry.index)
                yrows.append({"길이": h, "모델": m, "연도": y, "순수익": (1 + ry).prod() - 1,
                              "벤치": (1 + by).prod() - 1, "초과누적": (1 + ry - by).prod() - 1,
                              "K200": (1 + K200.reindex(ry.index).fillna(0)).prod() - 1,
                              "MDD": metrics(ry)["MDD"], "Sharpe": metrics(ry)["Sharpe"]})
            curves.append(pd.DataFrame({"date": s.index, "길이": h, "모델": m,
                                        "누적_순0.23%": (1 + s).cumprod().values - 1,
                                        "누적초과_순0.23%": (1 + s - b).cumprod().values - 1,
                                        "낙폭": ((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).values}))
        bb = B.reindex(g.index).fillna(0)
        d = metrics(bb)
        d.update({"길이": h, "모델": "벤치 U300 동일가중", "비용": "없음", "구분": "절대", "연교체율": np.nan})
        rows.append(d)
        kk = K200.reindex(g.index).fillna(0)
        d = metrics(kk)
        d.update({"길이": h, "모델": "코스피200", "비용": "없음", "구분": "절대", "연교체율": np.nan})
        rows.append(d)
        curves.append(pd.DataFrame({"date": kk.index, "길이": h, "모델": "코스피200", "누적_순0.23%": (1 + kk).cumprod().values - 1,
                                    "누적초과_순0.23%": np.nan, "낙폭": ((1 + kk).cumprod() / (1 + kk).cumprod().cummax() - 1).values}))
        curves.append(pd.DataFrame({"date": bb.index, "길이": h, "모델": "벤치", "누적_순0.23%": (1 + bb).cumprod().values - 1,
                                    "누적초과_순0.23%": 0.0, "낙폭": ((1 + bb).cumprod() / (1 + bb).cumprod().cummax() - 1).values}))
    M = pd.DataFrame(rows)
    M.to_csv(REP / "metrics.csv", index=False)
    pd.DataFrame(yrows).to_csv(REP / "yearly.csv", index=False)
    pd.concat(curves).to_csv(REP / "curves.csv", index=False)
    show = M[(M["비용"].isin(["순0.23%", "없음"])) & M["모델"].isin(["B_lowvol", "Ridge_T3", "LGB_T2", "LGB_T3", "벤치 U300 동일가중", "코스피200"])]
    pd.set_option("display.width", 250)
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
