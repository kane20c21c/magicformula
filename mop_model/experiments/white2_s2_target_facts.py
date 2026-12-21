# -*- coding: utf-8 -*-
"""
white2_s2_target_facts.py — 화이트포트 재설계 2단계: 목표 후보별 사실 조사 (검증 전용 · 학습 없음 · 일봉만)

배경: 볼트 "2026-12-21 작업 지시서 — 화이트포트 목표 재설정·재설계" §5 단계 2 (케인 2026-12-22 "시작해줘").
      유화이트 연구의 모델·점수·규칙은 쓰지 않는다 (케인 2026-12-22 "유화이트 고려하지 말고 새로 시작").
      실행 틀 = 현행 화이트(신호일 t 저녁 → t+1 시가 매수 → t+1 종가 청산). 1분봉 없음.

정의:
  I        = 다음 거래일 종가 / 시가 − 1 (KRX 정규장, LLV panel). 다음 거래일 거래량 0·시가 0 이면 제외.
  후보군   = 신호일의 유니버스 구성원 (LLV ticker_groups.membership_mask — U7·v2·종목 상태, 그 시점 규칙).
  변동성   = 신호일 YZ_20 의 그날 후보군 안 5분위 (1 = 가장 낮음).
  σ_i      = 신호일까지 20일 장중 수익(종가/시가−1) 표준편차 (15일 이상).
  목표 후보 (지시서 §3-1):
    A   (가) I > 0
    CUR 현행  I > 그날 후보군 중앙값
    C   (다) I > 그날 후보군 평균
    D10 (라) I 가 그날 상위 10% · D20 상위 20%
    E   (마) I/σ_i > 그날 중앙값
    (나) 는 I 자체 — 표 T1·T4 의 분포·오라클로 본다.
  비용 = 왕복 0.30% (운영 화이트 가정, leakfree_walkforward ②) · 참고 0.23% (intraday_sim 기본).

산출: build/white2/s2_*.csv + 표준출력. 사용 (에어, mop_model/ 에서): python3 experiments/white2_s2_target_facts.py
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MOP = os.path.dirname(HERE)
STOLAB = os.path.dirname(os.path.dirname(MOP))
LLV = os.environ.get("LLV_PATH") or next(p for p in (os.path.join(STOLAB, "LongLiveVault"), os.path.join(STOLAB, "longlivevault"))
                                         if os.path.isdir(p))
sys.path.insert(0, LLV)
from stolab_data import ticker_groups as tg      # noqa: E402

OUT = os.path.join(MOP, "build", "white2")
START, END = "2023-03-02", "2026-12-17"          # 신호일. END 다음 날(12-18) 종가까지 KRX 확정
COST, COST2 = 0.30, 0.23
TARGETS = ["A", "CUR", "C", "D10", "D20", "E"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def load():
    cols = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume", "Amount", "MarketCap", "YZ_20"]
    px = pd.read_parquet(os.path.join(LLV, "data", "ohlcv", "panel.parquet"), columns=cols)
    px["Ticker"] = px.Ticker.astype(str); px["Date"] = pd.to_datetime(px.Date)
    px = px[px.Ticker.isin(tg.universe_eligible())].sort_values(["Ticker", "Date"]).reset_index(drop=True)
    px["member"] = tg.membership_mask(px).to_numpy()
    px["nx_member"] = px.groupby("Ticker").member.shift(-1)
    dates = np.sort(px.Date.unique()); nd = dict(zip(dates[:-1], dates[1:]))
    g = px.groupby("Ticker")
    ok_o = px.Open > 0
    px["id1"] = np.where(ok_o, px.Close / px.Open.where(ok_o) - 1.0, np.nan)
    px["sig_i"] = g.id1.transform(lambda s: s.rolling(20, min_periods=15).std())
    px["id20"] = g.id1.transform(lambda s: s.rolling(20, min_periods=15).mean())
    px["id_up20"] = g.id1.transform(lambda s: (s > 0).astype(float).where(s.notna()).rolling(20, min_periods=15).mean())
    for c in ("Date", "Open", "High", "Low", "Close", "Volume"):
        px["nx_" + c] = g[c].shift(-1)
    ok = (px.nx_Date == px.Date.map(nd)) & (px.nx_Open > 0) & (px.nx_Volume > 0)
    px["I"] = np.where(ok, px.nx_Close / px.nx_Open - 1.0, np.nan) * 100.0
    px["LO"] = np.where(ok, px.nx_Low / px.nx_Open - 1.0, np.nan) * 100.0
    px["HI"] = np.where(ok, px.nx_High / px.nx_Open - 1.0, np.nan) * 100.0
    d = px[px.member & px.I.notna() & px.YZ_20.notna() & (px.Date >= START) & (px.Date <= END)].copy()
    D = d.groupby("Date")
    d["mean_d"] = D.I.transform("mean"); d["med_d"] = D.I.transform("median")
    d["pct"] = D.I.rank(pct=True)
    d["z"] = d.I / (d.sig_i.where(d.sig_i > 0) * 100.0)
    d["zmed"] = d.groupby("Date").z.transform("median")
    d["vq"] = np.ceil(D.YZ_20.rank(pct=True) * 5).clip(1, 5).astype(int)
    d["A"] = (d.I > 0).astype(float)
    d["CUR"] = (d.I > d.med_d).astype(float)
    d["C"] = (d.I > d.mean_d).astype(float)
    d["D10"] = (d.pct > 0.9).astype(float)
    d["D20"] = (d.pct > 0.8).astype(float)
    d["E"] = np.where(d.z.isna(), np.nan, (d.z > d.zmed).astype(float))
    d["yq"] = d.Date.dt.year.astype(str) + "Q" + d.Date.dt.quarter.astype(str)
    return d.reset_index(drop=True)


def periods(d):
    dt = d.Date
    return {"전체 2023-03~": dt >= START, "2023": dt.dt.year == 2023, "2024": dt.dt.year == 2024, "2025": dt.dt.year == 2025,
            "2026상": (dt >= "2026-01-01") & (dt < "2026-07-01"), "2026하": dt >= "2026-07-01",
            "2026Q3": (dt >= "2026-07-01") & (dt < "2026-10-01"), "2026Q4": dt >= "2026-10-01",
            "화이트 v2 대조 2024-09-02~2026-12-15": (dt >= "2024-09-02") & (dt <= "2026-12-15"),
            "화이트 운영 2026-09-11~12-15": (dt >= "2026-09-11") & (dt <= "2026-12-15")}


def tstat(s):
    s = pd.Series(s).dropna()
    return float(s.mean() / s.std(ddof=1) * np.sqrt(len(s))) if len(s) > 2 and s.std(ddof=1) > 0 else np.nan


def t1_base(d):
    """분기별 기저율 — 날짜별 값을 낸 뒤 날짜 평균."""
    def day(x):
        top = x.I[x.pct > 0.9]; bot = x.I[x.pct <= 0.1]
        return pd.Series({"n": len(x), "mean": x.I.mean(), "med": x.I.median(), "pA": (x.I > 0).mean(), "p0": (x.I == 0).mean(),
                          "pC": (x.I > x.I.mean()).mean(), "thr90": x.I.quantile(0.9), "top10": top.mean(), "bot10": bot.mean(),
                          "xsd": x.I.std()})
    dd = d.groupby("Date").apply(day)
    dd["yq"] = dd.index.year.astype(str) + "Q" + dd.index.quarter.astype(str)
    rows = []
    for k, x in list(dd.groupby("yq")) + [("전체", dd)]:
        rows.append({"구간": k, "일수": len(x), "종목수": x.n.mean(), "EW평균I": x["mean"].mean(), "t": tstat(x["mean"]),
                     "EW평균>0인날": (x["mean"] > 0).mean() * 100, "중앙값I": x.med.mean(), "P(I>0)": x.pA.mean() * 100,
                     "P(I=0)": x.p0.mean() * 100, "P(I>평균)": x.pC.mean() * 100, "상위10%문턱": x.thr90.mean(),
                     "상위10%평균": x.top10.mean(), "하위10%평균": x.bot10.mean(), "횡단면σ": x.xsd.mean()})
    return pd.DataFrame(rows), dd


def t2_vol(d, P):
    rows = []
    for pn in ("전체 2023-03~", "2026하"):
        x = d[P[pn]]
        for q, y in x.groupby("vq"):
            r = {"구간": pn, "변동성분위": q, "행": len(y), "평균I": y.I.mean(), "σ(I)": y.I.std(), "평균I/σ": y.z.mean()}
            for t in TARGETS:
                r["P(" + t + ")"] = y[t].mean() * 100
            r["P(저가≤−3%)"] = (y.LO <= -3).mean() * 100
            rows.append(r)
    return pd.DataFrame(rows)


def breakeven(y, t, cost):
    pos, neg = y.I[y[t] == 1], y.I[y[t] == 0]
    ep, en = pos.mean(), neg.mean()
    return ep, en, (cost - en) / (ep - en) * 100 if ep > en else np.nan


def t3_cond(d, P):
    """양성/음성 조건부 장중 수익과 손익분기 적중률 (고른 10종목이 '평균적인' 양성·음성이라는 가정)."""
    rows = []
    for pn in ("전체 2023-03~", "2025", "2026상", "2026하"):
        x = d[P[pn]]
        for t in TARGETS:
            y = x[x[t].notna()]
            ep, en, be = breakeven(y, t, COST); _, _, be2 = breakeven(y, t, COST2)
            base = y[t].mean() * 100
            rows.append({"구간": pn, "목표": t, "기저율": base, "E[I|양성]": ep, "E[I|음성]": en, "손익분기 적중률(0.30)": be,
                         "필요 배율": be / base, "손익분기(0.23)": be2})
    return pd.DataFrame(rows)


def t3b_cond_vol(d, P):
    rows = []
    x = d[P["전체 2023-03~"]]
    for t in TARGETS:
        for q, y in x.groupby("vq"):
            y = y[y[t].notna()]
            ep, en, be = breakeven(y, t, COST)
            rows.append({"목표": t, "변동성분위": q, "기저율": y[t].mean() * 100, "E[I|양성]": ep, "E[I|음성]": en,
                         "손익분기 적중률(0.30)": be})
    return pd.DataFrame(rows)


def daily_pick(d, key, k=10, asc=False, tie=None):
    by = [key] + ([tie] if tie else [])
    s = d.dropna(subset=[key]).sort_values(["Date"] + by, ascending=[True] + [asc] * len(by))
    return s.groupby("Date").head(k)


def t45_oracle_base(d, P):
    ew = d.groupby("Date").I.mean()
    picks = {"유니버스 동일가중": None,
             "기준선: 저변동 10": daily_pick(d, "YZ_20", asc=True),
             "기준선: 20일 장중 양의 날 비율 상위 10": daily_pick(d, "id_up20", asc=False, tie="id20"),
             "참고: 고변동 10": daily_pick(d, "YZ_20", asc=False),
             "오라클: I 상위 10": daily_pick(d, "I", asc=False),
             "오라클: I/σ 상위 10": daily_pick(d, "z", asc=False)}
    ser = {k: (ew if v is None else v.groupby("Date").I.mean()) for k, v in picks.items()}
    rows = []
    for pn in ("전체 2023-03~", "2025", "2026상", "2026하", "2026Q4", "화이트 v2 대조 2024-09-02~2026-12-15", "화이트 운영 2026-09-11~12-15"):
        days = d.Date[P[pn]].unique()
        for k, s in ser.items():
            x = s.reindex(days).dropna(); ex = (s - ew).reindex(days).dropna()
            net = x - COST
            cum = (1 + net / 100).cumprod(); mdd = float((cum / cum.cummax() - 1).min() * 100)
            rows.append({"구간": pn, "바구니": k, "일수": len(x), "비용 전 %/일": x.mean(), "t": tstat(x), "비용 뒤 %/일": net.mean(),
                         "플러스인 날": (x > 0).mean() * 100, "초과(대 EW)": ex.mean(), "초과 t": tstat(ex), "비용 뒤 MDD": mdd,
                         "평균 변동성분위": np.nan if picks[k] is None else picks[k][picks[k].Date.isin(days)].vq.mean()})
    return pd.DataFrame(rows), ser


def t6_white(d):
    f = os.path.join(MOP, "build", "leakfree", "white_v2.parquet")
    if not os.path.exists(f):
        print("white_v2.parquet 없음 — T6 생략"); return None, None
    w = pd.read_parquet(f); w["Ticker"] = w.Ticker.astype(str); w["Date"] = pd.to_datetime(w.Date)
    m = w.merge(d, on=["Date", "Ticker"], how="left", suffixes=("_w", ""))
    chk = m[m.intra_T1.notna()]
    cov = chk.I.notna().mean() * 100
    both = chk[chk.I.notna()]
    diff = (both.intra_T1 * 100 - both.I).abs()
    check = {"white_v2 행": len(w), "목표 있는 행": len(chk), "이 스크립트 후보군과 겹침(%)": cov, "I 차이 최대(%p)": diff.max(),
             "I 차이 0.01%p 초과 행": int((diff > 0.01).sum()),
             "그중 다음 날 구성원 아님(재편입일 라벨)": int(((diff > 0.01) & (both.nx_member == False)).sum()),  # noqa: E712
             "그중 신호일이 점검일(금)": int(((diff > 0.01) & (both.Date.dt.dayofweek == 4)).sum()), "기간": f"{w.Date.min().date()}~{w.Date.max().date()}"}
    m = both.copy()
    seg = {"전체 2024-09~12-15": m.Date >= "2024-09-02", "연구 ~2026-09-10": m.Date <= "2026-09-10", "운영 2026-09-11~": m.Date >= "2026-09-11",
           "2026Q2": (m.Date >= "2026-04-01") & (m.Date < "2026-07-01"), "2026Q3": (m.Date >= "2026-07-01") & (m.Date < "2026-10-01"),
           "2026Q4": m.Date >= "2026-10-01"}
    rows = []
    for sn, mk in seg.items():
        x = m[mk]; top = x[x["rank"] <= 10]
        ic = x.groupby("Date").apply(lambda g: g.p.corr(g.I, method="spearman"))
        icz = x.groupby("Date").apply(lambda g: g.p.corr(g.z, method="spearman"))
        dayI = top.groupby("Date").I.mean(); ew = x.groupby("Date").I.mean()
        r = {"구간": sn, "일수": x.Date.nunique(), "IC(I)": ic.mean(), "IC(I/σ)": icz.mean(), "상위10 비용 전": dayI.mean(),
             "비용 뒤": dayI.mean() - COST, "초과(대 후보군)": (dayI - ew).mean(), "초과 t": tstat(dayI - ew),
             "상위10 평균I/σ": top.z.mean(), "후보군 평균I/σ": x.z.mean(), "상위10 중 변동성 1~2분위(%)": (top.vq <= 2).mean() * 100}
        for t in TARGETS:
            r[t + " 적중률"] = top[t].mean() * 100; r[t + " 기저율"] = x[t].mean() * 100
        rows.append(r)
    return pd.DataFrame(rows), check


def t7_stop(d, P):
    rows = []
    for pn in ("전체 2023-03~", "2026하"):
        x = d[P[pn]]
        for nm, y in [("후보군 전체", x)] + [(f"변동성 {q}분위", y) for q, y in x.groupby("vq")]:
            hit = y[y.LO <= -3]
            rows.append({"구간": pn, "대상": nm, "저가≤−3% 비율": len(hit) / len(y) * 100, "닿은 종목의 종가 수익(시가 대비)": hit.I.mean(),
                         "닿은 뒤 종가>−3% 비율": (hit.I > -3).mean() * 100, "−3%에서 팔면 − 들고 가면": (-3 - hit.I).mean(),
                         "손절 없을 때 평균I": y.I.mean(), "−3% 손절 가정 평균": np.where(y.LO <= -3, -3.0, y.I).mean()})
    return pd.DataFrame(rows)


def show(name, df, nd=3):
    print("\n" + "=" * 8, name); print(df.round(nd).to_string(index=False))
    df.to_csv(os.path.join(OUT, name.split(" ")[0] + ".csv"), index=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load(); P = periods(d)
    print(f"후보군-일 {len(d):,} · 신호일 {d.Date.nunique()} ({d.Date.min().date()}~{d.Date.max().date()}) · 하루 평균 {len(d)/d.Date.nunique():.0f}종목")
    print(f"I=0 행 {int((d.I == 0).sum()):,} · σ_i 없는 행 {int(d.sig_i.isna().sum()):,} · 단위 = % (I 는 다음 날 시가→종가)")
    a, dd = t1_base(d); show("s2_t1_base 분기별 기저율", a)
    show("s2_t2_vol 변동성 분위별 양성 비율", t2_vol(d, P))
    show("s2_t3_cond 목표별 조건부 수익·손익분기 적중률", t3_cond(d, P))
    show("s2_t3b_cond_vol 목표×변동성 분위 손익분기", t3b_cond_vol(d, P))
    b, ser = t45_oracle_base(d, P); show("s2_t45_baseline 기준선·오라클", b)
    w, chk = t6_white(d)
    if w is not None:
        print("\n[검산] white_v2 대조:", chk); show("s2_t6_white 화이트 v2 점수의 목표별 적중", w)
    show("s2_t7_stop −3% 손절 사실", t7_stop(d, P))
    dd.to_csv(os.path.join(OUT, "s2_daily.csv"))
    d[["Date", "Ticker", "I", "LO", "HI", "vq", "z", "nx_member"] + TARGETS].to_parquet(os.path.join(OUT, "s2_rows.parquet"), index=False)
    # 검산용: 12-21 발견 정리의 화이트 63일(신호 09-11~12-15 근처) 중앙값·상승 비율
    x = dd[(dd.index >= "2026-09-10") & (dd.index <= "2026-12-14")]
    print(f"\n[검산] 신호일 2026-09-10~12-14 {len(x)}일: 그날 중앙값 평균 {x.med.mean():+.3f}% · P(I>0) {x.pA.mean()*100:.1f}% · EW 평균 {x['mean'].mean():+.3f}%")


if __name__ == "__main__":
    main()
