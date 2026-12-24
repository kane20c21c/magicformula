# -*- coding: utf-8 -*-
"""
white2_s4_prebuy_facts.py — 화이트포트 재설계: 매수 직전 정보 조사 (검증 전용 · 학습 없음)

배경: 일봉 장중 후보 조사(white2_s3)에서 새 정보는 2~3개뿐. 케인 2026-12-24 10:35 "시작" — 전날 애프터마켓·당일 프리장 정보가
      당일 시가→종가를 가르는지 학습 없이 먼저 본다. 이 정보를 쓰려면 신호 시각을 아침(08:50 무렵)으로 옮겨야 한다 (실행 틀 변경 — 따로 결정).

자료 (미니에서 읽어 온 사본 build/white2/ext/):
  nx_daily.parquet   LLV NXT 일봉 2025-03-04~2026-11-20 — NX_Close = 애프터마켓 종가(20:00) · NX_Open = 그날 NXT 첫 체결가
  pre_bars.csv       프리장 요약 2025-12-16~2026-12-15 — 08:00·08:10·08:20·08:30·08:40·08:49 시점 가격 · 누적 거래량 · 체결 분 수
대상: 매수일 D 의 I = 종가/시가 − 1 과 I/σ (σ = 전날까지 20일 장중 표준편차). 행은 신호일 t(= D 전 거래일) 기준, 후보군 = t 의 유니버스 구성원.

후보 (모두 D 09:00 전에 알 수 있는 값):
  a_aft      t 의 애프터 수익 = NX 종가(20:00) ÷ KRX 종가 − 1                      [NXT 일봉]
  n_pre0800  프리장 시가 갭 = D 의 NX 시가 ÷ t 의 KRX 종가 − 1                      [NXT 일봉 · ⚠ 프리장 체결이 없던 종목은 09:00 뒤 가격일 수 있다]
  q_ret30 · q_ret49   08:30 · 08:49 가격 ÷ t 의 KRX 종가 − 1                        [프리장 요약]
  q_ret49z   q_ret49 ÷ 20일 갭 표준편차
  q_drift    08:49 ÷ 08:10 − 1 (프리장 안에서의 변화)
  q_amt      프리장 누적 거래량 × 08:49 가격 ÷ 20일 평균 거래대금
  q_nbars    프리장 체결 분 수
참고(매수 전에는 모른다): x_gapD = D 의 KRX 시가 ÷ t 의 종가 − 1 — 프리장 정보가 갭을 얼마나 미리 알려 주는지 견주는 용도.

검증 = white2_s3 과 같은 3관문. ⚠ 통과 기준 (결과 보기 전 고정): 기존 9개와 상관 < 0.7 · 변동성 5분위와 가장 닮은 기존 지표 5분위에서 IC 부호 5줄 일치 ·
   자료 기간을 앞뒤 절반으로 갈라 부호 일치 · |IC(I/σ)| ≥ 0.010. 기간이 짧다 (421일 / 244일) — p 값으로 유의성을 주장하지 않는다.
사용 (에어, mop_model/ 에서): python3 experiments/white2_s4_prebuy_facts.py  →  build/white2/s4_*.csv
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import white2_s3_feature_facts as s3     # noqa: E402

OUT, EXT = s3.OUT, os.path.join(s3.OUT, "ext")
CTRL, G1_MAX, IC_MIN, K = s3.CTRL, s3.G1_MAX, s3.IC_MIN, s3.K
CANDS = {"a_aft": "전날 애프터 수익 (20:00 ÷ 종가)", "n_pre0800": "프리장 시가 갭 (NXT 첫 체결 ÷ 전일 종가)",
         "q_ret30": "08:30 가격 ÷ 전일 종가", "q_ret49": "08:49 가격 ÷ 전일 종가", "q_ret49z": "08:49 수익 ÷ 갭 표준편차",
         "q_drift": "08:49 ÷ 08:10 (프리장 안 변화)", "q_amt": "프리장 거래대금 ÷ 20일 평균 거래대금", "q_nbars": "프리장 체결 분 수",
         "x_gapD": "(참고·매수 전 모름) 당일 실제 갭"}
CAP = 0.35                                 # 전일 종가 대비 ±35% 밖은 권리 변동·오류로 보고 버린다


def build():
    d = s3.load()                                           # 행 = 신호일 t · I = 다음 날(D) 장중 · 기존 9개 포함
    px = pd.read_parquet(os.path.join(s3.LLV, "data", "ohlcv", "panel.parquet"), columns=["Date", "Ticker", "Open", "Close", "Amount"])
    px["Ticker"] = px.Ticker.astype(str); px["Date"] = pd.to_datetime(px.Date)
    px = px.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    dates = np.sort(px.Date.unique()); nd = dict(zip(dates[:-1], dates[1:]))
    g = px.groupby("Ticker")
    px["a20"] = g.Amount.transform(lambda s: s.where(s > 0).rolling(20, min_periods=10).mean())
    px["gap_"] = px.Open.where(px.Open > 0) / g.Close.shift(1) - 1.0
    px["sg20"] = px.groupby("Ticker").gap_.transform(lambda s: s.rolling(20, min_periods=15).std())
    px["nxO"] = g.Open.shift(-1); px["nxD"] = g.Date.shift(-1)
    d = d.merge(px[["Date", "Ticker", "Close", "a20", "sg20", "nxO", "nxD"]].rename(columns={"Close": "C_t"}), on=["Date", "Ticker"], how="left")
    d["D"] = d.Date.map(nd)
    d["x_gapD"] = np.where((d.nxD == d.D) & (d.nxO > 0), d.nxO / d.C_t - 1.0, np.nan)
    nx = pd.read_parquet(os.path.join(EXT, "nx_daily.parquet")); nx["Ticker"] = nx.Ticker.astype(str).str.zfill(6); nx["Date"] = pd.to_datetime(nx.Date)
    v = nx.NX_Volume > 0
    nt = nx.assign(a_aft=np.where(v & (nx.J_Close > 0) & (nx.NX_Close > 0), nx.NX_Close / nx.J_Close - 1.0, np.nan))[["Date", "Ticker", "a_aft"]]
    d = d.merge(nt, on=["Date", "Ticker"], how="left")
    nD = nx.assign(nxopen=nx.NX_Open.where(v & (nx.NX_Open > 0)))[["Date", "Ticker", "nxopen"]].rename(columns={"Date": "D"})
    d = d.merge(nD, on=["D", "Ticker"], how="left")
    d["n_pre0800"] = d.nxopen / d.C_t - 1.0
    pb = pd.read_csv(os.path.join(EXT, "pre_bars.csv"), dtype={"ticker": str, "date": str})
    pb["Ticker"] = pb.ticker.str.zfill(6); pb["D"] = pd.to_datetime(pb.date, format="%Y%m%d")
    d = d.merge(pb[["D", "Ticker", "nbars", "open0800", "p0810", "p0830", "p0849", "vol_cum"]], on=["D", "Ticker"], how="left")
    d["q_ret30"] = d.p0830 / d.C_t - 1.0; d["q_ret49"] = d.p0849 / d.C_t - 1.0
    d["q_ret49z"] = d.q_ret49 / d.sg20.where(d.sg20 > 0)
    d["q_drift"] = d.p0849 / d.p0810.where(d.p0810 > 0) - 1.0
    d["q_amt"] = d.vol_cum * d.p0849 / d.a20.where(d.a20 > 0)
    d["q_nbars"] = d.nbars.where(d.p0849.notna())
    for c in ("a_aft", "n_pre0800", "q_ret30", "q_ret49", "x_gapD"):
        d.loc[d[c].abs() > CAP, c] = np.nan
    d.loc[d.q_ret49.isna(), ["q_ret49z", "q_drift", "q_amt"]] = np.nan
    return d.replace([np.inf, -np.inf], np.nan)


def gates(d, c):
    x = d[d[c].notna()].copy()
    cnt = x.groupby("Date").Ticker.transform("size"); x = x[cnt >= 50]
    if x.Date.nunique() < 40:
        return None
    cols = [c] + CTRL + ["z", "I"]
    R = x.groupby("Date")[cols].rank(pct=True); R.columns = ["r_" + k for k in cols]
    x = pd.concat([x, R], axis=1)
    x["vq"] = np.ceil(x.groupby("Date").YZ_20.rank(pct=True) * 5).clip(1, 5)
    icz = x.groupby("Date").apply(lambda g: g["r_" + c].corr(g.r_z)); icI = x.groupby("Date").apply(lambda g: g["r_" + c].corr(g.r_I))
    cc = pd.Series({k: x.groupby("Date").apply(lambda g: g["r_" + c].corr(g["r_" + k])).mean() for k in CTRL})
    top = cc.abs().idxmax(); m = icz.mean(); sgn = np.sign(m)
    icv = x.groupby(["Date", "vq"]).apply(lambda g: g["r_" + c].corr(g.r_z)).groupby(level="vq").mean()
    x["_cq"] = np.ceil(x["r_" + top] * 5).clip(1, 5)
    icc = x.dropna(subset=["_cq"]).groupby(["Date", "_cq"]).apply(lambda g: g["r_" + c].corr(g.r_z)).groupby(level="_cq").mean()
    days = np.sort(x.Date.unique()); mid = days[len(days) // 2]
    h1, h2 = icz[icz.index < mid].mean(), icz[icz.index >= mid].mean()
    co = []
    for _, gdf in x.groupby("Date"):
        X = gdf[["r_" + k for k in CTRL] + ["r_" + c]].to_numpy(dtype=float) - 0.5
        y = gdf.r_z.to_numpy(dtype=float) - 0.5
        keep = ~np.isnan(y)
        co.append(np.linalg.lstsq(np.c_[np.ones(keep.sum()), np.nan_to_num(X[keep])], y[keep], rcond=None)[0][-1])
    hi = x.sort_values(["Date", c], ascending=[True, False]).groupby("Date").head(K).groupby("Date").I.mean()
    lo = x.sort_values(["Date", c], ascending=[True, True]).groupby("Date").head(K).groupby("Date").I.mean()
    ew = x.groupby("Date").I.mean()
    nv, nc = int((np.sign(icv) == sgn).sum()), int((np.sign(icc) == sgn).sum())
    g1, g2, g3, mag = abs(cc[top]) < G1_MAX, (nv == 5 and nc == 5), (np.sign(h1) == sgn and np.sign(h2) == sgn), abs(m) >= IC_MIN
    fail = [n for n, okk in (("1 상관", g1), ("2 이중정렬", g2), ("3 기간", g3), ("크기", mag)) if not okk]
    return {"후보": c, "설명": CANDS[c], "일수": int(x.Date.nunique()), "기간": f"{pd.Timestamp(days[0]).date()}~{pd.Timestamp(days[-1]).date()}",
            "하루 종목": len(x) / x.Date.nunique(), "가장 닮은 기존": top[2:], "그 상관": cc[top], "IC(I/σ)": m, "t": s3.tstat(icz), "IC(I)": icI.mean(),
            "변동성 5분위 부호": f"{nv}/5", "닮은 지표 5분위 부호": f"{nc}/5", "IC 앞 절반": h1, "IC 뒤 절반": h2, "통제 뒤 t": s3.tstat(co),
            "상위10 I": hi.mean(), "하위10 I": lo.mean(), "같은 날 동일가중 I": ew.mean(), "하위10 − 동일가중 t": s3.tstat(lo - ew),
            "상위10 − 동일가중 t": s3.tstat(hi - ew), "하위10 일별 σ": lo.std(),
            "판정": ("참고" if c.startswith("x_") else "통과" if not fail else "탈락: " + " · ".join(fail))}


def main():
    d = build()
    pd.set_option("display.width", 330); pd.set_option("display.max_columns", 40)
    T = pd.DataFrame([r for r in (gates(d, c) for c in CANDS) if r is not None])
    T.to_csv(os.path.join(OUT, "s4_candidates.csv"), index=False)
    print(T.drop(columns=["설명"]).round(3).to_string(index=False))
    # 점검 1: NXT 일봉 시가가 프리장 첫 체결가와 같은가 (겹치는 기간)
    o = d[d.nxopen.notna() & d.D.between("2025-12-16", "2026-11-20")]
    has = o.open0800.notna()
    print(f"\n[점검] NXT 일봉 시가 vs 프리장: 겹치는 종목-일 {len(o):,} · 프리장 체결 있음 {has.mean()*100:.1f}% · 그중 시가 = 프리장 첫 체결가 "
          f"{(np.isclose(o.nxopen[has], o.open0800[has])).mean()*100:.1f}% · 프리장 체결 없는데 NXT 시가 있음 {(~has).mean()*100:.1f}%")
    # 점검 2: 프리장 수익이 실제 갭을 얼마나 미리 알려 주나 · 날 단위 시장 방향
    q = d[d.q_ret49.notna() & d.x_gapD.notna()]
    print(f"[점검] 08:49 수익 vs 실제 갭: 그날 순위 상관 일 평균 {q.groupby('Date').apply(lambda g: g.q_ret49.corr(g.x_gapD, method='spearman')).mean():.3f}"
          f" · (실제 갭 − 08:49 수익) 평균 {((q.x_gapD - q.q_ret49)*100).mean():+.3f}% · 표준편차 {((q.x_gapD - q.q_ret49)*100).std():.3f}%")
    day = q.groupby("Date").agg(pm=("q_ret49", "mean"), I=("I", "mean"), gap=("x_gapD", "mean"))
    print(f"[점검] 날 단위 ({len(day)}일): 후보군 평균 08:49 수익 vs 평균 장중 I 상관 {day.pm.corr(day.I):+.3f} · 평균 실제 갭 vs 평균 장중 I 상관 {day.gap.corr(day.I):+.3f}")
    d[["Date", "D", "Ticker", "I", "z", "vq_" if "vq_" in d else "YZ_20"] + [c for c in CANDS]].to_parquet(os.path.join(OUT, "s4_rows.parquet"), index=False)


if __name__ == "__main__":
    main()
