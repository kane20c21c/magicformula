# -*- coding: utf-8 -*-
"""
white2_s3_feature_facts.py — 화이트포트 재설계: 장중 전용 피처 후보 조사 (검증 전용 · 학습 없음 · 일봉만)

배경: 사전 등록 v1(목표 비교)은 불통과 (볼트 2026-12-24). 피처 148개 중 장중 전용은 5개뿐 (케인 12-24 09:58).
      케인 12-24 10:13 "진행해줘" — 일봉으로 만들 수 있는 장중 후보를 학습 없이 먼저 거른다.
      매수 직전 정보(애프터·프리장)는 이 조사 범위 밖 (실행 틀 변경 — 따로 결정).

검증 = StoLab 지표 검증 3관문 (2026-09-03 확립). 대상 = 다음 날 I/σ (목표 (마)) · 참고로 I.
  관문 1  기존 지표와 상관 — 그날 순위 상관(일 평균)의 최대 절대값이 0.7 이상이면 '이미 재고 있는 것'.
          기존 = 장중 5개(id1·id20·id_up20·gd20·gshare20) + YZ_20 + ret1·ret5·ret20.
  관문 2  이중정렬 — (a) 변동성 5분위 안에서 (b) 가장 상관 높은 기존 지표 5분위 안에서 후보의 IC 부호가 5줄 모두 같다.
  관문 3  기간 분할 — 2023~24 와 2025~26 에서 IC 부호가 같다 (세부 5블록은 함께 보고).
⚠ 통과 기준 (결과 보기 전 고정): 관문 1·2·3 모두 + |IC(I/σ)| 일 평균 ≥ 0.010.
   p 값으로 유의성을 주장하지 않는다 (t 는 날짜 표본 기준 참고 값).

모든 후보는 신호일 t 의 시가·고가·저가·종가까지만 쓴다 (롤링·shift 만). 산출: build/white2/s3_*.csv
사용 (에어, mop_model/ 에서): python3 experiments/white2_s3_feature_facts.py
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MOP = os.path.dirname(HERE); STOLAB = os.path.dirname(os.path.dirname(MOP))
LLV = os.environ.get("LLV_PATH") or next(p for p in (os.path.join(STOLAB, "LongLiveVault"), os.path.join(STOLAB, "longlivevault"))
                                         if os.path.isdir(p))
sys.path.insert(0, LLV)
from stolab_data import ticker_groups as tg      # noqa: E402

OUT = os.path.join(MOP, "build", "white2")
START, END = "2023-03-02", "2026-12-18"
G1_MAX, IC_MIN, K = 0.7, 0.010, 10
CTRL = ["c_id1", "c_id20", "c_idup20", "c_gd20", "c_gshare20", "c_yz20", "c_ret1", "c_ret5", "c_ret20"]
BLOCKS = [("2023", "2023-01-01", "2023-12-31"), ("2024", "2024-01-01", "2024-12-31"), ("2025", "2025-01-01", "2025-12-31"),
          ("2026상", "2026-01-01", "2026-06-30"), ("2026하", "2026-07-01", "2026-12-31")]
HALVES = [("2023~24", "2023-01-01", "2024-12-31"), ("2025~26", "2025-01-01", "2026-12-31")]

# 후보: 이름 → (묶음, 설명)
CANDS = {
    "v_sig20": ("장중 변동성", "20일 장중 수익 표준편차"),
    "v_sig5_20": ("장중 변동성", "5일 ÷ 20일 장중 표준편차"),
    "v_rng20": ("장중 변동성", "20일 평균 고저 범위"),
    "v_rng1_20": ("장중 변동성", "당일 고저 범위 ÷ 20일 평균"),
    "p_clv1": ("마감 위치·꼬리", "당일 종가의 고저 범위 안 위치"),
    "p_clv5": ("마감 위치·꼬리", "5일 평균 마감 위치"),
    "p_clv20": ("마감 위치·꼬리", "20일 평균 마감 위치"),
    "p_upw1": ("마감 위치·꼬리", "당일 윗꼬리 ÷ 고저 범위"),
    "p_upw5": ("마감 위치·꼬리", "5일 평균 윗꼬리 비중"),
    "p_loww1": ("마감 위치·꼬리", "당일 아랫꼬리 ÷ 고저 범위"),
    "p_loww5": ("마감 위치·꼬리", "5일 평균 아랫꼬리 비중"),
    "r_hi20": ("장중 도달 폭", "20일 평균 시가→고가"),
    "r_lo20": ("장중 도달 폭", "20일 평균 시가→저가"),
    "r_asym20": ("장중 도달 폭", "20일 평균 (시가→고가 + 시가→저가)"),
    "r_hi1": ("장중 도달 폭", "당일 시가→고가"),
    "r_lo1": ("장중 도달 폭", "당일 시가→저가"),
    "g_gap1": ("갭과 장중", "당일 갭"),
    "g_gap1z": ("갭과 장중", "당일 갭 ÷ 20일 갭 표준편차"),
    "g_fade20": ("갭과 장중", "20일 중 갭과 장중 방향이 반대인 날 비율"),
    "g_corr60": ("갭과 장중", "60일 갭·장중 상관"),
    "g_updn60": ("갭과 장중", "60일 갭상승일 장중 평균 − 갭하락일 장중 평균"),
    "m_id1z": ("장중 수익 이어짐", "당일 장중 수익 ÷ σ"),
    "m_id5": ("장중 수익 이어짐", "5일 평균 장중 수익"),
    "m_id5z": ("장중 수익 이어짐", "5일 장중 수익 합 ÷ (σ·√5)"),
    "m_id60": ("장중 수익 이어짐", "60일 평균 장중 수익"),
    "m_idup5": ("장중 수익 이어짐", "5일 장중 양의 날 비율"),
    "m_idup60": ("장중 수익 이어짐", "60일 장중 양의 날 비율"),
    "m_idmon20": ("장중 수익 이어짐", "20일 평균 장중 − 20일 평균 갭"),
    "m_streak": ("장중 수익 이어짐", "장중 수익 같은 부호 연속 일수 (부호 포함)"),
    "s_rel1": ("시장·섹터 장중", "당일 장중 − 대분류 섹터 평균"),
    "s_sec1": ("시장·섹터 장중", "대분류 섹터의 당일 장중 평균"),
    "s_sec5": ("시장·섹터 장중", "대분류 섹터의 5일 장중 평균"),
    "s_sec20": ("시장·섹터 장중", "대분류 섹터의 20일 장중 평균"),
    "s_beta60": ("시장·섹터 장중", "60일 장중 베타 (대 후보군 평균 장중)"),
    "s_idio1": ("시장·섹터 장중", "당일 장중 − 베타 × 후보군 평균 장중"),
}


def roll(g, col, n, minp, how):
    return g[col].transform(lambda s: getattr(s.rolling(n, min_periods=minp), how)())


def load():
    cols = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume", "Amount", "MarketCap", "YZ_20"]
    px = pd.read_parquet(os.path.join(LLV, "data", "ohlcv", "panel.parquet"), columns=cols)
    px["Ticker"] = px.Ticker.astype(str); px["Date"] = pd.to_datetime(px.Date)
    px = px[px.Ticker.isin(tg.universe_eligible())].sort_values(["Ticker", "Date"]).reset_index(drop=True)
    px["member"] = tg.membership_mask(px).to_numpy()
    ok = (px.Open > 0) & (px.High > 0) & (px.Low > 0) & (px.Volume > 0)
    O, H, L, C = [px[c].where(ok) for c in ("Open", "High", "Low", "Close")]
    g = px.groupby("Ticker"); pc = g.Close.shift(1)
    px["id1"] = C / O - 1.0; px["gap"] = O / pc - 1.0
    px["rng"] = H / L - 1.0; px["hi"] = H / O - 1.0; px["lo"] = L / O - 1.0
    hl = (H - L).where((H - L) > 0)
    px["clv"] = (C - L) / hl
    px["upw"] = (H - np.maximum(O, C)) / hl; px["loww"] = (np.minimum(O, C) - L) / hl
    px["up"] = (px.id1 > 0).astype(float).where(px.id1.notna())
    px["fade"] = ((px.gap * px.id1) < 0).astype(float).where(px.gap.notna() & px.id1.notna())
    g = px.groupby("Ticker")
    sig20 = roll(g, "id1", 20, 15, "std"); px["sig20"] = sig20
    # 기존(대조)
    px["c_id1"] = px.id1; px["c_id20"] = roll(g, "id1", 20, 15, "mean"); px["c_idup20"] = roll(g, "up", 20, 15, "mean")
    px["c_gd20"] = roll(g, "gap", 20, 15, "mean")
    vg, vi = roll(g, "gap", 20, 15, "var"), roll(g, "id1", 20, 15, "var")
    px["c_gshare20"] = vg / (vg + vi); px["c_yz20"] = px.YZ_20
    for n in (1, 5, 20):
        px[f"c_ret{n}"] = g.Close.transform(lambda s, n=n: s.pct_change(n))
    # 장중 변동성
    px["v_sig20"] = sig20; px["v_sig5_20"] = roll(g, "id1", 5, 4, "std") / sig20.where(sig20 > 0)
    r20 = roll(g, "rng", 20, 15, "mean"); px["v_rng20"] = r20; px["v_rng1_20"] = px.rng / r20.where(r20 > 0)
    # 마감 위치·꼬리
    px["p_clv1"] = px.clv; px["p_clv5"] = roll(g, "clv", 5, 4, "mean"); px["p_clv20"] = roll(g, "clv", 20, 15, "mean")
    px["p_upw1"] = px.upw; px["p_upw5"] = roll(g, "upw", 5, 4, "mean")
    px["p_loww1"] = px.loww; px["p_loww5"] = roll(g, "loww", 5, 4, "mean")
    # 장중 도달 폭
    px["r_hi20"] = roll(g, "hi", 20, 15, "mean"); px["r_lo20"] = roll(g, "lo", 20, 15, "mean")
    px["r_asym20"] = px.r_hi20 + px.r_lo20; px["r_hi1"] = px.hi; px["r_lo1"] = px.lo
    # 갭과 장중
    sg = roll(g, "gap", 20, 15, "std")
    px["g_gap1"] = px.gap; px["g_gap1z"] = px.gap / sg.where(sg > 0); px["g_fade20"] = roll(g, "fade", 20, 15, "mean")
    both = px.gap.notna() & px.id1.notna()
    px["_x"] = px.gap.where(both); px["_y"] = px.id1.where(both); px["_xy"] = px._x * px._y
    px["_xx"] = px._x ** 2; px["_yy"] = px._y ** 2
    g = px.groupby("Ticker")
    mx, my, mxy, mxx, myy = [roll(g, c, 60, 40, "mean") for c in ("_x", "_y", "_xy", "_xx", "_yy")]
    den = np.sqrt((mxx - mx ** 2).clip(lower=0) * (myy - my ** 2).clip(lower=0))
    px["g_corr60"] = (mxy - mx * my) / den.where(den > 0)
    px["_yu"] = px._y.where(px._x > 0); px["_yd"] = px._y.where(px._x < 0)
    g = px.groupby("Ticker")
    px["g_updn60"] = roll(g, "_yu", 60, 10, "mean") - roll(g, "_yd", 60, 10, "mean")
    # 장중 수익 이어짐
    px["m_id1z"] = px.id1 / sig20.where(sig20 > 0); px["m_id5"] = roll(g, "id1", 5, 4, "mean")
    px["m_id5z"] = roll(g, "id1", 5, 4, "sum") / (sig20.where(sig20 > 0) * np.sqrt(5))
    px["m_id60"] = roll(g, "id1", 60, 40, "mean"); px["m_idup5"] = roll(g, "up", 5, 4, "mean"); px["m_idup60"] = roll(g, "up", 60, 40, "mean")
    px["m_idmon20"] = px.c_id20 - px.c_gd20
    s = np.sign(px.id1.fillna(0)); chg = (s != s.groupby(px.Ticker).shift()).astype(int)
    grp = chg.groupby(px.Ticker).cumsum()
    px["m_streak"] = (s * (px.groupby([px.Ticker, grp]).cumcount() + 1)).where(px.id1.notna())
    # 시장·섹터 장중 (그날 구성원 평균)
    px["sec"] = px.Ticker.map({t: tg.sector_of(t, "major") for t in px.Ticker.unique()})
    mem = px[px.member]
    mk = mem.groupby("Date").id1.mean(); px["mk"] = px.Date.map(mk)
    sec1 = mem.groupby(["Date", "sec"]).id1.mean().rename("s_sec1").reset_index()
    px = px.merge(sec1, on=["Date", "sec"], how="left").sort_values(["Ticker", "Date"]).reset_index(drop=True)
    px["s_rel1"] = px.id1 - px.s_sec1
    sp = sec1.pivot(index="Date", columns="sec", values="s_sec1").sort_index()
    for n, minp in ((5, 4), (20, 15)):
        r = sp.rolling(n, min_periods=minp).mean().stack().rename(f"s_sec{n}").reset_index()
        px = px.merge(r, on=["Date", "sec"], how="left")
    px = px.sort_values(["Ticker", "Date"]).reset_index(drop=True)
    b2 = px.id1.notna() & px.mk.notna()
    px["_a"] = px.id1.where(b2); px["_m"] = px.mk.where(b2); px["_am"] = px._a * px._m; px["_mm"] = px._m ** 2
    g = px.groupby("Ticker")
    ma, mm, mam, mmm = [roll(g, c, 60, 40, "mean") for c in ("_a", "_m", "_am", "_mm")]
    var = (mmm - mm ** 2)
    px["s_beta60"] = (mam - ma * mm) / var.where(var > 0); px["s_idio1"] = px.id1 - px.s_beta60 * px.mk
    # 라벨 (다음 거래일 시가→종가)
    dates = np.sort(px.Date.unique()); nd = dict(zip(dates[:-1], dates[1:]))
    g = px.groupby("Ticker")
    nxd, nxo, nxc, nxv = g.Date.shift(-1), g.Open.shift(-1), g.Close.shift(-1), g.Volume.shift(-1)
    okn = (nxd == px.Date.map(nd)) & (nxo > 0) & (nxv > 0)
    px["I"] = np.where(okn, nxc / nxo - 1.0, np.nan) * 100.0
    px["z"] = px.I / (px.sig20.where(px.sig20 > 0) * 100.0)
    d = px[px.member & px.I.notna() & px.YZ_20.notna() & (px.Date >= START) & (px.Date <= END)].copy()
    return d.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)


def tstat(s):
    s = pd.Series(s).dropna()
    return float(s.mean() / s.std(ddof=1) * np.sqrt(len(s))) if len(s) > 2 and s.std(ddof=1) > 0 else np.nan


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load(); cands = list(CANDS); allc = cands + CTRL
    print(f"후보군-일 {len(d):,} · 신호일 {d.Date.nunique()} ({d.Date.min().date()}~{d.Date.max().date()}) · 후보 {len(cands)}개 · 기존 {len(CTRL)}개")
    D = d.groupby("Date")
    R = D[allc + ["z", "I"]].rank(pct=True); R.columns = ["r_" + c for c in R.columns]
    d = pd.concat([d, R], axis=1)
    rc = ["r_" + c for c in allc]
    d["vq"] = np.ceil(D.YZ_20.rank(pct=True) * 5).clip(1, 5).astype(int)
    # 일별 IC
    icz = d.groupby("Date").apply(lambda g: g[rc].corrwith(g.r_z)); icI = d.groupby("Date").apply(lambda g: g[rc].corrwith(g.r_I))
    icz.columns = allc; icI.columns = allc
    # 관문 1: 그날 순위 상관 행렬의 일 평균
    cm = None; nday = 0
    for _, gdf in d.groupby("Date"):
        c = gdf[rc].corr().to_numpy()
        cm = np.nan_to_num(c) if cm is None else cm + np.nan_to_num(c); nday += 1
    cm = pd.DataFrame(cm / nday, index=allc, columns=allc)
    # 변동성 분위 안 IC
    icv = d.groupby(["Date", "vq"]).apply(lambda g: g[rc].corrwith(g.r_z)); icv.columns = allc
    icv_q = icv.groupby(level="vq").mean()
    rows = []
    for c in cands:
        cc = cm.loc[c, CTRL]; top = cc.abs().idxmax(); mc = float(cc[top])
        # 관문 2b: 가장 상관 높은 기존 지표 5분위 안 IC
        cq = np.ceil(d["r_" + top] * 5).clip(1, 5)
        icc = d.assign(_cq=cq).dropna(subset=["_cq"]).groupby(["Date", "_cq"]).apply(lambda g: g["r_" + c].corr(g.r_z))
        icc_q = icc.groupby(level="_cq").mean()
        m = icz[c].mean(); sgn = np.sign(m)
        nv = int((np.sign(icv_q[c]) == sgn).sum()); nc = int((np.sign(icc_q) == sgn).sum())
        hv = {n: icz[c][(icz.index >= a) & (icz.index <= b)].mean() for n, a, b in HALVES}
        bl = {n: icz[c][(icz.index >= a) & (icz.index <= b)].mean() for n, a, b in BLOCKS}
        nb = int(sum(np.sign(v) == sgn for v in bl.values()))
        # 다른 것들을 통제한 뒤의 몫: 날마다 순위 회귀 (기존 9 + 후보) → 후보 계수
        co = []
        for _, gdf in d.groupby("Date"):
            X = gdf[["r_" + k for k in CTRL] + ["r_" + c]].to_numpy(dtype=float) - 0.5
            y = gdf.r_z.to_numpy(dtype=float) - 0.5
            keep = ~np.isnan(y) & ~np.isnan(X[:, -1])
            if keep.sum() < 50:
                continue
            X = np.nan_to_num(X[keep]); y = y[keep]
            co.append(np.linalg.lstsq(np.c_[np.ones(len(y)), X], y, rcond=None)[0][-1])
        hi = d.dropna(subset=[c]).sort_values(["Date", c], ascending=[True, False]).groupby("Date").head(K).groupby("Date").I.mean()
        lo = d.dropna(subset=[c]).sort_values(["Date", c], ascending=[True, True]).groupby("Date").head(K).groupby("Date").I.mean()
        g1 = abs(mc) < G1_MAX; g2 = (nv == 5 and nc == 5); g3 = all(np.sign(v) == sgn for v in hv.values()); mag = abs(m) >= IC_MIN
        fail = [n for n, okk in (("1 상관", g1), ("2 이중정렬", g2), ("3 기간", g3), ("크기", mag)) if not okk]
        rows.append({"묶음": CANDS[c][0], "후보": c, "설명": CANDS[c][1], "결측%": d[c].isna().mean() * 100,
                     "가장 닮은 기존": top[2:], "그 상관": mc, "IC(I/σ)": m, "t": tstat(icz[c]), "IC(I)": icI[c].mean(),
                     "변동성 5분위 부호": f"{nv}/5", "닮은 지표 5분위 부호": f"{nc}/5",
                     **{"IC " + n: v for n, v in hv.items()}, "5블록 부호": f"{nb}/5", **{"IC " + n: v for n, v in bl.items()},
                     "통제 뒤 계수": float(np.mean(co)), "통제 뒤 t": tstat(co),
                     "상위10 I": hi.mean(), "하위10 I": lo.mean(), "판정": "통과" if not fail else "탈락: " + " · ".join(fail)})
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    T.to_csv(os.path.join(OUT, "s3_candidates.csv"), index=False)
    cm.to_csv(os.path.join(OUT, "s3_corr.csv")); icv_q.T.to_csv(os.path.join(OUT, "s3_ic_by_vol.csv"))
    show = ["묶음", "후보", "가장 닮은 기존", "그 상관", "IC(I/σ)", "t", "IC(I)", "변동성 5분위 부호", "닮은 지표 5분위 부호",
            "IC 2023~24", "IC 2025~26", "5블록 부호", "통제 뒤 t", "상위10 I", "하위10 I", "판정"]
    print("\n======== 후보 표"); print(T[show].round(3).to_string(index=False))
    print("\n======== 기존 지표 (참고)")
    ref = pd.DataFrame([{"기존": c[2:], "IC(I/σ)": icz[c].mean(), "t": tstat(icz[c]), "IC(I)": icI[c].mean(),
                         **{"IC " + n: icz[c][(icz.index >= a) & (icz.index <= b)].mean() for n, a, b in HALVES}} for c in CTRL])
    print(ref.round(3).to_string(index=False)); ref.to_csv(os.path.join(OUT, "s3_controls.csv"), index=False)
    ok = T[T["판정"] == "통과"]
    print(f"\n통과 {len(ok)}개: {list(ok['후보'])}")
    if len(ok) > 1:
        print("\n통과 후보끼리 상관:"); print(cm.loc[ok["후보"], ok["후보"]].round(2).to_string())


if __name__ == "__main__":
    main()
