# -*- coding: utf-8 -*-
"""xs_horizon/build_panel.py — U300 유니버스 × 거래일 패널 (라벨 5·10일 · 타깃 3종 · 길이별 피쳐).

설계 정본 = PLAN.md (케인·클로이 2026-12-05). 원천 = 연구 정본 data_2015 (kms_data) + data_idx/krx_sector_members.
한 방향 원칙: LLV 를 읽지 않는다.

    cd korean_mkt_study && python3 xs_horizon/build_panel.py

산출 (git 밖):  xs_horizon/out/panel.parquet   date·ticker × 피쳐(같은 날 U300 안 백분위) · 원수익 R5/R10 · 타깃 T{1,2,3}_{5,10}
                xs_horizon/out/features.json   길이별 피쳐 목록과 묶음(가지치기 단위)
                xs_horizon/out/regime.parquet  날짜별 나눠 보기 태그 (모델 입력 아님)
                xs_horizon/out/checks.md       1단계 점검표

정의 메모
- U300: 매월 마지막 거래일 20일 평균 거래대금(종가×거래량, KRX J) 상위 300 → 다음 달 적용.
        제외 = 우선주·스팩·코스닥 관리(meta, 그 달 또는 가장 최근 달) · 데이터 상 거래 60일 미만.
- 라벨: t 장 마감 피쳐 → t+1 시가 진입 → t+1+h 시가 청산. t+1 정지(시가 없음)면 라벨 없음.
        청산일 정지·상폐면 그때까지 마지막 종가 (미래 구간의 정지를 보고 표본을 빼지 않는다).
- 월 자료(meta·foreign·fundamentals·dart) = 월말 라벨 → 다음 달 거래일부터 (최대 3개월 앞 값까지 이어 씀).
- 시장 대비: 같은 시장 U300 동일가중 평균 대비 (외부 지수 대신 — LLV 에서도 같은 정의로 재현 가능).
- 업종: 연도 Y = Y−1 연말 스냅샷, 종목마다 '구성 종목 수가 가장 적은 업종' (포괄 '제조'·코스닥 소속부 제외),
        이름으로 묶는다 (코스피·코스닥 같은 이름 = 같은 업종). 그날 U300 안 같은 업종 5종목 미만이면 업종값 없음.
        2024 이전 스냅샷엔 코스닥 'IT 서비스'·'통신' 업종이 없어 그 종목들이 소속부에만 있다 → '코스닥 미분류(구분류)'
        한 묶음 (나중 스냅샷을 당겨 쓰면 미래 정보라서).
- 거래 가능 (그날 행 제외): 정지일 · 최근 20거래일 안에 |일간 수익| > 30.5% (가격제한 밖 = 정리매매·미수정 사건).
- 가격 = '마지막으로 실제 거래된 종가' (정지일 종가 칸에 찍힌 값은 쓰지 않는다 — 2026-06 기가레인 정지 중 ×10 사례).
- T3k (3단계, 문서에선 T3'): R − β_K200 × R_K200(h, 시가→시가), β_K200 = 60일 코스피200 일수익 베타.
  mcap = 일별 시총 원값 (U300 시총가중 기준용).
- 펀더멘털: EPS·ROE 에 음수가 없다(적자 = 0 으로 기록) → 적자와 미산출을 못 가른다. per0 = 'PER 미산출' 표시, ep 는 그때 0.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
sys.path.insert(0, str(KMS))
import kms_data as K  # noqa: E402

OUT = HERE / "out"
UNIV = "u300"
N_UNIV = 300
MIN_AGE = 60
HORIZONS = (5, 10)
MIN_SECTOR_N = 5
MONTHLY_FFILL = 3
SECTOR_SKIP_CODES = {"1027", "2024", "2181", "2182", "2183", "2184", "2189"}

F5 = {  # 5일 모델 (Track B)
    "price": ["r1", "r2", "r3", "r5", "r10", "r20", "xmkt5", "ma5", "ma20", "valspk1", "valspk3", "vol10", "gap", "intra", "clv"],
    "flow": ["f1", "f3", "f5", "i1", "i3", "i5", "p3", "p5", "fdays5", "idays5", "div5"],
    "fund": ["fr_chg1m", "bp", "roe", "logmcap"],
    "sector": ["sec_r5", "rel_sec5", "f5_rel_sec"],
}
F10 = {  # 10일 모델 (Track A)
    "price": ["r5", "r10", "r20", "r60", "xmkt10", "ma20", "ma60", "hi252", "vol20", "turn5", "turn20", "gap", "intra"],
    "flow": ["f5", "f10", "f20", "i5", "i10", "i20", "p10", "fdays10", "idays10", "div10"],
    "fund": ["fr_chg1m", "fr_chg3m", "exh", "bp", "ep", "per0", "roe", "div", "opp", "ag", "logmcap", "age"],
    "sector": ["sec_r20", "rel_sec10", "f10_rel_sec"],
}
NO_RANK = {"per0"}   # 0/1 그대로


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def monthly_to_daily(df: pd.DataFrame, col: str, dates: pd.DatetimeIndex, tickers, lag_months: int = 1,
                     transform=None) -> pd.DataFrame:
    """월말 라벨 값 → 일별 wide. 거래일 t 에는 (t 의 달 − lag_months) 라벨 값. 빠진 달은 최대 MONTHLY_FFILL 개월 이어 씀."""
    d = df[["date", "ticker", col]].copy()
    d["ym"] = pd.to_datetime(d["date"]).dt.to_period("M")
    w = d.pivot_table(index="ym", columns="ticker", values=col, aggfunc="last")
    allm = pd.period_range(w.index.min(), dates[-1].to_period("M"), freq="M")
    w = w.reindex(allm).ffill(limit=MONTHLY_FFILL)
    if transform is not None:
        w = transform(w)
    key = dates.to_period("M") - lag_months
    out = w.reindex(key)
    out.index = dates
    return out.reindex(columns=tickers)


# ── 5단계 ④ 시점 그대로 와이드버스·유니버스 (케인 2026-12-06 "원칙대로 재구성") ───────────────
WB_MCAP, WB_VAL = 1e12, 50e8          # 와이드버스 연 1회: 전년 말 시총 ≥ 1조 & 전년 일평균 거래대금 ≥ 50억 (2026-11 편입 규칙)
U7_AMT, U7_OUT = 50e8, 2              # 유니버스 U7: 20일 평균 거래대금 ≥ 50억, 점검일 2회 연속 미달 편출 (LLV ticker_groups)


def expiry_checks(dates):
    """매월 옵션 만기(둘째 목요일)가 든 주의 마지막 거래일 (LLV ticker_groups.check_dates 와 같은 규칙)."""
    import datetime as _dt
    out = []
    for per in pd.period_range(dates.min(), dates.max(), freq="M"):
        first = _dt.date(per.year, per.month, 1)
        thu = first + _dt.timedelta(days=(3 - first.weekday()) % 7 + 7)
        mon, fri = pd.Timestamp(thu - _dt.timedelta(days=3)), pd.Timestamp(thu + _dt.timedelta(days=1))
        wk = dates[(dates >= mon) & (dates <= fri)]
        if len(wk):
            out.append(wk[-1])
    return out


def pit_universe(dates, tickers, VAL, val20, listed, meta):
    """일별 멤버 행렬 (와이드버스 누적 ∩ U7 상태 ∩ 우선주·스팩·관리 아님) + 점검표 정보.
    와이드버스: Y 년 첫 거래일부터 = (Y−1 년 12월 말 시총 ≥ 1조 & Y−1 년 일평균 거래대금 ≥ 50억) 을 누적 (편출 없음, 상장 구간만).
      2015 년은 앞 자료가 없어 2015-01 월말 시총 · 1월 일평균으로 대신한다 (학습 구간에만 쓰임).
    U7: 점검일마다 20일 평균(15일↑) ≥ 50억이면 미달 횟수 0, 아니면 +1, 값 없으면 그대로. 미달 2회 미만 = 멤버.
      점검 다음 거래일부터 적용, 첫 점검 전은 멤버 (LLV membership_mask 와 같음)."""
    years = sorted(set(dates.year))
    W, wb_rows = set(), {}
    mm = meta.copy(); mm["date"] = pd.to_datetime(mm["date"])
    for y in years:
        if y == years[0]:
            g = mm[(mm["date"].dt.year == y) & (mm["date"].dt.month == 1)].set_index("ticker")
            v = VAL.loc[str(y) + "-01"].mean()
        else:
            g = mm[(mm["date"].dt.year == y - 1) & (mm["date"].dt.month == 12)].set_index("ticker")
            v = VAL.loc[str(y - 1)].mean()
        cap = g["mktcap"].reindex(tickers)
        new = set(tickers[((cap >= WB_MCAP) & (v.reindex(tickers) >= WB_VAL)).to_numpy()])
        wb_rows[y] = (len(new - W), len(W | new))
        W |= new
        wb_rows[y] = wb_rows[y] + (frozenset(W),)
    checks = expiry_checks(dates)
    below = pd.Series(0, index=tickers); state = pd.Series(True, index=tickers)
    S = {}
    for c in checks:
        x = val20.loc[c]
        below = below.where(x.isna(), np.where(x >= U7_AMT, 0, below + 1))
        state = below < U7_OUT
        S[c] = state.copy()
    S = pd.DataFrame(S).T.reindex(columns=tickers)
    k = np.searchsorted(S.index.values, dates.values, side="left") - 1
    U = np.ones((len(dates), len(tickers)), dtype=bool)
    U[k >= 0] = S.to_numpy(dtype=bool)[k[k >= 0]]
    WBm = np.zeros_like(U)
    for y, (_, _, ws) in wb_rows.items():
        cols = tickers.isin(list(ws)); WBm[np.ix_(dates.year == y, cols)] = True
    mm["ym"] = mm["date"].dt.to_period("M")
    badm = mm.assign(bad=mm["is_pref"].astype(bool) | mm["is_spac"].astype(bool) | mm["is_managed"].astype(bool)) \
        .pivot_table(index="ym", columns="ticker", values="bad", aggfunc="last")
    badm = badm.reindex(pd.period_range(badm.index.min(), dates[-1].to_period("M"), freq="M")).ffill()
    bad = badm.reindex(dates.to_period("M") - 1).reindex(columns=tickers).fillna(False).astype(bool).to_numpy()
    M = pd.DataFrame(WBm & U & ~bad, index=dates, columns=tickers) & listed
    M_all = pd.DataFrame(U & ~bad, index=dates, columns=tickers) & listed     # uni_wide 학습 모집단: 와이드버스 조건만 뺀 U7 통과 종목
    return M, {y: (a, b) for y, (a, b, _) in wb_rows.items()}, S, checks, M_all


def build(end: str | None = None):
    OUT.mkdir(parents=True, exist_ok=True)
    checks: list[str] = ["# xs_horizon 1단계 점검표", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", ""]

    # ── 가격 ─────────────────────────────────────────────────────────────
    log("가격 로드")
    px = K.load("prices").reset_index()
    if end:
        px = px[px["date"] <= pd.Timestamp(end)]
    px = px.drop_duplicates(["date", "ticker"], keep="last").set_index(["date", "ticker"]).sort_index()
    W = {c: px[c].unstack("ticker").astype("float64") for c in ["open", "high", "low", "close", "volume"]}
    O, H, L, C, V = (W[c] for c in ["open", "high", "low", "close", "volume"])
    dates, tickers = C.index, C.columns
    halt = V.isna() | (V <= 0)
    O_ok = O.where(~halt & (O > 0))
    listed = C.notna()
    C_raw = C
    Cff = C.where(~halt).ffill()                 # 마지막 실제 거래 종가 (상폐 뒤까지 이어짐 — 라벨용)
    C = Cff.where(listed)                        # 피쳐용: 상장 구간만
    odd = ((C_raw - C).abs() / C > 0.01) & halt & listed
    VAL = (C * V).where(listed)
    ret1 = C / C.shift(1) - 1
    tradable = ~halt & (ret1.abs().rolling(20, min_periods=1).max() <= 0.305)
    age = C.notna().cumsum().where(C.notna())
    val20 = VAL.rolling(20, min_periods=15).mean()
    checks += [f"- 가격: {dates[0].date()} ~ {dates[-1].date()} · {len(dates):,}거래일 · {len(tickers):,}종목", ""]

    # ── 메타 (월말) ───────────────────────────────────────────────────────
    meta = K.load("meta").reset_index()
    meta["ym"] = pd.to_datetime(meta["date"]).dt.to_period("M")
    meta_last = meta["ym"].max()

    # ── U300 ─────────────────────────────────────────────────────────────
    log("U300 유니버스")
    ym_t = dates.to_period("M")
    last_td = pd.Series(dates, index=dates).groupby(ym_t).max()
    meta_by_m = {m: g.set_index("ticker") for m, g in meta.groupby("ym")}
    meta_months = sorted(meta_by_m)
    members: dict = {}
    for m, d in last_td.items():
        if m + 1 > ym_t[-1]:
            continue
        mm = max([x for x in meta_months if x <= m], default=None)
        if mm is None:
            continue
        g = meta_by_m[mm]
        bad = set(g.index[g["is_pref"].astype(bool) | g["is_spac"].astype(bool) | g["is_managed"].astype(bool)])
        v = val20.loc[d]
        ok = v.notna() & (age.loc[d] >= MIN_AGE) & ~v.index.isin(bad)
        if UNIV == "m3f30":   # 5단계 ③ (케인 2026-12-06): 월말 시총 ≥ 3조원(명목 고정) & 외국인 지분율 ≥ 30%
            big = set(g.index[(g["mktcap"] >= 3e12) & (g["foreign"] >= 0.30)])
            members[m + 1] = set(v[ok & v.index.isin(big)].index)
        else:
            members[m + 1] = set(v[ok].nlargest(N_UNIV).index)
    M = pd.DataFrame(False, index=dates, columns=tickers)
    for m, s in members.items():
        rows = ym_t == m
        if rows.any() and s:
            M.loc[rows, list(s)] = True
    M_pit = None
    if UNIV in ("uni_pit", "uni_wide", "uni_a"):
        M, wb_info, U7S, ckd, M_all = pit_universe(dates, tickers, VAL, val20, listed, meta)
        M_pit = M & tradable
        if UNIV in ("uni_wide", "uni_a"):   # 5단계 ⑤ B (케인 2026-12-06): 넓게 배우고(거래대금 허들 통과 전 종목) 유니버스에서 고른다
            M = M_all
        members = {m: set(M.columns[M.loc[ym_t == m].iloc[0].to_numpy()]) for m in sorted(set(ym_t)) if (ym_t == m).any()}
        checks += ["## 시점 그대로 와이드버스 (연 1회 누적)", "| 연도 | 새로 편입 | 누적 |", "|---|---:|---:|"] + \
                  [f"| {y} | {a} | {b} |" for y, (a, b) in wb_info.items()] + [""]
        ckd_df = pd.DataFrame({"date": ckd}); ckd_df.to_csv(OUT / "u7_checks.csv", index=False)
        U7S.to_parquet(OUT / "u7_status.parquet")
    M_univ = M.copy()
    M = M & tradable
    sizes = M.sum(axis=1)
    sizes = sizes[sizes > 0]
    ms = sorted(m for m in members if (ym_t == m).any() and members[m])
    turn = [len(members[b] - members[a]) for a, b in zip(ms[:-1], ms[1:])]
    dropped = int((M_univ & ~M).values.sum())
    checks += ["## U300", f"- 적용 월 {ms[0]} ~ {ms[-1]} ({len(ms)}개월) · 거래 가능 하루 평균 {sizes.mean():.0f}종목 (최소 {sizes.min()})",
               f"- 월 교체(새로 들어온 종목) 중앙 {np.median(turn):.0f} · 최대 {max(turn)}",
               f"- 거래 가능 필터로 뺀 행 {dropped:,} (정지일·최근 20일 가격제한 밖)",
               f"- 메타 마지막 달 {meta_last} — 그 뒤 달은 이 달 제외표시를 씀", ""]

    # 패널 행 = U300 (날짜, 종목). 피쳐 행렬은 만들자마자 이 행들만 뽑아 넣는다 (메모리 절약).
    ri, ci = np.nonzero(M.values)
    P = pd.DataFrame({"date": dates[ri], "ticker": tickers[ci]})
    P["in_uni"] = M_pit.values[ri, ci] if M_pit is not None else True

    def take(w):
        return w.reindex(index=dates, columns=tickers).values[ri, ci]

    class _Put(dict):
        def __setitem__(self, k, w):
            P[k] = take(w)

    # ── 시총(일별) = 월말 시총 × 종가 / 그 월말 종가 ─────────────────────────
    log("시총·수급")
    mk = monthly_to_daily(meta, "mktcap", dates, tickers)
    c_me = C.loc[last_td.values]
    c_me.index = last_td.index
    allm = pd.period_range(c_me.index.min(), ym_t[-1], freq="M")
    c_me = c_me.reindex(allm).ffill(limit=MONTHLY_FFILL).reindex(ym_t - 1)
    c_me.index = dates
    mcap = (mk * C / c_me).where(lambda x: x > 0)

    # ── 수급 ──────────────────────────────────────────────────────────────
    fl = K.load("investor_flow").reset_index()
    flow_end = pd.Timestamp(fl["date"].max())
    after = dates > flow_end
    FL = {}
    for k, col in (("f", "외국인"), ("i", "기관"), ("p", "개인")):
        w = fl.pivot_table(index="date", columns="ticker", values=col, aggfunc="last").reindex(index=dates, columns=tickers)
        w = w.where(C.notna()).fillna(0).where(C.notna())          # 정지일 행 없음 = 0
        w.loc[after] = np.nan                                       # 수급 자료 끝 뒤는 0 으로 채우지 않는다
        FL[k] = w
    checks += [f"- 수급 자료 끝 {flow_end.date()} (그 뒤 수급 피쳐는 결측)", ""]

    feats = _Put()
    for k in (1, 2, 3, 5, 10, 20, 60):
        feats[f"r{k}"] = C / C.shift(k) - 1
    for k in (5, 20, 60):
        feats[f"ma{k}"] = C / C.rolling(k, min_periods=k).mean() - 1
    feats["hi252"] = C / C.rolling(252, min_periods=120).max() - 1
    feats["vol10"] = ret1.rolling(10, min_periods=8).std()
    feats["vol20"] = ret1.rolling(20, min_periods=16).std()
    feats["valspk1"] = VAL / val20
    feats["valspk3"] = VAL.rolling(3, min_periods=3).mean() / val20
    feats["gap"] = O_ok / C.shift(1) - 1
    feats["intra"] = C / O_ok - 1
    rng = H - L
    feats["clv"] = ((C - L) / rng).where(rng > 0, 0.5)
    feats["turn5"] = VAL.rolling(5, min_periods=4).mean() / mcap
    feats["turn20"] = VAL.rolling(20, min_periods=15).mean() / mcap
    feats["logmcap"] = np.log(mcap)
    feats["age"] = np.log1p(age)
    for k in ("f", "i", "p"):
        for n in (1, 3, 5, 10, 20):
            feats[f"{k}{n}"] = FL[k].rolling(n, min_periods=n).sum() / mcap
    for k in ("f", "i"):
        for n in (5, 10):
            feats[f"{k}days{n}"] = (FL[k] > 0).astype(float).where(FL[k].notna()).rolling(n, min_periods=n).sum()

    if UNIV == "uni_a":   # A 단계 새 피쳐 후보 (케인 2026-12-06) — extra_features.py
        import extra_features as XF
        log("새 피쳐")
        Hc, Lc = H.where(~halt & (H > 0)), L.where(~halt & (L > 0))
        for k, w in XF.compute(O_ok, Hc, Lc, C, V.where(~halt), VAL, FL, log=log).items():
            feats[k] = w

    # ── 월 자료 ───────────────────────────────────────────────────────────
    log("월 자료")
    fo = K.load("foreign").reset_index()
    feats["fr_chg1m"] = monthly_to_daily(fo, "foreign_ratio", dates, tickers, transform=lambda w: w.diff(1))
    feats["fr_chg3m"] = monthly_to_daily(fo, "foreign_ratio", dates, tickers, transform=lambda w: w.diff(3))
    feats["exh"] = monthly_to_daily(fo, "exhaustion", dates, tickers)
    fu = K.load("fundamentals").reset_index()
    pbr = monthly_to_daily(fu, "PBR", dates, tickers)
    per = monthly_to_daily(fu, "PER", dates, tickers)
    eps = monthly_to_daily(fu, "EPS", dates, tickers)
    feats["bp"] = (1 / pbr).where(pbr > 0)
    feats["ep"] = (1 / per).where(per > 0, 0.0).where(per.notna())
    feats["per0"] = (per <= 0).astype(float).where(per.notna())
    feats["roe"] = monthly_to_daily(fu, "ROE", dates, tickers)
    feats["div"] = monthly_to_daily(fu, "DIV", dates, tickers)
    da = K.load("dart_factors").reset_index()
    feats["opp"] = monthly_to_daily(da, "op_profitability", dates, tickers)
    feats["ag"] = monthly_to_daily(da, "asset_growth", dates, tickers)
    market = monthly_to_daily(meta, "market", dates, tickers)

    # ── 라벨 ──────────────────────────────────────────────────────────────
    log("라벨")
    Cff = C.ffill()
    entry = O_ok.shift(-1)
    R = {}
    for h in HORIZONS:
        ex = O_ok.shift(-(1 + h)).fillna(Cff.shift(-(1 + h)))
        R[h] = ex / entry - 1

    # ── 베타 (60일, U300 동일가중 일수익 대비) ─────────────────────────────
    m_ret = ret1.where(M_pit if UNIV in ("uni_wide", "uni_a") else M).mean(axis=1)   # uni_wide: 유니버스 동일가중 대비
    mr = m_ret.rolling(60, min_periods=40).mean()
    cov = ret1.mul(m_ret, axis=0).rolling(60, min_periods=40).mean() - ret1.rolling(60, min_periods=40).mean().mul(mr, axis=0)
    var = (m_ret * m_ret).rolling(60, min_periods=40).mean() - mr * mr
    beta = cov.div(var, axis=0).clip(-1, 4)

    # ── 코스피200 기준 베타·h일 수익 (T3k 타깃, 3단계 2026-12-05) ──────────────
    kd = K.load("kospi200_daily").reset_index()
    kd["Date"] = pd.to_datetime(kd["Date"])
    kd = kd.set_index("Date").reindex(dates)
    k_ret = kd["Close"].pct_change()
    kr = k_ret.rolling(60, min_periods=40).mean()
    cov_k = ret1.mul(k_ret, axis=0).rolling(60, min_periods=40).mean() - ret1.rolling(60, min_periods=40).mean().mul(kr, axis=0)
    var_k = (k_ret * k_ret).rolling(60, min_periods=40).mean() - kr * kr
    beta_k = cov_k.div(var_k, axis=0).clip(-1, 4)
    k_open = kd["Open"]
    RK = {h: k_open.shift(-(1 + h)) / k_open.shift(-1) - 1 for h in HORIZONS}

    # ── 쌓기 ──────────────────────────────────────────────────────────────
    log("패널 쌓기")
    P["market"] = take(market)
    P["beta"] = take(beta)
    P["beta_k"] = take(beta_k)
    P["mcap"] = take(mcap)
    for h in HORIZONS:
        P[f"R{h}"] = take(R[h])

    # 업종
    sm = K.load("krx_sector_members", set="indices")
    sm = sm[~sm["code"].astype(str).isin(SECTOR_SKIP_CODES)]
    n = sm.groupby(["snap", "code"]).ticker.transform("size")
    sm = sm.assign(n=n).sort_values(["snap", "ticker", "n"]).drop_duplicates(["snap", "ticker"])
    sm["year"] = sm["snap"].astype(str).str[:4].astype(int) + 1     # Y−1 연말 스냅샷 → Y 에 적용
    sm = sm[sm["snap"].astype(str).str[4:6] == "12"]                 # 연말 스냅샷만 (20261029 는 2027 용이 아님 — 제외)
    P["year"] = P["date"].dt.year
    P = P.merge(sm[["year", "ticker", "name"]].rename(columns={"name": "sector"}), on=["year", "ticker"], how="left")
    old = P["sector"].isna() & (P["market"] == "KOSDAQ") & (P["year"] <= 2024)
    later = sm[sm["year"] == 2026].set_index("ticker")["name"]
    lat = P.loc[old, "ticker"].drop_duplicates().map(later).value_counts(normalize=True).head(6)
    P.loc[old, "sector"] = "코스닥 미분류(구분류)"
    checks += [f"- 업종 배정률 {P['sector'].notna().mean():.1%} · 그중 '코스닥 미분류(구분류)' {old.mean():.1%}",
               "  이 묶음 종목이 2025 연말 스냅샷에서 받은 업종: " + ", ".join(f"{k} {v:.0%}" for k, v in lat.items()), ""]

    # 시장 대비 · 업종 상대 (원값으로)
    # uni_wide: 평균은 '그날 유니버스 행'으로 낸다 (운영에서 유니버스 종목만으로 다시 만들 수 있게)
    Pu = P[P["in_uni"]] if UNIV in ("uni_wide", "uni_a") else P
    for k in (5, 10):
        mk = Pu.groupby(["date", "market"])[f"r{k}"].mean().rename("_m")
        P[f"xmkt{k}"] = P[f"r{k}"] - P[["date", "market"]].merge(mk, left_on=["date", "market"], right_index=True, how="left")["_m"].to_numpy()
    gu = Pu.groupby(["date", "sector"])
    sstat = pd.DataFrame({"n": gu["ticker"].size(), "r5": gu["r5"].mean(), "r10": gu["r10"].mean(), "r20": gu["r20"].mean(),
                          "f5": gu["f5"].mean(), "f10": gu["f10"].mean()})
    J = P[["date", "sector"]].merge(sstat, left_on=["date", "sector"], right_index=True, how="left")
    ok = (P["sector"].notna() & (J["n"].to_numpy() >= MIN_SECTOR_N))
    P["sec_r5"] = pd.Series(J["r5"].to_numpy(), index=P.index).where(ok)
    P["sec_r20"] = pd.Series(J["r20"].to_numpy(), index=P.index).where(ok)
    P["rel_sec5"] = P["r5"] - pd.Series(J["r5"].to_numpy(), index=P.index).where(ok)
    P["rel_sec10"] = P["r10"] - pd.Series(J["r10"].to_numpy(), index=P.index).where(ok)
    P["f5_rel_sec"] = P["f5"] - pd.Series(J["f5"].to_numpy(), index=P.index).where(ok)
    P["f10_rel_sec"] = P["f10"] - pd.Series(J["f10"].to_numpy(), index=P.index).where(ok)

    # ── 타깃 ──────────────────────────────────────────────────────────────
    log("타깃")
    for h in HORIZONS:
        r = P[f"R{h}"]
        gd = r.groupby(P["date"])
        rm = gd.transform("mean")
        if UNIV in ("uni_wide", "uni_a"):   # 시장 = 유니버스 동일가중 (베타 기준과 같게)
            rm = P[["date"]].merge(r[P["in_uni"]].groupby(P.loc[P["in_uni"], "date"]).mean().rename("_m"),
                                   left_on="date", right_index=True, how="left")["_m"].set_axis(P.index)
        gs = r.groupby([P["date"], P["sector"]])
        sm_ = gs.transform("mean")
        sn = gs.transform("count")
        sec_mean = sm_.where(P["sector"].notna() & (sn >= MIN_SECTOR_N), rm)
        P[f"T1_{h}"] = gd.rank(pct=True)
        P[f"T2_{h}"] = (r - sec_mean).groupby(P["date"]).rank(pct=True)
        P[f"T3_{h}"] = (r - P["beta"].fillna(1.0) * rm).groupby(P["date"]).rank(pct=True)
        rk = RK[h].reindex(P["date"]).to_numpy()
        P[f"T3k_{h}"] = (r - P["beta_k"].fillna(1.0) * rk).groupby(P["date"]).rank(pct=True)

    # ── 점검 (원값 단계) ──────────────────────────────────────────────────
    log("점검")
    for h in HORIZONS:
        r = P[f"R{h}"]
        by_y = r.isna().groupby(P["year"]).mean()
        checks += [f"## 라벨 {h}일", f"- 결측 {r.isna().mean():.2%} (연도별 최대 {by_y.max():.1%} @ {by_y.idxmax()} — 마지막 해는 끝 {h+1}거래일 라벨 없음이 정상)",
                   f"- |R| ≥ 100% {int((r.abs() >= 1).sum())}행 · R ≤ −50% {int((r <= -0.5).sum())}행", ""]
        top = P.loc[r.abs().nlargest(5).index, ["date", "ticker", f"R{h}"]]
        checks += ["  극단값 5개: " + ", ".join(f"{d.date()} {t} {v:+.0%}" for d, t, v in top.itertuples(index=False)), ""]
    oc = odd.sum().sort_values(ascending=False)
    oc = oc[oc > 0]
    checks += ["## 정지일 종가 칸이 마지막 거래 종가와 1% 넘게 다른 종목 (원천 수정주가 누락 의심 — 패널은 마지막 거래 종가를 씀)",
               f"- {len(oc)}종목 · " + ", ".join(f"{t} {n}일" for t, n in oc.head(10).items()), ""]
    jump = P[(P["r1"] <= -0.5) | (P["r1"] >= 1.0)]
    checks += ["## U300 안 일간 수익 ≤−50% 또는 ≥+100% (수정주가 누락 의심)", f"- {len(jump)}행"]
    checks += ["  " + ", ".join(f"{d.date()} {t} {v:+.0%}" for d, t, v in jump[["date", "ticker", "r1"]].head(20).itertuples(index=False)), ""]

    # 펀더멘털 시점 정합성: EPS 가 바뀐 달 분포 (사업보고서 3월 말 마감 → 4월 라벨 전에 바뀌면 의심)
    e = fu.copy()
    e["ym"] = pd.to_datetime(e["date"]).dt.to_period("M")
    ew = e.pivot_table(index="ym", columns="ticker", values="EPS", aggfunc="last")
    ch = (ew.diff().abs() > 0) & ew.notna() & ew.shift().notna()
    share = ch.sum(axis=1) / ew.notna().sum(axis=1)
    bym = share.groupby(share.index.month).mean()
    checks += ["## 펀더멘털 시점 점검 — 월말 라벨별 EPS 바뀐 종목 비율 (2015~ 평균)",
               "| 월 | " + " | ".join(str(i) for i in bym.index) + " |", "|---|" + "---:|" * len(bym),
               "| 비율 | " + " | ".join(f"{v:.0%}" for v in bym.values) + " |", ""]

    # ── 백분위 ────────────────────────────────────────────────────────────
    log("백분위")
    allf = sorted({f for d in (F5, F10) for g_ in d.values() for f in g_} | {"div5", "div10"})
    if UNIV == "uni_a":
        import extra_features as XF
        allf = sorted(set(allf) | set(XF.EXTRA)); NO_RANK.update(XF.EXTRA_NO_RANK)
    base = [f for f in allf if f not in ("div5", "div10")]
    if UNIV in ("uni_wide", "uni_a"):
        # 그날 유니버스 행의 분포에서 몇 % 위치인가 (유니버스 밖 행도 같은 잣대 — 운영은 유니버스 종목만으로 재현 가능)
        dcode = P["date"].to_numpy(); uni = P["in_uni"].to_numpy()
        order = np.argsort(dcode, kind="stable"); bounds = np.flatnonzero(np.r_[True, dcode[order][1:] != dcode[order][:-1], True])

        def upct(x):
            x = np.asarray(x, float); out = np.full(len(x), np.nan)
            for a_, b_ in zip(bounds[:-1], bounds[1:]):
                ix = order[a_:b_]; ref = np.sort(x[ix][uni[ix] & ~np.isnan(x[ix])])
                if len(ref) == 0: continue
                xx = x[ix]; ok_ = ~np.isnan(xx)
                lo = np.searchsorted(ref, xx[ok_], "left"); hi = np.searchsorted(ref, xx[ok_], "right")
                o = np.full(len(ix), np.nan); o[ok_] = (lo + hi) / 2 / len(ref); out[ix] = o
            return out
        for f in base:
            if f not in NO_RANK:
                P[f] = upct(P[f])
        P["div5"] = upct(P["f5"] - P["r5"])
        P["div10"] = upct(P["f10"] - P["r10"])
    else:
        for f in base:
            if f not in NO_RANK:
                P[f] = P.groupby("date")[f].rank(pct=True)
        P["div5"] = (P["f5"] - P["r5"]).groupby(P["date"]).rank(pct=True)
        P["div10"] = (P["f10"] - P["r10"]).groupby(P["date"]).rank(pct=True)

    na = P[allf].isna().mean().sort_values(ascending=False)
    checks += ["## 피쳐 결측률 (U300 행 기준, 상위 15)", "| 피쳐 | 결측 |", "|---|---:|"] + \
              [f"| {k} | {v:.1%} |" for k, v in na.head(15).items()] + [""]

    keep = ["date", "ticker", "in_uni", "market", "sector", "beta", "beta_k", "mcap"] + allf + [f"R{h}" for h in HORIZONS] + \
           [f"T{j}_{h}" for h in HORIZONS for j in (1, 2, 3)] + [f"T3k_{h}" for h in HORIZONS]
    P = P[keep].copy()
    for c in P.columns:
        if P[c].dtype == "float64":
            P[c] = P[c].astype("float32")
    P.to_parquet(OUT / "panel.parquet", index=False)
    fj = {"5": F5, "10": F10, "no_rank": sorted(NO_RANK)}
    if UNIV == "uni_a":
        fj["all"] = allf      # A 단계: 길이마다 폴드 안에서 고른다 (후보 = 전부)
    json.dump(fj, open(OUT / "features.json", "w"), ensure_ascii=False, indent=1)

    # ── 나눠 보기 태그 ───────────────────────────────────────────────────
    adv = (ret1 > 0).sum(axis=1)
    dec = (ret1 < 0).sum(axis=1)
    ratio = adv / (adv + dec)
    a20 = ratio.rolling(20).mean()
    mkt20 = (1 + m_ret).rolling(20).apply(np.prod, raw=True) - 1
    u60 = (1 + m_ret).rolling(60, min_periods=50).apply(np.prod, raw=True) - 1
    k60 = (1 + k_ret).rolling(60, min_periods=50).apply(np.prod, raw=True) - 1
    reg = pd.DataFrame({"adv_ratio": ratio, "adv20": a20, "breadth_up": (a20 > a20.rolling(250, min_periods=120).median()),
                        "u300_r20": mkt20, "mkt_up": mkt20 > 0,
                        "u300_r60": u60, "k200_r60": k60, "small_lead": (u60 - k60) > 0})
    # small_lead: 지난 60거래일 U300 동일가중이 코스피200 보다 많이 올랐다 = '중소형 우위' (그날 장 마감까지의 정보)
    reg.index.name = "date"
    reg.reset_index().to_parquet(OUT / "regime.parquet", index=False)

    checks += ["## 패널", f"- {len(P):,}행 · 날짜 {P['date'].nunique():,}개 · 종목 {P['ticker'].nunique():,}개 · 열 {P.shape[1]}",
               f"- 파일 {(OUT / 'panel.parquet').stat().st_size / 1e6:.0f}MB", ""]
    (OUT / "checks.md").write_text("\n".join(checks), encoding="utf-8")
    log("완료", len(P))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", help="이 날짜까지만 (YYYY-MM-DD)")
    ap.add_argument("--univ", default="u300", choices=["u300", "m3f30", "uni_pit", "uni_wide", "uni_a"],
                    help="모집단: u300 (기본) · m3f30 = 월말 시총 3조↑ & 외인 30%%↑ (5단계 ③) · uni_pit = 시점 그대로 와이드버스∩U7 유니버스 (5단계 ④) · uni_wide = 거래대금 허들 통과 전 종목으로 배우고 백분위는 유니버스 분포 기준 (5단계 ⑤ B) → out/<이름>/")
    a = ap.parse_args()
    UNIV = a.univ
    if UNIV == "uni_a":
        HORIZONS = (5, 10, 15)    # A 단계: 5·10 기본 + 15 (케인 — 더 길게는 반대)
    if UNIV != "u300":
        OUT = HERE / "out" / UNIV
    build(a.end)
