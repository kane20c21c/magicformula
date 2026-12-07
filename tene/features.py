"""테느포트 피처 38개 — 운영 정본 (케인 2026-12-07, 연구 xs_horizon/build_panel.py 의 10일 세트를 LLV 원천으로 옮김).

정의는 연구와 같게 둔다 (재현이 목적). 연구와 다른 점은 원천뿐이고, 차이는 `SOURCE_NOTES` 에 적는다.
  가격 13 : r5 r10 r20 r60 · xmkt10 · ma20 ma60 · hi252 · vol20 · turn5 turn20 · gap · intra
  수급 10 : f5 f10 f20 · i5 i10 i20 · p10 · fdays10 idays10 · div10
  월 자료 12 : fr_chg1m fr_chg3m · exh · bp ep per0 · roe · div · opp ag · logmcap · age
  업종 3 : sec_r20 · rel_sec10 · f10_rel_sec
  → 그날 모집단(거래대금 상위 300 ∩ 거래 가능) 안 백분위 (per0 는 0/1 그대로).

시점: t 장 마감 값으로 계산 → 연구 라벨은 t+1 시가 진입. 월 자료는 월말 라벨을 다음 달 거래일부터 (최대 3개월 이어 씀).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

LLV_ROOT = Path(__file__).resolve().parents[2] / "LongLiveVault"
DATA = LLV_ROOT / "data"

F10 = {
    "price": ["r5", "r10", "r20", "r60", "xmkt10", "ma20", "ma60", "hi252", "vol20", "turn5", "turn20", "gap", "intra"],
    "flow": ["f5", "f10", "f20", "i5", "i10", "i20", "p10", "fdays10", "idays10", "div10"],
    "fund": ["fr_chg1m", "fr_chg3m", "exh", "bp", "ep", "per0", "roe", "div", "opp", "ag", "logmcap", "age"],
    "sector": ["sec_r20", "rel_sec10", "f10_rel_sec"],
}
FEATURES = [f for g in F10.values() for f in g]
NO_RANK = {"per0"}
MONTHLY_FFILL = 3
MIN_SECTOR_N = 5
DATA_START = pd.Timestamp("2015-01-02")          # 연구 age 의 기준 시작일 (그 전 상장 종목은 여기서부터 센다)
SECTOR_SKIP_CODES = {"1027", "2024", "2181", "2182", "2183", "2184", "2189"}   # 포괄 '제조'·코스닥 소속부 (연구와 같다)
LOOKBACK_DAYS = 420                              # hi252(252거래일) + 월 자료 3개월 여유

SOURCE_NOTES = {
    "volume": "연구 = KRX 정규장(J). 운영 = Volume_J 가 있으면 그것, 없으면 Volume(KRX+NXT 통합) — turn5·turn20 에 영향",
    "flow": "연구 = pykrx 원(외국인=외국인+기타외국인). 운영 = LLV 수급 (과거 pykrx 원, 최근 KIS 백만원 절사)",
    "mcap": "연구와 같은 근사: 직전 월말 시총 × 종가 / 그 월말 종가 (월말 시총 = LLV 패널 MarketCap)",
    "market": "연구 meta.market(월말) ↔ 운영 month_end.Market (외국인 한도 응답의 시장)",
    "age": "연구 = 2015-01-02 부터 상장 거래일 수 ↔ 운영 = max(상장일, 2015-01-02) 부터 거래일 수 (issue_status.ListingDate)",
}


# ── 읽기 ─────────────────────────────────────────────────────────
def _read(name: str, data_dir: Path) -> pd.DataFrame:
    p = data_dir / name
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_parquet(p)


def load_panel(start: pd.Timestamp, end: pd.Timestamp, data_dir: Path = DATA, tickers=None) -> pd.DataFrame:
    cols = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume", "MarketCap", "Foreign_Net", "Inst_Net", "Retail_Net"]
    p = data_dir / "ohlcv" / "panel.parquet"
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(p).schema.names)
    if "Volume_J" in have:
        cols.append("Volume_J")
    filt = [("Date", ">=", start), ("Date", "<=", end)]
    if tickers is not None:
        filt.append(("Ticker", "in", sorted(tickers)))
    px = pd.read_parquet(p, columns=cols, filters=filt)
    px["Ticker"] = px.Ticker.astype(str).str.zfill(6)
    px["Date"] = pd.to_datetime(px.Date)
    return px.drop_duplicates(["Date", "Ticker"], keep="last")


def trading_days(data_dir: Path = DATA) -> pd.DatetimeIndex:
    k = pd.read_parquet(data_dir / "ohlcv" / "tickers" / "KOSPI200.parquet", columns=["Date"])
    return pd.DatetimeIndex(sorted(pd.to_datetime(k.Date).unique()))


def top300_members(groups_dir: Path = LLV_ROOT / "groups") -> dict:
    """{적용 월(Period): set(티커)} — LLV groups/top300_{적용일}.json (월말 계산 → 다음 달)."""
    out = {}
    for f in sorted(Path(groups_dir).glob("top300_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        out[pd.Period(d["effective_date"][:7], "M")] = set(d["members"])
    return out


# ── 월 자료 ───────────────────────────────────────────────────────
def monthly_to_daily(w: pd.DataFrame, dates: pd.DatetimeIndex, tickers, lag_months: int = 1, transform=None) -> pd.DataFrame:
    """월 라벨(Period index) wide → 일별. 거래일 t = (t 의 달 − lag) 라벨, 빠진 달은 최대 MONTHLY_FFILL 개월 이어 씀.
    transform 은 이어 쓴 뒤 월 단위로 적용한다 (연구와 같은 순서 — fr_chg 의 diff)."""
    allm = pd.period_range(w.index.min(), dates[-1].to_period("M"), freq="M")
    w = w.reindex(allm).ffill(limit=MONTHLY_FFILL)
    if transform is not None:
        w = transform(w)
    out = w.reindex(dates.to_period("M") - lag_months)
    out.index = dates
    return out.reindex(columns=tickers)


def _month_wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    d = df.copy()
    d["ym"] = pd.to_datetime(d["Date"]).dt.to_period("M")
    return d.pivot_table(index="ym", columns="Ticker", values=col, aggfunc="last")


def dart_monthly(dart: pd.DataFrame, months: pd.PeriodIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """월 라벨별 영업이익률·자산증가율 — FY Y 는 Y+1 년 4월 라벨부터 (연구 dart_factors 규칙, 2026-12-07 복원).
    자산증가율 분모 = 전년 사업보고서의 자산총계 (재작성된 전기 값이 아님)."""
    d = dart.copy()
    d["Ticker"] = d.Ticker.astype(str).str.zfill(6)
    a = d.pivot_table(index="FY", columns="Ticker", values="Assets", aggfunc="last")
    opp = (d.set_index(["FY", "Ticker"]).OpIncome / d.set_index(["FY", "Ticker"]).Equity).unstack()
    ag = a / a.shift(1) - 1
    fy = pd.Series([m.year - 1 if m.month >= 4 else m.year - 2 for m in months], index=months)
    O = opp.reindex(fy.values); O.index = months
    G = ag.reindex(fy.values); G.index = months
    return O, G


def sector_by_year(members: pd.DataFrame) -> pd.DataFrame:
    """(year, ticker, sector) — Y−1 연말 스냅샷을 Y 에 · 종목마다 구성 종목 수가 가장 적은 업종 (연구와 같다)."""
    sm = members[~members["code"].astype(str).isin(SECTOR_SKIP_CODES)].copy()
    sm["n"] = sm.groupby(["snap", "code"]).ticker.transform("size")
    sm = sm.sort_values(["snap", "ticker", "n"]).drop_duplicates(["snap", "ticker"])
    sm = sm[sm["snap"].astype(str).str[4:6] == "12"]
    sm["year"] = sm["snap"].astype(str).str[:4].astype(int) + 1
    return sm[["year", "ticker", "name"]].rename(columns={"name": "sector"})


# ── 계산 ─────────────────────────────────────────────────────────
def listing_dates(data_dir: Path = DATA) -> pd.Series:
    """{티커: 상장일} — LLV issue_status.ListingDate (2026-12-07~ 열). 열이 아직 없으면 빈 Series (age 결측)."""
    p = Path(data_dir) / "issue_status.parquet"
    if not p.exists():
        return pd.Series(dtype="datetime64[ns]")
    import pyarrow.parquet as pq
    if "ListingDate" not in pq.ParquetFile(p).schema.names:
        import logging
        logging.getLogger(__name__).warning("[tene] issue_status 에 ListingDate 가 아직 없음 — age 는 결측")
        return pd.Series(dtype="datetime64[ns]")
    st = pd.read_parquet(p, columns=["Date", "Ticker", "ListingDate"]).dropna(subset=["ListingDate"])
    st["Ticker"] = st.Ticker.astype(str).str.zfill(6)
    return st.sort_values("Date").groupby("Ticker").ListingDate.last()


def build(end, start=None, members=None, data_dir: Path = DATA, out_dates=None, listing=None) -> pd.DataFrame:
    """피처 패널 (date, ticker) — 모집단 = members ∩ 거래 가능.

    end/start: 출력 날짜 범위 (start 없으면 end 하루). members: {Period(적용 월): set} 또는 {Timestamp(날짜): set}
      (없으면 LLV groups/top300). out_dates 를 주면 그 날짜들만 출력.
    반환 열: date · ticker · market · sector · mcap · 피처 38개(백분위) · raw_<피처>(원값, 재현 점검용).
    """
    data_dir = Path(data_dir)
    end = pd.Timestamp(end)
    start = pd.Timestamp(start) if start is not None else end
    members = members if members is not None else top300_members(data_dir.parent / "groups")
    by_date = bool(members) and isinstance(next(iter(members)), pd.Timestamp)
    td = trading_days(data_dir)
    dates_out = pd.DatetimeIndex([d for d in td if start <= d <= end]) if out_dates is None else pd.DatetimeIndex(out_dates)
    all_t = sorted(set().union(*members.values())) if members else None
    px = load_panel(dates_out.min() - pd.Timedelta(days=LOOKBACK_DAYS), end, data_dir, tickers=all_t)

    W = {c: px.pivot(index="Date", columns="Ticker", values=c).astype("float64")
         for c in ["Open", "High", "Low", "Close", "Volume", "MarketCap", "Foreign_Net", "Inst_Net", "Retail_Net"]
         + (["Volume_J"] if "Volume_J" in px.columns else [])}
    dates = W["Close"].index
    tickers = W["Close"].columns
    O, H, L, C = W["Open"], W["High"], W["Low"], W["Close"]
    V = W["Volume_J"].combine_first(W["Volume"]) if "Volume_J" in W else W["Volume"]
    halt = V.isna() | (V <= 0)
    listed = C.notna()
    O_ok = O.where(~halt & (O > 0))
    C = C.where(~halt).ffill().where(listed)                 # 마지막으로 실제 거래된 종가
    VAL = (C * V).where(listed)
    ret1 = C / C.shift(1) - 1
    tradable = ~halt & (ret1.abs().rolling(20, min_periods=1).max() <= 0.305)

    # 시총 근사 (연구와 같다): 직전 월말 시총 × 종가 / 그 월말 종가
    ym = dates.to_period("M")
    last_td = pd.Series(dates, index=dates).groupby(ym).max()
    mk_me = W["MarketCap"].where(W["MarketCap"] > 0).loc[last_td.values]; mk_me.index = last_td.index
    c_me = C.loc[last_td.values]; c_me.index = last_td.index
    allm = pd.period_range(c_me.index.min(), ym[-1], freq="M")
    mk_d = mk_me.reindex(allm).ffill(limit=MONTHLY_FFILL).reindex(ym - 1).set_axis(dates)
    c_d = c_me.reindex(allm).ffill(limit=MONTHLY_FFILL).reindex(ym - 1).set_axis(dates)
    mcap = (mk_d * C / c_d).where(lambda x: x > 0)

    FL = {}
    for k, col in (("f", "Foreign_Net"), ("i", "Inst_Net"), ("p", "Retail_Net")):
        FL[k] = W[col].where(listed).fillna(0).where(listed)

    f: dict[str, pd.DataFrame] = {}
    for k in (5, 10, 20, 60):
        f[f"r{k}"] = C / C.shift(k) - 1
    for k in (20, 60):
        f[f"ma{k}"] = C / C.rolling(k, min_periods=k).mean() - 1
    f["hi252"] = C / C.rolling(252, min_periods=120).max() - 1
    f["vol20"] = ret1.rolling(20, min_periods=16).std()
    f["turn5"] = VAL.rolling(5, min_periods=4).mean() / mcap
    f["turn20"] = VAL.rolling(20, min_periods=15).mean() / mcap
    f["gap"] = O_ok / C.shift(1) - 1
    f["intra"] = C / O_ok - 1
    f["logmcap"] = np.log(mcap)
    for k, n in (("f", 5), ("f", 10), ("f", 20), ("i", 5), ("i", 10), ("i", 20), ("p", 10)):
        f[f"{k}{n}"] = FL[k].rolling(n, min_periods=n).sum() / mcap
    for k in ("f", "i"):
        f[f"{k}days10"] = (FL[k] > 0).astype(float).where(FL[k].notna()).rolling(10, min_periods=10).sum()

    # age = max(상장일, 2015-01-02) 부터 거래일 수 (연구: 2015-01-02 부터 상장 일수)
    td_all = trading_days(data_dir)
    lst = listing if listing is not None else listing_dates(data_dir)
    pos = pd.Series(np.arange(len(td_all)), index=td_all)
    first = pd.to_datetime(lst.reindex(tickers)).clip(lower=DATA_START)          # 상장일 모르면 결측 (2015 로 메우지 않는다)
    first_pos = pd.Series(np.searchsorted(td_all.values, first.values.astype("datetime64[ns]")), index=tickers).astype(float)
    first_pos[first.isna().to_numpy()] = np.nan
    dpos = pos.reindex(dates).to_numpy().astype(float)
    age = pd.DataFrame(dpos[:, None] - first_pos.to_numpy()[None, :] + 1, index=dates, columns=tickers)
    f["age"] = np.log1p(age.where(age > 0)).where(listed)

    # 월 자료
    me = _read("month_end.parquet", data_dir)
    me["Ticker"] = me.Ticker.astype(str).str.zfill(6)
    fr = _month_wide(me, "Foreign_Ratio")
    f["fr_chg1m"] = monthly_to_daily(fr, dates, tickers, transform=lambda w: w.diff(1))
    f["fr_chg3m"] = monthly_to_daily(fr, dates, tickers, transform=lambda w: w.diff(3))
    f["exh"] = monthly_to_daily(_month_wide(me, "Foreign_Exhaustion"), dates, tickers)
    pbr = monthly_to_daily(_month_wide(me, "PBR"), dates, tickers)
    per = monthly_to_daily(_month_wide(me, "PER"), dates, tickers)
    bps = monthly_to_daily(_month_wide(me, "BPS"), dates, tickers)
    eps = monthly_to_daily(_month_wide(me, "EPS"), dates, tickers)
    f["bp"] = (1 / pbr).where(pbr > 0)
    f["ep"] = (1 / per).where(per > 0, 0.0).where(per.notna())
    f["per0"] = (per <= 0).astype(float).where(per.notna())
    f["roe"] = (eps / bps.replace(0, np.nan)).where(bps > 0)
    f["div"] = monthly_to_daily(_month_wide(me, "DIV"), dates, tickers)
    market = monthly_to_daily(_month_wide(me.assign(mk=me.Market.map({"KOSPI": 1.0, "KOSDAQ": 2.0})), "mk"), dates, tickers)
    da = _read("dart_annual.parquet", data_dir)
    months = pd.period_range((dates.min() - pd.DateOffset(months=6)).to_period("M"), ym[-1], freq="M")
    Om, Gm = dart_monthly(da, months)
    f["opp"] = monthly_to_daily(Om, dates, tickers)
    f["ag"] = monthly_to_daily(Gm, dates, tickers)

    # ── 출력 행 = members ∩ 거래 가능 ─────────────────────────────
    def mem_of(d):
        return members.get(d, set()) if by_date else members.get(d.to_period("M"), set())
    rows = [(d, t) for d in dates_out if d in dates for t in sorted(mem_of(d)) if t in tickers and bool(tradable.at[d, t])]
    P = pd.DataFrame(rows, columns=["date", "ticker"])
    if P.empty:
        return P
    ri = dates.get_indexer(P.date); ci = tickers.get_indexer(P.ticker)
    take = lambda w: w.reindex(index=dates, columns=tickers).to_numpy()[ri, ci]   # noqa: E731
    for k, w in f.items():
        P[k] = take(w)
    P["mcap"] = take(mcap)
    P["market"] = pd.Series(take(market)).map({1.0: "KOSPI", 2.0: "KOSDAQ"}).to_numpy()

    # 시장 대비 · 업종 (원값으로, 그날 모집단 평균)
    mk = P.groupby(["date", "market"])["r10"].transform("mean")
    P["xmkt10"] = P["r10"] - mk
    P["year"] = P["date"].dt.year
    ks = _read("krx_sector_members.parquet", data_dir)
    P = P.merge(sector_by_year(ks), on=["year", "ticker"], how="left")
    P.loc[P.sector.isna() & (P.market == "KOSDAQ") & (P.year <= 2024), "sector"] = "코스닥 미분류(구분류)"
    g = P.groupby(["date", "sector"])
    n = g["ticker"].transform("size")
    ok = P.sector.notna() & (n >= MIN_SECTOR_N)
    P["sec_r20"] = g["r20"].transform("mean").where(ok)
    P["rel_sec10"] = (P["r10"] - g["r10"].transform("mean")).where(ok)
    P["f10_rel_sec"] = (P["f10"] - g["f10"].transform("mean")).where(ok)
    # 백분위 — div10 은 연구(기본 경로)와 같이 **백분위로 바꾼 f10 − r10** 을 다시 백분위로 (원값 차이가 아니다)
    for k in FEATURES:
        if k == "div10":
            continue
        P[f"raw_{k}"] = P[k]
        if k not in NO_RANK:
            P[k] = P.groupby("date")[k].rank(pct=True)
    P["raw_div10"] = P["f10"] - P["r10"]
    P["div10"] = P["raw_div10"].groupby(P["date"]).rank(pct=True)
    keep = ["date", "ticker", "market", "sector", "mcap"] + FEATURES + [f"raw_{k}" for k in FEATURES]
    return P[keep].sort_values(["date", "ticker"]).reset_index(drop=True)


__all__ = ["build", "listing_dates", "FEATURES", "F10", "NO_RANK", "top300_members", "monthly_to_daily", "dart_monthly",
           "sector_by_year", "SOURCE_NOTES"]
