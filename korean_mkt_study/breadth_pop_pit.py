# -*- coding: utf-8 -*-
"""breadth_pop_pit.py — 통일장 ⑦ 브레드스 모집단 비교 2·3단계 (케인 2026-12-10).

2단계  시점별 명단(생존편향을 줄인) 브레드스를 2015 부터 만든다. 모집단 = KOSPI+KOSDAQ 전 종목에서 우선주·스팩·관리 제외.
       U50  = 유니버스 v1 규칙(LLV ticker_groups.status_table 그대로) — 20일 평균 거래대금 ≥ 50억, 점검일 2회 연속 미달 편출,
              만기 주 금요일 점검 → 다음 거래일부터. ⚠ 운영 유니버스는 '와이드버스 ∩' 인데 여기선 와이드버스 자리에 전 종목.
              ⚠ 50억은 명목값이라 시장 거래대금이 작던 과거엔 종목 수가 적다.
       T300 = 거래대금 상위 300 (LLV top300 규칙) — 월말 거래일 20일 평균 거래대금 상위 300, 상장 60거래일↑, 다음 거래일부터.
       가격 = data_2015/prices (수정주가, KRX 단독 거래량 — 거래대금 = 종가×거래량). 플래그 = data_2015/meta (월말).
       ⚠ prices 는 2026-06 상장 명단 기준이라 그 전에 상장폐지된 종목이 없다 — 시점별 명단으로 거르고 남은 결손률을 찍는다.
3단계  (가) 모집단 × (나) 관문 해제 조건을 조정 사건으로 비교 (regime_events.py 의 사건·지표 그대로).
       관문 현행 = 관문 창 & 브레드스 하락 → 모드, 브레드스 상승까지 현금 (market_layer.judge.gated)
       관문 창한정 = 관문 창 안에서 브레드스 하락인 날만 현금, 창이 끝나면 C2 로 돌아감
       학습 2016-07-01 ~ 2026-05-29 만 — 보류 구간(2026-06~) 미사용.
사용   python3 breadth_pop_pit.py  → out/regime/breadth_pop_pit.{log,parquet} · breadth_pop_events.csv
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
MF = HERE.parent; LLV = MF.parent / "LongLiveVault"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(MF)); sys.path.insert(0, str(LLV))
from market_layer import MarketLayerConfig, breadth_value, hyst, c2_state, gap_shock, gated   # noqa: E402
from market_layer.history import HISTORY_PATH                                                  # noqa: E402
from stolab_data import market_breadth as mb                                                   # noqa: E402
from stolab_data import ticker_groups as tg                                                    # noqa: E402
import regime_events as RE                                                                     # noqa: E402

OUT = HERE / "out" / "regime"; D15 = HERE / "data_2015"
TOP_N, TOP_WIN, TOP_MINP, TOP_AGE = 300, 20, 15, 60


def load():
    p = pd.read_parquet(D15 / "prices.parquet", columns=["close", "volume"]).reset_index()
    p = p[p.close > 0].sort_values(["ticker", "date"])
    p["chg"] = p.groupby("ticker").close.pct_change()
    p["val"] = p.close * p.volume
    m = pd.read_parquet(D15 / "meta.parquet", columns=["value", "is_pref", "is_spac", "is_managed", "name"]).reset_index()
    return p, m


def flags(m, tickers):
    pref = set(m.loc[m.is_pref.fillna(False), "ticker"]) | {t for t in tickers if not str(t).endswith("0")}
    spac = set(m.loc[m.is_spac.fillna(False) | m.name.astype(str).str.contains("스팩"), "ticker"])
    man = m.loc[m.is_managed.fillna(False), ["date", "ticker"]]
    return pref | spac, man


def managed_on(man, d):
    """d 이전 마지막 월말의 관리종목 (코스닥만 원천 있음)."""
    ds = man.date[man.date <= d]
    return set() if ds.empty else set(man.loc[man.date == ds.max(), "ticker"])


def apply_members(dates, checks, member_sets):
    """점검일 c 의 명단을 c 다음 거래일부터 적용. 첫 점검 전은 빈 명단."""
    out = {}
    ci = np.searchsorted(np.array(checks, dtype="datetime64[ns]"), np.array(dates, dtype="datetime64[ns]"), side="left") - 1
    for d, k in zip(dates, ci):
        out[d] = member_sets[k] if k >= 0 else set()
    return out


def ratio_from(p, mem):
    q = p.dropna(subset=["chg"])
    ok = np.fromiter((t in mem.get(d, ()) for d, t in zip(q.date, q.ticker)), bool, len(q))
    q = q[ok]; g = q.groupby("date").chg
    a, d = g.apply(lambda s: (s > 0).sum()), g.apply(lambda s: (s < 0).sum())
    return (a / (a + d)), (a + d)


def build_u50(p, excl, man):
    px = p.rename(columns={"date": "Date", "ticker": "Ticker", "close": "Close", "volume": "Volume"})[["Date", "Ticker", "Close", "Volume"]]
    px = px[~px.Ticker.isin(excl)]
    px["Amount"] = px.Close * px.Volume
    S, A = tg.status_table(px)                       # v1 규칙 (시총 열 없음 → 2026-12-11 전엔 원래 v1)
    checks = list(S.index); sets = []
    for c in checks:
        row = S.loc[c]; ok = set(row.index[row.fillna(False).astype(bool)])
        ok &= set(A.loc[c].dropna().index)           # 값이 한 번도 없던 종목(상장 전) 제외 — status_table 은 이들을 True 로 둔다
        sets.append(ok - managed_on(man, c))
    return checks, sets


def build_t300(p, excl, man):
    td = pd.DatetimeIndex(sorted(p.date.unique()))
    me = pd.Series(td, index=td).groupby(td.to_period("M")).max().tolist()
    V = p.pivot_table(index="date", columns="ticker", values="val")
    a20 = V.rolling(TOP_WIN, min_periods=TOP_MINP).mean()
    first = p.groupby("ticker").date.min()
    pos = {d: i for i, d in enumerate(td)}
    checks, sets = [], []
    for c in me:
        i = pos[c]
        if i < TOP_WIN: continue
        age_ok = set(first.index[first <= td[max(0, i - TOP_AGE)]])
        x = a20.loc[c].dropna(); x = x[x.index.isin(age_ok) & ~x.index.isin(excl | managed_on(man, c))]
        checks.append(c); sets.append(set(x.sort_values(ascending=False).head(TOP_N).index))
    return checks, sets


def survivorship(m, p, excl):
    """월말 meta.value(그날 거래대금) 상위 300 · 50억 이상 중 prices 에 없는 비율."""
    have = set(p.ticker); rows = []
    for d, g in m[~m.ticker.isin(excl)].groupby("date"):
        g = g.dropna(subset=["value"])
        top = g.nlargest(TOP_N, "value"); big = g[g.value >= 50e8]
        rows.append({"date": d, "top300 결손%": (~top.ticker.isin(have)).mean() * 100,
                     "50억↑ 결손%": (~big.ticker.isin(have)).mean() * 100 if len(big) else np.nan, "50억↑ 수": len(big)})
    return pd.DataFrame(rows).set_index("date")


def idx(name):
    d = pd.read_parquet(LLV / "data" / "ohlcv" / "tickers" / f"{name}.parquet"); d["Date"] = pd.to_datetime(d.Date)
    return d.drop_duplicates("Date", keep="last").set_index("Date").sort_index()


def gated_window(win, br, base):
    """관문 창한정 — 창 안 & 브레드스 하락인 날만 현금, 그 밖은 base."""
    b = br.to_numpy(bool); bs = base.reindex(br.index).to_numpy(bool)
    return pd.Series(np.where(win & ~b, False, bs), index=br.index, dtype=bool)


def main():
    pd.set_option("display.width", 250)
    p, m = load(); excl, man = flags(m, p.ticker.unique())
    end = p.date.max()
    print(f"prices {p.date.min().date()} ~ {end.date()} · {p.ticker.nunique()} 종목 · 제외(우선주·스팩) {len(excl & set(p.ticker))}")

    sv = survivorship(m, p, excl)
    print("\n== 생존편향 점검 — 월말 명단 중 prices 에 없는 비율 (연평균) ==")
    print(sv.groupby(sv.index.year).mean().round(2).to_string())

    dates = sorted(p.date.unique()); R, N, CNT = {}, {}, {}
    for nm, fn in (("U50", build_u50), ("T300", build_t300)):
        checks, sets = fn(p, excl, man)
        CNT[nm] = pd.Series([len(s) for s in sets], index=checks)
        R[nm], N[nm] = ratio_from(p, apply_members(dates, checks, sets))
    print("\n== 명단 크기 (점검일 평균, 연도별) ==")
    print(pd.DataFrame({k: v.groupby(v.index.year).mean() for k, v in CNT.items()}).round(0).to_string())
    print("\n== 하루 센 종목 수(상승+하락) 연평균 ==")
    print(pd.DataFrame({k: v.groupby(v.index.year).mean() for k, v in N.items()}).round(0).to_string())

    K, T = idx("KOSPI200").loc[:end], idx("KRX_TMI_MID").loc[:end]
    bdf = mb.load_breadth(LLV / "data" / "market_breadth.parquet")
    R = {"M": mb.ratio_series(bdf, mb.SOURCE_KRX, mb.KRX_PHASE).loc[:end], **R}
    cfg = MarketLayerConfig(); I = K.Close.dropna().index; k = K.Close.reindex(I).astype(float)
    c2 = c2_state(k, T.Close.astype(float), cfg); win, shock = gap_shock(K.Open, k, I, cfg)
    BV = {n: breadth_value(r, I, cfg) for n, r in R.items()}
    BR = {n: hyst(v, cfg.breadth_band, -cfg.breadth_band) for n, v in BV.items()}
    # 검산 — M + 현행 관문 = 라벨 표 ⑦
    h = pd.read_parquet(HISTORY_PATH); h.index = pd.to_datetime(h.index); hh = h.p7.dropna().loc[:end]
    p7M = gated(win, BR["M"], c2); ok = (p7M.reindex(hh.index) == hh.astype(bool)).sum()
    print(f"\n검산: 현행 재계산 ⑦ = 라벨 표 {ok}/{len(hh)}"); assert ok == len(hh)
    print("유효 시작(브레드스 값이 처음 ±0.05 를 넘은 날):",
          {n: str(v[(v.abs() >= 0.05)].index.min().date()) for n, v in BV.items()})
    lab = {"M": "전 종목", "U50": "U50(50억 규칙)", "T300": "T300(상위 300)"}
    S = {"C2 단독": c2, "⑤ 현행(전 종목)": gated(win, BR["M"], pd.Series(True, index=I))}
    for n in R:
        S[f"⑦ {lab[n]} · 관문 현행"] = gated(win, BR[n], c2)
        S[f"⑦ {lab[n]} · 관문 창한정"] = gated_window(win, BR[n], c2)
    st = pd.DataFrame(S); st["k200"] = k
    for n in R:
        st[f"breadth_{n}"] = BR[n]; st[f"bv_{n}"] = BV[n]; st[f"ratio_{n}"] = R[n].reindex(I)
    st.to_parquet(OUT / "breadth_pop_pit.parquet")

    # ── 3단계: regime_events 와 같은 사건·지표 (학습 2016-07 ~ 2026-05) ──
    kk = pd.read_parquet(OUT / "layer_levels.parquet")["코스피 200"]
    ib = int(np.searchsorted(kk.index, RE.B, side="right")) - 1
    EV = [e for e in RE.events(kk, 20) if RE.A <= kk.index[e["trig"]] and e["trig"] + 60 <= ib]
    for e in EV: e["rec"] = min(e["rec"], ib)
    inside = np.zeros(len(kk), bool)
    for e in EV: inside[e["peak"]:e["rec"] + 1] = True
    print(f"\n조정 사건 {len(EV)}개 (regime_events 20일 정의 · 학습 구간)")
    rows, det = [], {}
    for nm, s in S.items():
        s2 = s.reindex(kk.index).ffill().fillna(True).astype(bool)
        P = pd.DataFrame([RE.per_event(kk, s2, e) for e in EV]); det[nm] = P; resp = P[P.대응 != "미대응"]
        r = {"판정기": nm, "대응": f"{len(resp)}/{len(P)}", "왕복이득 중앙%": P.왕복이득.median(), "+사건%": (P.왕복이득 > 0).mean() * 100,
             "왕복이득 합%p": P.왕복이득.sum()}
        r.update(RE.timing(kk, s2, inside)); rows.append(r)
    Tb = pd.DataFrame(rows).set_index("판정기")
    Tb.to_csv(OUT / "breadth_pop_events.csv")
    print("\n== 사건 기준 + 타이밍 (판정 다음 날부터 K200 보유/현금) ==")
    print(Tb[["대응", "왕복이득 중앙%", "+사건%", "왕복이득 합%p", "CAGR%", "MDD%", "보유 비중%", "현금기간 사건 안(로그%p)", "현금기간 사건 밖(로그%p)"]]
          .round(1).to_string())
    print(f"(단순 보유 CAGR {Tb['단순보유 CAGR%'].iloc[0]:.1f}% · MDD {Tb['단순보유 MDD%'].iloc[0]:.1f}%)")

    # 하위 기간 — 앞뒤 반 (학습 안의 안정성)
    print("\n== 하위 기간 CAGR% / MDD% (판정 다음 날 K200) ==")
    r = kk.pct_change().fillna(0); sub = {"2016-07~2021-03": ("2016-07-01", "2021-03-31"), "2021-04~2026-05": ("2021-04-01", "2026-05-29")}
    rows = []
    for nm, s in S.items():
        pos = s.reindex(kk.index).ffill().fillna(True).astype(bool).shift(1, fill_value=True); x = {"판정기": nm}
        for sn, (a, b) in sub.items():
            rr = (r * pos).loc[a:b]; eq = (1 + rr).cumprod(); yrs = len(rr) / 252
            x[f"{sn} CAGR"] = (eq.iloc[-1] ** (1 / yrs) - 1) * 100; x[f"{sn} MDD"] = (eq / eq.cummax() - 1).min() * 100
        rows.append(x)
    bh = {"판정기": "단순 보유"}
    for sn, (a, b) in sub.items():
        eq = (1 + r.loc[a:b]).cumprod(); bh[f"{sn} CAGR"] = (eq.iloc[-1] ** (252 / len(eq)) - 1) * 100; bh[f"{sn} MDD"] = (eq / eq.cummax() - 1).min() * 100
    print(pd.DataFrame(rows + [bh]).set_index("판정기").round(1).to_string())

    # 사건별 왕복이득 (%) — 현행 vs 대안
    keys = ["⑦ 전 종목 · 관문 현행", "⑦ 전 종목 · 관문 창한정", "⑦ U50(50억 규칙) · 관문 현행", "⑦ T300(상위 300) · 관문 현행", "⑦ T300(상위 300) · 관문 창한정", "C2 단독"]
    tri = [kk.index[e["trig"]].date() for e in EV]
    E = pd.DataFrame({kk_: det[kk_].왕복이득.to_numpy() for kk_ in keys}, index=tri)
    E.insert(0, "고점→저점%", [(kk.iloc[e["trough"]] / kk.iloc[e["peak"]] - 1) * 100 for e in EV])
    print("\n== 사건별 왕복이득 % (+ = 그냥 들고 있던 것보다 이득) ==")
    print(E.round(1).to_string()); E.to_csv(OUT / "breadth_pop_events_detail.csv")

    # ⑦ 이 현행과 갈린 구간 — T300·U50 (학습 구간)
    for n in ("U50", "T300"):
        a_, b_ = S["⑦ 전 종목 · 관문 현행"].loc["2016-07-01":"2026-05-29"], S[f"⑦ {lab[n]} · 관문 현행"].loc["2016-07-01":"2026-05-29"]
        d = a_ != b_; gid = (~d).cumsum()[d]
        print(f"\n== ⑦ 현행 vs {lab[n]} 갈린 구간 (5일 이상, 학습) — 일치 {(~d).mean()*100:.1f}% ==")
        for _, g in d[d].groupby(gid):
            if len(g) < 5: continue
            s0, e0 = g.index[0], g.index[-1]; k0 = k.shift(1).loc[s0]; k1 = k.loc[e0]
            print(f"  {s0.date()}~{e0.date()} {len(g):>3}일 현행={'보유' if a_[s0] else '현금'} {n}={'보유' if b_[s0] else '현금'} "
                  f"K200 {k0:,.2f}→{k1:,.2f} ({(k1/k0-1)*100:+.1f}%)")


if __name__ == "__main__":
    main()
