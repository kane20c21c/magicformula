# -*- coding: utf-8 -*-
"""breadth_pop_compare.py — 통일장 ⑦ 브레드스 모집단 비교 1단계 (케인 2026-12-10).

질문  ⑦ 의 브레드스를 KOSPI+KOSDAQ 전 종목이 아니라 우리 무대(유니버스·와이드버스)로 세면 판정이 어떻게 바뀌나.
방법  market_layer.judge() 를 그대로 쓰고 브레드스 비율만 바꿔 넣는다 (C2·갭쇼크·관문은 그대로).
      현행   = LLV market_breadth KRX 확정 (전 종목) — 운영 정의
      유니버스 = LLV groups/universe 최신 명단 (현재 명단을 과거에 소급 → ⚠ 생존편향)
      와이드버스 = LLV core+extend − ETF (현재 명단 → ⚠ 생존편향)
      비율 = 전일 대비 상승 ÷ (상승+하락), 패널 수정주가 종가로 센다. 띠 ±0.05 (참고 ±0.03).
기간  2024-01-02 ~ 패널 마지막 날 (패널이 2023-01-02 부터라 유니버스 브레드스는 2023-06-28 부터 값이 생김)
성과  판정 다음 날 코스피 200 보유/현금 — 종가 대 종가 근사, 비용 없음 (운영 체결은 09:10 시가)
⚠    2026-06~ 은 보류 구간 — 숫자는 참고용 (판정 근거 아님). 2단계(시점별 명단) = breadth_pop_pit.py
사용  python3 breadth_pop_compare.py   → out/regime/breadth_pop_compare.{log,csv}
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
MF = HERE.parent; LLV = MF.parent / "LongLiveVault"
sys.path.insert(0, str(MF)); sys.path.insert(0, str(LLV))
from market_layer import judge, MarketLayerConfig                       # noqa: E402
from market_layer.history import HISTORY_PATH                           # noqa: E402
from stolab_data import market_breadth as mb                            # noqa: E402
from stolab_data.core_tickers import TICKER_LIST                        # noqa: E402
from stolab_data.extend_tickers import EXTEND_LIST                      # noqa: E402

OUT = HERE / "out" / "regime"; START = "2024-01-02"


def idx(name):
    d = pd.read_parquet(LLV / "data" / "ohlcv" / "tickers" / f"{name}.parquet"); d["Date"] = pd.to_datetime(d.Date)
    return d.drop_duplicates("Date", keep="last").set_index("Date").sort_index()


def panel_ratio(p, members):
    q = p[p.Ticker.isin(members)].dropna(subset=["chg"]); g = q.groupby("Date").chg
    a, d = g.apply(lambda s: (s > 0).sum()), g.apply(lambda s: (s < 0).sum())
    return a / (a + d)


def runs(s):
    rid = s.ne(s.shift()).cumsum()
    return [(g.index[0].date(), g.index[-1].date(), len(g), bool(g.iloc[0])) for _, g in s.groupby(rid)]


def main():
    lst = list(TICKER_LIST) + list(EXTEND_LIST)
    etf = {t for t, _, s in lst if s == "ETF"}; wide = {t for t, _, s in lst} - etf
    uf = sorted((LLV / "groups").glob("universe_*.json"))[-1]; uni = set(json.load(open(uf))["members"])
    print(f"와이드버스(ETF 제외) {len(wide)} · 유니버스 {uf.stem} {len(uni)}")

    p = pd.read_parquet(LLV / "data" / "ohlcv" / "panel.parquet", columns=["Date", "Ticker", "Close"])
    p["Date"] = pd.to_datetime(p.Date); p = p[p.Close > 0].sort_values(["Ticker", "Date"])
    p["chg"] = p.groupby("Ticker").Close.pct_change()
    h = pd.read_parquet(HISTORY_PATH); h.index = pd.to_datetime(h.index); end = h.index.max()
    K, T = idx("KOSPI200").loc[:end], idx("KRX_TMI_MID").loc[:end]
    bdf = mb.load_breadth(LLV / "data" / "market_breadth.parquet")
    R = {"현행(전 종목)": mb.ratio_series(bdf, mb.SOURCE_KRX, mb.KRX_PHASE).loc[:end],
         f"유니버스 {len(uni)}": panel_ratio(p, uni), f"와이드버스 {len(wide)}": panel_ratio(p, wide)}
    run = lambda r, band=0.05: judge(K.Open.astype(float), K.Close.astype(float), T.Close.astype(float), r,   # noqa: E731
                                     MarketLayerConfig(breadth_band=band))
    D = {n: run(r) for n, r in R.items()}
    for n in list(R)[1:]:
        D[n + " ±0.03"] = run(R[n], 0.03)
    base = list(R)[0]
    # 검산 — 현행 재계산 = 국면 라벨 표
    hh = h.p7.dropna(); ok = (D[base].p7.reindex(hh.index) == hh.astype(bool)).sum()
    print(f"검산: 현행 재계산 ⑦ = 라벨 표 {ok}/{len(hh)}")
    assert ok == len(hh), "현행 재계산이 라벨 표와 다르다 — 재료·코드 확인"

    w = slice(START, None); k = K.Close.loc[w]; r = k.pct_change().fillna(0)
    print(f"\n기간 {k.index[0].date()} ~ {k.index[-1].date()} ({len(k)}일)")
    rb = R[base].loc[w]
    for n in list(R)[1:]:
        print(f"  비율 상관 현행-{n}: {rb.corr(R[n].loc[w]):.3f} · 브레드스값 상관 {D[base].breadth_value.loc[w].corr(D[n].breadth_value.loc[w]):.3f}")
    rows = []
    for n, d in D.items():
        x = d.loc[w]
        rows.append({"정의": n, "브레드스 일치%": (x.breadth == D[base].breadth.loc[w]).mean() * 100,
                     "⑦ 일치%": (x.p7 == D[base].p7.loc[w]).mean() * 100, "⑦ 현금일": int((~x.p7).sum())})
    print("\n", pd.DataFrame(rows).round(1).to_string(index=False))

    def perf(s, a, b):
        pos = s.astype(bool).shift(1, fill_value=True).loc[a:b]; rr = r.loc[a:b]
        eq = (1 + rr * pos).cumprod(); bh = (1 + rr).cumprod()
        return {"⑦ 누적%": (eq.iloc[-1] - 1) * 100, "⑦ MDD%": (eq / eq.cummax() - 1).min() * 100, "현금 비중%": (~pos).mean() * 100,
                "단순보유%": (bh.iloc[-1] - 1) * 100, "보유 MDD%": (bh / bh.cummax() - 1).min() * 100}
    rows = []
    for nm, (a, b) in {"학습 2024-01~2026-05": (START, "2026-05-29"), "보류(참고) 2026-06~": ("2026-06-01", None), "전체": (START, None)}.items():
        for n, d in D.items():
            rows.append({"구간": nm, "정의": n, **perf(d.p7.loc[w], a, b)})
    P = pd.DataFrame(rows); print("\n", P.round(1).to_string(index=False))

    print("\n== ⑦ 이 현행과 갈린 날 (유니버스 ±0.05) ==")
    un = list(R)[1]; a, b = D[base].loc[w], D[un].loc[w]; diff = a.p7 != b.p7
    gid = (~diff).cumsum()[diff]
    for _, g in diff[diff].groupby(gid):
        s, e = g.index[0], g.index[-1]; k0 = K.Close.shift(1).loc[s]; k1 = K.Close.loc[e]
        lab = lambda v, t, f: t if v else f                                                       # noqa: E731
        print(f"  {s.date()}~{e.date()} {len(g):>3}일  현행={lab(a.p7[s],'보유','현금')} 유니버스={lab(b.p7[s],'보유','현금')}  "
              f"K200 {k0:,.2f}→{k1:,.2f} ({(k1/k0-1)*100:+.1f}%)  현행 브레드스={lab(a.breadth[s],'상승','하락')} "
              f"유니버스 브레드스={lab(b.breadth[s],'상승','하락')} C2={lab(a.c2[s],'보유','퇴출')} 관문창={int(a.gate_window.loc[s:e].sum())}일")
    for n in (base, un):
        print(f"\n== {n} ⑦ 구간 ==")
        for s, e, L, v in runs(D[n].p7.loc[w]):
            print(f"  {s} ~ {e} {L:>3}일 {'보유' if v else '현금'}")
    out = pd.DataFrame({f"{n}|{c}": D[n][c] for n in D for c in ("breadth_value", "breadth", "p7")}).loc[w]
    out.insert(0, "k200", k); out.to_csv(OUT / "breadth_pop_compare.csv"); P.to_csv(OUT / "breadth_pop_compare_perf.csv", index=False)


if __name__ == "__main__":
    main()
