# -*- coding: utf-8 -*-
"""xs_horizon/stage6_univ2.py — 1단계: 새 유니버스 규칙으로 테느포트 재검증 (케인 2026-12-06).

    cd korean_mkt_study && python3 xs_horizon/stage6_univ2.py

새 규칙 (케인 확정):
  와이드버스 = (연 1회: 전년 말 시총 ≥ 1조 & 전년 일평균 거래대금 ≥ 50억, 누적)  ∪  (한 번이라도 U300 에 든 종목, 누적)   — 편출 없음
  유니버스   = 와이드버스 ∩ [20일 평균 거래대금 ≥ 50억] ∩ [시총 ≥ 7,000억] − 우선주·스팩·관리
               두 조건 모두 만기 주 금요일 점검 · 2회 연속 미달이면 편출 · 다음 거래일 적용 (U7 과 같은 꼴)
시총(일별) = 직전 월말 시총 × 종가 / 그 월말 종가 (build_panel 과 같은 근사).
테느포트 = 넓은 모집단(U300)으로 학습한 4단계 점수(개발 → ① 6개월 → ② 분기), 고르기 = U300 ∩ 새 유니버스. 10/30 기본, 5/15 참고. 순 0.23%.
  ⚠ U300 밖 유니버스 종목(거래가 적은 대형주)은 점수가 없어 이 검증에서는 고를 수 없다.
비교: 같은 점수로 U300 전체 / 옛 유니버스(§19 재구성) 안 · 새 유니버스 동일가중 · 코스피200.
산출: out/univ2/members.parquet · out/stage5/univ2_{size,yearly,metrics}.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
sys.path.insert(0, str(KMS)); sys.path.insert(0, str(HERE))
import kms_data as K  # noqa: E402
import sim_metrics as SM  # noqa: E402
from build_panel import expiry_checks, WB_MCAP, WB_VAL  # noqa: E402
from stage4_eval import ensemble as ens_u300  # noqa: E402
import stage5_unipit as UP4  # noqa: E402

OUT = HERE / "out"; U2 = OUT / "univ2"; S5 = OUT / "stage5"
AMT_MIN, CAP_MIN, OUT_AFTER = 50e8, 7000e8, 2


def members():
    px = K.load("prices", columns=["close", "volume"]).reset_index().drop_duplicates(["date", "ticker"])
    C = px.pivot(index="date", columns="ticker", values="close").astype(float)
    V = px.pivot(index="date", columns="ticker", values="volume").astype(float).reindex_like(C)
    dates, tickers = C.index, C.columns
    halt = V.isna() | (V <= 0); listed = C.notna()
    VAL = (C.where(~halt).ffill().where(listed) * V).where(listed)
    a20 = VAL.rolling(20, min_periods=15).mean()
    meta = K.load("meta").reset_index(); meta["date"] = pd.to_datetime(meta["date"]); meta["ym"] = meta["date"].dt.to_period("M")
    # 일별 시총 = 직전 월말 시총 × 종가 / 그 월말 종가
    ym = dates.to_period("M"); last_td = pd.Series(dates, index=dates).groupby(ym).max()
    mk = meta.pivot_table(index="ym", columns="ticker", values="mktcap", aggfunc="last").reindex(columns=tickers)
    c_me = C.loc[last_td.values]; c_me.index = last_td.index
    mk_d = mk.reindex(ym - 1).set_axis(dates); c_d = c_me.reindex(ym - 1).set_axis(dates)
    cap = (mk_d * C / c_d).where(lambda x: x > 0)
    # 와이드버스: 연 1회 규칙 누적 ∪ U300 누적
    W = pd.DataFrame(False, index=dates, columns=tickers); acc = set()
    for y in sorted(set(dates.year)):
        if y == dates.year.min():
            g = meta[(meta["date"].dt.year == y) & (meta["date"].dt.month == 1)].set_index("ticker"); v = VAL.loc[str(y) + "-01"].mean()
        else:
            g = meta[(meta["date"].dt.year == y - 1) & (meta["date"].dt.month == 12)].set_index("ticker"); v = VAL.loc[str(y - 1)].mean()
        acc |= set(tickers[((g["mktcap"].reindex(tickers) >= WB_MCAP) & (v.reindex(tickers) >= WB_VAL)).to_numpy()])
        W.loc[dates.year == y, list(acc)] = True
    P3 = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker"])
    first_u3 = P3.groupby("ticker")["date"].min()
    for t, d0 in first_u3.items():
        if t in W.columns:
            W.loc[W.index >= d0, t] = True
    # 점검: 거래대금·시총 각각 2회 연속 미달 편출
    checks = expiry_checks(dates)
    ba = pd.Series(0, index=tickers); bc = pd.Series(0, index=tickers); S = {}
    for c in checks:
        x, m = a20.loc[c], cap.loc[c]
        ba = ba.where(x.isna(), np.where(x >= AMT_MIN, 0, ba + 1))
        bc = bc.where(m.isna(), np.where(m >= CAP_MIN, 0, bc + 1))
        S[c] = (ba < OUT_AFTER) & (bc < OUT_AFTER)
    S = pd.DataFrame(S).T.reindex(columns=tickers)
    k = np.searchsorted(S.index.values, dates.values, side="left") - 1
    St = np.ones((len(dates), len(tickers)), dtype=bool); St[k >= 0] = S.to_numpy(bool)[k[k >= 0]]
    bad = meta.assign(b=meta["is_pref"].astype(bool) | meta["is_spac"].astype(bool) | meta["is_managed"].astype(bool)) \
        .pivot_table(index="ym", columns="ticker", values="b", aggfunc="last")
    bad = bad.reindex(pd.period_range(bad.index.min(), ym[-1], freq="M")).ffill().reindex(ym - 1).reindex(columns=tickers)
    bad = bad.fillna(False).astype(bool).to_numpy()
    M = pd.DataFrame(W.to_numpy() & St & ~bad, index=dates, columns=tickers) & listed
    r, c_ = np.nonzero(M.values)
    mem = pd.DataFrame({"date": dates[r], "ticker": tickers[c_]})
    U2.mkdir(parents=True, exist_ok=True); mem.to_parquet(U2 / "members.parquet", index=False)
    return mem, W


def main():
    mem, W = members()
    old = pd.read_parquet(OUT / "uni_pit" / "panel.parquet", columns=["date", "ticker"])
    P3 = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker"])
    pd.set_option("display.width", 240); pd.set_option("display.max_columns", 20)
    # 크기
    n_new = mem.groupby("date").size(); n_old = old.groupby("date").size()
    n_in3 = mem.merge(P3, on=["date", "ticker"]).groupby("date").size()
    n_wb = W.sum(axis=1)
    sz = pd.DataFrame({"와이드버스": n_wb, "새 유니버스": n_new, "옛 유니버스": n_old, "새 유니버스∩U300": n_in3}).dropna()
    sz = sz.groupby(sz.index.year).mean().round(0); sz.to_csv(S5 / "univ2_size.csv")
    print("=== 크기 (하루 평균) ===\n" + sz.to_string())
    # 2026-11-16 검산: 실제 LLV 유니버스 대비
    act = set(json.load(open(KMS.parents[1] / "LongLiveVault" / "groups" / "universe_2026-11-16.json"))["members"])
    s = set(mem[mem["date"] == "2026-11-16"]["ticker"])
    print(f"\n2026-11-16 새 규칙 재구성 {len(s)} · 실제(옛 규칙) {len(act)} · 겹침 {len(s & act)} · 새에만 {len(s - act)} · 실제에만 {len(act - s)}")
    # 운용
    oo = SM.price_matrix(); days = oo.index
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(days); k_oo = ko.shift(-1) / ko - 1
    u300 = lambda t: pd.read_parquet(OUT / "wf_preds_10_ens.parquet") if t == "dev" else ens_u300(t)  # noqa: E731
    G = {"U300 전체": u300,
         "새 유니버스 안 (U300∩)": lambda t: u300(t).merge(mem, on=["date", "ticker"]),
         "옛 유니버스 안 (U300∩)": lambda t: u300(t).merge(old, on=["date", "ticker"])}
    S = {}
    for nm, g in G.items():
        for N, X in ((10, 30), (5, 15)):
            S[f"{nm} {N}/{X}"], _ = UP4.run_chain(g, oo, N, X)
    idx = S["U300 전체 10/30"].index
    mm = mem.groupby("date")["ticker"].apply(list)
    S["새 유니버스 동일가중"] = pd.Series({d: oo.loc[d, oo.columns.intersection(mm.get(days[days.get_loc(d) - 1], []))].mean() for d in idx}).fillna(0)
    S["코스피200"] = k_oo.reindex(idx).fillna(0)
    rows = {}
    for nm, s in S.items():
        s = s.reindex(idx).fillna(0)
        r = {str(y): (1 + s[s.index.year == y]).prod() - 1 for y in range(2019, 2027)}
        for sp, (a, b) in UP4.SPANS.items():
            mt = SM.metrics(s.loc[a:b]); r[f"{sp} CAGR"] = mt["CAGR"]; r[f"{sp} MDD"] = mt["MDD"]; r[f"{sp} Martin"] = mt["Martin"]
        rows[nm] = r
    T = pd.DataFrame(rows).T; T.to_csv(S5 / "univ2_metrics.csv")
    print("\n=== 연도별 ===\n" + T[[str(y) for y in range(2019, 2027)]].round(3).to_string())
    print("\n=== 구간 ===\n" + T[[c for c in T.columns if "CAGR" in c or "MDD" in c]].round(3).to_string())
    print("\n=== Martin ===\n" + T[[c for c in T.columns if "Martin" in c]].round(2).to_string())


if __name__ == "__main__":
    main()
