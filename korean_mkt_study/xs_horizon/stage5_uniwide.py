# -*- coding: utf-8 -*-
"""xs_horizon/stage5_uniwide.py — 5단계 ⑤ B: 넓게 배우고 유니버스 안에서 고르기 (케인 2026-12-06 "B부터").

    cd korean_mkt_study && python3 xs_horizon/build_panel.py --univ uni_wide && zsh xs_horizon/run_uni_wide.sh
    python3 xs_horizon/stage5_uniwide.py

학습 모집단 = 거래대금 허들(U7: 20일 평균 ≥ 50억, 2회 연속 미달 편출) 통과 전 종목 − 우선주·스팩·관리 (하루 약 620).
피쳐 = 38개 전부, 값은 '그날 유니버스 행 분포에서의 위치'(유니버스 밖 행도 같은 잣대) · 베타·시장평균·업종평균 = 유니버스 기준.
  → 운영에서는 유니버스 종목 데이터만으로 같은 피쳐를 만든다.
고르기 = 유니버스(④ 와 같은 시점 그대로 재구성) 행만 남겨 ENS 순위. 5/15 (테느포트) · 10/30 대조.
비교 = ④ 유니버스로 학습한 판 · 유니버스 동일가중 · 코스피200 · 스윙·유스윙.
다시 만들기 기준 (§19 과 같음): 개발 ENS IC < 0.10 또는 5/15 개발 CAGR < 18%.
산출: out/stage5/uniwide_{ic,metrics,yearly}.csv · tene_nov_uniwide.csv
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
from stage5_highvol import ic_within  # noqa: E402
import stage5_unipit as UP4  # noqa: E402
import diag_tene_nov as DN  # noqa: E402

OUT = HERE / "out"; UW = OUT / "uni_wide"; S5 = OUT / "stage5"; H = 10
INU = pd.read_parquet(UW / "panel.parquet", columns=["date", "ticker", "in_uni"])
INU = INU[INU["in_uni"]][["date", "ticker"]]


def ens_w(tag):
    sfx = "" if tag == "dev" else f"{tag}_"
    a = pd.read_parquet(UW / f"wf_preds_{H}_{sfx}y3.parquet"); b = pd.read_parquet(UW / f"wf_preds_{H}_{sfx}y4.parquet")
    cols = ["LGB_T3", "LGB_T3k"]
    b = b[["date", "ticker"] + cols].rename(columns={c: c + "_y4" for c in cols})
    E = a[["date", "ticker", f"R{H}"] + cols].merge(b, on=["date", "ticker"], how="inner").merge(INU, on=["date", "ticker"])
    cc = cols + [c + "_y4" for c in cols]
    for c in cc:
        E[c + "_p"] = E.groupby("date")[c].rank(pct=True)
    E["ENS"] = E[[c + "_p" for c in cc]].mean(axis=1)
    return E


def main():
    oo = SM.price_matrix(); days = oo.index
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"]); k2 = k2.set_index("Date")
    ko = k2["Open"].reindex(days); k_oo = ko.shift(-1) / ko - 1; k_cc = k2["Close"].pct_change()
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    rows = []
    for nm, get in (("⑤B 넓게 학습 · 유니버스에서 고름", ens_w), ("④ 유니버스로 학습", UP4.ens_up)):
        D = get("dev"); D = D[(D["date"] >= "2019-01-01") & D[f"R{H}"].notna()]
        for sc in ("ENS", "LGB_T3", "LGB_T3k"):
            ic = ic_within(D, sc)
            rows.append({"판": nm, "점수": sc, "하루 종목": round(D.groupby("date").size().mean()), "IC": ic.mean(),
                         "ICIR": ic.mean() / ic.std(), **{str(y): v for y, v in ic.groupby(ic.index.year).mean().items()}})
    T = pd.DataFrame(rows); T.to_csv(S5 / "uniwide_ic.csv", index=False)
    print("=== 개발 구간 IC — 유니버스 안 R10 순위 (2019~2023) ===\n" + T.round(4).to_string(index=False))
    strat, turn = {}, {}
    for N, X in ((5, 15), (10, 30)):
        strat[f"⑤B 테느포트 {N}/{X}"], turn[f"⑤B 테느포트 {N}/{X}"] = UP4.run_chain(ens_w, oo, N, X)
        strat[f"④ 유니버스 학습 {N}/{X}"], turn[f"④ 유니버스 학습 {N}/{X}"] = UP4.run_chain(UP4.ens_up, oo, N, X)
    P = pd.read_parquet(OUT / "uni_pit" / "panel.parquet", columns=["date", "ticker", "vol20", "mcap"])
    mem = P.groupby("date")["ticker"].apply(list); ew = {}
    for i in range(days.get_loc(pd.Timestamp("2019-01-02")), len(days) - 1):
        tk = mem.get(days[i - 1]); ew[days[i]] = np.nan if tk is None else oo.iloc[i][oo.columns.intersection(tk)].mean()
    strat["유니버스 동일가중"] = pd.Series(ew).fillna(0)
    cc = pd.read_csv(S5 / "compare_curves.csv", parse_dates=["date"]).pivot(index="date", columns="판", values="누적")
    for nm in ("스윙포트 (v1.2.3.7 근사)", "유스윙포트 (스윙+⑦)"):
        e = 1 + cc[nm]; strat[nm] = (e / e.shift(1) - 1).fillna(e.iloc[0] - 1)
    rows, yrows = [], []
    for sp, (a, b) in UP4.SPANS.items():
        idx = None
        for s in strat.values():
            ii = s.loc[a:b].index; idx = ii if idx is None else idx.intersection(ii)
        rows.append({"구간": sp, "판": "코스피200 (시가)", **SM.metrics(k_oo.reindex(idx).fillna(0))})
        for nm, s in strat.items():
            s = s.reindex(idx).fillna(0); kb = (k_cc if "스윙" in nm else k_oo).reindex(idx).fillna(0)
            rows.append({"구간": sp, "판": nm, **SM.metrics(s), "K200대비_자산비": (1 + s).prod() / (1 + kb).prod() - 1,
                         "베타": np.cov(s, kb)[0, 1] / kb.var(), "연교체율": turn.get(nm, np.nan)})
            if sp == "전체 2019~":
                for y, sy in s.groupby(s.index.year):
                    yrows.append({"판": nm, "연도": y, "수익": (1 + sy).prod() - 1})
        if sp == "전체 2019~":
            kk = k_oo.reindex(idx).fillna(0)
            for y, sy in kk.groupby(kk.index.year):
                yrows.append({"판": "코스피200", "연도": y, "수익": (1 + sy).prod() - 1})
    M = pd.DataFrame(rows); M.to_csv(S5 / "uniwide_metrics.csv", index=False)
    Y = pd.DataFrame(yrows).pivot(index="판", columns="연도", values="수익"); Y.to_csv(S5 / "uniwide_yearly.csv")
    cols = ["구간", "판", "CAGR", "변동성", "Sharpe", "MDD", "Calmar", "Martin", "K200대비_자산비", "베타", "연교체율"]
    print("\n=== 운용 (순 0.23%) ===\n" + M[cols].round(3).to_string(index=False)); print(Y.round(3).to_string())

    # 보유 성격 · 판정 · 11월 재현
    Ea = pd.concat([ens_w(t)[["date", "ticker", "ENS"]] for t in ("dev", "h1", "h2b")]).drop_duplicates(["date", "ticker"])
    Pc = P.copy(); Pc["mc_p"] = Pc.groupby("date")["mcap"].rank(pct=True)
    t5 = Ea.assign(r=Ea.groupby("date")["ENS"].rank(ascending=False)).query("r <= 5").merge(Pc, on=["date", "ticker"])
    t5 = t5[t5["date"] >= "2019-01-01"]
    print("\n⑤B 상위 5 — 유니버스 안 vol20·시총 백분위 연평균:\n" + t5.groupby(t5["date"].dt.year)[["vol20", "mc_p"]].mean().round(3).to_string())
    ic_dev = float(T[(T["판"].str.startswith("⑤B")) & (T["점수"] == "ENS")]["IC"].iloc[0])
    cagr_dev = float(M[(M["구간"] == "개발 2019~2023") & (M["판"] == "⑤B 테느포트 5/15")]["CAGR"].iloc[0])
    print(f"\n다시 만들기 판정: 개발 IC {ic_dev:.3f} (기준 ≥ 0.10) · 5/15 개발 CAGR {cagr_dev:.1%} (기준 ≥ 18%) → "
          + ("유지" if (ic_dev >= 0.10 and cagr_dev >= 0.18) else "피쳐 구성부터 다시"))
    meta = K.load("meta", columns=["name"]).reset_index()
    names = meta.dropna(subset=["name"]).groupby("ticker")["name"].last().to_dict()
    uset = set(json.load(open(DN.UNIV))["members"])
    # 운영 재현: 11-16 부터는 실제 LLV 명단, 그 전은 재구성 명단. 실제 명단에만 있는 종목은 점수가 없어 빠진다.
    W = pd.read_parquet(UW / "panel.parquet", columns=["date", "ticker"])
    Eh = pd.concat([ens_w(t) for t in ("h1", "h2b")])[["date", "ticker", "ENS"]]
    ev, eq, held = DN.run(Eh[(Eh["date"] >= "2025-10-01") & ((Eh["date"] < "2026-11-16") | Eh["ticker"].isin(uset))], oo, names)
    n = ev[(pd.to_datetime(ev["체결일"]) >= "2026-11-01") & (pd.to_datetime(ev["체결일"]) <= "2026-12-01")]
    n.to_csv(S5 / "tene_nov_uniwide.csv", index=False)
    a_, b_ = pd.Timestamp("2026-11-02"), pd.Timestamp("2026-12-01")
    print(f"\n=== 11월 재현 (⑤B 5/15) === 수익 {eq[eq.index < b_].iloc[-1] / eq[eq.index < a_].iloc[-1] - 1:+.1%}"
          f" · 11-16 실제 명단 중 점수 있는 종목 {len(uset & set(W[W['date'] == '2026-11-16']['ticker']))}/{len(uset)}")
    print(n.to_string(index=False, formatters={"보유수익": lambda v: "" if pd.isna(v) else f"{v:+.1%}",
                                                "보유일": lambda v: "" if pd.isna(v) else f"{int(v)}"}))
    print("데이터 끝 보유:", ", ".join(f"{names.get(t, t)} {r:+.1%}·{d}일" for t, (r, d) in held.items()))


if __name__ == "__main__":
    main()
