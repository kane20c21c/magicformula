# -*- coding: utf-8 -*-
"""xs_horizon/stage5_unipit.py — 5단계 ④ 테느포트를 '시점 그대로 유니버스' 위에서 다시 (케인 2026-12-06 "(가) 전체 피쳐").

    cd korean_mkt_study && python3 xs_horizon/build_panel.py --univ uni_pit && zsh xs_horizon/run_uni_pit.sh
    python3 xs_horizon/stage5_unipit.py

모집단 = 와이드버스(연 1회: 전년 말 시총 ≥ 1조 & 전년 일평균 거래대금 ≥ 50억, 누적) ∩ U7(만기 주 금요일 점검,
  20일 평균 거래대금 ≥ 50억, 2회 연속 미달 편출) − 우선주·스팩·관리. 피쳐 38개 전부, 백분위·베타 = 그날 유니버스 안.
점수 = LGB T3·T3k × 학습 3·4년 백분위 평균 (4단계와 같은 일정: 개발 → ① 6개월 → ② 분기).
비교: U300 판(같은 일정) · 유니버스 동일가중 · 코스피200 · 스윙·유스윙(compare_curves.csv 재사용).
다시 만들기 기준 (케인 승인, 결과 보기 전): 개발 구간 ENS IC < 0.10 또는 테느포트 5/15 개발 CAGR < 18% → 피쳐 구성부터 다시.
산출: out/stage5/unipit_{metrics,yearly,ic,overlap}.csv · tene_nov_unipit.csv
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
from stage3_gate import sim_gated  # noqa: E402
from stage4_eval import ensemble as ens_u300  # noqa: E402
from stage5_highvol import ic_within  # noqa: E402
import diag_tene_nov as DN  # noqa: E402

OUT = HERE / "out"; UP = OUT / "uni_pit"; S5 = OUT / "stage5"; H = 10
SPANS = {"개발 2019~2023": ("2019-01-01", "2023-12-31"), "① 2024-01~2025-09 (참고)": ("2024-01-01", "2025-09-30"),
         "② 2025-10~ (참고)": ("2025-10-01", "2026-12-31"), "전체 2019~": ("2019-01-01", "2026-12-31")}


def ens_up(tag):
    sfx = "" if tag == "dev" else f"{tag}_"
    a = pd.read_parquet(UP / f"wf_preds_{H}_{sfx}y3.parquet"); b = pd.read_parquet(UP / f"wf_preds_{H}_{sfx}y4.parquet")
    cols = ["LGB_T3", "LGB_T3k"]
    b = b[["date", "ticker"] + cols].rename(columns={c: c + "_y4" for c in cols})
    E = a[["date", "ticker", f"R{H}", f"T1_{H}"] + cols].merge(b, on=["date", "ticker"], how="inner")
    cc = cols + [c + "_y4" for c in cols]
    for c in cc:
        E[c + "_p"] = E.groupby("date")[c].rank(pct=True)
    E["ENS"] = E[[c + "_p" for c in cc]].mean(axis=1)
    return E


def run_chain(get, oo, N, X):
    days = oo.index; parts = []; tvs = []
    for tag in ("dev", "h1", "h2b"):
        E = get(tag)
        st = sorted(E.loc[E[f"R{H}"].notna(), "date"].unique()) if tag == "dev" else sorted(E["date"].unique())
        if tag == "dev":
            rng = days[days.get_loc(st[0]) + 1 + H: days.get_loc(st[-1]) + H + 1]
        else:
            lt = min(days.get_loc(st[-1]) + 1, len(days) - 2); rng = days[days.get_loc(st[0]) + 1: lt + 1]
        s, tv = sim_gated(E, oo, "ENS", 0.0023, rng, N, X, {}, {})
        parts.append(s.loc[:"2023-12-31"] if tag == "dev" else s); tvs.append(tv)
    s = pd.concat(parts); return s[~s.index.duplicated()].loc["2019-01-01":], float(np.mean(tvs))


def main():
    S5.mkdir(parents=True, exist_ok=True)
    oo = SM.price_matrix(); days = oo.index
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"]); k2 = k2.set_index("Date")
    ko = k2["Open"].reindex(days); k_oo = ko.shift(-1) / ko - 1; k_cc = k2["Close"].pct_change()
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    # ── IC: 유니버스 판 vs U300 판 (개발, 그날 자기 모집단 안 R10 순위) · 단일 피쳐 누출 점검 ──────
    Eu = ens_up("dev"); Eo = pd.read_parquet(OUT / f"wf_preds_{H}_ens.parquet")
    rows = []
    for nm, D in (("유니버스 판", Eu), ("U300 판", Eo)):
        D = D[(D["date"] >= "2019-01-01") & D[f"R{H}"].notna()]
        for sc in ("ENS", "LGB_T3", "LGB_T3k"):
            ic = ic_within(D, sc)
            rows.append({"판": nm, "점수": sc, "IC": ic.mean(), "ICIR": ic.mean() / ic.std(),
                         **{str(y): v for y, v in ic.groupby(ic.index.year).mean().items()}})
    T = pd.DataFrame(rows); T.to_csv(S5 / "unipit_ic.csv", index=False)
    print("=== 개발 구간 IC (2019~2023) ===\n" + T.round(4).to_string(index=False))
    feats = [f for g in json.load(open(UP / "features.json"))[str(H)].values() for f in g]
    P = pd.read_parquet(UP / "panel.parquet"); Pd = P[(P["date"] <= "2023-12-31") & P[f"R{H}"].notna()]
    fic = pd.Series({f: ic_within(Pd, f).mean() for f in feats}).sort_values(key=abs, ascending=False)
    print("단일 피쳐 |IC| 상위 8 (누출 점검 |IC| ≥ 0.15):", ", ".join(f"{k} {v:+.3f}" for k, v in fic.head(8).items()))


    # ── 운용 비교 ───────────────────────────────────────────────────────
    strat, turn = {}, {}
    for N, X in ((5, 15), (10, 30)):
        strat[f"테느포트 유니버스 {N}/{X}"], turn[f"테느포트 유니버스 {N}/{X}"] = run_chain(ens_up, oo, N, X)
        strat[f"테느포트 U300 {N}/{X}"], turn[f"테느포트 U300 {N}/{X}"] = run_chain(
            lambda t: pd.read_parquet(OUT / f"wf_preds_{H}_ens.parquet") if t == "dev" else ens_u300(t), oo, N, X)
    mem = P.groupby("date")["ticker"].apply(list)
    ew = {}
    for i in range(days.get_loc(pd.Timestamp("2019-01-02")), len(days) - 1):
        tk = mem.get(days[i - 1]); ew[days[i]] = np.nan if tk is None else oo.iloc[i][oo.columns.intersection(tk)].mean()
    strat["유니버스 동일가중"] = pd.Series(ew).fillna(0)
    cc = pd.read_csv(S5 / "compare_curves.csv", parse_dates=["date"]).pivot(index="date", columns="판", values="누적")
    for nm in ("스윙포트 (v1.2.3.7 근사)", "유스윙포트 (스윙+⑦)"):
        e = 1 + cc[nm]; strat[nm] = (e / e.shift(1) - 1).fillna(e.iloc[0] - 1)
    rows, yrows = [], []
    for sp, (a, b) in SPANS.items():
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
    M = pd.DataFrame(rows); M.to_csv(S5 / "unipit_metrics.csv", index=False)
    Y = pd.DataFrame(yrows).pivot(index="판", columns="연도", values="수익"); Y.to_csv(S5 / "unipit_yearly.csv")
    cols = ["구간", "판", "CAGR", "변동성", "Sharpe", "MDD", "Calmar", "Martin", "K200대비_자산비", "베타", "연교체율"]
    print("\n=== 운용 (순 0.23%) ===\n" + M[cols].round(3).to_string(index=False)); print(Y.round(3).to_string())


    # ── 종목 겹침 · 보유 성격 ─────────────────────────────────────────────
    Eall_u = pd.concat([ens_up(t)[["date", "ticker", "ENS"]] for t in ("dev", "h1", "h2b")]).drop_duplicates(["date", "ticker"])
    Eall_o = pd.concat([Eo[["date", "ticker", "ENS"]]] + [ens_u300(t)[["date", "ticker", "ENS"]] for t in ("h1", "h2b")]).drop_duplicates(["date", "ticker"])
    top = lambda E: E.assign(r=E.groupby("date")["ENS"].rank(ascending=False, method="first")).query("r <= 5").groupby("date")["ticker"].apply(set)  # noqa: E731
    tu, to = top(Eall_u[Eall_u["date"] >= "2019-01-01"]), top(Eall_o[Eall_o["date"] >= "2019-01-01"])
    j = pd.concat({"u": tu, "o": to}, axis=1).dropna()
    ov = j.apply(lambda r: len(r["u"] & r["o"]) / 5, axis=1)
    O = ov.groupby(ov.index.year).mean(); O.to_csv(S5 / "unipit_overlap.csv")
    print("\n상위 5 겹침 비율 (유니버스 판 vs U300 판), 연평균:", {int(k): round(v, 2) for k, v in O.items()})
    Pc = P[["date", "ticker", "vol20", "mcap"]].copy(); Pc["mc_p"] = Pc.groupby("date")["mcap"].rank(pct=True)
    t5 = Eall_u.assign(r=Eall_u.groupby("date")["ENS"].rank(ascending=False)).query("r <= 5").merge(Pc, on=["date", "ticker"])
    print("유니버스 판 상위 5 — 유니버스 안 vol20·시총 백분위 연평균:\n" + t5.groupby(t5["date"].dt.year)[["vol20", "mc_p"]].mean().round(3).to_string())
    # ── 다시 만들기 판정 ─────────────────────────────────────────────────
    ic_dev = float(T[(T["판"] == "유니버스 판") & (T["점수"] == "ENS")]["IC"].iloc[0])
    cagr_dev = float(M[(M["구간"] == "개발 2019~2023") & (M["판"] == "테느포트 유니버스 5/15")]["CAGR"].iloc[0])
    print(f"\n다시 만들기 판정: 개발 IC {ic_dev:.3f} (기준 ≥ 0.10) · 5/15 개발 CAGR {cagr_dev:.1%} (기준 ≥ 18%) → "
          + ("유지" if (ic_dev >= 0.10 and cagr_dev >= 0.18) else "피쳐 구성부터 다시"))
    # ── 11월 재현: 실제 LLV 유니버스 명단(11-16) 으로 제약 ──────────────────
    meta = K.load("meta", columns=["name"]).reset_index()
    names = meta.dropna(subset=["name"]).groupby("ticker")["name"].last().to_dict()
    uset = set(json.load(open(DN.UNIV))["members"])
    Eh = pd.concat([ens_up("h1"), ens_up("h2b")])[["date", "ticker", "ENS"]]
    Eh = Eh[Eh["ticker"].isin(uset) | (Eh["date"] < "2026-11-16")]
    ev, eq, held = DN.run(Eh[Eh["date"] >= "2025-10-01"], oo, names)
    n = ev[(pd.to_datetime(ev["체결일"]) >= "2026-11-01") & (pd.to_datetime(ev["체결일"]) <= "2026-12-01")]
    n.to_csv(S5 / "tene_nov_unipit.csv", index=False)
    a_, b_ = pd.Timestamp("2026-11-02"), pd.Timestamp("2026-12-01")
    print(f"\n=== 11월 재현 (유니버스 판, 11-16 부터 실제 명단) === 수익 {eq[eq.index < b_].iloc[-1] / eq[eq.index < a_].iloc[-1] - 1:+.1%}")
    print(n.to_string(index=False, formatters={"보유수익": lambda v: "" if pd.isna(v) else f"{v:+.1%}",
                                                "보유일": lambda v: "" if pd.isna(v) else f"{int(v)}"}))
    print("데이터 끝 보유:", ", ".join(f"{names.get(t, t)} {r:+.1%}·{d}일" for t, (r, d) in held.items()))


if __name__ == "__main__":
    main()
