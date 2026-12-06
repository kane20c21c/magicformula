# -*- coding: utf-8 -*-
"""xs_horizon/stage4_eval.py — 4단계 확인 구간 평가 (PLAN §13 사전 등록 그대로, 2026-12-06).

    cd korean_mkt_study && python3 xs_horizon/stage4_eval.py

입력: out/wf_preds_10_{h1|h2a|h2b}_y{3|4}.parquet (walkforward.py --tag ...)
판: 주력 = 유-새 모델(ENS = T3·T3k × 3·4년, 10/30, ⑦ 게이트) · 대조 = 새 모델(게이트 없음) · ENS+T2 게이트 있음/없음.
구간: ① h1 2024-01 ~ 2025-09 (6개월 재학습) · ② h2a 2025-10 ~ (고정) · ② h2b 2025-10 ~ (분기 재학습).
판정 (주력, 순0.23%): ① K200 대비 CAGR > 0 그리고 MDD 가 코스피200 MDD 보다 얕음 → 통과.
                      ② (b) K200 대비 CAGR > 0 → '운영 후보', 아니면 '보류'.
산출: out/stage4/{metrics,quarterly,curves}.csv · verdict.md
"""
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

OUT = HERE / "out"; S4 = OUT / "stage4"; H = 10
PERIODS = {"① 정상 2024-01~2025-09 (6개월 재학습)": "h1", "② 고변동 2025-10~ (a) 고정 모델": "h2a",
           "② 고변동 2025-10~ (b) 분기 재학습": "h2b"}


def ensemble(tag):
    a = pd.read_parquet(OUT / f"wf_preds_{H}_{tag}_y3.parquet", columns=["date", "ticker", f"R{H}", "LGB_T2", "LGB_T3", "LGB_T3k"])
    b = pd.read_parquet(OUT / f"wf_preds_{H}_{tag}_y4.parquet", columns=["date", "ticker", "LGB_T2", "LGB_T3", "LGB_T3k"])
    b = b.rename(columns={c: c + "_y4" for c in ["LGB_T2", "LGB_T3", "LGB_T3k"]})
    E = a.merge(b, on=["date", "ticker"], how="inner")
    for c in ["LGB_T2", "LGB_T3", "LGB_T3k", "LGB_T2_y4", "LGB_T3_y4", "LGB_T3k_y4"]:
        E[c + "_p"] = E.groupby("date")[c].rank(pct=True)
    E["ENS"] = E[["LGB_T3_p", "LGB_T3k_p", "LGB_T3_y4_p", "LGB_T3k_y4_p"]].mean(axis=1)
    E["ENS_T2"] = E[["LGB_T2_p", "LGB_T3_p", "LGB_T3k_p", "LGB_T2_y4_p", "LGB_T3_y4_p", "LGB_T3k_y4_p"]].mean(axis=1)
    return E


def main():
    S4.mkdir(parents=True, exist_ok=True)
    oo = SM.price_matrix()
    h = pd.read_parquet(KMS.parent / "output" / "market_layer" / "regime_history.parquet"); h.index = pd.to_datetime(h.index)
    cash_day = (h["p7"].reindex(oo.index).shift(1) == False).to_dict()   # noqa: E712
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(oo.index); k200 = ko.shift(-1) / ko - 1
    rows, qrows, curves, verdict = [], [], [], ["# 4단계 확인 구간 판정 (PLAN §13 사전 등록)", ""]
    for pname, tag in PERIODS.items():
        E = ensemble(tag)
        sig = sorted(E["date"].unique())
        last = min(oo.index.get_loc(sig[-1]) + 1, len(oo.index) - 2)       # 마지막 날의 다음 시가가 있는 날까지
        rng = oo.index[oo.index.get_loc(sig[0]) + 1: last + 1]
        kb = k200.reindex(rng).fillna(0)
        cs = pd.Series(cash_day).reindex(rng).fillna(False)
        mk = SM.metrics(kb)
        rows.append({"구간": pname, "판": "코스피200", "비용": "-", **mk, "K200대비CAGR": np.nan, "⑦현금일": np.nan})
        for label, col, gate in [("유-새 모델 (주력)", "ENS", True), ("새 모델 (대조)", "ENS", False),
                                 ("ENS+T2 ⑦ (대조)", "ENS_T2", True), ("ENS+T2 (대조)", "ENS_T2", False)]:
            for ck, rt in (("023", 0.0023), ("043", 0.0043)):
                s, tv = sim_gated(E, oo, col, rt, rng, 10, 30, cash_day if gate else {}, {})
                m = SM.metrics(s); x = SM.metrics(s - kb)
                rows.append({"구간": pname, "판": label, "비용": ck, **m, "K200대비CAGR": x["CAGR"], "K200대비Sharpe": x["Sharpe"],
                             "K200대비MDD": x["MDD"], "연교체율": tv, "⑦현금일": float(cs.mean()) if gate else 0.0})
                if ck == "023":
                    q = (1 + s).groupby(s.index.to_period("Q")).prod() - 1
                    qk = (1 + kb).groupby(kb.index.to_period("Q")).prod() - 1
                    for qq in q.index:
                        qrows.append({"구간": pname, "판": label, "분기": str(qq), "수익": q[qq], "코스피200": qk[qq]})
                    curves.append(pd.DataFrame({"date": s.index, "구간": tag, "판": label, "누적": ((1 + s).cumprod() - 1).values}))
                    if label.startswith("유-새"):
                        ok_ret, ok_mdd = x["CAGR"] > 0, m["MDD"] > mk["MDD"]
                        if tag == "h1":
                            v = "통과" if (ok_ret and ok_mdd) else "불통과"
                            verdict += [f"## ①  {v}", f"- K200 대비 CAGR {x['CAGR']:+.1%} ({'>0' if ok_ret else '≤0'}) · MDD {m['MDD']:.1%} vs 코스피200 {mk['MDD']:.1%} ({'얕음' if ok_mdd else '깊거나 같음'})", ""]
                        elif tag == "h2b":
                            v = "운영 후보" if ok_ret else "보류"
                            verdict += [f"## ② (b) 분기 재학습  {v}", f"- K200 대비 CAGR {x['CAGR']:+.1%} · MDD {m['MDD']:.1%} vs 코스피200 {mk['MDD']:.1%}", ""]
                        else:
                            verdict += [f"## ② (a) 고정 모델 (보고만)", f"- K200 대비 CAGR {x['CAGR']:+.1%} · MDD {m['MDD']:.1%} vs 코스피200 {mk['MDD']:.1%}", ""]
        curves.append(pd.DataFrame({"date": kb.index, "구간": tag, "판": "코스피200", "누적": ((1 + kb).cumprod() - 1).values}))
        print(pname, "완료", flush=True)
    M = pd.DataFrame(rows); M.to_csv(S4 / "metrics.csv", index=False)
    Q = pd.DataFrame(qrows); Q.to_csv(S4 / "quarterly.csv", index=False)
    pd.concat(curves).to_csv(S4 / "curves.csv", index=False)
    (S4 / "verdict.md").write_text("\n".join(verdict), encoding="utf-8")
    pd.set_option("display.width", 280); pd.set_option("display.max_columns", 30)
    cols = ["구간", "판", "비용", "CAGR", "변동성", "Sharpe", "Sortino", "MDD", "Calmar", "Ulcer", "Martin", "Omega", "K200대비CAGR", "K200대비Sharpe", "연교체율", "⑦현금일"]
    print(M[cols].round(3).to_string(index=False))
    print(Q.pivot_table(index=["구간", "판"], columns="분기", values="수익").round(3).to_string())
    print(Q.groupby(["구간", "분기"])["코스피200"].first().round(3).to_string())
    print("\n".join(verdict))


if __name__ == "__main__":
    main()
