# -*- coding: utf-8 -*-
"""xs_horizon/stage5_overlay.py — 5단계 ② 저변동 알파 + 시장 노출 (케인 2026-12-06 "수익 추구형").

    cd korean_mkt_study && python3 xs_horizon/stage5_overlay.py

모델 = 새 모델 (ENS, 10/30, 게이트 없음, 순 0.23%). 시장 노출 두 가지:
  (가) 코스피200 보유 혼합 — 모델 (1−w) + 코스피200 w, 매월 첫 거래일 다시 맞춤 (w = 0·30·50·70·100%).
  (나) 코스피200 선물 덧대기 — 모델 100% 에 선물 명목 k 를 더함: 일수익 = 모델 + k × (코스피200 − 콜금리).
       k = 0.5 · 1.0 고정, 그리고 '베타 1 맞춤' k = 1 − β (β = 전날까지 120일 모델의 코스피200 베타, 0~1 로 자름).
       증거금·롤오버 비용은 넣지 않음 (선물 증거금은 현금 일부를 묶는다 — 실제로는 주식 몫이 조금 줄어든다).
코스피200 = 시가→시가 (지수 복리 = TIGER 200 첫날 매수·끝날 매도, 가격만 — PLAN §14).
구간: 개발 2019~2023 · ① 2024-01~2025-09 · ② 2025-10~ (분기 재학습 b). ①·② 는 이미 연 구간 = 참고.
산출: out/stage5/overlay_{metrics,curves}.csv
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
from stage4_eval import ensemble  # noqa: E402

OUT = HERE / "out"; S5 = OUT / "stage5"; H = 10


def mix_monthly(s, kb, w):
    """두 장부를 매월 첫 거래일에 (1−w):w 로 다시 맞춘다."""
    a, b, out = 1 - w, w, []
    prev_m = None
    for d in s.index:
        if prev_m is not None and d.month != prev_m:
            tot = a + b; a, b = tot * (1 - w), tot * w
        prev_m = d.month
        tot0 = a + b
        a *= 1 + s[d]; b *= 1 + kb[d]
        out.append((a + b) / tot0 - 1)
    return pd.Series(out, index=s.index)


def asset_ratio(s, kb):
    """끝 자산 / 코스피200 끝 자산 − 1, 연율."""
    r = (1 + s).prod() / (1 + kb).prod()
    return r - 1, r ** (252 / len(s)) - 1


def main():
    S5.mkdir(parents=True, exist_ok=True)
    oo = SM.price_matrix()
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(oo.index); k200 = ko.shift(-1) / ko - 1
    er = K.load("ecos_rates", set="indices"); er["date"] = pd.to_datetime(er["date"])
    call = er[er["name"] == "CALL1D"].set_index("date")["rate"].sort_index().reindex(oo.index).ffill() / 100 / 252
    # 구간별 모델 일수익
    runs = {}
    E = pd.read_parquet(OUT / f"wf_preds_{H}_ens.parquet")
    sig = sorted(E.loc[E[f"R{H}"].notna(), "date"].unique())
    rng = oo.index[oo.index.get_loc(sig[0]) + 1 + H: oo.index.get_loc(sig[-1]) + H + 1]
    s, _ = sim_gated(E, oo, "ENS", 0.0023, rng, 10, 30, {}, {})
    runs["개발 2019~2023"] = s.loc["2019-01-01":"2023-12-31"]
    for name, tag in (("① 2024-01~2025-09 (참고)", "h1"), ("② 2025-10~ (참고, b)", "h2b")):
        E = ensemble(tag); sig = sorted(E["date"].unique())
        last = min(oo.index.get_loc(sig[-1]) + 1, len(oo.index) - 2)
        rng = oo.index[oo.index.get_loc(sig[0]) + 1: last + 1]
        runs[name], _ = sim_gated(E, oo, "ENS", 0.0023, rng, 10, 30, {}, {})
    # 전체 이어붙인 판 (개발 → ① → ②) 베타 추정용
    allm = pd.concat(runs.values()).sort_index()
    allm = allm[~allm.index.duplicated()]
    kb_all = k200.reindex(allm.index).fillna(0)
    cov = allm.rolling(120, min_periods=60).cov(kb_all); var = kb_all.rolling(120, min_periods=60).var()
    beta = (cov / var).shift(1).clip(0, 1).fillna(0.5)
    rows, curves = [], []
    for name, s in runs.items():
        kb = k200.reindex(s.index).fillna(0); rf = call.reindex(s.index).fillna(0)
        strat = {"코스피200 보유": kb, "모델 단독": s}
        for w in (0.3, 0.5, 0.7):
            strat[f"(가) 모델 {int((1-w)*100)} + 코스피200 {int(w*100)}"] = mix_monthly(s, kb, w)
        for k in (0.5, 1.0):
            strat[f"(나) 모델 + 선물 {k:.1f}배"] = s + k * (kb - rf)
        kk = 1 - beta.reindex(s.index)
        strat["(나) 모델 + 선물 베타1 맞춤"] = s + kk * (kb - rf)
        for sn, r in strat.items():
            m = SM.metrics(r); ar, ara = asset_ratio(r, kb)
            b = np.cov(r, kb)[0, 1] / kb.var()
            rows.append({"구간": name, "판": sn, **m, "K200대비_자산비": ar, "K200대비_자산비연율": ara, "베타": b,
                         "선물평균배": float(kk.mean()) if "베타1" in sn else np.nan})
            curves.append(pd.DataFrame({"date": r.index, "구간": name, "판": sn, "누적": ((1 + r).cumprod() - 1).values}))
    M = pd.DataFrame(rows); M.to_csv(S5 / "overlay_metrics.csv", index=False)
    pd.concat(curves).to_csv(S5 / "overlay_curves.csv", index=False)
    pd.set_option("display.width", 280); pd.set_option("display.max_columns", 30)
    cols = ["구간", "판", "CAGR", "변동성", "Sharpe", "MDD", "Calmar", "Martin", "K200대비_자산비", "K200대비_자산비연율", "베타", "선물평균배"]
    print(M[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
