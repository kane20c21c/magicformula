# -*- coding: utf-8 -*-
"""xs_horizon/stage5_compare.py — 남은 후보 모델 vs 스윙포트·유스윙포트, 같은 날짜 위 (케인 2026-12-06 "그림자 1~2개 고르게").

    cd korean_mkt_study && python3 xs_horizon/stage5_compare.py

후보 (모두 U300 앙상블 ENS = LGB T3·T3k × 학습 3·4년, 10일, 순 0.23%):
  새 10/30 · 유-새 10/30(⑦ 게이트) · 새 5/15 · 유-새 5/15 · 새 10/30 + 선물 베타1 · 새 5/15 + 선물 베타1
  예측 = 개발(wf_preds_10_ens) → ①(h1, 6개월 재학습) → ②(h2b, 분기 재학습) 이어붙임 (4단계와 같은 판).
  선물 베타1 = 모델 + (1 − β)×(코스피200 − 콜금리), β = 전날까지 120일 모델의 코스피200 베타 (0~1).
스윙·유스윙 = stage3_final 과 같은 연구 엔진(v1.2.3.7 근사, 10×400만) — 2019-01 ~ 2026-12-04 로 다시 굴림. 종가 평가.\n  엔진 데이터를 data/ (2026-06 끝) 대신 data_2015 (새 모델과 같은 정본) 로 바꿔 끝까지 굴린다.
기준: 코스피200 (모델은 시가→시가, 스윙은 종가→종가 — 각자 자기 평가와 같은 기준).
구간: 개발 2019~2023 (깨끗) · ① 2024-01~2025-09 · ② 2025-10~ (참고) · 전체 2019~.
산출: out/stage5/compare_{metrics,yearly,corr}.csv · compare_curves.csv
"""
import sys
from dataclasses import replace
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
import stage3_final as F3  # noqa: E402

OUT = HERE / "out"; S5 = OUT / "stage5"; H = 10
SPANS = {"개발 2019~2023": ("2019-01-01", "2023-12-31"), "① 2024-01~2025-09 (참고)": ("2024-01-01", "2025-09-30"),
         "② 2025-10~ (참고)": ("2025-10-01", "2026-12-31"), "전체 2019~": ("2019-01-01", "2026-12-31")}


def swing_runs(end):
    import backtest as bt
    bt.DATA = KMS / "data_2015"      # 엔진 기본 data/ 는 2026-06-30 까지 — 새 모델과 같은 연구 정본(2015~2026-12)으로
    from r2_yz_s3_portsim import run_backtest2
    from r2_yz_events import rolling_r2_slope
    panel = bt.load_panel(bt.UniverseParams(), bt.VolScaleParams(), end=end)   # 기본 end 2026-06-30 → 끝까지
    ep = bt.EntryParams()
    r2, _ = rolling_r2_slope(np.log(panel.close), 120)
    yzr = bt._yang_zhang(panel.open, panel.high, panel.low, panel.close, 10) / \
        bt._yang_zhang(panel.open, panel.high, panel.low, panel.close, 120)
    not_worst = ~((r2 >= F3.R2_HI) & (yzr < F3.YZR_LO))
    xp = replace(bt.ExitParams(), switch_day=8, vol_linked=False)
    pp = replace(bt.PortfolioParams(), capital_krw=40_000_000.0, max_positions=10, slot_krw=4_000_000.0, max_slots_per_stock=2)
    sw = run_backtest2(panel, ep, xp=xp, pp=pp, start="2019-01-01", end=end, signal_mask=not_worst)
    h = pd.read_parquet(KMS.parent / "output" / "market_layer" / "regime_history.parquet"); h.index = pd.to_datetime(h.index)
    hold_sig = h["p7"].reindex(panel.dates).fillna(True).astype(bool)
    gate_cash_day = (~hold_sig).shift(1).fillna(False).to_numpy()
    mask = not_worst & pd.DataFrame(np.repeat(hold_sig.to_numpy()[:, None], len(panel.tickers), axis=1),
                                    index=panel.dates, columns=panel.tickers)

    def gated_stop(pz, i, xp_):
        return np.inf if gate_cash_day[i] else bt._stop_line(pz, i, xp_)

    us = run_backtest2(panel, ep, xp=xp, pp=pp, start="2019-01-01", end=end, signal_mask=mask, stop_fn=gated_stop)
    out = {}
    for nm, res in (("스윙포트 (v1.2.3.7 근사)", sw), ("유스윙포트 (스윙+⑦)", us)):
        r = res["equity"]["equity"].pct_change().fillna(0); r.index = pd.to_datetime(r.index)
        tr = res["trades"]
        out[nm] = (r, {"평균보유일": tr.loc[tr.side == "SELL", "hold_days"].mean(),
                       "투자비중": (res["equity"]["mv"] / res["equity"]["equity"]).mean(),
                       "연매수건수": (tr.side == "BUY").sum() / (len(r) / 252)})
    return out


def model_runs(oo, cash_day, k200, call):
    days = oo.index
    preds = [("dev", pd.read_parquet(OUT / f"wf_preds_{H}_ens.parquet"))] + [(t, ensemble(t)) for t in ("h1", "h2b")]
    out = {}
    for N, X in ((10, 30), (5, 15)):
        for gname, cd in (("", {}), ("유-", cash_day)):
            parts, tvs = [], []
            for tag, E in preds:
                st = sorted(E.loc[E[f"R{H}"].notna(), "date"].unique()) if tag == "dev" else sorted(E["date"].unique())
                if tag == "dev":
                    rng = days[days.get_loc(st[0]) + 1 + H: days.get_loc(st[-1]) + H + 1]
                else:
                    lt = min(days.get_loc(st[-1]) + 1, len(days) - 2)
                    rng = days[days.get_loc(st[0]) + 1: lt + 1]
                s, tv = sim_gated(E, oo, "ENS", 0.0023, rng, N, X, cd, {})
                parts.append(s.loc[:"2023-12-31"] if tag == "dev" else s); tvs.append(tv)
            s = pd.concat(parts); s = s[~s.index.duplicated()].loc["2019-01-01":]
            out[f"{gname}새 {N}/{X}"] = (s, {"연교체율": float(np.mean(tvs))})
    for N, X in ((10, 30), (5, 15)):
        s = out[f"새 {N}/{X}"][0]
        kb = k200.reindex(s.index).fillna(0); rf = call.reindex(s.index).fillna(0)
        beta = (s.rolling(120, min_periods=60).cov(kb) / kb.rolling(120, min_periods=60).var()).shift(1).clip(0, 1).fillna(0.5)
        out[f"새 {N}/{X} + 선물 베타1"] = (s + (1 - beta) * (kb - rf), {"연교체율": out[f"새 {N}/{X}"][1]["연교체율"],
                                                                      "선물평균배": float((1 - beta).mean())})
    return out


def main():
    S5.mkdir(parents=True, exist_ok=True)
    oo = SM.price_matrix()
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"]); k2 = k2.set_index("Date")
    ko = k2["Open"].reindex(oo.index); k_oo = ko.shift(-1) / ko - 1
    k_cc = k2["Close"].pct_change()
    er = K.load("ecos_rates", set="indices"); er["date"] = pd.to_datetime(er["date"])
    call = er[er["name"] == "CALL1D"].set_index("date")["rate"].sort_index().reindex(oo.index).ffill() / 100 / 252
    hh = pd.read_parquet(KMS.parent / "output" / "market_layer" / "regime_history.parquet"); hh.index = pd.to_datetime(hh.index)
    cash_day = (hh["p7"].reindex(oo.index).shift(1) == False).to_dict()      # noqa: E712
    runs = model_runs(oo, cash_day, k_oo, call)
    print("모델 완료", flush=True)
    end = str(oo.index[-2].date())
    runs.update(swing_runs(end))
    print("스윙 완료", flush=True)
    rows, yrows, curves = [], [], []
    for sp, (a, b) in SPANS.items():
        idx = None
        for s, _ in runs.values():
            ii = s.loc[a:b].index; idx = ii if idx is None else idx.intersection(ii)
        for kname, kser in (("코스피200 (시가 기준)", k_oo), ("코스피200 (종가 기준)", k_cc)):
            rows.append({"구간": sp, "판": kname, **SM.metrics(kser.reindex(idx).fillna(0))})
        for nm, (s, inf) in runs.items():
            s = s.reindex(idx).fillna(0)
            kb = (k_cc if "스윙" in nm else k_oo).reindex(idx).fillna(0)
            rows.append({"구간": sp, "판": nm, **SM.metrics(s), "K200대비_자산비": (1 + s).prod() / (1 + kb).prod() - 1,
                         "베타": np.cov(s, kb)[0, 1] / kb.var(), **inf})
            if sp == "전체 2019~":
                for y, sy in s.groupby(s.index.year):
                    yrows.append({"판": nm, "연도": y, "수익": (1 + sy).prod() - 1, "MDD": SM.metrics(sy)["MDD"]})
                curves.append(pd.DataFrame({"date": s.index, "판": nm, "누적": ((1 + s).cumprod() - 1).values}))
        if sp == "전체 2019~":
            for kname, kser in (("코스피200", k_cc),):
                kk = kser.reindex(idx).fillna(0)
                for y, sy in kk.groupby(kk.index.year):
                    yrows.append({"판": kname, "연도": y, "수익": (1 + sy).prod() - 1, "MDD": SM.metrics(sy)["MDD"]})
            D = pd.DataFrame({nm: s.reindex(idx).fillna(0) for nm, (s, _) in runs.items()})
    M = pd.DataFrame(rows); M.to_csv(S5 / "compare_metrics.csv", index=False)
    Y = pd.DataFrame(yrows); Y.to_csv(S5 / "compare_yearly.csv", index=False)
    pd.concat(curves).to_csv(S5 / "compare_curves.csv", index=False)
    mo = (1 + D).groupby(D.index.to_period("M")).prod() - 1
    C = pd.concat({"일별": D.corr(), "월별": mo.corr()}); C.to_csv(S5 / "compare_corr.csv")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
    cols = ["구간", "판", "CAGR", "변동성", "Sharpe", "Sortino", "MDD", "Calmar", "Martin", "Omega", "최악달", "K200대비_자산비", "베타",
            "연교체율", "선물평균배", "평균보유일", "투자비중", "연매수건수"]
    print(M[[c for c in cols if c in M.columns]].round(3).to_string(index=False))
    print(Y.pivot(index="판", columns="연도", values="수익").round(3).to_string())
    print(Y.pivot(index="판", columns="연도", values="MDD").round(3).to_string())
    print(C.round(2).to_string())


if __name__ == "__main__":
    main()
