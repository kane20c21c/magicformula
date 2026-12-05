# -*- coding: utf-8 -*-
"""xs_horizon/stage3_final.py — 제안 모델 추정 + 같은 기간 스윙포트·유스윙포트 비교 (케인 2026-12-05 밤, 개발 구간만).

    cd korean_mkt_study && python3 xs_horizon/stage3_final.py

제안 모델 (PLAN §12 3단계 추가 점검 뒤 클로이 추천)
  10일 · B 방식(장부 하나) · 버퍼 10/30 (비교로 20/40)
  점수 = 앙상블: LGB_T3 · LGB_T3k × 학습 3년·4년 의 '같은 날 백분위' 평균 (2018 은 4년판이 없어 3년판 둘만)
스윙 (연구 엔진 r2_yz_s3_portsim.run_backtest2 — 운영 v1.2.3.7 근사)
  유니버스 4조·외인 30% 월별 · W1 신호 + R²·YZR 제외(R² ≥ 0.701 & YZR(10/120) < 0.885 → 안 삼)
  손절 4분기, 전환 D+9, 변동배율 끔 · D+6 검사 없음 · 10슬롯 × 400만(자본 4,000만, 종목당 2슬롯까지)
  ⚠ 운영 v1.2.3.8 의 '종가 확인 → 익일 시가' 손절은 이 엔진에 없다 — 장중 저가 감지(선 도달 시 선가 × 99.5%)로 근사.
유스윙 = 스윙 + ⑦(통일장 C2+갭쇼크) 게이트: 전날 ⑦ = 현금이면 다음 날 시가에 전량 매도(×99.5%)·매수 없음, 보유면 스윙 그대로.
  ⑦ = MagicFormula/output/market_layer/regime_history.parquet 의 p7 (유효 2016-04-22~, 읽기만).
기간: 2018-01 ~ 2023-12 (새 모델 학습 3년판 검증 구간) · 2019~2023 도 따로. 모두 같은 날짜 위에서 지표를 낸다.
산출: out/stage3/final_{metrics,yearly,corr}.csv · final_curves.csv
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
from stage3_qa import sim_book  # noqa: E402

OUT = HERE / "out"; S3 = OUT / "stage3"
H = 10
R2_HI, YZR_LO = 0.701, 0.885      # 운영 strategy_reference 상수 (MagicFormula CLAUDE.md 스윙 v1.2.3.4)


def ensemble():
    a = pd.read_parquet(OUT / f"wf_preds_{H}_y3.parquet", columns=["date", "ticker", f"R{H}", "LGB_T3", "LGB_T3k"])
    b = pd.read_parquet(OUT / f"wf_preds_{H}_y4.parquet", columns=["date", "ticker", "LGB_T3", "LGB_T3k"])
    b = b.rename(columns={"LGB_T3": "LGB_T3_y4", "LGB_T3k": "LGB_T3k_y4"})
    E = a.merge(b, on=["date", "ticker"], how="left")
    comps = ["LGB_T3", "LGB_T3k", "LGB_T3_y4", "LGB_T3k_y4"]
    for c in comps:
        E[c + "_p"] = E.groupby("date")[c].rank(pct=True)
    E["ENS"] = E[[c + "_p" for c in comps]].mean(axis=1, skipna=True)
    E["ENS_y3"] = E[["LGB_T3_p", "LGB_T3k_p"]].mean(axis=1)
    E.to_parquet(OUT / f"wf_preds_{H}_ens.parquet", index=False)
    return E


def swing_runs():
    import backtest as bt
    from r2_yz_s3_portsim import run_backtest2
    from r2_yz_events import rolling_r2_slope
    panel = bt.load_panel(bt.UniverseParams(), bt.VolScaleParams())
    ep = bt.EntryParams()
    r2, _ = rolling_r2_slope(np.log(panel.close), 120)
    yzr = bt._yang_zhang(panel.open, panel.high, panel.low, panel.close, 10) / \
        bt._yang_zhang(panel.open, panel.high, panel.low, panel.close, 120)
    not_worst = ~((r2 >= R2_HI) & (yzr < YZR_LO))
    xp = replace(bt.ExitParams(), switch_day=8, vol_linked=False)
    pp = replace(bt.PortfolioParams(), capital_krw=40_000_000.0, max_positions=10, slot_krw=4_000_000.0, max_slots_per_stock=2)
    sw = run_backtest2(panel, ep, xp=xp, pp=pp, start="2018-01-01", end="2023-12-31", signal_mask=not_worst)
    h = pd.read_parquet(KMS.parent / "output" / "market_layer" / "regime_history.parquet")
    h.index = pd.to_datetime(h.index)
    assert "p7" in h.columns, h.columns
    p7 = h["p7"].reindex(panel.dates)
    hold_sig = p7.fillna(True).astype(bool)                      # 그날 판정 = 다음 날 행동 (결측 = 막지 않음, 유효 2016-04~ 라 이 기간엔 없음)
    gate_cash_day = (~hold_sig).shift(1).fillna(False).to_numpy()  # i 일 시가에 현금이어야 하나 = i−1 일 판정
    mask = not_worst & pd.DataFrame(np.repeat(hold_sig.to_numpy()[:, None], len(panel.tickers), axis=1),
                                    index=panel.dates, columns=panel.tickers)

    def gated_stop(pz, i, xp_):
        if gate_cash_day[i]:
            return np.inf                                        # 시가에 전량 (엔진: min(시가, 선) × (1−0.5%))
        return bt._stop_line(pz, i, xp_)

    us = run_backtest2(panel, ep, xp=xp, pp=pp, start="2018-01-01", end="2023-12-31", signal_mask=mask, stop_fn=gated_stop)
    cash_share = float((~hold_sig).loc["2018-01-01":"2023-12-31"].mean())
    return sw, us, cash_share


def main():
    S3.mkdir(parents=True, exist_ok=True)
    oo = SM.price_matrix()
    E = ensemble()
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"]); k2 = k2.set_index("Date")
    ko = k2["Open"].reindex(oo.index); k200_oo = ko.shift(-1) / ko - 1
    kc = k2["Close"].pct_change()
    P = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker", "mcap"]); P = P[P["date"] <= "2023-12-31"]
    from stage3_sim import bench_cw
    bcw = bench_cw(P, oo)
    sig = sorted(E.loc[E[f"R{H}"].notna(), "date"].unique())
    rng = oo.index[oo.index.get_loc(sig[0]) + 1 + H: oo.index.get_loc(sig[-1]) + H + 1]
    series, info = {}, {}
    for name, col, N, X in [("새모델 앙상블 10/30", "ENS", 10, 30), ("새모델 앙상블 20/40", "ENS", 20, 40),
                            ("참고: LGB_T3 3년 10/30", "LGB_T3", 10, 30)]:
        for ck, rt in (("023", 0.0023), ("043", 0.0043)):
            s, inf, _ = sim_book(E, oo, col, rt, rng, N, X)
            series[f"{name} · 순{ck}"] = s; info[f"{name} · 순{ck}"] = inf
    sw, us, cash_share = swing_runs()
    for name, res in (("스윙 (v1.2.3.7 근사)", sw), ("유스윙 (스윙+⑦)", us)):
        eq = res["equity"]["equity"]
        r = eq.pct_change().fillna(0); r.index = pd.to_datetime(r.index)
        series[name] = r
        tr = res["trades"]; s_ = tr[tr.side == "SELL"]
        inv = (res["equity"]["mv"] / res["equity"]["equity"]).mean()
        info[name] = {"연교체율": np.nan, "평균보유일": s_["hold_days"].mean(), "투자비중": inv, "매수건수": int((tr.side == "BUY").sum())}
    info["유스윙 (스윙+⑦)"]["⑦현금일비율"] = cash_share
    # 새 모델(시가→시가 날짜)과 스윙(종가 평가)을 같은 날짜 축에 — 날짜 교집합
    rows, yrows = [], []
    for per, (a, b) in {"2018~2023": ("2018-01-01", "2023-12-31"), "2019~2023": ("2019-01-01", "2023-12-31")}.items():
        idx = None
        for s in series.values():
            ii = s.loc[a:b].index
            idx = ii if idx is None else idx.intersection(ii)
        kb_oo = k200_oo.reindex(idx).fillna(0); kb_c = kc.reindex(idx).fillna(0); cw = bcw.reindex(idx).fillna(0)
        rows.append({"기간": per, "전략": "코스피200", **SM.metrics(kb_c)})
        for name, s in series.items():
            s = s.reindex(idx).fillna(0)
            kb = kb_c if name.startswith(("스윙", "유스윙")) else kb_oo     # 스윙은 종가 평가 → 코스피200 도 종가 기준
            d = {"기간": per, "전략": name, **SM.metrics(s)}
            mk = SM.metrics(s - kb)
            d.update({"K200대비CAGR": mk["CAGR"], "K200대비Sharpe": mk["Sharpe"], "K200대비MDD": mk["MDD"],
                      "U300시총가중대비CAGR": SM.metrics(s - cw)["CAGR"], **info.get(name, {})})
            rows.append(d)
            if per == "2018~2023":
                for y, sy in s.groupby(s.index.year):
                    yrows.append({"전략": name, "연도": y, "수익": (1 + sy).prod() - 1, "코스피200": (1 + kb.reindex(sy.index)).prod() - 1})
    M = pd.DataFrame(rows); M.to_csv(S3 / "final_metrics.csv", index=False)
    Y = pd.DataFrame(yrows); Y.to_csv(S3 / "final_yearly.csv", index=False)
    idx = None
    for s in series.values():
        idx = s.loc["2018-01-01":"2023-12-31"].index if idx is None else idx.intersection(s.loc["2018-01-01":"2023-12-31"].index)
    D = pd.DataFrame({k: v.reindex(idx).fillna(0) for k, v in series.items() if "순043" not in k})
    mo = (1 + D).groupby(D.index.to_period("M")).prod() - 1
    C = pd.concat({"일별": D.corr(), "월별": mo.corr()})
    C.to_csv(S3 / "final_corr.csv")
    cur = (1 + D).cumprod() - 1; cur["코스피200(종가)"] = (1 + kc.reindex(idx).fillna(0)).cumprod() - 1
    cur.to_csv(S3 / "final_curves.csv")
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    show = ["기간", "전략", "CAGR", "변동성", "Sharpe", "Sortino", "MDD", "Calmar", "Ulcer", "Martin", "Omega", "K200대비CAGR", "K200대비Sharpe",
            "U300시총가중대비CAGR", "연교체율", "평균보유일", "투자비중"]
    print(M[[c for c in show if c in M.columns]].round(3).to_string(index=False))
    print(Y.pivot_table(index="전략", columns="연도", values="수익").round(3).to_string())
    print(Y.groupby("연도")["코스피200"].first().round(3).to_dict())
    print(C.round(2).to_string())
    print("유스윙 ⑦ 현금일 비율", round(cash_share, 3))


if __name__ == "__main__":
    main()
