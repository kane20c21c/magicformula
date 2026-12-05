# -*- coding: utf-8 -*-
"""xs_horizon/stage3_qa.py — 케인 질문(2026-12-05 저녁)에 답하는 추가 점검 (개발 구간만).

    cd korean_mkt_study && python3 xs_horizon/stage3_qa.py

A 버퍼 폭: B 방식(장부 하나)에서 보유 N · 매도선 X — (10,20) (10,30) (20,30) (20,40) (20,60) (20,80).
  K200 대비 CAGR(0.23%·0.43%) · 연 교체율(한 해 매수 금액 ÷ 포트 평가액 = 포트 전체가 몇 번 갈렸나) · 평균 보유 거래일 · 매도 사유 비율.
B 4분해: 상위20 − K200 = (U300 시총가중 − K200) + (U300 동일가중 − U300 시총가중) + 업종 선택 + 업종 안 종목.
C 스윙(연구 엔진 기준선)과: 매수 종목이 그날 U300 에 있었나 · 모델 점수 백분위 · 상위 20/40 안 비율 ·
  모델 점수와 스윙 거래 수익의 순위 상관 · 날마다 보유 종목 겹침.
D 크기 국면 다른 정의: 코스피 소형주 − 코스피 대형주, KRX 소형 TMI − KRX 중대형 TMI (60거래일) — U300 동일가중 정의와 일치율, 나눠 본 성과.
산출: out/stage3/qa_*.csv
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

OUT = HERE / "out"; S3 = OUT / "stage3"
BUFS = [(10, 20), (10, 30), (20, 30), (20, 40), (20, 60), (20, 80)]
CASES = [(10, "LGB_T2"), (10, "LGB_T3"), (10, "LGB_T3k"), (5, "LGB_T3"), (5, "LGB_T2")]


def sim_book(Pr, oo, model, rt, rng, N, X, keep_hold=False):
    days = oo.index; A = oo.to_numpy(); col = {t: j for j, t in enumerate(oo.columns)}
    rank = Pr.assign(_r=Pr.groupby("date")[model].rank(ascending=False, method="first"))
    by_day = {d: g.set_index("ticker")["_r"] for d, g in rank.groupby("date")}
    pos, since = {}, {}
    cash, bought = 1.0, 0.0
    ret = pd.Series(np.nan, index=days)
    holds, reasons, hold_days = {}, {"순위밖": 0, "유니버스이탈": 0}, []
    s, e = days.get_loc(rng[0]), days.get_loc(rng[-1])
    for i in range(s, e + 1):
        r = by_day.get(days[i - 1]); total = cash + sum(pos.values())
        if r is not None:
            for t in list(pos):
                rr = r.get(t)
                if rr is None or rr > X:
                    reasons["유니버스이탈" if rr is None else "순위밖"] += 1
                    hold_days.append(i - since.pop(t)); cash += pos.pop(t)
            for t in r[r <= N].sort_values().index:
                if len(pos) >= N: break
                if t in pos or t not in col: continue
                amt = min(cash, total / N)
                if amt <= 1e-12: break
                cash -= amt; pos[t] = amt * (1 - rt); since[t] = i; bought += amt / total  # 평가액 대비
        for t in pos: pos[t] *= 1 + A[i, col[t]]
        after = cash + sum(pos.values())
        ret.iloc[i] = after / total - 1 if total > 0 else 0.0
        if keep_hold: holds[days[i]] = set(pos)
    n = sum(reasons.values())
    info = {"연교체율": bought / (len(rng) / 252), "평균보유일": float(np.mean(hold_days)) if hold_days else np.nan,
            "유니버스이탈비율": reasons["유니버스이탈"] / n if n else np.nan}
    return ret.reindex(rng).fillna(0), info, holds


def main():
    S3.mkdir(parents=True, exist_ok=True)
    oo = SM.price_matrix()
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"].reindex(oo.index); k200 = ko.shift(-1) / ko - 1
    pd.set_option("display.width", 250)

    # ── A 버퍼 폭 ──
    rows = []
    for tag in ("y3", "y4"):
        for h, m in CASES:
            Pr = pd.read_parquet(OUT / f"wf_preds_{h}_{tag}.parquet", columns=["date", "ticker", f"R{h}", m])
            sig = sorted(Pr.loc[Pr[f"R{h}"].notna(), "date"].unique())
            rng = oo.index[oo.index.get_loc(sig[0]) + 1 + h: oo.index.get_loc(sig[-1]) + h + 1]
            kb = k200.reindex(rng).fillna(0)
            for N, X in BUFS:
                d = {"학습": tag, "길이": h, "모델": m, "보유N": N, "매도선X": X}
                for ck, rt in (("023", 0.0023), ("043", 0.0043)):
                    s, info, _ = sim_book(Pr, oo, m, rt, rng, N, X)
                    mt = SM.metrics(s - kb)
                    d.update({f"K200대비CAGR_{ck}": mt["CAGR"], f"Sharpe_{ck}": mt["Sharpe"], f"상대MDD_{ck}": mt["MDD"]})
                    if ck == "023":
                        d.update(info); d["절대MDD"] = SM.metrics(s)["MDD"]
                rows.append(d); print(d, flush=True)
    pd.DataFrame(rows).to_csv(S3 / "qa_buffer.csv", index=False)

    # ── B 4분해 ──
    P = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker", "sector", "mcap"])
    drows = []
    for h in (5, 10):
        kh = ko.shift(-(1 + h)) / ko.shift(-1) - 1
        Pr = pd.read_parquet(OUT / f"wf_preds_{h}_y3.parquet")
        Pr = Pr[Pr[f"R{h}"].notna()].merge(P, on=["date", "ticker"], how="left"); R = f"R{h}"
        g = Pr.groupby("date")
        Pr["u"] = g[R].transform("mean")
        Pr["_w"] = Pr["mcap"].where(Pr["mcap"] > 0, 0)
        Pr["_wr"] = Pr["_w"] * Pr[R]
        Pr["ucw"] = g["_wr"].transform("sum") / g["_w"].transform("sum")
        gs = Pr.groupby(["date", "sector"])[R]
        Pr["sm"] = gs.transform("mean").where(gs.transform("count") >= 5, Pr["u"])
        Pr.loc[Pr["sector"].isna(), "sm"] = Pr.loc[Pr["sector"].isna(), "u"]
        for m in ["B_lowvol", "LGB_T2", "LGB_T3", "LGB_T3k"]:
            rk = Pr.groupby("date")[m].rank(ascending=False, method="first")
            T = Pr[rk <= 20].groupby("date").agg(top=(R, "mean"), sec=("sm", "mean"), u=("u", "first"), ucw=("ucw", "first"))
            T["k"] = kh.reindex(T.index); T = T.dropna(); ann = 252 / h
            drows.append({"길이": h, "모델": m, "①유니버스(시총가중U300−K200)": (T.ucw - T.k).mean() * ann,
                          "②동일가중효과(U300 동일−시총)": (T.u - T.ucw).mean() * ann, "③업종선택": (T.sec - T.u).mean() * ann,
                          "④업종안종목": (T.top - T.sec).mean() * ann, "합계_K200대비": (T.top - T.k).mean() * ann,
                          "모델vs시총가중U300(②+③+④)": (T.top - T.ucw).mean() * ann})
    D = pd.DataFrame(drows); D.to_csv(S3 / "qa_decomp4.csv", index=False); print(D.round(4).to_string(index=False))

    # ── C 스윙과 종목 일치·IC ──
    import backtest as BT
    res = BT.run_backtest(BT.load_panel(BT.UniverseParams(), BT.VolScaleParams()), BT.EntryParams(), start="2018-01-01", end="2023-12-31")
    tr = res["trades"]; tr["date"] = pd.to_datetime(tr["date"])
    days = oo.index
    buys = tr[tr.side == "BUY"].copy(); sells = tr[tr.side == "SELL"].copy()
    # 첫 진입만 (보유 중 불타기 제외) — 매도와 짝지어 거래 수익
    trades = []
    for tk, g in tr.sort_values("date").groupby("ticker"):
        open_ = None
        for _, x in g.iterrows():
            if x.side == "BUY" and open_ is None:
                open_ = x.date
            elif x.side == "SELL" and open_ is not None:
                trades.append({"ticker": tk, "buy": open_, "sell": x.date, "ret": x.ret}); open_ = None
    T = pd.DataFrame(trades)
    T["sig"] = [days[days.get_loc(b) - 1] for b in T["buy"]]
    crow, orow = [], []
    for h in (5, 10):
        Pr = pd.read_parquet(OUT / f"wf_preds_{h}_y3.parquet", columns=["date", "ticker", "LGB_T2", "LGB_T3", "LGB_T3k"])
        for m in ["LGB_T2", "LGB_T3", "LGB_T3k"]:
            Pr[f"{m}_pct"] = Pr.groupby("date")[m].rank(pct=True)
            Pr[f"{m}_rk"] = Pr.groupby("date")[m].rank(ascending=False, method="first")
        J = T.merge(Pr, left_on=["sig", "ticker"], right_on=["date", "ticker"], how="left")
        inval = J["date"].notna()
        for m in ["LGB_T2", "LGB_T3", "LGB_T3k"]:
            j = J[inval]
            crow.append({"길이": h, "모델": m, "스윙거래": len(J), "그날U300안": inval.mean(), "모델백분위_평균": j[f"{m}_pct"].mean(),
                         "상위20안": (j[f"{m}_rk"] <= 20).mean(), "상위40안": (j[f"{m}_rk"] <= 40).mean(),
                         "상위절반": (j[f"{m}_pct"] >= 0.5).mean(),
                         "점수vs거래수익_순위상관": j[f"{m}_pct"].corr(j["ret"], method="spearman"),
                         "상위절반_평균수익": j.loc[j[f"{m}_pct"] >= 0.5, "ret"].mean(), "하위절반_평균수익": j.loc[j[f"{m}_pct"] < 0.5, "ret"].mean()})
    C = pd.DataFrame(crow); C.to_csv(S3 / "qa_swing_ic.csv", index=False); print(C.round(3).to_string(index=False))
    # 보유 겹침 (10일 LGB_T3 · LGB_T2, B 20/40)
    sw_hold = {}
    for _, x in T.iterrows():
        for d in days[(days >= x.buy) & (days < x.sell)]:
            sw_hold.setdefault(d, set()).add(x.ticker)
    for h, m in [(10, "LGB_T2"), (10, "LGB_T3"), (5, "LGB_T3")]:
        Pr = pd.read_parquet(OUT / f"wf_preds_{h}_y3.parquet", columns=["date", "ticker", f"R{h}", m])
        sig = sorted(Pr.loc[Pr[f"R{h}"].notna(), "date"].unique())
        rng = days[days.get_loc(sig[0]) + 1 + h: days.get_loc(sig[-1]) + h + 1]
        _, _, holds = sim_book(Pr, oo, m, 0.0023, rng, 20, 40, keep_hold=True)
        ov = [(len(holds[d] & sw_hold.get(d, set())), len(sw_hold.get(d, set())), len(holds[d])) for d in rng if d in holds]
        ov = np.array(ov, float)
        orow.append({"길이": h, "모델": m, "평균_겹친종목수": ov[:, 0].mean(), "스윙보유_평균": ov[:, 1].mean(), "모델보유_평균": ov[:, 2].mean(),
                     "스윙보유중_모델에도있는비율": ov[:, 0].sum() / max(ov[:, 1].sum(), 1), "겹침0인날비율": (ov[:, 0] == 0).mean()})
    O = pd.DataFrame(orow); O.to_csv(S3 / "qa_swing_overlap.csv", index=False); print(O.round(3).to_string(index=False))

    # ── D 크기 국면 다른 정의 ──
    ki = K.load("krx_indices", set="indices"); ki["date"] = pd.to_datetime(ki["date"])
    cl = ki.pivot_table(index="date", columns="name", values="close").reindex(oo.index)
    r60 = cl / cl.shift(60) - 1
    reg = pd.read_parquet(OUT / "regime.parquet").set_index("date").reindex(oo.index)
    tags = {"U300동일가중−K200": reg["small_lead"].astype("boolean"),
            "코스피소형−코스피대형": (r60["코스피 소형주"] - r60["코스피 대형주"]) > 0,
            "KRX소형TMI−KRX중대형TMI": (r60["KRX 소형 TMI"] - r60["KRX 중대형 TMI"]) > 0}
    cur = pd.read_csv(S3 / "curves.csv", parse_dates=["date"])
    rrows = []
    base = tags["U300동일가중−K200"].shift(1)
    for name, tg in tags.items():
        tg1 = tg.shift(1)
        agree = (tg1 == base).loc["2018-01-01":"2023-12-31"].mean()
        for (h, m, ap), g in cur[cur["모델"].isin(["LGB_T2", "LGB_T3", "LGB_T3k"]) & (cur["방식"] == "B")].groupby(["길이", "모델", "방식"]):
            g = g.set_index("date").sort_index()
            x = ((1 + g["K200대비누적"]) / (1 + g["K200대비누적"].shift(1)) - 1).dropna()
            mk = tg1.reindex(x.index).fillna(False).astype(bool)
            rrows.append({"정의": name, "U300정의와일치율": agree, "길이": h, "모델": m, "중소형우위_일수": int(mk.sum()),
                          "중소형우위_K200대비연율": x[mk].mean() * 252, "대형우위_K200대비연율": x[~mk].mean() * 252})
    Rg = pd.DataFrame(rrows); Rg.to_csv(S3 / "qa_size_regime.csv", index=False); print(Rg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
