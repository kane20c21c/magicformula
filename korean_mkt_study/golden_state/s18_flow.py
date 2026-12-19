"""golden_state/s18_flow.py — 외국인·기관·개인 수급의 통상 해석 검증 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s18_flow.py

재료 = data_2015 investor_flow (원 단위 순매수, 장 마감 뒤 확정 → 진입은 t+1 시가).
강도 두 기준 (케인: 둘 다):
  시총 대비   = 순매수 합 ÷ 직전 월말 시가총액 (s6 과 같다)
  거래대금 대비 = 순매수 합 ÷ 같은 기간 거래대금 합 (거래대금 ≈ 종가 × 거래량 — 원 거래대금 일별 열이 없어 근사)
A. 강도 5분위 (외국인·기관·개인 × 5·20일 × 두 기준): 그날 멤버 안 5분위, 상위 − 하위 이후 상대수익.
B. 사건 (기대 = 통상 해석):
  연속 순매수 3·5일 도달 ▲ / 연속 순매도 3·5일 도달 ▼ (외국인·기관)
  쌍끌이 = 그날 외국인·기관 하루 강도 모두 상위 10% ▲ / 쌍매도 = 모두 하위 10% ▼
  수급 전환 = 20일 누적 순매수 부호가 − → + ▲ / + → − ▼ (외국인·기관)
  개인 대량 순매수 (하루 강도 상위 10%) ▼ / 대량 순매도 (하위 10%) ▲
  저가 매집 = 20일 수익 하위 30% & 5일 순매수 강도 상위 20% ▲ · 비교: 상승 중(상위 30%) & 상위 20% ▲
결과·t·통제 = s16 과 같다 (t+1 시가 → t+1+h 시가 상대 로그수익, 날짜 평균 + Newey-West, 5일×14일 수익 5분위 칸 대비).
안정성 = 연도 · ⑦ 국면 · 코스피/코스닥.
산출: out/s18/s18_report.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(KMS))
import kms_data as K  # noqa: E402
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s14_rsi import nw_t, REGIME, HS  # noqa: E402

WHO = {"F": "외국인", "I": "기관", "P": "개인"}
BASIS = {"cap": "시총 대비", "val": "거래대금 대비"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stack(X):
    return X.stack(future_stack=True)


def run_len(pos):
    """pos: bool DataFrame. t 에서 끝나는 연속 True 일수."""
    a = pos.to_numpy().astype(np.int32); out = np.zeros_like(a)
    for t in range(len(a)):
        out[t] = (out[t - 1] + 1) * a[t] if t else a[t]
    return pd.DataFrame(out, index=pos.index, columns=pos.columns)


def main():
    out = OUT / "s18"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, C, V, halt, bad, e = B["M"], B["O"], B["C"], B["V"], B["halt"], B["bad"], B["e"]
    idx, cols = M.index, M.columns
    fl = K.load("investor_flow").reset_index(); fl["date"] = pd.to_datetime(fl["date"])
    FL = {k: fl.pivot_table(index="date", columns="ticker", values=WHO[k]).reindex(index=idx, columns=cols) for k in WHO}
    meta = K.load("meta").reset_index(); meta["date"] = pd.to_datetime(meta["date"])
    cap = meta.pivot_table(index="date", columns="ticker", values="mktcap")
    cap.index = (cap.index.to_period("M") + 1)
    capd = cap.reindex(idx.to_period("M")).set_axis(idx).reindex(columns=cols).ffill(limit=70)
    mk = meta.pivot_table(index="date", columns="ticker", values="market", aggfunc="last")
    mkd = mk.reindex(idx, method="ffill").reindex(columns=cols)
    val = (C * V).where(~halt)
    log("재료")

    # 강도
    S = {}
    for k in WHO:
        for n in (1, 5, 20):
            s = FL[k].rolling(n, min_periods=n).sum()
            S[(k, n, "cap")] = s / capd
            S[(k, n, "val")] = s / val.rolling(n, min_periods=n).sum().where(lambda x: x > 0)
    rk20 = e.rolling(20, min_periods=20).sum().where(M).rank(axis=1, pct=True)
    r = B["r"].fillna(0)
    rk14 = r.rolling(14).sum().where(M).rank(axis=1, pct=True); rk5 = r.rolling(5).sum().where(M).rank(axis=1, pct=True)
    bin2 = np.minimum((rk5 * 5).fillna(-1).astype(int), 4) * 5 + np.minimum((rk14 * 5).fillna(-1).astype(int), 4)
    lo = np.log(O.where((O > 0) & ~halt))
    rel = {}
    for h in HS:
        f = lo.shift(-(1 + h)) - lo.shift(-1); rel[h] = f.sub(f.where(M).mean(axis=1), axis=0)
    ok = M & ~bad & FL["F"].notna() & FL["I"].notna() & capd.notna() & rk20.notna()
    reg = pd.read_parquet(REGIME)["p7"].reindex(idx)

    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for h in HS:
        A[f"rel{h}"] = stack(rel[h]).reindex(A.index) * 100
    A["b2"] = stack(bin2).reindex(A.index); A["rk20"] = stack(rk20).reindex(A.index)
    A["mkt"] = stack(mkd).reindex(A.index)
    for key, X in S.items():
        A["s_" + "_".join(map(str, key))] = stack(X).reindex(A.index)
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])
    A["p7"] = A["date"].map(reg).map({True: "⑦ 보유", False: "⑦ 현금"}).fillna("판정 전")
    cell = {h: A.groupby(["date", "b2"])[f"rel{h}"].mean().rename("cm") for h in HS}
    log("행", len(A))
    mkts = [m for m in A["mkt"].dropna().unique()]

    def ev_stats(ev, sgn):
        row = {"건수": len(ev)}
        for h in HS:
            d = ev.groupby("date")[f"rel{h}"].mean(); row[f"r{h}"] = d.mean(); row[f"r{h}_t"] = nw_t(d, h)
            row[f"hit{h}"] = (np.sign(ev[f"rel{h}"]) == sgn).sum() / max(ev[f"rel{h}"].notna().sum(), 1) * 100
            z = ev.join(cell[h], on=["date", "b2"]); dd = (z[f"rel{h}"] - z["cm"]).groupby(z["date"]).mean()
            row[f"c{h}"] = dd.mean(); row[f"c{h}_t"] = nw_t(dd, h)
        for m in mkts:
            g = ev[ev["mkt"] == m]
            row[f"{m}_5"] = g.groupby("date")["rel5"].mean().mean(); row[f"{m}_20"] = g.groupby("date")["rel20"].mean().mean()
        for p in ["⑦ 보유", "⑦ 현금"]:
            g = ev[ev["p7"] == p]; row[f"{p}_20"] = g.groupby("date")["rel20"].mean().mean()
        yv = ev.groupby([ev["date"].dt.year, "date"])["rel10"].mean().groupby(level=0).mean()
        row["plus_yrs"] = f"{(np.sign(yv) == sgn).sum()}/{len(yv)}"
        return row

    rep = ["# 외국인·기관·개인 수급 — 통상 해석대로 움직이나 (s18)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "수익 = t+1 시가 → t+1+h 시가 상대 로그수익(%). 평균·t = 날짜 평균 · Newey-West. 통제 = 같은 날 5일×14일 수익 5분위 칸 평균 대비. "
           "거래대금 대비의 거래대금은 종가×거래량 근사.", "", f"행 {len(A):,} (2015~2026 유니버스 멤버·정상 거래일·수급 있는 날)", ""]

    # A. 5분위
    rep += [f"시장 구분 값: {mkts}", "", "## A. 순매수 강도 5분위 — 상위(5) − 하위(1) 이후 상대수익 차이 (%) · t",
            "| 주체 | 기간 | 기준 | 1일 | 5일 | 10일 | 20일 | 5일 t | 20일 t | 통제 5일 | t | 통제 20일 | t | " + " | ".join(f"{m} 20일" for m in mkts) + " | 기대방향 해(10일) |",
            "|---|---|---|" + "---:|" * (11 + len(mkts))]
    qtab = []
    for k in WHO:
        for n in (5, 20):
            for b in BASIS:
                col = f"s_{k}_{n}_{b}"
                q = A.groupby("date")[col].rank(pct=True)
                A["_q"] = np.minimum((q * 5).fillna(-1).astype(int), 4)
                sg = -1 if k == "P" else 1
                res = {}
                for h in HS:
                    m = A.groupby(["date", "_q"])[f"rel{h}"].mean().unstack()
                    d = (m[4] - m[0]).dropna(); res[h] = (d.mean(), nw_t(d, h))
                    mc = A.groupby(["date", "b2", "_q"])[f"rel{h}"].mean().unstack()
                    dc = (mc[4] - mc[0]).dropna().groupby(level="date").mean(); res[f"c{h}"] = (dc.mean(), nw_t(dc, h))
                    if h == 10:
                        yv = d.groupby(d.index.year).mean(); res["yrs"] = f"{(np.sign(yv) == sg).sum()}/{len(yv)}"
                mk20 = []
                for mm in mkts:
                    g = A[A["mkt"] == mm]
                    if len(g):
                        m2 = g.groupby(["date", "_q"])["rel20"].mean().unstack(); mk20.append((m2[4] - m2[0]).dropna().mean())
                    else:
                        mk20.append(np.nan)
                rep.append(f"| {WHO[k]} | {n}일 | {BASIS[b]} | " + " | ".join(f"{res[h][0]:+.2f}" for h in HS)
                           + f" | {res[5][1]:+.1f} | {res[20][1]:+.1f} | {res['c5'][0]:+.2f} | {res['c5'][1]:+.1f} | {res['c20'][0]:+.2f} | {res['c20'][1]:+.1f} | "
                           + " | ".join(f"{v:+.2f}" for v in mk20) + f" | {res['yrs']} |")
                if n == 5 and b == "cap":
                    prof = [A[A["_q"] == qq].groupby("date")["rel20"].mean().mean() for qq in range(5)]
                    qtab.append((WHO[k], prof))
                log("A", k, n, b)
    rep += ["", "기대 방향: 외국인·기관 = 상위가 좋음(+) · 개인 = 상위가 나쁨(−, 역지표). 시장 이름은 meta.market 값 그대로.", "",
            "### 5일 시총 대비 5분위별 20일 상대수익 (%) — 단조성 확인", "| 주체 | 1 (최대 순매도) | 2 | 3 | 4 | 5 (최대 순매수) |", "|---|---:|---:|---:|---:|---:|"]
    rep += [f"| {w} | " + " | ".join(f"{v:+.2f}" for v in p) + " |" for w, p in qtab] + [""]

    # B. 사건
    EV = []
    for k in ["F", "I"]:
        pos, neg = FL[k] > 0, FL[k] < 0
        rp, rn = run_len(pos), run_len(neg)
        for n in (3, 5):
            EV.append((f"{WHO[k]} {n}일 연속 순매수", rp == n, +1, "연속"))
            EV.append((f"{WHO[k]} {n}일 연속 순매도", rn == n, -1, "연속"))
        s20 = FL[k].rolling(20, min_periods=20).sum()
        EV.append((f"{WHO[k]} 20일 누적 − → + 전환", (s20 > 0) & (s20.shift(1) <= 0), +1, "전환"))
        EV.append((f"{WHO[k]} 20일 누적 + → − 전환", (s20 < 0) & (s20.shift(1) >= 0), -1, "전환"))
    for b in BASIS:
        rkF = S[("F", 1, b)].where(M).rank(axis=1, pct=True); rkI = S[("I", 1, b)].where(M).rank(axis=1, pct=True)
        rkP = S[("P", 1, b)].where(M).rank(axis=1, pct=True)
        EV.append((f"쌍끌이 (하루 {BASIS[b]})", (rkF > 0.9) & (rkI > 0.9), +1, "쌍끌이"))
        EV.append((f"쌍매도 (하루 {BASIS[b]})", (rkF <= 0.1) & (rkI <= 0.1), -1, "쌍끌이"))
        EV.append((f"개인 대량 순매수 (하루 {BASIS[b]})", rkP > 0.9, -1, "개인"))
        EV.append((f"개인 대량 순매도 (하루 {BASIS[b]})", rkP <= 0.1, +1, "개인"))
        for k in ["F", "I"]:
            r5k = S[(k, 5, b)].where(M).rank(axis=1, pct=True)
            EV.append((f"저가 매집 {WHO[k]} (5일 {BASIS[b]})", (rk20 <= 0.3) & (r5k > 0.8), +1, "매집"))
            EV.append((f"상승 중 동반 {WHO[k]} (5일 {BASIS[b]})", (rk20 > 0.7) & (r5k > 0.8), +1, "매집"))
    Ai = A.set_index(["date", "ticker"])
    rows = []
    for name, mask, sgn, grp in EV:
        E = stack(mask & ok); E = E[E].index
        ev = Ai.loc[Ai.index.intersection(E)].reset_index()
        rows.append({"묶음": grp, "사건": name, "기대": "▲" if sgn > 0 else "▼", **ev_stats(ev, sgn)})
        log(name, len(ev))
    R = pd.DataFrame(rows); R.to_csv(out / "s18_events.csv", index=False)

    rep += ["## B. 사건 — 이후 상대수익 (%) · t · 통제", "| 묶음 | 사건 | 기대 | 건수 | 1일 | 5일 | 10일 | 20일 | 5일 t | 20일 t | 5일 기대방향% | 통제 5일 | t | 통제 20일 | t | 기대방향 해(10일) |",
            "|---|---|:-:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, q in R.iterrows():
        rep.append(f"| {q['묶음']} | {q['사건']} | {q['기대']} | {int(q['건수']):,} | " + " | ".join(f"{q[f'r{h}']:+.2f}" for h in HS)
                   + f" | {q['r5_t']:+.1f} | {q['r20_t']:+.1f} | {q['hit5']:.1f} | {q['c5']:+.2f} | {q['c5_t']:+.1f} | {q['c20']:+.2f} | {q['c20_t']:+.1f} | {q['plus_yrs']} |")
    rep += ["", "## C. 사건 — 시장·국면별 상대수익 (%)", "| 사건 | " + " | ".join(f"{m} 5일 | {m} 20일" for m in mkts) + " | ⑦ 보유 20일 | ⑦ 현금 20일 |",
            "|---|" + "---:|" * (2 * len(mkts) + 2)]
    for _, q in R.iterrows():
        rep.append(f"| {q['사건']} | " + " | ".join(f"{q[f'{m}_5']:+.2f} | {q[f'{m}_20']:+.2f}" for m in mkts) + f" | {q['⑦ 보유_20']:+.2f} | {q['⑦ 현금_20']:+.2f} |")
    rep.append("")
    (out / "s18_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
