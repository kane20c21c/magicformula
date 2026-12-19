"""golden_state/s16_obv_chaikin.py — OBV·체이킨: 일반적인 해석대로 움직이나 (케인 2026-12-19).

    cd korean_mkt_study && python3 golden_state/s16_obv_chaikin.py

정의 (LLV indicator_calculator 와 같은 식, data_2015 로 다시 계산):
  OBV        = Σ sign(ΔC) × V        OBV_Dir20 = 최근 20일 sign(ΔC)×V 합의 부호
  A/D        = Σ ((C−L)−(H−C))/(H−L) × V   (H=L 이면 0)    체이킨 = EMA3(A/D) − EMA10(A/D)
  거래정지일은 V=0 으로 기여 없음. 기준 기간 20일.
사건 ('기대' = 통상 해석이 말하는 이후 방향):
  OBV 선행 돌파      OBV 가 직전 20일 최고를 처음 넘음 · 가격(종가)은 직전 20일 최고 미만     기대 +
  OBV 선행 이탈      OBV 가 직전 20일 최저를 처음 밑돎 · 가격은 직전 20일 최저 초과           기대 −
  가격 신고점·OBV 미동반  종가 > 직전 20일 최고, OBV ≤ 직전 20일 최고 (약세 다이버전스)    기대 −
  가격 신고점·OBV 동반    종가·OBV 둘 다 직전 20일 최고 초과 (확인)                         기대 +
  가격 신저점·OBV 미동반  종가 < 직전 20일 최저, OBV ≥ 직전 20일 최저 (강세 다이버전스)    기대 +
  가격 신저점·OBV 동반    둘 다 직전 20일 최저 미만 (확인)                                 기대 −
  체이킨 0선 상향 / 하향                                                                    기대 + / −
  가격 신저점·체이킨 > 0 (강세) / 가격 신고점·체이킨 < 0 (약세)                              기대 + / −
상태: OBV_Dir20 = +1 / −1 그룹의 이후 수익 (차이 = +1 − (−1)).
결과·t·통제는 s14 와 같다. 겹침 = 그날 RSI ≥ 70 / ≤ 30, 볼린저 z ≥ 2 / ≤ −2 비율.
산출: out/s16/s16_report.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s14_rsi import nw_t, REGIME, HS  # noqa: E402
from magic_formula.indicators import _rsi  # noqa: E402

W = 20


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stack(X):
    return X.stack(future_stack=True)


def main():
    out = OUT / "s16"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, H, L, C, V, halt, bad = B["M"], B["O"], B["H"], B["L"], B["C"], B["V"], B["halt"], B["bad"]
    Cf = C.where(~halt).ffill()
    Vh = V.where(~halt).fillna(0)
    sv = np.sign(Cf.diff()).fillna(0) * Vh
    OBV = sv.cumsum().where(Cf.notna())
    dir20 = np.sign(sv.rolling(W, min_periods=W).sum())
    rng = (H - L).where(~halt)
    mfm = (((C - L) - (H - C)) / rng).where(rng > 0).fillna(0)
    AD = (mfm * Vh).cumsum().where(Cf.notna())
    CH = AD.ewm(span=3, adjust=False).mean() - AD.ewm(span=10, adjust=False).mean()
    CHp = CH.shift(1)
    pmax, pmin = Cf.shift(1).rolling(W, min_periods=W).max(), Cf.shift(1).rolling(W, min_periods=W).min()
    omax, omin = OBV.shift(1).rolling(W, min_periods=W).max(), OBV.shift(1).rolling(W, min_periods=W).min()
    omax_p, omin_p = OBV.shift(2).rolling(W, min_periods=W).max(), OBV.shift(2).rolling(W, min_periods=W).min()
    RSI = Cf.apply(_rsi).where(Cf.notna().cumsum() > 28)
    ma, sd = Cf.rolling(20, min_periods=20).mean(), Cf.rolling(20, min_periods=20).std(ddof=1)
    Zb = (Cf - ma) / sd.where(sd > 0)
    warm = Cf.notna().cumsum() > 60
    ok = M & ~bad & warm & pmax.notna() & omax.notna()

    EV = [
        ("OBV 선행 돌파 (가격 고점 아님)", (OBV > omax) & ~(OBV.shift(1) > omax_p) & (Cf < pmax), +1),
        ("OBV 선행 이탈 (가격 저점 아님)", (OBV < omin) & ~(OBV.shift(1) < omin_p) & (Cf > pmin), -1),
        ("가격 신고점 · OBV 미동반", (Cf > pmax) & (OBV <= omax), -1),
        ("가격 신고점 · OBV 동반", (Cf > pmax) & (OBV > omax), +1),
        ("가격 신저점 · OBV 미동반", (Cf < pmin) & (OBV >= omin), +1),
        ("가격 신저점 · OBV 동반", (Cf < pmin) & (OBV < omin), -1),
        ("체이킨 0선 상향", (CH > 0) & (CHp <= 0), +1),
        ("체이킨 0선 하향", (CH < 0) & (CHp >= 0), -1),
        ("가격 신저점 · 체이킨 > 0", (Cf < pmin) & (CH > 0), +1),
        ("가격 신고점 · 체이킨 < 0", (Cf > pmax) & (CH < 0), -1),
    ]

    lo = np.log(O.where((O > 0) & ~halt))
    fwd = {h: lo.shift(-(1 + h)) - lo.shift(-1) for h in HS}
    rel = {h: fwd[h].sub(fwd[h].where(M).mean(axis=1), axis=0) for h in HS}
    r = B["r"].fillna(0)
    rk14 = r.rolling(14).sum().where(M).rank(axis=1, pct=True)
    rk5 = r.rolling(5).sum().where(M).rank(axis=1, pct=True)
    bin2 = np.minimum((rk5 * 5).fillna(-1).astype(int), 4) * 5 + np.minimum((rk14 * 5).fillna(-1).astype(int), 4)
    reg = pd.read_parquet(REGIME)["p7"].reindex(M.index)

    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for h in HS:
        A[f"raw{h}"] = stack(fwd[h]).reindex(A.index); A[f"rel{h}"] = stack(rel[h]).reindex(A.index)
    A["b2"] = stack(bin2).reindex(A.index)
    A["dir"] = stack(dir20).reindex(A.index)
    A["rsi"] = stack(RSI).reindex(A.index); A["zb"] = stack(Zb).reindex(A.index)
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])
    Ai = A.set_index(["date", "ticker"])
    cell = {h: A.groupby(["date", "b2"])[f"rel{h}"].mean().rename("cm") for h in HS}
    log("기준 행", len(A))

    def stats(ev, sgn):
        row = {"건수": len(ev)}
        for h in HS:
            for col in ["raw", "rel"]:
                x = ev[f"{col}{h}"] * 100; d = x.groupby(ev["date"]).mean()
                row[f"{col}{h}"] = d.mean(); row[f"{col}{h}_t"] = nw_t(d, h)
                row[f"{col}{h}_med"] = x.median(); row[f"{col}{h}_hit"] = (np.sign(x) == sgn).sum() / max(x.notna().sum(), 1) * 100
            z = ev.join(cell[h], on=["date", "b2"]); ex = (z[f"rel{h}"] - z["cm"]) * 100
            dd = ex.groupby(z["date"]).mean(); row[f"c{h}"] = dd.mean(); row[f"c{h}_t"] = nw_t(dd, h)
        return row

    rows, yrs, regs, ovl = [], [], [], []
    for name, mask, sgn in EV:
        E = stack(mask & ok); E = E[E].index
        ev = Ai.loc[Ai.index.intersection(E)].reset_index()
        rows.append({"사건": name, "기대": "+" if sgn > 0 else "−", **stats(ev, sgn)})
        ev["year"] = ev["date"].dt.year
        yrs.append(ev.groupby("year")["rel5"].apply(lambda s: s.mean() * 100).rename(name))
        ev["p7"] = ev["date"].map(reg).map({True: "⑦ 보유", False: "⑦ 현금"}).fillna("판정 전")
        regs.append(ev.groupby("p7").agg(건수=("rel5", "size"), r5=("rel5", "mean"), r20=("rel20", "mean")).assign(사건=name))
        ovl.append((name, (ev["rsi"] >= 70).mean() * 100, (ev["rsi"] <= 30).mean() * 100, (ev["zb"] >= 2).mean() * 100, (ev["zb"] <= -2).mean() * 100))
        log(name, len(ev))
    S = pd.DataFrame(rows).set_index("사건"); S.to_csv(out / "s16_summary.csv")

    # OBV_Dir20 상태
    st_rows = []
    for v, lab in [(1, "OBV_Dir20 = +1"), (-1, "OBV_Dir20 = −1")]:
        g = A[A["dir"] == v]
        st_rows.append({"상태": lab, "비중%": len(g) / len(A) * 100, **stats(g, v)})
    diff = {}
    for h in HS:
        p = A[A["dir"] == 1].groupby("date")[f"rel{h}"].mean(); m = A[A["dir"] == -1].groupby("date")[f"rel{h}"].mean()
        d = (p - m).dropna() * 100; diff[h] = (d.mean(), nw_t(d, h))

    f = lambda k, p=2: (lambda r_: f"{r_[k]:+.{p}f}")  # noqa: E731

    def tab(df, keycol, cols_fmt, title):
        hdr = [keycol, "기대", "건수"] + [c for c, _ in cols_fmt]
        lines = [f"## {title}", "| " + " | ".join(hdr) + " |", "|---|:-:|" + "---:|" * (len(hdr) - 2)]
        for nm_, r_ in df.iterrows():
            lines.append(f"| {nm_} | {r_['기대']} | {int(r_['건수']):,} | " + " | ".join(fn(r_) for _, fn in cols_fmt) + " |")
        return lines + [""]

    rep = ["# OBV·체이킨 — 일반적인 해석대로 움직이나 (s16)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "기준 20일. 결과 = t+1 시가 → t+1+h 시가 로그수익(%). 평균·t = 날짜 평균과 Newey-West. '기대' = 통상 해석의 이후 방향, "
           "'기대방향%' = 그 방향으로 간 비율. 통제② = 같은 날 5일×14일 수익 5분위 칸 평균 대비.", "",
           f"표본 {len(A):,}행 (2015~2026 유니버스 멤버·정상 거래일·상장 60일 이후)", ""]
    rep += tab(S, "사건", [(f"{h}일", f(f"rel{h}")) for h in HS] + [(f"{h}일 t", f(f"rel{h}_t", 1)) for h in HS], "1. 상대 수익 날짜 평균(%) · t")
    rep += tab(S, "사건", [(f"{h}일 중앙", f(f"rel{h}_med")) for h in HS] + [(f"{h}일 기대방향%", f(f"rel{h}_hit", 1)) for h in HS], "1-b. 상대 수익 중앙값 · 기대 방향 비율")
    rep += tab(S, "사건", [(f"{h}일", f(f"raw{h}")) for h in HS] + [(f"{h}일 t", f(f"raw{h}_t", 1)) for h in HS], "2. 원 수익 날짜 평균(%) · t")
    rep += tab(S, "사건", [(f"{h}일", f(f"c{h}")) for h in HS] + [(f"{h}일 t", f(f"c{h}_t", 1)) for h in HS], "3. 통제② — 같은 최근 수익 칸 대비 초과(%)")
    T = pd.DataFrame(st_rows).set_index("상태")
    rep += ["## 4. OBV_Dir20 상태 (매집 / 분산)", "| 상태 | 비중% | 상대5일 | t | 상대20일 | t | 통제5일 | t | 통제20일 | t |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rep += [f"| {i} | {r_['비중%']:.1f} | {r_['rel5']:+.2f} | {r_['rel5_t']:+.1f} | {r_['rel20']:+.2f} | {r_['rel20_t']:+.1f} | {r_['c5']:+.2f} | {r_['c5_t']:+.1f} | {r_['c20']:+.2f} | {r_['c20_t']:+.1f} |"
            for i, r_ in T.iterrows()]
    rep += ["", "(+1) − (−1) 상대수익 차이: " + " · ".join(f"{h}일 {diff[h][0]:+.2f}% (t {diff[h][1]:+.1f})" for h in HS), ""]
    Y = pd.concat(yrs, axis=1).T
    rep += ["## 5. 연도별 상대 5일 단순평균(%)", "| 사건 | " + " | ".join(str(c) for c in Y.columns) + " |", "|---|" + "---:|" * len(Y.columns)]
    rep += [f"| {i} | " + " | ".join(f"{v:+.2f}" if pd.notna(v) else "" for v in r_) + " |" for i, r_ in Y.iterrows()] + [""]
    G = pd.concat(regs)
    rep += ["## 6. ⑦ 국면별 (단순평균)", "| 사건 | 국면 | 건수 | 상대 5일% | 상대 20일% |", "|---|---|---:|---:|---:|"]
    rep += [f"| {r_['사건']} | {i} | {int(r_['건수']):,} | {r_['r5'] * 100:+.2f} | {r_['r20'] * 100:+.2f} |" for i, r_ in G.iterrows()] + [""]
    rep += ["## 7. 같은 날 RSI·볼린저와 겹침 (%)", "| 사건 | RSI ≥ 70 | RSI ≤ 30 | 볼린저 ≥ +2σ | 볼린저 ≤ −2σ |", "|---|---:|---:|---:|---:|"]
    rep += [f"| {a} | {b:.1f} | {c:.1f} | {d:.1f} | {e:.1f} |" for a, b, c, d, e in ovl] + [""]
    (out / "s16_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
