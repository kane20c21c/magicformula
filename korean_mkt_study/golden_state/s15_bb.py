"""golden_state/s15_bb.py — 볼린저밴드 상단·하단 돌파 뒤: 되돌림인가 돌파(추세)인가 (케인 2026-12-19).

    cd korean_mkt_study && python3 golden_state/s15_bb.py

밴드 = 운영 magic_formula.indicators._bollinger 와 같은 정의 (종가 20일 평균 ± k × 20일 표준편차, ddof=1).
z = (종가 − MA20) / σ20  →  z = +2 가 상단, −2 가 하단.
사건 (t 종가, 유니버스 멤버·정상 거래일):
  진입형  z 가 +2·+2.5 를 위로 / −2·−2.5 를 아래로 뚫음
  탈출형  +2·+2.5 밖에서 안으로 / −2·−2.5 밖에서 안으로 복귀
결과·t·통제는 s14 와 같다 (t+1 시가 → t+1+h 시가, 날짜 평균 + Newey-West, 최근 5·14일 수익 칸 통제).
스퀴즈 = 밴드 폭(4σ/MA20)의 자기 직전 120일 백분위가 하위 20% 인 날의 사건.
RSI 겹침 = 같은 날 RSI14 ≥ 70 (상단 쪽) / ≤ 30 (하단 쪽) 비율.
'기대 방향' 은 되돌림 해석 기준 (상단 뒤 하락 / 하단 뒤 상승). 돌파 해석이 맞으면 부호가 반대로 나온다.
산출: out/s15/s15_report.md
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

EVENTS = [("상단 +2σ 돌파", "in", 2.0, -1), ("+2.5σ 돌파", "in", 2.5, -1), ("하단 −2σ 이탈", "in", -2.0, +1), ("−2.5σ 이탈", "in", -2.5, +1),
          ("+2σ 밖→안 복귀", "out", 2.0, -1), ("+2.5σ 밖→안 복귀", "out", 2.5, -1), ("−2σ 밖→안 복귀", "out", -2.0, +1), ("−2.5σ 밖→안 복귀", "out", -2.5, +1)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stack(X):
    return X.stack(future_stack=True)


def main():
    out = OUT / "s15"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, C, halt, bad = B["M"], B["O"], B["C"], B["halt"], B["bad"]
    Cf = C.where(~halt).ffill()
    ma = Cf.rolling(20, min_periods=20).mean(); sd = Cf.rolling(20, min_periods=20).std(ddof=1)
    Z = ((Cf - ma) / sd.where(sd > 0))
    Zp = Z.shift(1)
    bw = (4 * sd / ma)
    sq = bw.rolling(120, min_periods=60).rank(pct=True) <= 0.20          # 그날 포함 직전 120일 중 하위 20%
    RSI = Cf.apply(_rsi).where(Cf.notna().cumsum() > 28)
    ok = M & ~bad & Z.notna() & Zp.notna()
    lo = np.log(O.where((O > 0) & ~halt))
    fwd = {h: lo.shift(-(1 + h)) - lo.shift(-1) for h in HS}
    rel = {h: fwd[h].sub(fwd[h].where(M).mean(axis=1), axis=0) for h in HS}
    r = B["r"].fillna(0)
    rk14 = r.rolling(14).sum().where(M).rank(axis=1, pct=True)
    rk5 = r.rolling(5).sum().where(M).rank(axis=1, pct=True)
    bin1 = np.minimum((rk14 * 20).fillna(-1).astype(int), 19)
    bin2 = np.minimum((rk5 * 5).fillna(-1).astype(int), 4) * 5 + np.minimum((rk14 * 5).fillna(-1).astype(int), 4)
    reg = pd.read_parquet(REGIME)["p7"].reindex(M.index)

    A = pd.DataFrame({"ok": stack(ok)}); A = A[A["ok"]].drop(columns="ok")
    for h in HS:
        A[f"raw{h}"] = stack(fwd[h]).reindex(A.index); A[f"rel{h}"] = stack(rel[h]).reindex(A.index)
    A["b1"] = stack(bin1).reindex(A.index); A["b2"] = stack(bin2).reindex(A.index)
    A["sq"] = stack(sq).reindex(A.index).fillna(False).astype(bool)
    A["rsi"] = stack(RSI).reindex(A.index)
    A = A.reset_index(); A.columns = ["date", "ticker"] + list(A.columns[2:])
    log("기준 행", len(A))

    def ev_mask(kind, th):
        if kind == "in":
            return (Z >= th) & (Zp < th) if th > 0 else (Z <= th) & (Zp > th)
        return (Z < th) & (Zp >= th) if th > 0 else (Z > th) & (Zp <= th)

    def stats(ev, nonev, sgn):
        row = {"건수": len(ev)}
        for h in HS:
            for col in ["raw", "rel"]:
                x = ev[f"{col}{h}"] * 100; d = x.groupby(ev["date"]).mean()
                row[f"{col}{h}_mean"] = d.mean(); row[f"{col}{h}_t"] = nw_t(d, h)
                row[f"{col}{h}_med"] = x.median(); row[f"{col}{h}_hit"] = (np.sign(x) == sgn).sum() / max(x.notna().sum(), 1) * 100
            for b in ["b1", "b2"]:
                cell = nonev.groupby(["date", b])[f"rel{h}"].mean().rename("cm")
                z = ev.join(cell, on=["date", b]); ex = (z[f"rel{h}"] - z["cm"]) * 100
                dd = ex.groupby(z["date"]).mean(); row[f"{b}{h}_mean"] = dd.mean(); row[f"{b}{h}_t"] = nw_t(dd, h)
        return row

    Ai = A.set_index(["date", "ticker"])
    summ, sqrows, by_year, by_reg, overlap = [], [], [], [], []
    for name, kind, th, sgn in EVENTS:
        E = stack(ev_mask(kind, th) & ok); E = E[E].index
        ev = Ai.loc[Ai.index.intersection(E)].reset_index()
        nonev = A.merge(ev[["date", "ticker"]].assign(_e=1), on=["date", "ticker"], how="left"); nonev = nonev[nonev["_e"].isna()]
        summ.append({"사건": name, **stats(ev, nonev, sgn)})
        for lab_, part in [("스퀴즈 뒤", ev[ev["sq"]]), ("그 외", ev[~ev["sq"]])]:
            s = stats(part, nonev, sgn)
            sqrows.append({"사건": name, "구분": lab_, "건수": s["건수"], "비율%": len(part) / max(len(ev), 1) * 100,
                           "rel5": s["rel5_mean"], "rel5_t": s["rel5_t"], "rel20": s["rel20_mean"], "rel20_t": s["rel20_t"],
                           "b2_5": s["b25_mean"], "b2_5_t": s["b25_t"], "b2_20": s["b220_mean"], "b2_20_t": s["b220_t"]})
        ev["year"] = ev["date"].dt.year
        by_year.append((ev.groupby("year")["rel5"].mean() * 100).rename(name))
        ev["p7"] = ev["date"].map(reg).map({True: "⑦ 보유", False: "⑦ 현금"}).fillna("판정 전")
        g = ev.groupby("p7")
        by_reg.append(pd.DataFrame({"건수": g.size(), "상대5일%": g["rel5"].mean() * 100, "상대20일%": g["rel20"].mean() * 100}).assign(사건=name))
        rs = ev["rsi"].dropna()
        overlap.append((name, ((rs >= 70) if th > 0 else (rs <= 30)).mean() * 100, rs.median()))
        log(name, len(ev))

    S = pd.DataFrame(summ).set_index("사건"); S.to_csv(out / "s15_summary.csv")
    f = lambda k, p=2: (lambda r_: f"{r_[k]:+.{p}f}")  # noqa: E731

    def tab(cols_fmt, title):
        hdr = ["사건", "건수"] + [c for c, _ in cols_fmt]
        lines = [f"## {title}", "| " + " | ".join(hdr) + " |", "|---|" + "---:|" * (len(hdr) - 1)]
        for nm_, r_ in S.iterrows():
            lines.append(f"| {nm_} | {int(r_['건수']):,} | " + " | ".join(fn(r_) for _, fn in cols_fmt) + " |")
        return lines + [""]

    rep = ["# 볼린저밴드 돌파 뒤 — 되돌림인가 돌파인가 (s15)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "밴드 = 20일 ± kσ (운영 _bollinger 정의). 결과 = t+1 시가 → t+1+h 시가 로그수익(%). 평균·t = 날짜 평균과 Newey-West. "
           "'기대 방향' = 되돌림 해석(상단 뒤 하락·하단 뒤 상승). 통제② = 5일×14일 5분위 칸 비사건 대비.", "",
           f"표본 {len(A):,}행 (2015~2026 유니버스 멤버·정상 거래일)", ""]
    for col, lab in [("rel", "상대"), ("raw", "원")]:
        rep += tab([(f"{h}일", f(f"{col}{h}_mean")) for h in HS] + [(f"{h}일 t", f(f"{col}{h}_t", 1)) for h in HS],
                   f"{'1' if col == 'rel' else '2'}. {lab} 수익 날짜 평균(%) · t")
        rep += tab([(f"{h}일 중앙", f(f"{col}{h}_med")) for h in HS] + [(f"{h}일 기대방향%", f(f"{col}{h}_hit", 1)) for h in HS],
                   f"{'1' if col == 'rel' else '2'}-b. {lab} 수익 중앙값(%) · 되돌림 방향으로 간 비율")
    for b, lab in [("b1", "통제① 14일 수익 20분위"), ("b2", "통제② 5일×14일 5분위")]:
        rep += tab([(f"{h}일", f(f"{b}{h}_mean")) for h in HS] + [(f"{h}일 t", f(f"{b}{h}_t", 1)) for h in HS],
                   f"3. {lab} — 같은 날·같은 최근 수익 칸 비사건 대비 초과(%)")
    Q = pd.DataFrame(sqrows)
    rep += ["## 4. 스퀴즈(밴드 폭 120일 하위 20%) 뒤 vs 그 외", "| 사건 | 구분 | 건수 | 비율% | 상대5일 | t | 상대20일 | t | 통제②5일 | t | 통제②20일 | t |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rep += [f"| {q['사건']} | {q['구분']} | {int(q['건수']):,} | {q['비율%']:.1f} | {q['rel5']:+.2f} | {q['rel5_t']:+.1f} | {q['rel20']:+.2f} | {q['rel20_t']:+.1f} | "
            f"{q['b2_5']:+.2f} | {q['b2_5_t']:+.1f} | {q['b2_20']:+.2f} | {q['b2_20_t']:+.1f} |" for _, q in Q.iterrows()] + [""]
    Y = pd.concat(by_year, axis=1).T
    rep += ["## 5. 연도별 상대 5일(%)", "| 사건 | " + " | ".join(str(c) for c in Y.columns) + " |", "|---|" + "---:|" * len(Y.columns)]
    rep += [f"| {i} | " + " | ".join(f"{v:+.2f}" if pd.notna(v) else "" for v in r_) + " |" for i, r_ in Y.iterrows()] + [""]
    G = pd.concat(by_reg)
    rep += ["## 6. ⑦ 국면별", "| 사건 | 국면 | 건수 | 상대 5일% | 상대 20일% |", "|---|---|---:|---:|---:|"]
    rep += [f"| {r_['사건']} | {i} | {int(r_['건수']):,} | {r_['상대5일%']:+.2f} | {r_['상대20일%']:+.2f} |" for i, r_ in G.iterrows()] + [""]
    rep += ["## 7. RSI 와 겹침 — 같은 날 RSI ≥ 70 (상단 쪽) / ≤ 30 (하단 쪽)", "| 사건 | 겹침% | 그날 RSI 중앙값 |", "|---|---:|---:|"]
    rep += [f"| {a} | {b:.1f} | {c:.1f} |" for a, b, c in overlap] + [""]
    (out / "s15_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
