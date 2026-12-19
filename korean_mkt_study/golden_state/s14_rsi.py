"""golden_state/s14_rsi.py — RSI 과매수·과매도 뒤 가격이 실제로 되돌아오나 (케인 2026-12-19).

    cd korean_mkt_study && python3 golden_state/s14_rsi.py

RSI = 운영 magic_formula.indicators._rsi (Wilder, 14). 종가는 거래정지일을 직전 종가로 채워 계산.
사건 (t 종가 기준, t 에 유니버스 멤버 · 정상 거래일):
  진입형  상향 70·80 = RSI 가 문턱을 위로 뚫음 / 하향 30·20 = 아래로 뚫음
  탈출형  70·80 아래로 복귀 / 30·20 위로 복귀
결과 = t+1 시가 → t+1+h 시가 로그수익 (h = 1·5·10·20), 원 / 유니버스 대비 상대(그날 멤버 평균 차감).
t 값 = 날짜별 평균 → 날짜 시계열에 Newey-West(시차 h).
통제 = 같은 날 · 같은 최근 수익 칸의 비사건 종목 평균을 뺀 초과수익 (①14일 수익 20분위 ②5일×14일 각 5분위).
산출: out/s14/s14_report.md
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
from magic_formula.indicators import _rsi  # noqa: E402

KMS = HERE.parent
REGIME = KMS.parent / "output" / "market_layer" / "archive" / "regime_history_v1.0_all.parquet"
HS = [1, 5, 10, 20]
# (이름, 종류, 문턱, 기대 방향: −1 = 이후 하락 기대 / +1 = 반등 기대)
EVENTS = [("상향 70", "in", 70, -1), ("상향 80", "in", 80, -1), ("하향 30", "in", 30, +1), ("하향 20", "in", 20, +1),
          ("70 아래 복귀", "out", 70, -1), ("80 아래 복귀", "out", 80, -1), ("30 위 복귀", "out", 30, +1), ("20 위 복귀", "out", 20, +1)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def nw_t(s: pd.Series, lag: int) -> float:
    x = s.dropna().to_numpy(); n = len(x)
    if n < 30:
        return np.nan
    u = x - x.mean(); v = (u @ u) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / n
    return x.mean() / np.sqrt(v / n)


def main():
    out = OUT / "s14"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, O, C, halt, bad = B["M"], B["O"], B["C"], B["halt"], B["bad"]
    Cf = C.where(~halt).ffill()
    R = Cf.apply(_rsi)
    R = R.where(Cf.notna().cumsum() > 28)          # 워밍업 28일
    Rp = R.shift(1)
    ok = M & ~bad & R.notna() & Rp.notna()
    lo = np.log(O.where((O > 0) & ~halt))
    fwd = {h: lo.shift(-(1 + h)) - lo.shift(-1) for h in HS}
    rel = {h: fwd[h].sub(fwd[h].where(M).mean(axis=1), axis=0) for h in HS}
    r = B["r"].fillna(0)
    r5, r14 = r.rolling(5).sum(), r.rolling(14).sum()
    reg = pd.read_parquet(REGIME)["p7"].reindex(M.index)
    log("재료 끝")

    def ev_mask(kind, th):
        if kind == "in":
            return (R >= th) & (Rp < th) if th >= 50 else (R <= th) & (Rp > th)
        return (R < th) & (Rp >= th) if th >= 50 else (R > th) & (Rp <= th)

    # 통제 칸 (그날 멤버 안 순위)
    rk14 = r14.where(M).rank(axis=1, pct=True)
    rk5 = r5.where(M).rank(axis=1, pct=True)
    bin1 = np.minimum((rk14 * 20).fillna(-1).astype(int), 19)
    bin2 = np.minimum((rk5 * 5).fillna(-1).astype(int), 4) * 5 + np.minimum((rk14 * 5).fillna(-1).astype(int), 4)

    def stack(X):
        return X.stack(future_stack=True)

    base_rows = pd.DataFrame({"ok": stack(ok)})
    base_rows = base_rows[base_rows["ok"]].drop(columns="ok")
    for h in HS:
        base_rows[f"raw{h}"] = stack(fwd[h]).reindex(base_rows.index)
        base_rows[f"rel{h}"] = stack(rel[h]).reindex(base_rows.index)
    base_rows["b1"] = stack(bin1).reindex(base_rows.index)
    base_rows["b2"] = stack(bin2).reindex(base_rows.index)
    base_rows["rsi"] = stack(R).reindex(base_rows.index)
    base_rows = base_rows.reset_index(); base_rows.columns = ["date", "ticker"] + list(base_rows.columns[2:])
    log("기준 행", len(base_rows))

    rep = ["# RSI 과매수·과매도 뒤 되돌림 (s14)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "RSI14 = 운영 _rsi (Wilder). 결과 = t+1 시가 → t+1+h 시가 로그수익(%). 상대 = 유니버스 평균 차감. "
           "'기대 방향' = 과매수 뒤 하락 / 과매도 뒤 상승. 평균·t = 날짜마다 사건 평균을 낸 뒤의 평균과 Newey-West t. 통제① = 14일 수익 20분위, 통제② = 5일×14일 5분위 칸의 비사건 종목 대비.", "",
           f"표본: 2015~2026 유니버스 멤버·정상 거래일 {len(base_rows):,}행", ""]
    allm = {h: base_rows[f"raw{h}"].mean() * 100 for h in HS}
    rep += ["기준선(모든 행) 원 수익 평균: " + " · ".join(f"{h}일 {allm[h]:+.2f}%" for h in HS), ""]

    summ, by_year, by_reg, revert = [], [], [], []
    for name, kind, th, sgn in EVENTS:
        em = ev_mask(kind, th) & ok
        E = stack(em); E = E[E].index
        ev = base_rows.set_index(["date", "ticker"]).loc[base_rows.set_index(["date", "ticker"]).index.intersection(E)].reset_index()
        n = len(ev)
        row = {"사건": name, "건수": n}
        nonev = base_rows.merge(ev[["date", "ticker"]].assign(_e=1), on=["date", "ticker"], how="left")
        nonev = nonev[nonev["_e"].isna()]
        for h in HS:
            for col in ["raw", "rel"]:
                x = ev[f"{col}{h}"] * 100
                d = x.groupby(ev["date"]).mean()
                row[f"{col}{h}_pool"] = x.mean(); row[f"{col}{h}_mean"] = d.mean(); row[f"{col}{h}_med"] = x.median()
                row[f"{col}{h}_hit"] = ((np.sign(x) == sgn).sum() / x.notna().sum()) * 100
                row[f"{col}{h}_t"] = nw_t(d, h)
            for b in ["b1", "b2"]:
                cell = nonev.groupby(["date", b])[f"rel{h}"].mean().rename("cm")
                z = ev.join(cell, on=["date", b])
                ex = (z[f"rel{h}"] - z["cm"]) * 100
                dd = ex.groupby(z["date"]).mean(); row[f"{b}{h}_mean"] = dd.mean(); row[f"{b}{h}_t"] = nw_t(dd, h)
        summ.append(row)
        ev["year"] = ev["date"].dt.year
        by_year.append((ev.groupby("year")["rel5"].mean() * 100).rename(name))
        ev["p7"] = ev["date"].map(reg).map({True: "⑦ 보유", False: "⑦ 현금"}).fillna("판정 전")
        g = ev.groupby("p7")
        by_reg.append(pd.DataFrame({"건수": g.size(), "상대5일%": g["rel5"].mean() * 100, "상대20일%": g["rel20"].mean() * 100}).assign(사건=name))
        # RSI 가 50 을 다시 건너는 데 걸린 거래일 (중앙값)
        Rv = R.to_numpy(); ix = {d: i for i, d in enumerate(R.index)}; cx = {c: j for j, c in enumerate(R.columns)}
        samp = ev.sample(min(5000, n), random_state=1) if n else ev
        days = []
        for d_, t_ in zip(samp["date"], samp["ticker"]):
            i, j = ix[d_], cx[t_]; seg = Rv[i + 1:i + 61, j]
            hit = np.where((seg < 50) if th >= 50 else (seg > 50))[0]
            days.append(hit[0] + 1 if len(hit) else np.nan)
        revert.append((name, np.nanmedian(days) if days else np.nan, np.mean(np.isnan(days)) * 100 if days else np.nan))
        log(name, n)

    S = pd.DataFrame(summ).set_index("사건")
    S.to_csv(out / "s14_summary.csv")

    def tab(cols_fmt, title, note=""):
        lines = [f"## {title}"] + ([note, ""] if note else [])
        hdr = ["사건", "건수"] + [c for c, _ in cols_fmt]
        lines += ["| " + " | ".join(hdr) + " |", "|---|" + "---:|" * (len(hdr) - 1)]
        for nm_, r_ in S.iterrows():
            lines.append(f"| {nm_} | {int(r_['건수']):,} | " + " | ".join(f(r_) for _, f in cols_fmt) + " |")
        return lines + [""]

    f = lambda k, p=2: (lambda r_: f"{r_[k]:+.{p}f}")  # noqa: E731
    for col, lab in [("rel", "상대"), ("raw", "원")]:
        rep += tab([(f"{h}일 평균", f(f"{col}{h}_mean")) for h in HS] + [(f"{h}일 t", f(f"{col}{h}_t", 1)) for h in HS],
                   f"{'1' if col == 'rel' else '2'}. {lab} 수익 — 날짜 평균(%) · t (사건이 몰린 날에 휘둘리지 않게 날짜마다 평균 낸 뒤 평균)")
        rep += tab([(f"{h}일 단순평균", f(f"{col}{h}_pool")) for h in HS], f"{'1' if col == 'rel' else '2'}-a. {lab} 수익 — 사건 단순평균(%) (참고: 몰린 날 비중이 큼)")
        rep += tab([(f"{h}일 중앙", f(f"{col}{h}_med")) for h in HS] + [(f"{h}일 기대방향%", f(f"{col}{h}_hit", 1)) for h in HS],
                   f"{'1' if col == 'rel' else '2'}-b. {lab} 수익 중앙값(%) · 기대 방향으로 간 비율")
    for b, lab in [("b1", "통제① 14일 수익 20분위"), ("b2", "통제② 5일×14일 5분위")]:
        rep += tab([(f"{h}일 초과", f(f"{b}{h}_mean")) for h in HS] + [(f"{h}일 t", f(f"{b}{h}_t", 1)) for h in HS],
                   f"3. {lab} — 같은 날·같은 최근 수익 칸의 비사건 종목 대비 상대 초과수익(%)")
    Y = pd.concat(by_year, axis=1).T
    rep += ["## 4. 연도별 상대 5일 평균(%)", "| 사건 | " + " | ".join(str(c) for c in Y.columns) + " |", "|---|" + "---:|" * len(Y.columns)]
    rep += [f"| {i} | " + " | ".join(f"{v:+.2f}" if pd.notna(v) else "" for v in r_) + " |" for i, r_ in Y.iterrows()] + [""]
    G = pd.concat(by_reg)
    rep += ["## 5. 통일장 ⑦ 국면별 (v1.0 동결 이력)", "| 사건 | 국면 | 건수 | 상대 5일% | 상대 20일% |", "|---|---|---:|---:|---:|"]
    rep += [f"| {r_['사건']} | {i} | {int(r_['건수']):,} | {r_['상대5일%']:+.2f} | {r_['상대20일%']:+.2f} |" for i, r_ in G.iterrows()] + [""]
    rep += ["## 6. RSI 가 50 을 다시 건너는 데 걸린 거래일 (사건당 최대 5,000건 표본)", "| 사건 | 중앙값(일) | 60일 안에 못 건넘% |", "|---|---:|---:|"]
    rep += [f"| {a} | {b:.0f} | {c:.1f} |" for a, b, c in revert] + [""]
    (out / "s14_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
