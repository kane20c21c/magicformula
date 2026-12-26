# -*- coding: utf-8 -*-
"""ma20_turn/t1_rule.py — 20일 이동평균 방향 전환 매매 1~3단계 (케인 2026-12-24).

    cd korean_mkt_study && python3 ma20_turn/t1_rule.py

규칙: 이동평균이 하락→상승으로 바뀐 첫날 t (종가 판정) → 다음 거래일 시가 매수, 상승→하락 첫날 → 다음 거래일 시가 매도.
      값이 같은 날은 직전 상태 유지. 손절·목표가 없음. 왕복 0.23%. 정지일은 이동평균 계산에서 뺀다.
방향의 정의 (항등식): SMA n = C_t vs C_{t-n} · WMA n(직선) = C_t vs 직전 n일 단순평균 · EMA = C_t vs EMA_{t-1}.
대상 = golden_state s0_members (시점 그대로 유니버스, 431종목 이력). 매수는 멤버인 날만, 매도는 멤버가 아니어도 규칙대로.
합계 비교: 매일 '대상 종목(전날 멤버 또는 보유 중)' 에 1/N 씩, 신호 없는 종목 몫은 현금 — 규칙 vs 전부 보유 vs 같은 비중 보유.
한계: 배당 제외(양쪽 같음) · 합계는 매일 1/N 재조정 가정(재조정 비용 없음, 양쪽 같음) · 슬리피지 없음.
산출 (git 밖): ma20_turn/out/t1_*.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; KMS = HERE.parent
sys.path.insert(0, str(KMS))
import kms_data as K  # noqa: E402

OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
FEE = 0.00115; START = pd.Timestamp("2016-01-04"); MID = pd.Timestamp("2021-01-01")


def raw_sign(c, kind):
    """이동평균이 어제보다 오르면 +1, 내리면 -1, 같거나 모르면 0."""
    n = int(kind[3:5]); s = pd.Series(c)
    if kind.startswith("SMA"):
        ref = s.shift(n)
    elif kind.startswith("WMA"):
        ref = s.shift(1).rolling(n).mean()
    else:
        ref = s.ewm(span=n, adjust=False).mean().shift(1); ref.iloc[:3 * n] = np.nan
    d = (s - ref).to_numpy()
    return np.where(np.isnan(d), 0, np.sign(np.where(np.abs(d) < 1e-9 * s, 0, d))).astype(int)


def state(sg, confirm=1):
    out = np.zeros(len(sg), int); cur = 0; run = 0; last = 0
    for i, x in enumerate(sg):
        if x != 0:
            run = run + 1 if x == last else 1; last = x
            if run >= confirm:
                cur = x
        out[i] = cur
    return out


def load():
    M = pd.read_parquet(KMS / "golden_state" / "out" / "s0_members.parquet"); M = M.loc[:, M.any()]
    px = K.load("prices", columns=["open", "close", "volume"]).reset_index()
    px = px[px.ticker.isin(M.columns)].drop_duplicates(["date", "ticker"], keep="last")
    W = {c: px.pivot(index="date", columns="ticker", values=c).reindex(index=M.index, columns=M.columns).astype(float) for c in ["open", "close", "volume"]}
    return M.fillna(False).astype(bool), W["open"], W["close"], W["volume"]


def gate_up(c, n=60):
    """n일선이 오르는 중이면 True (같은 날은 직전 상태 유지)."""
    return state(raw_sign(c, f"SMA{n}")) == 1


def entry(st, g60, i, gate):
    """매수 신호일 판정. gate None = 20일선 상승 전환 · A = 전환일에 60일선 상승 중일 때만 · B = 둘 다 상승이 된 첫날."""
    if gate == "B":
        return st[i] == 1 and g60[i] and not (st[i - 1] == 1 and g60[i - 1])
    up = st[i] == 1 and st[i - 1] == -1
    return up and (gate is None or g60[i])


def run(kind, M, O, C, V, confirm=1, dates=None, gate=None):
    """반환: 거래표 T, 종목×날 보유수익 S(비용 전)·비용 K·보유 여부 P·종가수익 R·대상일 E"""
    dates = M.index; nd = len(dates); i0 = dates.searchsorted(START)
    cols = M.columns; shp = (nd, len(cols))
    S = np.zeros(shp); Kc = np.zeros(shp); P = np.zeros(shp); R = np.zeros(shp); tr = []
    Mv = M.to_numpy()
    for j, tk in enumerate(cols):
        o, c, v = O[tk].to_numpy(), C[tk].to_numpy(), V[tk].to_numpy()
        ok = np.where(np.isfinite(o) & np.isfinite(c) & np.isfinite(v) & (o > 0) & (c > 0) & (v > 0))[0]
        if len(ok) < 40:
            continue
        oo, cc = o[ok], c[ok]
        r = np.zeros(len(ok)); r[1:] = cc[1:] / cc[:-1] - 1; R[ok, j] = r
        st = state(raw_sign(cc, kind), confirm); g60 = gate_up(cc); n = len(ok); ent = None
        for i in range(1, n):
            up = entry(st, g60, i, gate); dn = st[i] == -1 and st[i - 1] == 1
            if ent is None and up and ok[i] >= i0 and Mv[ok[i], j] and i + 1 < n:
                ent = i
            elif ent is not None and (dn or i == n - 1):
                b = ent + 1
                if dn and i + 1 < n:
                    e = i + 1; pe = oo[e]; why = "전환"
                else:
                    e = n - 1; pe = cc[e]; why = "보유 중" if ok[-1] == nd - 1 else "상장폐지·합병"
                if e < b:
                    ent = None; continue
                g = pe / oo[b] - 1; net = pe / oo[b] * (1 - FEE) / (1 + FEE) - 1
                seg = cc[b:e + 1]
                tr.append((tk, dates[ok[ent]], dates[ok[b]], dates[ok[e]], e - b, i - ent, g, net, seg.max() / oo[b] - 1, why))
                for q in range(b, e + 1):
                    if q == b:
                        x = (cc[q] if q < e or why != "전환" else pe) / oo[q] - 1
                    elif q == e and why == "전환":
                        x = pe / cc[q - 1] - 1
                    else:
                        x = r[q]
                    S[ok[q], j] = x; P[ok[q], j] = 1
                # 정지일도 보유로 센다 (수익 0)
                P[ok[b]:ok[e] + 1, j] = 1
                Kc[ok[b], j] += FEE; Kc[ok[e], j] += FEE
                ent = None
    T = pd.DataFrame(tr, columns=["ticker", "sig", "buy", "sell", "hold", "sigdays", "gross", "net", "mfe", "why"])
    E = np.vstack([np.zeros((1, len(cols)), bool), Mv[:-1]]) | (P > 0)
    E[:i0] = False
    # 상장폐지 뒤·가격 없음 제외
    listed = C.notna().to_numpy(); E &= listed
    return T, S, Kc, P, R, E


def agg(S, Kc, P, R, E, dates):
    N = E.sum(1); k = N > 0
    d = pd.DataFrame({"gross": np.where(E, S, 0).sum(1)[k] / N[k], "cost": np.where(E, Kc, 0).sum(1)[k] / N[k],
                      "expo": np.where(E, P, 0).sum(1)[k] / N[k], "ew": np.where(E, R, 0).sum(1)[k] / N[k], "n": N[k]}, index=dates[k])
    d["net"] = d.gross - d.cost
    d["same"] = d.expo.mean() * d.ew
    return d


def met(r):
    q = (1 + r).cumprod(); y = len(r) / 245.5
    dd = (q / np.maximum(q.cummax(), 1) - 1).min()
    return dict(total=(q.iloc[-1] - 1) * 100, cagr=(q.iloc[-1] ** (1 / y) - 1) * 100, mdd=dd * 100, vol=r.std() * 245.5 ** .5 * 100, sharpe=r.mean() / r.std() * 245.5 ** .5)


def nw_t(x, L=20):
    x = np.asarray(x); m = x.mean(); u = x - m; n = len(x); s = (u @ u) / n
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (u[l:] @ u[:-l]) / n
    return m / (s / n) ** .5


def alpha(y, x, L=20):
    X = np.c_[np.ones(len(x)), x]; b = np.linalg.lstsq(X, y, rcond=None)[0]; u = y - X @ b
    Z = X * u[:, None]; S = Z.T @ Z
    for l in range(1, L + 1):
        G = Z[l:].T @ Z[:-l]; S += (1 - l / (L + 1)) * (G + G.T)
    XX = np.linalg.inv(X.T @ X); V = XX @ S @ XX
    return b[0] * 245.5 * 100, b[0] / V[0, 0] ** .5, b[1]


def tstat(T):
    w = T[T.net > 0].net; l = T[T.net <= 0].net; s = T.net.sort_values(ascending=False); k = max(1, int(len(s) * .05))
    return dict(n=len(T), win=len(w) / len(T) * 100, mean=T.net.mean() * 100, gross=T.gross.mean() * 100, med=T.net.median() * 100, avgw=w.mean() * 100, avgl=l.mean() * 100,
                payoff=w.mean() / -l.mean(), hold=T.hold.mean(), hmed=T.hold.median(), whip=(T.sigdays <= 5).mean() * 100, whipmean=T[T.sigdays <= 5].net.mean() * 100,
                nonwhip=T[T.sigdays > 5].net.mean() * 100, sum_all=T.net.sum(), sum_top5=s.iloc[:k].sum(), mean_ex_top5=s.iloc[k:].mean() * 100)


VARS = [("SMA20", 1), ("SMA20", 2), ("WMA20", 1), ("WMA29", 1), ("EMA20", 1)]


def main():
    M, O, C, V = load(); dates = M.index
    k2 = K.load("kospi200_daily"); k2.index = pd.to_datetime(k2.index); kc = k2["Close"].astype(float).reindex(dates).ffill()
    bull = (kc > kc.rolling(200).mean()).shift(1)
    rows, ts, yr, per = [], [], {}, []
    for kind, cf in VARS:
        nm = kind + ("" if cf == 1 else f"_확인{cf}일")
        T, S, Kc, P, R, E = run(kind, M, O, C, V, cf); T.to_csv(OUT / f"t1_trades_{nm}.csv", index=False, encoding="utf-8-sig")
        D = agg(S, Kc, P, R, E, dates); D.to_csv(OUT / f"t1_daily_{nm}.csv", encoding="utf-8-sig")
        ts.append(dict(rule=nm, **tstat(T)))
        for pn, m in [("전체", D.index >= START), ("2016~2020", D.index < MID), ("2021~2026", D.index >= MID)]:
            d = D[m]; same = d.expo.mean() * d.ew; a, at, b = alpha(d.net.to_numpy(), d.ew.to_numpy()); ag, agt, _ = alpha(d.gross.to_numpy(), d.ew.to_numpy())
            for w, r in [("규칙(비용 뒤)", d.net), ("규칙(비용 전)", d.gross), ("같은 비중 보유", same), ("전부 보유", d.ew)]:
                rows.append(dict(rule=nm, period=pn, what=w, expo=d.expo.mean() * 100 if "보유" != w[-2:] or "같은" in w else 100, costyr=d.cost.mean() * 24550, **met(r),
                                 alpha=a if "뒤" in w else ag if "전)" in w else np.nan, alpha_t=at if "뒤" in w else agt if "전)" in w else np.nan, beta=b))
            per.append(dict(rule=nm, period=pn, diff_yr=(d.net - same).mean() * 24550, diff_t=nw_t(d.net - same), diffg_yr=(d.gross - same).mean() * 24550, diffg_t=nw_t(d.gross - same)))
        for rg, m in [("K200>200일선", bull.reindex(D.index) == 1), ("K200<200일선", bull.reindex(D.index) == 0)]:
            d = D[m.to_numpy()]; per.append(dict(rule=nm, period=rg, days=len(d), net_yr=d.net.mean() * 24550, ew_yr=d.ew.mean() * 24550, expo=d.expo.mean() * 100,
                                      diff_yr=(d.net - d.expo.mean() * d.ew).mean() * 24550))
        f = lambda x: ((1 + x).groupby(x.index.year).prod() - 1) * 100
        yr[nm] = f(D.net)
        if nm == "SMA20":
            yr["SMA20 비용 전"] = f(D.gross); yr["같은 비중"] = f(D.same); yr["전부 보유"] = f(D.ew); yr["비중%"] = D.expo.groupby(D.index.year).mean() * 100
            # 종목별
            z = []
            for j, tk in enumerate(M.columns):
                e = E[:, j]
                if e.sum() < 250: continue
                r = S[e, j] - Kc[e, j]; h = R[e, j]; f0 = P[e, j].mean()
                q = np.cumprod(1 + r); qh = np.cumprod(1 + h)
                dd = lambda q: (q / np.maximum.accumulate(np.r_[1, q])[1:] - 1).min() * 100
                z.append((tk, e.sum(), f0 * 100, (q[-1] - 1) * 100, (np.prod(1 + f0 * h) - 1) * 100, (qh[-1] - 1) * 100, dd(q), dd(qh)))
            Z = pd.DataFrame(z, columns=["ticker", "days", "expo", "rule", "same", "hold", "mdd_rule", "mdd_hold"]); Z.to_csv(OUT / "t1_by_stock.csv", index=False, encoding="utf-8-sig")
            print("종목별", len(Z), "규칙>보유", (Z.rule > Z.hold).mean(), "규칙>같은비중", (Z.rule > Z.same).mean(), "규칙 플러스", (Z.rule > 0).mean(), "보유 플러스", (Z.hold > 0).mean()); print(Z.describe().T.round(1))
            # 자리바꿈 검정: 보유 여부를 날짜축으로 통째로 밀어 우연 분포 (종가수익 기준)
            ix = np.where(E.any(1))[0]; Pp, Rr, Ee = P[ix], R[ix], E[ix]
            hold_close = lambda sh: (np.where(Ee, np.roll(Pp, sh, 0) * Rr, 0).sum(1) / Ee.sum(1))
            def exc(sh):
                p = np.where(Ee, np.roll(Pp, sh, 0), 0); x = (p * Rr).sum(1) / Ee.sum(1); w = p.sum(1) / Ee.sum(1); ew = np.where(Ee, Rr, 0).sum(1) / Ee.sum(1)
                return (x.mean() - w.mean() * ew.mean()) * 24550
            real = exc(0); null = np.array([exc(s) for s in range(60, len(ix) - 60, 10)])
            print("밀기 검정 real(체결일 종가 근사)", round(real, 2), "null mean/sd", null.mean().round(2), null.std().round(2), "p", (null >= real).mean().round(3))
            # 점검: 거래 재구성
            chk = T.groupby("ticker").gross.apply(lambda x: np.log1p(x).sum()); s2 = pd.Series(np.log1p(S).sum(0), index=M.columns).reindex(chk.index)
            print("거래↔일별 재구성 최대 차", (chk - s2).abs().max()); print(T.why.value_counts().to_dict())
            bad = (np.abs(np.log1p(S)) > np.log(1.305)); print("±30.5% 밖 보유일", bad.sum(), "합", S[bad].sum())
    # 지수 자체
    for kind, cf in VARS:
        kk = k2.reindex(dates); o = kk["Open"].astype(float).to_frame("K"); c = kk["Close"].astype(float).to_frame("K")
        T, S, Kc, P, R, E = run(kind, pd.DataFrame(True, index=dates, columns=["K"]), o, c, c * 0 + 1, cf); D = agg(S, Kc, P, R, E, dates)
        print("K200", kind, cf, len(T), {k: round(v, 1) for k, v in met(D.net).items()}, "보유", {k: round(v, 1) for k, v in met(D.ew).items()}, "같은비중", {k: round(v, 1) for k, v in met(D.same).items()}, round(D.expo.mean() * 100))
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    ts = pd.DataFrame(ts); rows = pd.DataFrame(rows); per = pd.DataFrame(per); yr = pd.DataFrame(yr)
    for n, d in [("tstat", ts), ("agg", rows), ("diff", per), ("year", yr)]:
        d.to_csv(OUT / f"t1_{n}.csv", encoding="utf-8-sig"); print("\n##", n); print(d.round(2).to_string())


if __name__ == "__main__":
    main()
