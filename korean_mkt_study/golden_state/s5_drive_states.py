# -*- coding: utf-8 -*-
"""golden_state/s5_drive_states.py — 나-1: 앞으로 5·10일 '드라이브 모양' 상태의 비율 (케인 2026-12-18).

    cd korean_mkt_study && python3 golden_state/s5_drive_states.py

드라이브 = 같은 부호가 3일 이상 이어진 구간 (길이 상관없이 한 개 — 상상상상상하상상상상 = 2개, 상상상상상상하상상하 = 1개).
부호 = 그날 유니버스 대비 상대 로그수익 e (케인 결정: 상대수익으로 센다. 원수익 기준은 비교용으로만).
창 = t+1 … t+H 의 일별 수익 (종가→종가). t 는 그날 시점 그대로 유니버스 멤버, 창 안에 정지·±30.5% 밖 날 없음.
10일 상태: 없음 · 단일 상승 · 단일 하락 · 상-상 · 상-하 · 하-상 · 하-하 · 세 개 (방향이 바뀌는 드라이브는 붙을 수 있어 10일에 3개가 가능)
5일 상태: 롱 상승(상승 연속 4~5) · 상승(정확히 3) · 없음 · 하락(정확히 3) · 롱 하락(4~5) — 5일엔 상승·하락 드라이브가 함께 못 생긴다(3+3>5)
비교 기준: 동전(매일 ½) 일 때의 이론 비율 = 2^H 가지 모양을 모두 센 값.
⑦ 국면: market_layer archive v1.0 (2015~) 의 p7 (True = 보유).
산출: golden_state/out/s5/s5_report.md · states_h{5,10}.parquet (date·ticker·state·rel·raw)
"""
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s2_report import md  # noqa: E402

KMS = HERE.parent
REGIME = KMS.parent / "output" / "market_layer" / "archive" / "regime_history_v1.0_all.parquet"
S10 = ["없음", "단일 상승", "단일 하락", "상-상", "상-하", "하-상", "하-하", "세 개"]
S5 = ["롱 상승", "상승", "없음", "하락", "롱 하락"]


def drives(bits):
    """bits: 1 = 상승, 0 = 하락 (길이 H). 반환 = [(방향, 길이), ...] 길이 3 이상 구간만."""
    return [(k, n) for k, g in groupby(bits) for n in [len(list(g))] if n >= 3]


def label10(bits):
    d = drives(bits)
    if not d:
        return "없음"
    if len(d) == 1:
        return "단일 상승" if d[0][0] else "단일 하락"
    if len(d) == 2:
        return ("상" if d[0][0] else "하") + "-" + ("상" if d[1][0] else "하")
    return "세 개"


def label5(bits):
    d = drives(bits)
    if not d:
        return "없음"
    k, n = d[0]
    return ("롱 상승" if n >= 4 else "상승") if k else ("롱 하락" if n >= 4 else "하락")


def table(H):
    """모양(정수 마스크, 비트 j = t+1+j 날) → 상태 이름."""
    f = label10 if H == 10 else label5
    return np.array([f([(m >> j) & 1 for j in range(H)]) for m in range(2 ** H)], dtype=object)


def masks(sign_up, ok, H):
    """sign_up: T×N (1/0), ok: T×N 유효. t 마다 t+1…t+H 를 비트로."""
    T, N = sign_up.shape
    m = np.zeros((T, N), dtype=np.int64); valid = np.ones((T, N), dtype=bool)
    for j in range(H):
        sh = np.zeros((T, N), dtype=np.int64); v = np.zeros((T, N), dtype=bool)
        sh[:T - 1 - j] = sign_up[1 + j:]; v[:T - 1 - j] = ok[1 + j:]
        m |= sh << j; valid &= v
    return m, valid


def main():
    out_dir = OUT / "s5"; out_dir.mkdir(parents=True, exist_ok=True)
    B = base()
    M, e, r, bad = B["M"], B["e"], B["r"], B["bad"]
    cols, idx = M.columns, M.index
    reg = pd.read_parquet(REGIME)["p7"].reindex(idx)
    rep = ["# 나-1 — 앞으로 5·10일 드라이브 모양 상태 비율 (s5)", "",
           "부호 기준: **상대** = 그날 유니버스 대비 상대 로그수익 (모델용) · 원 = 원 로그수익 (비교용). 동전 = 매일 ½ 일 때 이론 비율.", ""]
    O = B["O"]
    for H in (5, 10):
        tab = table(H); names = S10 if H == 10 else S5
        coin = pd.Series(tab).value_counts(normalize=True).reindex(names) * 100
        res = {}
        for basis, X in [("상대", e), ("원", r)]:
            okx = (~bad & X.notna() & (X != 0)).to_numpy()
            m, valid = masks((X.to_numpy() > 0).astype(np.int64), okx, H)
            keep = M.to_numpy() & valid
            lab = pd.Series(tab[m[keep]])
            ti, ci = np.nonzero(keep)
            res[basis] = pd.DataFrame({"date": idx[ti], "ticker": cols[ci], "state": lab.to_numpy()})
        d = res["상대"]
        d["raw_state"] = res["원"].set_index(["date", "ticker"])["state"].reindex(pd.MultiIndex.from_frame(d[["date", "ticker"]])).to_numpy()
        # 상대 로그수익 (시가 기준, 목표와 같은 정의): ln(O[t+1+H]/O[t+1]) − 그날 유니버스 평균
        lo = np.log(O.where(O > 0))
        fwd = lo.shift(-(1 + H)) - lo.shift(-1)
        fwd_rel = fwd.sub(fwd.where(M).mean(axis=1), axis=0)
        d["fwd_rel"] = fwd_rel.stack(future_stack=True).reindex(pd.MultiIndex.from_frame(d[["date", "ticker"]])).to_numpy()
        d["year"] = d["date"].dt.year; d["p7"] = d["date"].map(reg)
        d.to_parquet(out_dir / f"states_h{H}.parquet", index=False)
        share = pd.DataFrame({"상대%": d["state"].value_counts(normalize=True) * 100,
                              "원%": d["raw_state"].value_counts(normalize=True) * 100, "동전%": coin}).reindex(names)
        share["상대 − 동전 (%p)"] = share["상대%"] - share["동전%"]
        g = d.groupby("state")["fwd_rel"]
        share[f"{H}일 상대 로그수익 평균%"] = g.mean().reindex(names) * 100
        share["양수 비율%"] = g.apply(lambda s: (s > 0).mean() * 100).reindex(names)
        share.index.name = "상태"
        rep += [f"## {H}일 — 행 {len(d):,}", md(share, "{:+.2f}"), ""]
        yr = pd.crosstab(d["year"], d["state"], normalize="index").reindex(columns=names) * 100
        yr.index.name = "연도"
        rep += [f"### {H}일 상대 기준 — 연도별 비율 %", md(yr, "{:.1f}"), ""]
        rg = pd.crosstab(d["p7"].map({True: "⑦ 보유", False: "⑦ 현금"}).fillna("판정 전"), d["state"], normalize="index").reindex(columns=names) * 100
        rg.index.name = "국면"
        rep += [f"### {H}일 상대 기준 — ⑦ 국면별 비율 %", md(rg, "{:.1f}"), ""]
        if H == 10:
            ex = d[d["state"] == "세 개"].head(1)
            rep += [f"- '세 개' 예: {len(d[d['state'] == '세 개']):,}행 ({(d['state'] == '세 개').mean() * 100:.2f}%)"
                    + (f" · 첫 사례 {ex['date'].iloc[0].date()} {ex['ticker'].iloc[0]}" if len(ex) else ""), ""]
    (out_dir / "s5_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
