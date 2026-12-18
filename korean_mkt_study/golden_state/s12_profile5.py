"""golden_state/s12_profile5.py — 앞으로 5일 6상태별 이론 변수 23개의 t ~ t−4 평균 z 경로 (케인 2026-12-18).

    cd korean_mkt_study && python3 golden_state/s12_profile5.py

6상태 = s5 의 5일 상태에서 '없음' 을 5일 상대 로그수익 합(t+1~t+5 일별 e 합)의 부호로 둘로 나눔:
  롱 상승 · 상승 · 없음-상승 · 없음-하락 · 하락 · 롱 하락
z = 그날 유니버스 안 순위 정규점수 (s7 daily_z, 결측 0). 시차 t−k = 같은 종목의 k 거래일 전 z
(그날 유니버스 밖이었으면 결측 → 평균에서 빠짐). 적합 없음 — 평균만.
산출: out/s12/s12_report.md · profile.csv (상태 × 변수 × 시차)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s5_drive_states import masks, label5  # noqa: E402
from s6_theory_panel import FEATS  # noqa: E402
from s7_ridge import daily_z, KOR  # noqa: E402

ORDER = ["롱 상승", "상승", "없음-상승", "없음-하락", "하락", "롱 하락"]
LAGS = range(5)


def states6():
    B = base(); M, e, bad = B["M"], B["e"], B["bad"]
    H = 5
    lab = np.array([label5([(m >> j) & 1 for j in range(H)]) for m in range(2 ** H)], dtype=object)
    okx = (~bad & e.notna() & (e != 0)).to_numpy()
    m, valid = masks((e.to_numpy() > 0).astype(np.int64), okx, H)
    keep = M.to_numpy() & valid
    y = e.rolling(H, min_periods=H).sum().shift(-H).to_numpy()[keep]
    st = lab[m[keep]].astype(object)
    st = np.where(st == "없음", np.where(y > 0, "없음-상승", "없음-하락"), st)
    ti, ci = np.nonzero(keep)
    return pd.DataFrame({"date": M.index[ti], "ticker": M.columns[ci], "st6": st}), M.index


def main():
    out = OUT / "s12"; out.mkdir(parents=True, exist_ok=True)
    S, idx = states6()
    d = pd.read_parquet(OUT / "s6" / "panel.parquet", columns=["date", "ticker"] + list(FEATS))
    feats = list(FEATS)
    Z = daily_z(d, feats)
    Z[["date", "ticker"]] = d[["date", "ticker"]]
    lagged = {}
    for f in feats:
        P = Z.pivot(index="date", columns="ticker", values=f).reindex(idx)
        for k in LAGS:
            lagged[f"{f}|{k}"] = P.shift(k).stack(future_stack=True)
    L = pd.DataFrame(lagged)
    L.index.names = ["date", "ticker"]
    S = S.set_index(["date", "ticker"]).join(L, how="inner")
    rows = []
    for s in ORDER:
        g = S[S["st6"] == s]
        for f in feats:
            for k in LAGS:
                rows.append({"상태": s, "변수": f, "시차": k, "평균z": g[f"{f}|{k}"].mean(), "n": g[f"{f}|{k}"].notna().sum()})
    P = pd.DataFrame(rows)
    P.to_csv(out / "profile.csv", index=False)

    n = S["st6"].value_counts().reindex(ORDER)
    rep = ["# 앞으로 5일 6상태별 이론 변수 프로파일 (s12)", "",
           "값 = 그 상태가 시작되기 전 시점의 평균 z (전체 평균 ≈ 0). 시차 t = 상태 직전 날, t−4 = 4거래일 전.", "",
           "행 수: " + " · ".join(f"{k} {v:,}" for k, v in n.items()), ""]
    t0 = P[P["시차"] == 0].pivot(index="변수", columns="상태", values="평균z").reindex(index=feats, columns=ORDER)
    t0.insert(0, "변수명", [KOR.get(f, f) for f in feats])
    t0["롱상승−롱하락"] = t0["롱 상승"] - t0["롱 하락"]
    rep += ["## 1. 시점 t 평균 z", "| 변수 | " + " | ".join(ORDER) + " | 롱상승−롱하락 |",
            "|---|" + "---:|" * (len(ORDER) + 1)]
    rep += [f"| {r['변수명']} | " + " | ".join(f"{r[s]:+.3f}" for s in ORDER) + f" | {r['롱상승−롱하락']:+.3f} |"
            for _, r in t0.iterrows()]
    rep += ["", "## 2. 경로 t−4 → t (상태별, 변수별)", ""]
    for s in ORDER:
        w = P[P["상태"] == s].pivot(index="변수", columns="시차", values="평균z").reindex(index=feats, columns=[4, 3, 2, 1, 0])
        rep += [f"### {s}", "| 변수 | t−4 | t−3 | t−2 | t−1 | t |", "|---|---:|---:|---:|---:|---:|"]
        rep += [f"| {KOR.get(f, f)} | " + " | ".join(f"{w.loc[f, k]:+.3f}" for k in [4, 3, 2, 1, 0]) + " |" for f in feats]
        rep += [""]
    (out / "s12_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep[:40]))


if __name__ == "__main__":
    main()
