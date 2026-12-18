"""golden_state/s13b_kmeans_all.py — 2015~2026 전체로 k-means: 피처 22개가 어떤 조합으로 뭉치나 (케인 2026-12-19).

    cd korean_mkt_study && python3 golden_state/s13b_kmeans_all.py

s13 과 같은 행·피처 (t 의 z 22개, 5일 수익 제외). 분할 없이 전체로 적합.
1. k=3~10 관성·실루엣(표본) — 군집 수 참고
2. k=6 군집 중심 (22개 전부) + 군집별 지난 5일 6상태 구성 · 연도별 비중
3. 보조: 피처끼리의 상관 군집 (|상관| 기준 계층 군집) — 어떤 피처가 같이 움직이나
4. 시드 안정성: 시드 5개 할당 ARI
산출: out/s13/s13b_report.md · s13b_centers.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s6_theory_panel import FEATS  # noqa: E402
from s7_ridge import daily_z, KOR  # noqa: E402
from s13_cluster_past5 import ORDER, past_states, md_tab  # noqa: E402

AREA = {"tr": "추세", "mo": "모멘텀", "vo": "거래량", "va": "변동성", "fl": "수급"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    out = OUT / "s13"; out.mkdir(parents=True, exist_ok=True)
    feats = [f for f in FEATS if f != "mo_r5"]
    S = past_states()
    d = pd.read_parquet(OUT / "s6" / "panel.parquet", columns=["date", "ticker"] + feats)
    Z = daily_z(d, feats); Z[["date", "ticker"]] = d[["date", "ticker"]]
    D = S.merge(Z, on=["date", "ticker"], how="inner")
    D["year"] = D["date"].dt.year
    X = D[feats].to_numpy()
    rng = np.random.default_rng(7)
    sil_ix = rng.choice(len(X), 30_000, replace=False)
    log("행", len(D))

    rep = ["# k-means 전체 구간 (2015~2026) — 피처가 어떻게 뭉치나 (s13b)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           f"행 {len(D):,} · 피처 22개 (t 의 z, 5일 수익 제외) · 분할 없음", "",
           "## 1. 군집 수 참고", "| k | 관성(작을수록 촘촘) | 실루엣(표본 3만, 1에 가까울수록 잘 갈림) |", "|---:|---:|---:|"]
    for k in range(3, 11):
        km = KMeans(k, random_state=7, n_init=5).fit(X)
        rep.append(f"| {k} | {km.inertia_:,.0f} | {silhouette_score(X[sil_ix], km.labels_[sil_ix]):.3f} |")
        log("k", k)
    rep.append("")

    km = KMeans(6, random_state=7, n_init=10).fit(X)
    lab = km.labels_
    # 군집 번호를 지난 5일 평균 수익 순으로 다시 매김 (A = 가장 높음)
    order = pd.Series(D["yb"].to_numpy()).groupby(lab).mean().sort_values(ascending=False).index
    name = {c: "ABCDEF"[i] for i, c in enumerate(order)}
    D["c"] = [name[c] for c in lab]
    C = pd.DataFrame(km.cluster_centers_, columns=feats).rename(index=name).sort_index().T
    C.to_csv(out / "s13b_centers.csv")

    ct = pd.crosstab(D["c"], D["st"], normalize="index").reindex(columns=ORDER) * 100
    ct.insert(0, "비중%", D["c"].value_counts(normalize=True).sort_index() * 100)
    ct["오른 쪽 합"] = ct[["롱 상승", "상승", "없음-상승"]].sum(axis=1)
    ct["지난5일 평균%"] = D.groupby("c")["yb"].mean()
    ct.index.name = "군집"
    rep += ["## 2. k=6 군집별 지난 5일 상태 구성 (행 %) — 군집 이름 A~F = 지난 5일 평균 수익 높은 순"] + md_tab(ct) + [""]

    Ck = C.copy(); Ck.index = [f"{AREA[f[:2]]} · {KOR.get(f, f)}" for f in feats]; Ck.index.name = "영역 · 변수 (중심 z)"
    rep += ["## 3. k=6 군집 중심 — 22개 전부 (평균 z, ±0.5 이상이 그 군집의 특징)"] + md_tab(Ck, "{:+.2f}") + [""]

    rep += ["## 4. 군집마다 두드러진 변수 (|z| 상위 5)"]
    for c in C.columns:
        s = C[c].reindex(C[c].abs().sort_values(ascending=False).index[:5])
        rep.append(f"- **{c}** ({ct.loc[c, '비중%']:.1f}%): " + " · ".join(f"{KOR.get(f, f)} {v:+.2f}" for f, v in s.items()))
    rep.append("")

    yr = pd.crosstab(D["year"], D["c"], normalize="index") * 100
    yr.index.name = "연도"
    rep += ["## 5. 연도별 군집 비중 (%)"] + md_tab(yr) + [""]

    aris = []
    for sd in [11, 23, 37, 51, 89]:
        aris.append(adjusted_rand_score(lab, KMeans(6, random_state=sd, n_init=10).fit(X).labels_))
    rep += ["## 6. 시드 안정성 — 시드 5개로 다시 적합한 할당과의 ARI: " + " · ".join(f"{a:.3f}" for a in aris), ""]

    corr = pd.DataFrame(X, columns=feats).corr()
    dist = 1 - corr.abs().to_numpy(); np.fill_diagonal(dist, 0)
    L = linkage(squareform(dist, checks=False), "average")
    g = fcluster(L, t=0.6, criterion="distance")   # |상관| 0.4 이상끼리 묶임
    rep += ["## 7. 보조 — 피처끼리 같이 움직이는 묶음 (|상관| ≥ 약 0.4, 평균연결)"]
    for k in sorted(set(g)):
        mem = [f for f, gg in zip(feats, g) if gg == k]
        sub = corr.loc[mem, mem].to_numpy(); off = sub[~np.eye(len(mem), dtype=bool)]
        rep.append(f"- 묶음 {k}: " + " · ".join(f"{KOR.get(f, f)}({AREA[f[:2]]})" for f in mem)
                   + (f" — 묶음 안 평균 상관 {off.mean():+.2f}" if len(mem) > 1 else ""))
    rep.append("")
    (out / "s13b_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
