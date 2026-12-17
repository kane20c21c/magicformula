# -*- coding: utf-8 -*-
"""golden_state/s3_cluster.py — 3단계: 사후 상태 찾기 — SOM 과 GMM 둘 다 (케인 2026-12-17 "SOM, GMM 모두 해봐").

    cd korean_mkt_study && python3 golden_state/s1_descriptors.py && python3 golden_state/s3_cluster.py

입력: s1_desc_b{kb}f{kf}.parquet 의 묘사값 17개 → 전 구간 분위수로 정규 점수화(z, 같은 값은 무작위로 흩음), 결측 = 0(중앙).\n상태 지속은 창이 겹쳐서(이웃 날이 같은 날들을 공유) 기계적으로 부풀려진다 — 비교용으로만 본다.
SOM: 6×6 격자, 배치 학습(직접 구현 — minisom 미설치), 학습 표본 12만 행. 칸(노드) 36개를 다시 Ward 로 묶어 상태 k 개.
GMM: 전공분산, k = 4~10, 학습 표본 20만 행. BIC 와 안정성으로 k 를 본다.
안정성: 학습 표본을 앞 시기(~2020)·뒤 시기(2021~) 로 나눠 각각 학습 → 같은 평가 표본에 배정 → 두 배정의 ARI (1 = 같은 묶음).
상태 지속: 같은 종목이 다음 거래일에도 같은 상태인 비율 (무작위 기대 = Σ비중²).
산출 (git 밖): golden_state/out/s3/ — {som,gmm}_{조합}.parquet (행별 상태) · profiles_*.csv · s3_report.md · som_*.png
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s2_report import md  # noqa: E402

FEAT = ["rb", "rf", "pos", "effb", "efff", "lvb", "lvf", "drvb", "drvf", "ovb", "ovf",
        "lgap", "lintra", "secb", "secf", "crb", "crf"]
KOR = {"rb": "앞수익", "rf": "뒤수익", "pos": "위치", "effb": "앞효율", "efff": "뒤효율", "lvb": "앞거래량", "lvf": "뒤거래량",
       "drvb": "앞드라이브", "drvf": "뒤드라이브", "ovb": "앞겹침", "ovf": "뒤겹침", "lgap": "갭변동↑", "lintra": "장중변동↑",
       "secb": "앞섹터", "secf": "뒤섹터", "crb": "앞동조", "crf": "뒤동조"}
COMBOS = [(5, 5), (5, 10), (10, 5), (10, 10)]
GRID = (6, 6)
KS_GMM = range(4, 11)
KS_SOM = range(5, 9)
N_SOM, N_GMM, N_EVAL = 120_000, 200_000, 100_000
SEED = 7
S3 = OUT / "s3"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def zscore(d):
    """무작위 동순위 분위 → 정규 점수. 효율(=1 이 5일 중 같은 부호 전부)·드라이브(0.2 단위)처럼 값이 뭉친 묘사값이
    한 점으로 모이면 GMM 이 그 점에 폭 0 짜리 상태를 만든다 (스모크에서 '앞효율 +4.0' 5.7% 상태로 실제 발생).
    같은 값 덩어리는 그 분위 구간 안에 고르게 흩는다 (이산 변수의 randomized PIT)."""
    from scipy.stats import norm
    rng = np.random.default_rng(SEED)
    Z = np.zeros((len(d), len(FEAT)))
    for j, c in enumerate(FEAT):
        x = d[c].to_numpy(dtype=float); ok = np.isfinite(x); n = ok.sum()
        lo = pd.Series(x[ok]).rank(method="min").to_numpy() - 1
        cnt = pd.Series(x[ok]).map(pd.Series(x[ok]).value_counts()).to_numpy()
        u = (lo + rng.random(n) * cnt) / n
        Z[ok, j] = norm.ppf(np.clip(u, 0.5 / n, 1 - 0.5 / n))
    return Z.clip(-4, 4)


# ── SOM (배치 학습) ──────────────────────────────────────────────────────
def som_fit(X, grid=GRID, epochs=30, s0=3.0, s1=0.6, seed=SEED):
    rng = np.random.default_rng(seed)
    gy, gx = np.meshgrid(np.arange(grid[0]), np.arange(grid[1]), indexing="ij")
    pos = np.c_[gy.ravel(), gx.ravel()].astype(float)
    D2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    # 초기값: 주성분 두 축 평면 위 격자 (재현 가능, 무작위보다 안정)
    mu = X.mean(0); U, S, Vt = np.linalg.svd(X[rng.choice(len(X), 20000, replace=False)] - mu, full_matrices=False)
    a = (pos[:, 0] / (grid[0] - 1) - .5) * 2; b = (pos[:, 1] / (grid[1] - 1) - .5) * 2
    Wt = mu + np.outer(a, Vt[0] * S[0] / np.sqrt(20000) * 2) + np.outer(b, Vt[1] * S[1] / np.sqrt(20000) * 2)
    for ep in range(epochs):
        sig = s0 * (s1 / s0) ** (ep / max(epochs - 1, 1))
        bmu = som_bmu(X, Wt)
        Hm = np.exp(-D2[bmu] / (2 * sig ** 2))           # n × nodes
        Wt = (Hm.T @ X) / Hm.sum(0)[:, None]
    return Wt, pos


def som_bmu(X, Wt, chunk=200_000):
    out = np.empty(len(X), dtype=int)
    w2 = (Wt ** 2).sum(1)
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        out[i:i + chunk] = np.argmin(w2[None, :] - 2 * x @ Wt.T, axis=1)
    return out


def som_states(Wt, k):
    return fcluster(linkage(Wt, "ward"), k, criterion="maxclust") - 1


# ── 공통 요약 ───────────────────────────────────────────────────────────
def persistence(d, lab):
    s = pd.Series(lab, index=pd.MultiIndex.from_arrays([d["ticker"], d["date"]])).sort_index()
    nxt = s.groupby(level=0).shift(-1)
    ok = nxt.notna()
    same = float((s[ok] == nxt[ok]).mean())
    p = s.value_counts(normalize=True)
    return same, float((p ** 2).sum())


def profile(d, Z, lab):
    P = pd.DataFrame(Z, columns=FEAT).groupby(lab).mean()
    raw = d.groupby(lab).agg(n=("rb", "size"), 앞원수익=("rb_raw", "mean"), 뒤원수익=("rf_raw", "mean"))
    raw["비중%"] = raw["n"] / raw["n"].sum() * 100
    raw["앞원수익%"] = raw["앞원수익"] * 100; raw["뒤원수익%"] = raw["뒤원수익"] * 100
    yr = pd.crosstab(lab, d["year"].to_numpy(), normalize="columns") * 100
    return P, raw[["비중%", "앞원수익%", "뒤원수익%"]], yr


def describe(P, thr=0.45, top=5):
    out = {}
    for s, row in P.iterrows():
        r = row[row.abs() >= thr].sort_values(key=np.abs, ascending=False).head(top)
        out[s] = " · ".join(f"{KOR[c]}{'▲' if v > 0 else '▼'}{abs(v):.1f}" for c, v in r.items()) or "(평균 근처)"
    return out


def order_by(P):
    """상태 번호를 '앞수익 → 뒤수익' 순으로 다시 매긴다 (읽기 쉽게)."""
    key = (P["rb"].round(1) * 10 + P["rf"]).sort_values()
    return {old: new for new, old in enumerate(key.index)}


def main():
    global COMBOS, KS_GMM, N_SOM, N_GMM, N_EVAL, S3
    if "--smoke" in sys.argv:            # 빠른 점검: 한 조합 · 작은 표본 · 산출은 out/s3_smoke
        COMBOS, KS_GMM, N_SOM, N_GMM, N_EVAL, S3 = [(5, 5)], range(5, 7), 20_000, 20_000, 20_000, OUT / "s3_smoke"
    S3.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rep = ["# golden_state 3단계 — SOM · GMM 사후 상태 (s3)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "프로파일 값 = 그 상태 행들의 묘사값 평균 (분위수 정규 점수, 0 = 전체 중앙, ±1 ≈ 상·하위 16%).", ""]
    summary = []
    for kb, kf in COMBOS:
        tag = f"b{kb}f{kf}"
        d = pd.read_parquet(OUT / f"s1_desc_{tag}.parquet").reset_index(drop=True)
        Z = zscore(d)
        early = (d["year"] <= 2020).to_numpy()
        ie, il = np.flatnonzero(early), np.flatnonzero(~early)
        ev = rng.choice(len(d), N_EVAL, replace=False)
        log(f"{tag}: 행 {len(d):,}")
        rep += [f"## 앞 {kb} · 뒤 {kf}", ""]

        # ── GMM ──
        tr = rng.choice(len(d), N_GMM, replace=False)
        trE, trL = rng.choice(ie, N_GMM // 2, replace=False), rng.choice(il, N_GMM // 2, replace=False)
        rows = []
        models = {}
        for k in sorted(set(KS_GMM) | {6}):
            g = GaussianMixture(k, covariance_type="full", random_state=SEED, n_init=2, max_iter=300).fit(Z[tr])
            gE = GaussianMixture(k, covariance_type="full", random_state=SEED, n_init=1).fit(Z[trE])
            gL = GaussianMixture(k, covariance_type="full", random_state=SEED, n_init=1).fit(Z[trL])
            ari = adjusted_rand_score(gE.predict(Z[ev]), gL.predict(Z[ev]))
            rows.append({"k": k, "BIC(백만)": g.bic(Z[tr]) / 1e6, "앞뒤시기 ARI": ari, "가장 작은 상태%": np.bincount(g.predict(Z[ev])).min() / N_EVAL * 100})
            models[k] = g
            log(f"  GMM k={k} ARI {ari:.3f}")
        gt = pd.DataFrame(rows).set_index("k")
        rep += ["### GMM — k 고르기", md(gt, "{:,.3f}"), ""]

        # ── SOM ──
        ts = rng.choice(len(d), N_SOM, replace=False)
        Wt, pos = som_fit(Z[ts])
        WE, _ = som_fit(Z[rng.choice(ie, N_SOM, replace=False)])
        WL, _ = som_fit(Z[rng.choice(il, N_SOM, replace=False)])
        bmu = som_bmu(Z, Wt)
        q = float(np.sqrt(((Z[ev] - Wt[bmu[ev]]) ** 2).sum(1)).mean())
        srows = []
        for k in KS_SOM:
            ari = adjusted_rand_score(som_states(WE, k)[som_bmu(Z[ev], WE)], som_states(WL, k)[som_bmu(Z[ev], WL)])
            lab = som_states(Wt, k)[bmu]
            srows.append({"k": k, "앞뒤시기 ARI": ari, "가장 작은 상태%": np.bincount(lab).min() / len(lab) * 100})
        st = pd.DataFrame(srows).set_index("k")
        rep += [f"### SOM 6×6 — 칸 묶음 수 k 고르기 (양자화 오차 {q:.2f})", md(st, "{:,.3f}"), ""]
        np.save(S3 / f"som_{tag}_W.npy", Wt)
        pd.DataFrame({"date": d["date"], "ticker": d["ticker"], "node": bmu}).to_parquet(S3 / f"som_{tag}.parquet", index=False)

        # 칸 지도 (성분 평면) 그림
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
            fig, ax = plt.subplots(3, 6, figsize=(18, 9))
            cnt = np.bincount(bmu, minlength=len(Wt)).reshape(GRID) / len(bmu) * 100
            for i, c in enumerate(FEAT + ["_n"]):
                a = ax.flat[i]
                if c == "_n":
                    im = a.imshow(cnt, cmap="Greys"); a.set_title("칸별 비중 %")
                    for (y, x), v in np.ndenumerate(cnt):
                        a.text(x, y, f"{v:.1f}", ha="center", va="center", fontsize=7)
                else:
                    im = a.imshow(Wt[:, i].reshape(GRID), cmap="RdBu_r", vmin=-1.5, vmax=1.5); a.set_title(KOR[c])
                a.set_xticks([]); a.set_yticks([])
            fig.colorbar(im, ax=ax, shrink=0.6)
            fig.suptitle(f"SOM 6×6 성분 평면 — 앞 {kb} · 뒤 {kf} (빨강 = 높음, 파랑 = 낮음)")
            fig.savefig(S3 / f"som_{tag}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
        except Exception as ex:  # 그림 실패는 보고를 막지 않는다
            log(f"  그림 실패: {ex}")

        # ── 대표 k 로 두 방법 프로파일 (k = 6 기본 — 케인과 같이 다시 고른다) ──
        for meth in ["GMM", "SOM"]:
            k = 6
            lab = models[k].predict(Z) if meth == "GMM" else som_states(Wt, k)[bmu]
            P, raw, yr = profile(d, Z, lab)
            mp = order_by(P)
            lab = np.vectorize(mp.get)(lab)
            P, raw, yr = profile(d, Z, lab)
            pers, rnd = persistence(d, lab)
            desc = describe(P)
            pd.DataFrame({"date": d["date"], "ticker": d["ticker"], "state": lab}).to_parquet(S3 / f"{meth.lower()}_{tag}_k{k}.parquet", index=False)
            P.round(3).to_csv(S3 / f"profiles_{meth.lower()}_{tag}_k{k}.csv", encoding="utf-8-sig")
            tbl = raw.copy(); tbl["특징 (|z| ≥ 0.45)"] = pd.Series(desc)
            tbl.index.name = "상태"
            rep += [f"### {meth} k={k} 상태 프로파일 — 다음 날 같은 상태 {pers:.1%} (무작위면 {rnd:.1%})",
                    "| 상태 | 비중% | 앞 원수익% | 뒤 원수익% | 특징 |", "|---|---:|---:|---:|---|"] + \
                   [f"| {s} | {r['비중%']:.1f} | {r['앞원수익%']:+.2f} | {r['뒤원수익%']:+.2f} | {r['특징 (|z| ≥ 0.45)']} |" for s, r in tbl.iterrows()] + [""]
            Pt = P.T.rename(index=KOR); Pt.index.name = "묘사값"
            rep += [f"<details><summary>{meth} k={k} 전체 프로파일·연도 비중</summary>", "", md(Pt, "{:+.2f}"), "", md(yr.round(1).rename_axis("상태"), "{:.1f}"), "", "</details>", ""]
            summary.append({"조합": f"{kb}·{kf}", "방법": meth, "다음날 유지%": pers * 100, "무작위%": rnd * 100})
            if meth == "GMM":
                g_lab = lab
            else:
                ct = pd.crosstab(pd.Series(g_lab, name="GMM"), pd.Series(lab, name="SOM"), normalize="index") * 100
                rep += [f"### 같은 행에서 GMM 상태 → SOM 상태 (행 합 100%) · ARI {adjusted_rand_score(g_lab, lab):.3f}", md(ct.rename_axis("GMM\\SOM"), "{:.0f}"), ""]
    sm = pd.DataFrame(summary).set_index("조합")
    rep = rep[:5] + ["## 요약 — 상태 지속 (k=6)", md(sm, "{}") if False else
                     "\n".join(["| 조합 | 방법 | 다음날 유지% | 무작위% |", "|---|---|---:|---:|"] +
                               [f"| {i} | {r['방법']} | {r['다음날 유지%']:.1f} | {r['무작위%']:.1f} |" for i, r in sm.iterrows()]), ""] + rep[5:]
    (S3 / "s3_report.md").write_text("\n".join(rep), encoding="utf-8")
    log("끝")


if __name__ == "__main__":
    main()
