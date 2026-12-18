"""golden_state/s13_cluster_past5.py — t 의 이론 변수 22개로 '지난 5일(t−4~t) 6상태' 를 군집하나 (케인 2026-12-18).

    cd korean_mkt_study && python3 golden_state/s13_cluster_past5.py

라벨  = 지난 5일 6상태 (롱 상승 · 상승 · 없음-상승 · 없음-하락 · 하락 · 롱 하락) — s12 와 같은 정의를 t−4~t 창에.
피처  = t 의 z 22개 (5일 수익(반전) 제외 — 목표 그 자체). s7 daily_z.
군집  = GMM(full) · k-means, 학습 2015~2018 표본 → 2019~2026 적용. k=4~10 BIC, k=6 본 평가.
안정성 = 2019~2022 로 다시 학습한 모델과 시험 구간 할당 ARI.
기준선 = 같은 분할의 다항 로짓(라벨 사용) — 라벨을 알려 줬을 때의 상한.
산출: out/s13/s13_report.md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s5_drive_states import masks, label5  # noqa: E402
from s6_theory_panel import FEATS  # noqa: E402
from s7_ridge import daily_z, KOR  # noqa: E402

ORDER = ["롱 상승", "상승", "없음-상승", "없음-하락", "하락", "롱 하락"]
H = 5
SEED = 7
N_FIT = 150_000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def past_states():
    B = base(); M, e, bad = B["M"], B["e"], B["bad"]
    lab = np.array([label5([(m >> j) & 1 for j in range(H)]) for m in range(2 ** H)], dtype=object)
    okx = (~bad & e.notna() & (e != 0)).to_numpy()
    m, valid = masks((e.to_numpy() > 0).astype(np.int64), okx, H)   # 행 t = t+1…t+5
    T = m.shape[0]
    mp = np.zeros_like(m); vp = np.zeros_like(valid)
    mp[H:] = m[:T - H]; vp[H:] = valid[:T - H]                       # 행 t = t−4…t
    yp = e.rolling(H, min_periods=H).sum().to_numpy()
    keep = M.to_numpy() & vp & ~np.isnan(yp)
    st = lab[mp[keep]].astype(object)
    y = yp[keep]
    st = np.where(st == "없음", np.where(y > 0, "없음-상승", "없음-하락"), st)
    ti, ci = np.nonzero(keep)
    return pd.DataFrame({"date": M.index[ti], "ticker": M.columns[ci], "st": st, "yb": y * 100})


def md_tab(df, fmt="{:.1f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join([str(df.index.name or "")] + [str(c) for c in cols]) + " |",
           "|---|" + "---:|" * len(cols)]
    for i, r in df.iterrows():
        out.append("| " + " | ".join([str(i)] + [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]) + " |")
    return out


def main():
    out = OUT / "s13"; out.mkdir(parents=True, exist_ok=True)
    feats = [f for f in FEATS if f != "mo_r5"]
    S = past_states()
    d = pd.read_parquet(OUT / "s6" / "panel.parquet", columns=["date", "ticker"] + feats)
    Z = daily_z(d, feats); Z[["date", "ticker"]] = d[["date", "ticker"]]
    D = S.merge(Z, on=["date", "ticker"], how="inner")
    D["year"] = D["date"].dt.year
    log("행", len(D))
    rng = np.random.default_rng(SEED)
    tr = D[D["year"] <= 2018]; te = D[D["year"] >= 2019]
    tr2 = D[(D["year"] >= 2019) & (D["year"] <= 2022)]
    Xs = tr[feats].to_numpy()[rng.choice(len(tr), min(N_FIT, len(tr)), replace=False)]
    Xs2 = tr2[feats].to_numpy()[rng.choice(len(tr2), min(N_FIT, len(tr2)), replace=False)]
    Xte = te[feats].to_numpy(); yte = te["st"].to_numpy()

    rep = ["# 지난 5일 6상태를 t 의 이론 변수 22개로 군집하나 (s13)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           f"행 {len(D):,} (학습 2015~2018 {len(tr):,} 중 표본 {len(Xs):,} · 시험 2019~2026 {len(te):,})", ""]
    share = pd.Series(yte).value_counts(normalize=True).reindex(ORDER) * 100
    rep += ["시험 구간 상태 비율: " + " · ".join(f"{k} {v:.1f}%" for k, v in share.items()), ""]

    # BIC
    rep += ["## 1. GMM 군집 수 (BIC, 학습 표본 — 낮을수록 좋음)", "| k | BIC | 시험 ARI | 시험 NMI |", "|---:|---:|---:|---:|"]
    for k in range(4, 11):
        g = GaussianMixture(k, covariance_type="full", random_state=SEED, n_init=2).fit(Xs)
        p = g.predict(Xte)
        rep.append(f"| {k} | {g.bic(Xs):,.0f} | {adjusted_rand_score(yte, p):.4f} | {normalized_mutual_info_score(yte, p):.4f} |")
        log("bic", k)
    rep.append("")

    res = {}
    for name, mk in [("GMM", lambda X: GaussianMixture(6, covariance_type="full", random_state=SEED, n_init=2).fit(X)),
                     ("k-means", lambda X: KMeans(6, random_state=SEED, n_init=5).fit(X))]:
        m1 = mk(Xs); m2 = mk(Xs2)
        p = m1.predict(Xte); p2 = m2.predict(Xte)
        ptr = m1.predict(tr[feats].to_numpy())
        major = pd.crosstab(ptr, tr["st"].to_numpy()).idxmax(axis=1)           # 학습 구간 다수 상태로 이름 붙임
        acc = (pd.Series(p).map(major).to_numpy() == yte).mean()
        res[name] = dict(p=p, ari=adjusted_rand_score(yte, p), nmi=normalized_mutual_info_score(yte, p),
                         stab=adjusted_rand_score(p, p2), acc=acc)
        log(name)

    lr = LogisticRegression(C=1.0, max_iter=500).fit(tr[feats].to_numpy(), tr["st"].to_numpy())
    pl = lr.predict(Xte); pr = lr.predict_proba(Xte)
    acc_lr = (pl == yte).mean()
    auc = {c: roc_auc_score(yte == c, pr[:, list(lr.classes_).index(c)]) for c in ORDER}
    base_acc = share.max() / 100

    rep += ["## 2. k=6 요약 (시험 2019~2026)",
            "| 방법 | 라벨 사용 | ARI | NMI | 다수상태 정확도 | 안정성 ARI (2019~22 재학습 대비) |", "|---|:-:|---:|---:|---:|---:|"]
    for n, r in res.items():
        rep.append(f"| {n} | 아니오 | {r['ari']:.4f} | {r['nmi']:.4f} | {r['acc'] * 100:.1f}% | {r['stab']:.3f} |")
    rep.append(f"| 다항 로짓 | 예 | {adjusted_rand_score(yte, pl):.4f} | {normalized_mutual_info_score(yte, pl):.4f} | {acc_lr * 100:.1f}% | — |")
    rep += [f"| 가장 흔한 상태만 찍기 | — | 0 | 0 | {base_acc * 100:.1f}% | — |", "",
            "로짓 상태별 AUC: " + " · ".join(f"{c} {v:.3f}" for c, v in auc.items()), ""]

    for n, r in res.items():
        p = r["p"]
        T = te.assign(c=p)
        ct = pd.crosstab(T["c"], T["st"], normalize="index").reindex(columns=ORDER) * 100
        ct.insert(0, "비중%", T["c"].value_counts(normalize=True).sort_index() * 100)
        ct["지난5일 평균%"] = T.groupby("c")["yb"].mean()
        ct.index.name = "군집"
        rep += [f"## 3. {n} k=6 — 군집별 지난 5일 상태 구성 (행 %)"] + md_tab(ct) + [""]
        prof = T.groupby("c")[feats].mean().T
        prof.index = [KOR.get(f, f) for f in feats]
        prof.index.name = "변수 (평균 z)"
        top = prof.abs().max(axis=1).sort_values(ascending=False).index[:10]
        rep += [f"### {n} 군집 프로파일 — 군집 사이 차이가 큰 변수 10개"] + md_tab(prof.loc[top], "{:+.2f}") + [""]

    (out / "s13_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
