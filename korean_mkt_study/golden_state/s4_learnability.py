# -*- coding: utf-8 -*-
"""golden_state/s4_learnability.py — 4단계: 사후 상태를 '그날까지의 정보'로 맞힐 수 있나 (케인 2026-12-17 (다) — 가·나 둘 다).

    cd korean_mkt_study && python3 golden_state/s4_learnability.py [--smoke]

정답 두 가지 (조합 앞 kb · 뒤 kf 마다)
  가. 방향 4칸   = GMM k=4 (3단계에서 가장 안정 — 사실상 앞수익 ± × 뒤수익 ±)
  나. 성격 상태 = 뒤 반쪽 묘사값에서 부호를 뺀 것만으로 GMM (k 4~6 중 앞뒤 시기 ARI 최고)
      |뒤수익| · 뒤효율 · 뒤거래량 · |뒤드라이브| · 뒤겹침 · 갭변동↑ · 장중변동↑ · 뒤동조 · |뒤섹터|
피쳐 = t 장 마감까지만: 앞 반쪽 묘사값(앞수익·앞효율·앞거래량·앞드라이브·앞겹침·앞섹터·앞동조) + 보탬 13개(아래 extra).
모델 = LightGBM 다중 분류. 학습 2015-01 ~ 2021-12 (끝에서 뒤 길이만큼 버림) → 시험 2022-01 ~ (한 번, 손대지 않음).
기준선: B0 = 학습 구간 비율만 · B1 = 앞수익(rb) 하나만 (같은 LightGBM). 전체 모델이 B1 을 이겨야 '앞 반쪽 너머'를 아는 것.
지표: 로그손실(낮을수록 좋음) · B0 대비 개선% · 정확도 · 상태별 한-대-나머지 AUC.
가 에서는 '뒤수익 부호' 만 따로 — 앞수익 부호를 알 때 뒤 방향 AUC (0.5 = 동전).
산출: golden_state/out/s4/s4_report.md · 상태 라벨 parquet
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import adjusted_rand_score, log_loss, roc_auc_score
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s2_report import md  # noqa: E402
import s3_cluster as S3C  # noqa: E402

COMBOS = [(5, 5), (5, 10), (10, 5), (10, 10)]
BACK = ["rb", "effb", "lvb", "drvb", "ovb", "secb", "crb"]
CHAR = ["a_rf", "efff", "lvf", "a_drvf", "ovf", "lgap", "lintra", "crf", "a_secf"]
CHAR_KOR = {"a_rf": "|뒤수익|", "efff": "뒤효율", "lvf": "뒤거래량", "a_drvf": "|뒤드라이브|", "ovf": "뒤겹침",
            "lgap": "갭변동↑", "lintra": "장중변동↑", "crf": "뒤동조", "a_secf": "|뒤섹터|"}
TRAIN_END, TEST_START = pd.Timestamp("2021-12-31"), pd.Timestamp("2022-01-01")
SEED = 7
OUT4 = OUT / "s4"
PARAMS = dict(objective="multiclass", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, num_threads=8)
NROUND = 400


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def zcols(d, cols, seed=SEED):
    rng = np.random.default_rng(seed)
    Z = np.zeros((len(d), len(cols)))
    for j, c in enumerate(cols):
        x = d[c].to_numpy(dtype=float); ok = np.isfinite(x); n = ok.sum()
        s = pd.Series(x[ok]); lo = s.rank(method="min").to_numpy() - 1; cnt = s.map(s.value_counts()).to_numpy()
        Z[ok, j] = norm.ppf(np.clip((lo + rng.random(n) * cnt) / n, 0.5 / n, 1 - 0.5 / n))
    return Z.clip(-4, 4)


def extra_features(B):
    """t 장 마감까지만 쓰는 보탬 피쳐 (wide → 나중에 행에 붙임)."""
    e, sig, C, H, L, V, halt, sec_e = B["e"], B["sig"], B["C"], B["H"], B["L"], B["V"], B["halt"], B["sec_e"]
    Vh = V.where(~halt)
    s = lambda X, k: X.rolling(k, min_periods=k).sum()   # noqa: E731
    m = lambda X, k: X.rolling(k, min_periods=int(k * .75)).mean()  # noqa: E731
    sig20 = e.rolling(20, min_periods=15).std()
    F = {
        "x_r1": e / sig,
        "x_r20": s(e, 20) / (sig * np.sqrt(20)),
        "x_r60": s(e, 60) / (sig * np.sqrt(60)),
        "x_volreg": np.log(sig20 / sig),
        "x_sig": sig,
        "x_gap_share": m(B["gap"] ** 2, 20) / (m(B["gap"] ** 2, 20) + m(B["intra"] ** 2, 20)),
        "x_v5_60": np.log(m(Vh, 5) / m(Vh, 60)),
        "x_hi20": C / H.where(~halt).rolling(20, min_periods=15).max() - 1,
        "x_lo20": C / L.where(~halt).rolling(20, min_periods=15).min() - 1,
        "x_sec20": s(sec_e, 20) / (B["sig_sec"] * np.sqrt(20)),
        "x_cr20": e.rolling(20, min_periods=15).corr(sec_e),
        "x_ov20": m(B["ov"], 20),
    }
    mk = B["r"].where(B["M"]).mean(axis=1)
    F["x_mkt20"] = pd.DataFrame(np.broadcast_to(mk.rolling(20, min_periods=15).sum().to_numpy()[:, None], e.shape), index=e.index, columns=e.columns)
    return F


def attach(d, F):
    idx = pd.MultiIndex.from_arrays([d["date"], d["ticker"]])
    for n, X in F.items():
        d[n] = X.stack(future_stack=True).reindex(idx).to_numpy()
    return d


def fit_eval(Xtr, ytr, Xte, yte, k):
    ds = lgb.Dataset(Xtr, ytr)
    mdl = lgb.train({**PARAMS, "num_class": k}, ds, NROUND)
    p = mdl.predict(Xte)
    return mdl, p


def scores(yte, p, k, prior):
    ll = log_loss(yte, p, labels=list(range(k)))
    ll0 = log_loss(yte, np.tile(prior, (len(yte), 1)), labels=list(range(k)))
    auc = [roc_auc_score(yte == c, p[:, c]) for c in range(k)]
    return {"로그손실": ll, "B0 대비 개선%": (1 - ll / ll0) * 100, "정확도%": (p.argmax(1) == yte).mean() * 100,
            "AUC 평균": float(np.mean(auc))}, auc


def char_states(d, rng, kset=(4, 5, 6), n=150_000):
    d = d.copy()
    d["a_rf"] = d["rf"].abs(); d["a_drvf"] = d["drvf"].abs(); d["a_secf"] = d["secf"].abs()
    Z = zcols(d, CHAR); Z = np.nan_to_num(Z)
    early = np.flatnonzero((d["year"] <= 2020).to_numpy()); late = np.flatnonzero((d["year"] > 2020).to_numpy())
    n = min(n, len(d)); ev = rng.choice(len(d), min(80_000, len(d)), replace=False)
    best, rows = None, []
    for k in kset:
        g = GaussianMixture(k, covariance_type="full", random_state=SEED, n_init=2).fit(Z[rng.choice(len(d), n, replace=False)])
        gE = GaussianMixture(k, covariance_type="full", random_state=SEED).fit(Z[rng.choice(early, min(n // 2, len(early)), replace=False)])
        gL = GaussianMixture(k, covariance_type="full", random_state=SEED).fit(Z[rng.choice(late, min(n // 2, len(late)), replace=False)])
        ari = adjusted_rand_score(gE.predict(Z[ev]), gL.predict(Z[ev]))
        rows.append({"k": k, "앞뒤시기 ARI": ari})
        if best is None or ari > best[1]:
            best = (k, ari, g)
    k, ari, g = best
    lab = g.predict(Z)
    P = pd.DataFrame(Z, columns=CHAR).groupby(lab).mean()
    order = P["a_rf"].sort_values().index                       # 움직임 작은 → 큰 순으로 번호
    mp = {o: i for i, o in enumerate(order)}
    lab = np.vectorize(mp.get)(lab)
    P = pd.DataFrame(Z, columns=CHAR).groupby(lab).mean().rename(columns=CHAR_KOR)
    return lab, k, pd.DataFrame(rows).set_index("k"), P


def main():
    global COMBOS, NROUND, OUT4
    smoke = "--smoke" in sys.argv
    if smoke:
        COMBOS, NROUND, OUT4 = [(5, 5)], 60, OUT / "s4_smoke"
    OUT4.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    log("재료 (base)")
    B = base()
    F = extra_features(B)
    XF = BACK + list(F)
    rep = ["# golden_state 4단계 — 학습 가능성 (s4)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           f"학습 ~{TRAIN_END.date()} (끝에서 뒤 길이만큼 버림) → 시험 {TEST_START.date()}~ · 피쳐 {len(XF)}개: " + ", ".join(XF), ""]
    summ = []
    for kb, kf in COMBOS:
        tag = f"b{kb}f{kf}"
        d = pd.read_parquet(OUT / f"s1_desc_{tag}.parquet").reset_index(drop=True)
        if smoke:
            d = d.sample(120_000, random_state=SEED).sort_values(["date", "ticker"]).reset_index(drop=True)
        d = attach(d, F)
        td = pd.DatetimeIndex(np.sort(d["date"].unique()))
        cut = td[td.searchsorted(TRAIN_END, side="right") - 1 - kf]          # 뒤 창이 시험 구간에 닿지 않게
        tr = (d["date"] <= cut).to_numpy(); te = (d["date"] >= TEST_START).to_numpy()
        log(f"{tag}: 학습 {tr.sum():,} · 시험 {te.sum():,}")
        rep += [f"## 앞 {kb} · 뒤 {kf}", f"- 학습 {tr.sum():,}행 (~{pd.Timestamp(cut).date()}) · 시험 {te.sum():,}행", ""]

        # 정답 가: 방향 4칸
        Z = S3C.zscore(d)
        g = GaussianMixture(4, covariance_type="full", random_state=SEED, n_init=2).fit(Z[rng.choice(len(d), min(200_000, len(d)), replace=False)])
        la = g.predict(Z)
        P, _, _ = S3C.profile(d, Z, la)
        key = (P["rb"] > 0).astype(int) * 2 + (P["rf"] > 0).astype(int)          # 0 = (−,−) 1 = (−,+) 2 = (+,−) 3 = (+,+)
        if sorted(key) != [0, 1, 2, 3]:
            log(f"  ⚠ 방향 4칸이 네 칸으로 갈리지 않음: {key.to_dict()} — 앞수익·뒤수익 평균 순으로 대신 매김")
            key = pd.Series(range(4), index=(P["rb"] * 10 + P["rf"]).sort_values().index)
        la = np.vectorize(key.to_dict().get)(la)
        P2, raw2, _ = S3C.profile(d, Z, la)
        rep += ["### 가. 방향 4칸 (GMM k=4)", "| 칸 | 비중% | 앞 원수익% | 뒤 원수익% |", "|---|---:|---:|---:|"] + \
               [f"| {c} | {r['비중%']:.1f} | {r['앞원수익%']:+.2f} | {r['뒤원수익%']:+.2f} |" for c, r in raw2.iterrows()] + [""]
        # 정답 나: 성격 상태
        lb, kn, tb, PB = char_states(d, rng)
        pd.DataFrame({"date": d["date"], "ticker": d["ticker"], "dir4": la, "char": lb}).to_parquet(OUT4 / f"labels_{tag}.parquet", index=False)
        rep += [f"### 나. 성격 상태 — k 고르기 → k={kn}", md(tb, "{:.3f}"), "", "프로파일 (0 = 중앙, 번호 = 움직임 작은 순)",
                md(PB.T.rename_axis("묘사값"), "{:+.2f}"), "",
                "비중% " + " · ".join(f"{s}: {v:.1f}" for s, v in (pd.Series(lb).value_counts(normalize=True).sort_index() * 100).items()), ""]

        X = d[XF].to_numpy(dtype=float)
        for name, y, k in [("가. 방향 4칸", la, 4), ("나. 성격 상태", lb, kn)]:
            prior = np.bincount(y[tr], minlength=k) / tr.sum()
            _, pfull = fit_eval(X[tr], y[tr], X[te], y[te], k)
            _, pb1 = fit_eval(d.loc[tr, ["rb"]].to_numpy(), y[tr], d.loc[te, ["rb"]].to_numpy(), y[te], k)
            sF, aF = scores(y[te], pfull, k, prior); s1, a1 = scores(y[te], pb1, k, prior)
            t = pd.DataFrame([{"모델": "B1 앞수익만", **s1}, {"모델": "전체 피쳐", **sF}]).set_index("모델")
            rep += [f"### {name} — 시험 구간", md(t, "{:.4f}"), "",
                    "상태별 AUC (B1 → 전체): " + " · ".join(f"{c}: {a1[c]:.3f}→{aF[c]:.3f}" for c in range(k)), ""]
            summ.append({"조합": f"{kb}·{kf}", "정답": name, "k": k, "B1 개선%": s1["B0 대비 개선%"], "전체 개선%": sF["B0 대비 개선%"],
                         "B1 AUC": s1["AUC 평균"], "전체 AUC": sF["AUC 평균"]})
            if k == 4 and name.startswith("가"):
                # 뒤 방향만: 뒤수익 > 0 인지 — 앞 부호를 아는 상태에서
                yf = (d.loc[te, "rf"] > 0).to_numpy()
                up = [c for c in range(4) if P2.loc[c, "rf"] > 0]
                pf_up = pfull[:, up].sum(1)
                rb_pos = (d.loc[te, "rb"] > 0).to_numpy()
                rows = []
                for sgn, mk in [("앞 +", rb_pos), ("앞 −", ~rb_pos)]:
                    rows.append({"앞 부호": sgn, "행": mk.sum(), "뒤 + 비율%": yf[mk].mean() * 100,
                                 "뒤 방향 AUC(전체 피쳐)": roc_auc_score(yf[mk], pf_up[mk])})
                rep += ["뒤 방향만 (뒤 + 칸 확률 합으로 점수, 앞 부호별로 나눠 AUC):", md(pd.DataFrame(rows).set_index("앞 부호"), "{:,.3f}"), ""]
            log(f"  {name}: B1 {s1['B0 대비 개선%']:.2f}% → 전체 {sF['B0 대비 개선%']:.2f}%")
    sm = pd.DataFrame(summ)
    rep = rep[:4] + ["## 요약 (시험 구간, 로그손실 B0 대비 개선% · AUC 평균)",
                     "| 조합 | 정답 | k | B1 앞수익만 개선% | 전체 개선% | B1 AUC | 전체 AUC |", "|---|---|---:|---:|---:|---:|---:|"] + \
          [f"| {r['조합']} | {r['정답']} | {r['k']} | {r['B1 개선%']:.2f} | {r['전체 개선%']:.2f} | {r['B1 AUC']:.3f} | {r['전체 AUC']:.3f} |" for _, r in sm.iterrows()] + [""] + rep[4:]
    (OUT4 / "s4_report.md").write_text("\n".join(rep), encoding="utf-8")
    log("끝")


if __name__ == "__main__":
    main()
