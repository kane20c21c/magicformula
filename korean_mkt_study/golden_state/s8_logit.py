# -*- coding: utf-8 -*-
"""golden_state/s8_logit.py — 나-2 ②: 이론 변수 → 앞으로 5·10일 드라이브 모양 상태 (다항 로짓 워크포워드) (케인 2026-12-18).

    cd korean_mkt_study && python3 golden_state/s8_logit.py

정답: s6 패널의 st5 (롱 상승·상승·없음·하락·롱 하락) · st10 (없음·단일 상승·단일 하락·상-상·상-하·하-상·하-하·세 개).
변수: s7 과 같은 23개 (그날 순위 → 정규 점수). 다항 로짓 (lbfgs, C = 1.0 — 표본이 커서 거의 최우추정).
워크포워드: s7 과 같음 (2019~2026 시험, 직전 4년 학습, 끝에서 목표 길이만큼 버림).
성적: 로그손실 — 기준선(학습 구간 상태 비율) 대비 개선% · 상태별 한-대-나머지 AUC.
계수: '없음' 대비 대비(β_상태 − β_없음) — 변수 1σ 가 그 상태 쪽으로 로그오즈를 얼마나 미는지. 폴드 평균 · 같은 부호 폴드 수.
산출: golden_state/out/s8/s8_report.md · coef_h{5,10}.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s6_theory_panel import FEATS, AREA  # noqa: E402
from s7_ridge import daily_z, KOR, TEST_YEARS  # noqa: E402
from s5_drive_states import S5, S10  # noqa: E402

OUT8 = OUT / "s8"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    OUT8.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(OUT / "s6" / "panel.parquet")
    feats = list(FEATS)
    Z = daily_z(d, feats)
    X = Z[feats].to_numpy()
    dates = pd.DatetimeIndex(np.sort(d["date"].unique()))
    rep = ["# 나-2 ② — 이론 변수 → 앞으로 5·10일 드라이브 모양 (다항 로짓, s8)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", ""]
    for h, names in [(5, S5), (10, S10)]:
        y = d[f"st{h}"].map({n: i for i, n in enumerate(names)})
        ok = y.notna().to_numpy(); y = y.fillna(-1).astype(int).to_numpy()
        base = names.index("없음")
        rows, coefs, allp, ally = [], [], [], []
        for Y in TEST_YEARS:
            te = ok & (d["year"] == Y).to_numpy()
            end = dates[dates.searchsorted(pd.Timestamp(f"{Y}-01-01")) - 1 - h]
            tr = ok & (d["date"] >= pd.Timestamp(f"{Y - 4}-01-01")).to_numpy() & (d["date"] <= end).to_numpy()
            m = LogisticRegression(C=1.0, max_iter=400).fit(X[tr], y[tr])
            cls = list(m.classes_)
            p = np.zeros((te.sum(), len(names))); p[:, cls] = m.predict_proba(X[te])
            prior = np.bincount(y[tr], minlength=len(names)) / tr.sum()
            ll = log_loss(y[te], p, labels=list(range(len(names))))
            ll0 = log_loss(y[te], np.tile(prior, (te.sum(), 1)), labels=list(range(len(names))))
            rows.append({"연도": Y, "개선%": (1 - ll / ll0) * 100})
            B = np.zeros((len(names), len(feats))); B[cls] = m.coef_
            coefs.append(B - B[base]); allp.append(p); ally.append(y[te])
            log(f"h={h} Y={Y} 개선 {(1 - ll / ll0) * 100:.2f}%")
        P = np.vstack(allp); Yt = np.concatenate(ally)
        prior_all = np.bincount(Yt, minlength=len(names)) / len(Yt)
        yr = pd.DataFrame(rows).set_index("연도")
        auc = {n: roc_auc_score(Yt == i, P[:, i]) for i, n in enumerate(names)}
        rep += [f"## {h}일 ({len(names)}상태)", "",
                "로그손실 개선% (기준선 = 학습 구간 상태 비율) 연도별: " + " · ".join(f"{i} {v:+.2f}" for i, v in yr["개선%"].items())
                + f"  → 평균 {yr['개선%'].mean():+.2f}%", "",
                "| 상태 | 시험 비율 | AUC (한-대-나머지) |", "|---|---:|---:|"] + \
               [f"| {n} | {prior_all[i] * 100:.1f}% | {auc[n]:.3f} |" for i, n in enumerate(names)] + [""]
        Cm = np.mean(coefs, axis=0); Cs = np.sign(np.array(coefs))
        others = [n for n in names if n != "없음"]
        rows = []
        for j, f in enumerate(feats):
            r = {"영역": AREA[f[:2]], "변수": KOR[f], "이론": "+" if FEATS[f] > 0 else "−"}
            for n in others:
                i = names.index(n)
                same = int((Cs[:, i, j] == np.sign(Cm[i, j])).sum())
                r[n] = f"{Cm[i, j]:+.3f}" + ("" if same == len(coefs) else f" ({same}/{len(coefs)})")
            rows.append(r)
        ct = pd.DataFrame(rows)
        ct.to_csv(OUT8 / f"coef_h{h}.csv", index=False, encoding="utf-8-sig")
        rep += [f"### {h}일 계수 — '없음' 대비 로그오즈 (변수 1σ 당). 괄호 = 같은 부호 폴드 수 (없으면 {len(coefs)}/{len(coefs)} 모두 같음)",
                "| 영역 | 변수 | 이론 | " + " | ".join(others) + " |", "|---|---|:-:|" + "---:|" * len(others)] + \
               ["| " + " | ".join([r["영역"], r["변수"], r["이론"]] + [r[n] for n in others]) + " |" for _, r in ct.iterrows()] + [""]
    (OUT8 / "s8_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
