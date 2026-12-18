# -*- coding: utf-8 -*-
"""golden_state/s9_backward.py — 거꾸로 보기: t 의 이론 변수가 '지난' 5·10일 움직임을 담고 있나 (케인 2026-12-18).

    cd korean_mkt_study && python3 golden_state/s9_backward.py

앞(s7·s8)과 같은 변수·표준화·워크포워드. 목표만 과거로 바꾼다.
  yb5  = t−4 … t 일 상대 로그수익 합 (종가 기준) ,  yb10 = t−9 … t
  sb5·sb10 = 같은 기간의 드라이브 모양 (s5 상태를 H 거래일 뒤로 옮김: t−H 의 '앞으로 H일' = t 의 '지난 H일')
⚠ mo_r5(5일 상대수익)는 yb5 그 자체라 뺀다. 다른 변수도 지난 수익을 기계적으로 품은 것이 많다(RSI·섹터 상대강도·노력 대비 결과 등) —
  그 정도를 재는 것이 이번 목적이다.
비교용으로 앞(미래) 쪽 결과를 같은 표에 놓는다 (s7 single_ic.csv · s8 성적).
산출: golden_state/out/s9/s9_report.md
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s5_drive_states import S5, S10  # noqa: E402
from s6_theory_panel import FEATS, AREA  # noqa: E402
from s7_ridge import daily_z, daily_ic, KOR, TEST_YEARS, nonover, tstat  # noqa: E402

OUT9 = OUT / "s9"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    OUT9.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(OUT / "s6" / "panel.parquet")
    B = base()
    e = B["e"]
    ix = pd.MultiIndex.from_frame(d[["date", "ticker"]])
    for h in (5, 10):
        d[f"yb{h}"] = (e.rolling(h, min_periods=h).sum() * 100).stack(future_stack=True).reindex(ix).to_numpy()
    dates = pd.DatetimeIndex(np.sort(B["C"].index))
    for h in (5, 10):
        st = pd.read_parquet(OUT / "s5" / f"states_h{h}.parquet")[["date", "ticker", "state"]]
        pos = dates.searchsorted(st["date"]) + h
        st = st[pos < len(dates)].copy(); st["date"] = dates[pos[pos < len(dates)]]
        d = d.merge(st.rename(columns={"state": f"sb{h}"}), on=["date", "ticker"], how="left")
    feats = [f for f in FEATS if f != "mo_r5"]
    Z = daily_z(d, feats)
    for c in feats:
        d["z_" + c] = Z[c].to_numpy()
    rep = ["# 거꾸로 보기 — t 의 이론 변수 vs 지난 5·10일 (s9)", f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 5일 수익(반전) 변수는 목표 자체라 제외", ""]

    # 1. 단독 IC: 지난 vs 앞으로
    fwd = pd.read_csv(OUT / "s7" / "single_ic.csv")
    fwd = fwd.set_index("변수")
    rows = []
    for c in feats:
        r = {"영역": AREA[c[:2]], "변수": KOR[c]}
        for h in (5, 10):
            ic = daily_ic(d, "z_" + c, f"yb{h}")
            r[f"지난{h}"] = ic.mean(); r[f"앞{h}"] = fwd.loc[KOR[c], f"IC{h} 평균"]
        rows.append(r)
    t = pd.DataFrame(rows)
    rep += ["## 1. 변수 단독 IC — 지난 수익 vs 앞으로 수익 (날마다 순위상관 평균)",
            "| 영역 | 변수 | 지난 5일 | 앞 5일 | 지난 10일 | 앞 10일 |", "|---|---|---:|---:|---:|---:|"] + \
           [f"| {r['영역']} | {r['변수']} | {r['지난5']:+.3f} | {r['앞5']:+.4f} | {r['지난10']:+.3f} | {r['앞10']:+.4f} |" for _, r in t.iterrows()] + [""]

    # 2. 릿지 (같은 워크포워드)
    zf = ["z_" + c for c in feats]
    rep += ["## 2. 릿지 — 지난 수익을 맞히나 (시험 2019~2026, 직전 4년 학습)", "| 목표 | IC 평균 | t | 결정계수 R² (시험) |", "|---|---:|---:|---:|"]
    for h in (5, 10):
        yc = f"yb{h}"; preds = []
        for Y in TEST_YEARS:
            te = (d["year"] == Y) & d[yc].notna()
            tr = (d["date"] >= pd.Timestamp(f"{Y - 4}-01-01")) & (d["date"] < pd.Timestamp(f"{Y}-01-01")) & d[yc].notna()
            m = RidgeCV(alphas=np.logspace(1, 6, 11)).fit(d.loc[tr, zf].to_numpy(), d.loc[tr, yc].to_numpy())
            preds.append(pd.DataFrame({"date": d.loc[te, "date"], "pb": m.predict(d.loc[te, zf].to_numpy()), "y": d.loc[te, yc]}))
        q = pd.concat(preds)
        ic = daily_ic(q, "pb", "y")
        r2 = 1 - ((q["y"] - q["pb"]) ** 2).sum() / ((q["y"] - q["y"].mean()) ** 2).sum()
        rep.append(f"| 지난 {h}일 상대 로그수익 | {ic.mean():+.3f} | {tstat(nonover(ic, h)):+.1f} | {r2:.3f} |")
        log(f"릿지 지난 {h}: IC {ic.mean():.3f}")
    rep += ["", "비교: 앞으로 5일 IC +0.049 · 10일 +0.057 (s7).", ""]

    # 3. 다항 로짓 (지난 모양)
    X = d[zf].to_numpy()
    rep += ["## 3. 다항 로짓 — 지난 드라이브 모양을 맞히나", ""]
    for h, names in [(5, S5), (10, S10)]:
        y = d[f"sb{h}"].map({n: i for i, n in enumerate(names)}); ok = y.notna().to_numpy(); y = y.fillna(-1).astype(int).to_numpy()
        allp, ally, imp = [], [], []
        for Y in TEST_YEARS:
            te = ok & (d["year"] == Y).to_numpy()
            tr = ok & (d["date"] >= pd.Timestamp(f"{Y - 4}-01-01")).to_numpy() & (d["date"] < pd.Timestamp(f"{Y}-01-01")).to_numpy()
            m = LogisticRegression(C=1.0, max_iter=400).fit(X[tr], y[tr])
            p = np.zeros((te.sum(), len(names))); p[:, list(m.classes_)] = m.predict_proba(X[te])
            prior = np.bincount(y[tr], minlength=len(names)) / tr.sum()
            ll = log_loss(y[te], p, labels=list(range(len(names)))); ll0 = log_loss(y[te], np.tile(prior, (te.sum(), 1)), labels=list(range(len(names))))
            imp.append((1 - ll / ll0) * 100); allp.append(p); ally.append(y[te])
        P = np.vstack(allp); Yt = np.concatenate(ally)
        auc = [roc_auc_score(Yt == i, P[:, i]) for i in range(len(names))]
        acc = (P.argmax(1) == Yt).mean() * 100
        rep += [f"### 지난 {h}일 ({len(names)}상태) — 로그손실 개선 평균 {np.mean(imp):+.1f}% (연도 {min(imp):+.1f}~{max(imp):+.1f}) · 정확도 {acc:.1f}% (가장 흔한 상태 비율 {np.bincount(Yt).max() / len(Yt) * 100:.1f}%)",
                "| 상태 | AUC |", "|---|---:|"] + [f"| {n} | {a:.3f} |" for n, a in zip(names, auc)] + [""]
        log(f"로짓 지난 {h}: 개선 {np.mean(imp):.1f}%")
    rep += ["비교: 앞으로 모양 — 로그손실 개선 평균 +0.06%, AUC 0.50~0.53 (s8).", ""]
    (OUT9 / "s9_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
