# -*- coding: utf-8 -*-
"""golden_state/s10_residual.py — 앞쪽 예측력 중 '지난 움직임과 무관한 몫' (케인 2026-12-18).

    cd korean_mkt_study && python3 golden_state/s10_residual.py

과거 수익 통제 = 지난 5·10·20일 상대 로그수익 (R5·R10·R20, t 까지).
잔차화: 날마다(그날 멤버 단면) 각 이론 변수의 정규 점수를 R5·R10·R20 정규 점수에 회귀 → 잔차 → 다시 그날 순위 정규 점수.
  같은 날 자료만 쓰므로 미래 정보 없음. mo_r5 는 R5 그 자체라 뺀다 (이론 변수 22개).
앞쪽 릿지 (s7 과 같은 워크포워드·목표):
  A 과거 수익만 (R5·R10·R20)
  B 과거 수익 + YZ 수준
  C 잔차만 (22개)
  D 과거 수익 + 잔차 (정보량은 s7 전체와 같음)
  E 잔차만, YZ 수준 제외 — 과거 수익·저변동성 말고 이론 변수에 남은 정보
  참고 s7 전체 23개 (IC 5일 +0.049 · 10일 +0.057)
산출: golden_state/out/s10/s10_report.md
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from s6_theory_panel import FEATS, AREA  # noqa: E402
from s7_ridge import daily_z, daily_ic, KOR, TEST_YEARS, nonover, tstat  # noqa: E402

OUT10 = OUT / "s10"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def residualize(d, ys, xs):
    """날마다 ys(정규 점수) 를 [1, xs] 에 회귀한 잔차."""
    R = np.full((len(d), len(ys)), np.nan)
    Y = d[ys].to_numpy(); X = d[xs].to_numpy()
    for _, ix in d.groupby("date").indices.items():
        Xi = np.c_[np.ones(len(ix)), X[ix]]
        beta, *_ = np.linalg.lstsq(Xi, Y[ix], rcond=None)
        R[ix] = Y[ix] - Xi @ beta
    return pd.DataFrame(R, columns=ys, index=d.index)


def wf(d, cols, yc, h, dates):
    out = []
    for Y in TEST_YEARS:
        te = (d["year"] == Y) & d[yc].notna()
        end = dates[dates.searchsorted(pd.Timestamp(f"{Y}-01-01")) - 1 - h]
        tr = (d["date"] >= pd.Timestamp(f"{Y - 4}-01-01")) & (d["date"] <= end) & d[yc].notna()
        m = RidgeCV(alphas=np.logspace(1, 6, 11)).fit(d.loc[tr, cols].to_numpy(), d.loc[tr, yc].to_numpy())
        out.append((pd.DataFrame({"date": d.loc[te, "date"], "pred": m.predict(d.loc[te, cols].to_numpy()), "y": d.loc[te, yc]}), pd.Series(m.coef_, index=cols)))
    P = pd.concat([o[0] for o in out]); C = pd.DataFrame([o[1] for o in out])
    ic = daily_ic(P, "pred", "y")
    top = P.assign(rk=P.groupby("date")["pred"].rank(pct=True)).groupby("date").apply(
        lambda g: g.loc[g["rk"] > 0.9, "y"].mean() - g["y"].mean(), include_groups=False)
    yr = ic.groupby(ic.index.year).mean()
    return {"IC": ic.mean(), "t": tstat(nonover(ic, h)), "+해": f"{int((yr > 0).sum())}/{len(yr)}",
            "상위10%−평균": nonover(top, h).mean(), "t상위": tstat(nonover(top, h))}, C


def main():
    OUT10.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(OUT / "s6" / "panel.parquet")
    B = base()
    ix = pd.MultiIndex.from_frame(d[["date", "ticker"]])
    d["R5"] = d["mo_r5"]; d["R20"] = d["b_r20"]
    d["R10"] = B["e"].rolling(10, min_periods=10).sum().stack(future_stack=True).reindex(ix).to_numpy()
    for h in (5, 10):
        lo = d.groupby("date")[f"y{h}"].transform(lambda s: s.quantile(.01)); hi = d.groupby("date")[f"y{h}"].transform(lambda s: s.quantile(.99))
        d[f"yw{h}"] = d[f"y{h}"].clip(lo, hi) * 100
    feats = [f for f in FEATS if f != "mo_r5"]
    log("표준화")
    Z = daily_z(d, feats + ["R5", "R10", "R20"])
    for c in Z.columns:
        d["z_" + c] = Z[c].to_numpy()
    log("잔차화")
    past = ["z_R5", "z_R10", "z_R20"]
    Rz = residualize(d, ["z_" + f for f in feats], past)
    # 잔차가 과거 수익으로 얼마나 설명됐었나 (잔차화 전후 분산비)
    share = {f: 1 - Rz["z_" + f].var() / d["z_" + f].var() for f in feats}
    for f in feats:
        d["r_" + f] = Rz["z_" + f].to_numpy()
    Zr = daily_z(d, ["r_" + f for f in feats])
    for f in feats:
        d["rz_" + f] = Zr["r_" + f].to_numpy()
    dates = pd.DatetimeIndex(np.sort(d["date"].unique()))
    rep = ["# 앞쪽 예측력 중 지난 움직임과 무관한 몫 (s10)", f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 과거 수익 통제 = 지난 5·10·20일 상대 로그수익", ""]

    # 1. 단독: 원 변수 vs 잔차
    rows = []
    for f in feats:
        r = {"영역": AREA[f[:2]], "변수": KOR[f], "이론": "+" if FEATS[f] > 0 else "−", "과거수익 설명%": share[f] * 100}
        for h in (5, 10):
            ic = daily_ic(d, "rz_" + f, f"yw{h}"); yr = ic.groupby(ic.index.year).mean()
            r[f"잔차IC{h}"] = ic.mean(); r[f"t{h}"] = tstat(nonover(ic, h)); r[f"해{h}"] = f"{int((np.sign(yr) == FEATS[f]).sum())}/{len(yr)}"
        rows.append(r)
    t1 = pd.DataFrame(rows)
    rep += ["## 1. 변수별 — 과거 수익이 설명하던 몫과, 그걸 뺀 잔차의 앞쪽 IC",
            "| 영역 | 변수 | 이론 | 과거수익 설명 | 잔차 IC5 | t5 | 이론 방향 해 | 잔차 IC10 | t10 | 이론 방향 해 |", "|---|---|:-:|---:|---:|---:|:-:|---:|---:|:-:|"] + \
           [f"| {r['영역']} | {r['변수']} | {r['이론']} | {r['과거수익 설명%']:.0f}% | {r['잔차IC5']:+.4f} | {r['t5']:+.2f} | {r['해5']} | {r['잔차IC10']:+.4f} | {r['t10']:+.2f} | {r['해10']} |" for _, r in t1.iterrows()] + [""]

    # 2. 모델 비교
    sets = {"A 과거 수익만": ["z_R5", "z_R10", "z_R20"],
            "B 과거 수익 + YZ 수준": ["z_R5", "z_R10", "z_R20", "z_va_yzlvl"],
            "C 잔차만 (22)": ["rz_" + f for f in feats],
            "D 과거 수익 + 잔차": ["z_R5", "z_R10", "z_R20"] + ["rz_" + f for f in feats],
            "E 잔차만, YZ 수준 제외 (21)": ["rz_" + f for f in feats if f != "va_yzlvl"]}
    for h in (5, 10):
        rows = []; coefC = None
        for nm, cols in sets.items():
            r, C = wf(d, cols, f"yw{h}", h, dates); r["모델"] = nm; rows.append(r)
            if nm.startswith("C"):
                coefC = C
            log(f"h={h} {nm}: IC {r['IC']:.4f}")
        ref = {"5": (0.0487, 7.25, "8/8", 0.159), "10": (0.0570, 5.87, "8/8", 0.240)}[str(h)]
        rep += [f"## 2. 앞으로 {h}일 — 모델 비교 (시험 2019~2026)", "| 모델 | IC | t | IC>0 해 | 상위10% − 평균(%p) | t |", "|---|---:|---:|:-:|---:|---:|"] + \
               [f"| {r['모델']} | {r['IC']:+.4f} | {r['t']:+.2f} | {r['+해']} | {r['상위10%−평균']:+.3f} | {r['t상위']:+.2f} |" for r in rows] + \
               [f"| (참고) s7 전체 23개 | {ref[0]:+.4f} | {ref[1]:+.2f} | {ref[2]} | {ref[3]:+.3f} | |", ""]
        cm = coefC.mean(); same = (np.sign(coefC) == np.sign(cm)).sum()
        ct = sorted([(KOR[f], "+" if FEATS[f] > 0 else "−", cm["rz_" + f], int(same["rz_" + f])) for f in feats], key=lambda z: -abs(z[2]))
        rep += [f"### C(잔차만) {h}일 계수 — 큰 순 (변수 1σ 당 %p, 같은 부호 폴드)", "| 변수 | 이론 | 계수 | 같은 부호 |", "|---|:-:|---:|:-:|"] + \
               [f"| {a} | {b} | {c:+.4f} | {s}/{len(coefC)} |" for a, b, c, s in ct] + [""]
    (OUT10 / "s10_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
