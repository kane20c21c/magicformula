# -*- coding: utf-8 -*-
"""golden_state/s2_report.py — 1단계 묘사값 점검: 손 계산 대조 · ① 앞뒤 수익 2차원 분포 · 섹터 커버리지 · 묘사값 상관 (케인 2026-12-17).

    cd korean_mkt_study && python3 golden_state/s2_report.py
산출: golden_state/out/s2_report.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import load_prices, OUT  # noqa: E402

BINS = [-np.inf, -1.0, -0.33, 0.33, 1.0, np.inf]
LAB = ["≤−1σ", "−1~−⅓σ", "±⅓σ", "⅓~1σ", "≥1σ"]
FEAT = ["rb", "rf", "pos", "effb", "efff", "lvb", "lvf", "drvb", "drvf", "ovb", "ovf",
        "lgap", "lintra", "secb", "secf", "crb", "crf"]


def md(df, fmt="{:.1f}"):
    h = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    s = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([str(i)] + [fmt.format(v) if pd.notna(v) else "" for v in r]) + " |" for i, r in df.iterrows()]
    return "\n".join([h, s] + rows)


def hand_check(d, W):
    """무작위 5행: rb_raw 를 가격에서 손으로 다시 계산해 대조 (상대 기준 제외한 원수익 부분 + 유니버스 평균은 저장값 사용 안 함)."""
    M = pd.read_parquet(OUT / "s0_members.parquet")
    C, V, O = W["close"], W["volume"], W["open"]
    rs = d.sample(5, random_state=7)
    lines = []
    dates = C.index
    for _, x in rs.iterrows():
        i = dates.get_loc(x["date"]); k = K
        seg = dates[i - k: i + 1]
        lr = np.log(C.loc[seg]).diff().iloc[1:]
        mem = M.reindex(index=seg[1:], columns=C.columns).fillna(False).astype(bool)
        mk = lr.where(mem).mean(axis=1)
        manual = float((lr[x["ticker"]] - mk).sum())
        lines.append(f"| {x['date'].date()} | {x['ticker']} | {x['rb_raw']:.5f} | {manual:.5f} |")
    return ["| 날짜 | 종목 | 저장 rb_raw | 손 계산 |", "|---|---|---:|---:|"] + lines


def main():
    W = load_prices()
    out = ["# golden_state 1단계 보고 (s2)", ""]
    global K
    summ = []
    for kb, kf in [(5, 5), (5, 10), (10, 5), (10, 10)]:
        K = kb
        d = pd.read_parquet(OUT / f"s1_desc_b{kb}f{kf}.parquet")
        out += [f"## 앞 {kb} · 뒤 {kf}  (행 {len(d):,})", "", "### 손 계산 대조 (앞 반쪽 상대 로그수익 합)"] + hand_check(d, W) + [""]
        big = d["rb"] >= 1.0; mid = d["rb"].abs() < 0.33
        summ.append({"앞·뒤": f"{kb}·{kf}", "행": len(d), "corr(rb,rf)": d["rb"].corr(d["rf"]),
                     "순위상관": d["rb"].corr(d["rf"], method="spearman"),
                     "앞≥1σ→뒤≤−1σ%": (d.loc[big, "rf"] <= -1).mean() * 100, "앞≥1σ→뒤≥1σ%": (d.loc[big, "rf"] >= 1).mean() * 100,
                     "앞±⅓σ→뒤≤−1σ%": (d.loc[mid, "rf"] <= -1).mean() * 100, "앞±⅓σ→뒤≥1σ%": (d.loc[mid, "rf"] >= 1).mean() * 100,
                     "앞≥1σ→뒤 원수익%": d.loc[big, "rf_raw"].mean() * 100, "앞≤−1σ→뒤 원수익%": d.loc[d["rb"] <= -1, "rf_raw"].mean() * 100})
        d["B"] = pd.cut(d["rb"], BINS, labels=LAB); d["F"] = pd.cut(d["rf"], BINS, labels=LAB)
        jt = pd.crosstab(d["B"], d["F"], normalize="all") * 100
        jt.index.name = "앞\\뒤"
        out += ["### ① 앞 반쪽 × 뒤 반쪽 (σ 단위) — 전체 행 중 %", md(jt), ""]
        cond = pd.crosstab(d["B"], d["F"], normalize="index") * 100
        cond.index.name = "앞\\뒤"
        out += ["### 앞 반쪽이 주어졌을 때 뒤 반쪽 분포 (행 합 100%)", md(cond), ""]
        g = d.groupby("B", observed=True)
        mr = pd.DataFrame({"행 수": g.size(), "뒤 평균 rf(σ)": g["rf"].mean(), "뒤 평균 원수익%": g["rf_raw"].mean() * 100,
                           "뒤 양수 비율%": g["rf"].apply(lambda s: (s > 0).mean() * 100)})
        mr.index.name = "앞 반쪽"
        out += ["### 앞 반쪽 구간별 뒤 반쪽", md(mr, "{:,.2f}"), ""]
        yr = d.groupby("year").apply(lambda x: pd.Series({"행": len(x), "corr(rb,rf)": x["rb"].corr(x["rf"]),
                                                           "섹터 있는 행%": x["secb"].notna().mean() * 100}), include_groups=False)
        yr.index.name = "연도"
        out += ["### 연도별 앞뒤 상관 · 섹터 묘사값 커버리지", md(yr, "{:,.3f}"), ""]
        mj = d.groupby(d["major"].fillna("(없음)")).apply(lambda x: pd.Series({"행": len(x), "섹터값 있는 행%": x["secb"].notna().mean() * 100,
                                                                              "종목": x["ticker"].nunique()}), include_groups=False) \
            .sort_values("행", ascending=False)
        mj.index.name = "대분류"
        out += ["### 대분류별 섹터 묘사값 커버리지 (자기 제외 멤버 5 미만이면 비움)", md(mj, "{:,.1f}"), ""]
        cr = d[FEAT].corr(method="spearman")
        hi = [(a, b, cr.loc[a, b]) for i, a in enumerate(FEAT) for b in FEAT[i + 1:] if abs(cr.loc[a, b]) >= 0.5]
        out += ["### 묘사값끼리 순위상관 |ρ| ≥ 0.5 (군집 전에 겹치는 축 확인)", "| 값 1 | 값 2 | ρ |", "|---|---|---:|"] + \
               [f"| {a} | {b} | {v:+.2f} |" for a, b, v in sorted(hi, key=lambda z: -abs(z[2]))] + [""]
    sm = pd.DataFrame(summ).set_index("앞·뒤")
    out = ["# golden_state 1단계 보고 (s2)", "", "## 앞·뒤 길이 조합 요약", md(sm, "{:,.3f}"), ""] + out[2:]
    (OUT / "s2_report.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
