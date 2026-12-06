"""원인 ① 검증 — 순위 타깃이 저변동 쪽으로 기우는가 (케인 질문 2026-12-06).

개발 구간(~2023-12-31)만. 새 학습 없음, 패널 읽기만.
변동성 10분위(vol20 = 같은 날 U300 백분위)별로
  · 실제 수익(R, 같은 날 평균 대비 초과) 평균·중앙값
  · 순위 타깃 T1·T3·T3k 평균
  · 같은 날 상위 10%·하위 10% 에 든 비율 (승자·패자 분포)
  · 같은 날 상위 10개 종목(동일가중 10종목 포트에 해당)의 분위 분포
를 나란히 놓는다. 고변동 분위에서 수익 평균은 높은데 순위 평균이 낮으면 원인 ① 확인.
산출: out/diag_target/*.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).parent / "out"
DEV_END = pd.Timestamp("2023-12-31")
D = OUT / "diag_target"
D.mkdir(exist_ok=True)

cols = ["date", "ticker", "vol20", "turn20", "R5", "R10",
        "T1_5", "T3_5", "T3k_5", "T1_10", "T3_10", "T3k_10"]
P = pd.read_parquet(OUT / "panel.parquet", columns=cols)
P = P[P["date"] <= DEV_END].copy()
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def by_decile(P, key, h):
    X = P.dropna(subset=[key, f"R{h}", f"T1_{h}"]).copy()
    X["dec"] = np.minimum((X[key] * 10).astype(int), 9) + 1
    r = X[f"R{h}"]
    g = X.groupby("date")[f"R{h}"]
    X["xs"] = r - g.transform("mean")
    X["top10"] = g.rank(pct=True) > 0.9
    X["bot10"] = g.rank(pct=True) <= 0.1
    X["top_n"] = g.rank(ascending=False, method="first") <= 10
    G = X.groupby("dec")
    t = pd.DataFrame({
        "n": G.size(),
        "초과_평균%": G["xs"].mean() * 100,
        "초과_중앙%": G["xs"].median() * 100,
        "수익_표준편차%": G[f"R{h}"].std() * 100,
        "T1_평균": G[f"T1_{h}"].mean(),
        "T3_평균": G[f"T3_{h}"].mean(),
        "T3k_평균": G[f"T3k_{h}"].mean(),
        "상위10%_비율": G["top10"].mean() * 100,
        "하위10%_비율": G["bot10"].mean() * 100,
        "그날_1~10위_몫%": G["top_n"].sum() / X["top_n"].sum() * 100,
    })
    return t, X


for h in (5, 10):
    for key in ("vol20", "turn20"):
        t, X = by_decile(P, key, h)
        t.to_csv(D / f"decile_{key}_{h}.csv")
        print(f"\n=== h={h}  {key} 분위 (1=가장 조용) ===")
        print(t.round(3).to_string())
        if key == "vol20":
            # 시장 상승일 vs 하락일 (그날 U300 동일가중 평균 수익 부호)
            m = X.groupby("date")[f"R{h}"].transform("mean")
            X["mkt"] = np.where(m > 0, "상승", "하락")
            u = X.groupby(["mkt", "dec"])["xs"].mean().unstack(0) * 100
            u.to_csv(D / f"decile_vol20_{h}_by_mkt.csv")
            print(f"\n-- h={h} vol20 분위별 초과수익 평균% : 시장 상승 / 하락 시점 --")
            print(u.round(3).to_string())
            # 연도별: 고변동(9-10) - 저변동(1-2) 초과수익 차
            X["yr"] = X["date"].dt.year
            hi = X[X["dec"] >= 9].groupby("yr")["xs"].mean()
            lo = X[X["dec"] <= 2].groupby("yr")["xs"].mean()
            hi_t = X[X["dec"] >= 9].groupby("yr")[f"T1_{h}"].mean()
            lo_t = X[X["dec"] <= 2].groupby("yr")[f"T1_{h}"].mean()
            y = pd.DataFrame({"고변동_초과%": hi * 100, "저변동_초과%": lo * 100,
                              "차(고-저)%p": (hi - lo) * 100,
                              "고변동_T1": hi_t, "저변동_T1": lo_t})
            y.to_csv(D / f"yearly_vol20_{h}.csv")
            print(f"\n-- h={h} 연도별 고변동(9~10) vs 저변동(1~2) --")
            print(y.round(3).to_string())
print("\n기간:", P["date"].min().date(), "~", P["date"].max().date(), " 행:", len(P))
