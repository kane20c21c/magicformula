"""§15 다음 확인 — 그날(t) 이미 아는 국면으로 나눠도 '상승 국면 = 고변동 우위'가 살아 있나 (케인 2026-12-06).

국면 = MagicFormula regime_history (t 종가에 확정되는 값, 예측은 t 종가 → t+1 시가 진입):
  p7 (⑦ 보유/현금) · breadth (브레드스 상승/하락) · regime (2×2).
분위 = vol20 10분위 (1 = 가장 조용), 수익 = 같은 날 U300 평균 대비 초과.
주 판단은 개발 구간(~2023-12). 2024~ 는 이미 연 구간이라 '참고' 로만 따로 낸다.
산출: out/diag_regime/*.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "out"
D = OUT / "diag_regime"
D.mkdir(exist_ok=True)
DEV_END = pd.Timestamp("2023-12-31")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

h_df = pd.read_parquet(HERE.parent.parent / "output" / "market_layer" / "regime_history.parquet")
h_df.index = pd.to_datetime(h_df.index)
R = pd.DataFrame({
    "p7": h_df["p7"].map({True: "⑦보유", False: "⑦현금"}),
    "breadth": h_df["breadth"].map({True: "브레드스상승", False: "브레드스하락"}),
    "regime": h_df["regime"].astype("object"),
})

P = pd.read_parquet(OUT / "panel.parquet", columns=["date", "ticker", "vol20", "R5", "R10"])
P = P.merge(R, left_on="date", right_index=True, how="left")
print("국면 값이 있는 첫 날:", P.loc[P["p7"].notna(), "date"].min().date(),
      " 패널 끝:", P["date"].max().date())


def prep(X, h):
    X = X.dropna(subset=["vol20", f"R{h}"]).copy()
    X["dec"] = np.minimum((X["vol20"] * 10).astype(int), 9) + 1
    g = X.groupby("date")[f"R{h}"]
    X["xs"] = X[f"R{h}"] - g.transform("mean")
    X["mkt_up"] = g.transform("mean") > 0            # 사후 시장 방향 (진단 대조용)
    return X


def table(X, key):
    t = X.groupby([key, "dec"])["xs"].mean().unstack(0) * 100
    n = X.groupby(key)["date"].nunique()
    t.loc["거래일"] = n
    hi = X[X["dec"] >= 8].groupby([key, "date"])["xs"].mean()
    lo = X[X["dec"] <= 3].groupby([key, "date"])["xs"].mean()
    d = (hi - lo).groupby(level=0)
    t.loc["고(8~10)-저(1~3)%p"] = d.mean() * 100
    t.loc["  t값(날짜 기준)"] = d.mean() / d.std() * np.sqrt(d.count())
    return t


for h in (10, 5):
    for span, X0 in (("개발 2015~2023", P[P["date"] <= DEV_END]),
                     ("참고 2024~ (이미 연 구간)", P[P["date"] > DEV_END])):
        X = prep(X0, h)
        tag = "dev" if "개발" in span else "post"
        for key in ("p7", "breadth", "regime"):
            t = table(X.dropna(subset=[key]), key)
            t.to_csv(D / f"{tag}_{key}_{h}.csv")
            print(f"\n=== h={h} · {span} · {key} — 분위별 초과수익 평균% ===")
            print(t.round(3).to_string())
        # 국면이 사후 시장 방향을 얼마나 맞히나
        c = pd.crosstab(X.drop_duplicates("date")["p7"], X.drop_duplicates("date")["mkt_up"], normalize="index")
        print(f"\n-- h={h} · {span} · ⑦ 국면별 사후 시장 상승 비율 --\n{c.round(3)}")
        c = pd.crosstab(X.drop_duplicates("date")["breadth"], X.drop_duplicates("date")["mkt_up"], normalize="index")
        print(f"-- 브레드스 국면별 --\n{c.round(3)}")
    # 연도별 안정성: 개발 구간, regime 별 고-저
    X = prep(P[P["date"] <= DEV_END], h).dropna(subset=["regime"])
    X["yr"] = X["date"].dt.year
    hi = X[X["dec"] >= 8].groupby(["regime", "yr"])["xs"].mean()
    lo = X[X["dec"] <= 3].groupby(["regime", "yr"])["xs"].mean()
    y = ((hi - lo) * 100).unstack(0)
    y.to_csv(D / f"dev_yearly_regime_{h}.csv")
    print(f"\n-- h={h} 개발 구간 연도별 고(8~10)-저(1~3)%p, 국면별 --\n{y.round(2).to_string()}")
