"""golden_state/s29_port_overlay.py — 2단계-2: 약세·과열 게이트를 테느·스윙·데이포트 과거 신호에 씌우기 (케인 2026-12-20).

    cd korean_mkt_study && python3 golden_state/s29_port_overlay.py

게이트 = s28 (사건 뒤 5거래일 ON). 신호일 t 종가 기준 게이트 상태로 판정 (그날 신호와 같은 시점 정보).
포트 신호 (연구 산출물 — 운영 원장이 아니다):
  테느 = 10일 횡단면 모델 점수 상위 10 에 새로 든 종목 (2019~2023 xs_horizon wf_preds_10_ens ENS ·
         2024~2026-12 stage7 retrain_freq_preds 분기 재학습 4모델 백분위 평균). 우리 PIT 유니버스 안 종목만 순위.
         결과 = t+1 시가 → t+11 시가 유니버스 대비 상대수익 (산술 A10 · 로그 L10).
  스윙 = r2yz events_200_40 (MA200 위 · 40일 고점 대비 눌림 onset, 2014~) ∩ PIT 유니버스. 운영 R²·YZR 제외 필터·4조/30% 유니버스는 미적용.
         결과 = A10 · A20 (t+1 시가 진입).
  데이 = mop_model build/eh_base_ens (2024-09~2026-09 워크포워드) rank ≤ 10. 결과 = 다음 날 시가 ÷ 신호일 종가 − 1, 그날 후보 전체 평균 대비 (%).
값: ON 평균 − OFF 평균 (사건 단위, 괄호 t = 날짜 묶음). '게이트 뒤 평균' = OFF 만 남긴 평균 vs 전체.
산출: out/s29/s29_report.md
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from s24_flow_share import KMS, OUT  # noqa: F401
from s26_drive_indicators import cl_diff
from s28_gates import build

MF = KMS.parent
GROUPS = [("gA", "A 약세 (하나라도)"), ("gB_noLow", "B 과열 (BB 하단 제외)"), ("B5 BB 하단 아래", "B5 BB 하단 아래 (따로)"),
          ("B1 RSI 70 상향 돌파", "B1 RSI 70"), ("B2 5일 급등(상위 10%)", "B2 5일 급등"), ("B3 주가·거래량 동반 상승", "B3 동반 상승"),
          ("B4 BB 상단 위", "B4 BB 상단"), ("A4 20일 고점 −15% 첫 이탈", "A4 고점 −15%"), ("C1 조용한 상승", "C1 조용한 상승 (가점)")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tene_scores(univ):
    a = pd.read_parquet(KMS / "xs_horizon" / "out" / "wf_preds_10_ens.parquet", columns=["date", "ticker", "ENS"])
    a = a[(a.date >= "2019-01-01") & (a.date < "2024-01-01")]
    b = pd.read_parquet(KMS / "xs_horizon" / "out" / "stage7" / "retrain_freq_preds.parquet")
    q = sorted(f for f in b.fs.unique() if pd.Timestamp(f).month in (1, 4, 7, 10))
    b = b[b.fs.isin(q)].copy()
    b["fsq"] = b.groupby("date")["fs"].transform("max"); b = b[b.fs == b.fsq]
    cols = ["T3_y3", "T3_y4", "T3k_y3", "T3k_y4"]
    b["ENS"] = sum(b.groupby("date")[c].rank(pct=True) for c in cols) / 4
    s = pd.concat([a, b[["date", "ticker", "ENS"]]])
    s = s.merge(univ, on=["date", "ticker"], how="inner")
    s["rk"] = s.groupby("date")["ENS"].rank(ascending=False, method="first")
    top = s[s.rk <= 10][["date", "ticker"]]
    dates = np.sort(top.date.unique()); prev = dict(zip(dates[1:], dates[:-1]))
    S = set(zip(top.date, top.ticker))
    top["new"] = [(prev.get(d) is None) or ((prev[d], t) not in S) for d, t in zip(top.date, top.ticker)]
    return top[top.new][["date", "ticker"]]


def overlay(P, y, rep, title, scale=1.0):
    P = P.dropna(subset=[y]).copy(); g = P["date"].to_numpy(); yy = P[y].to_numpy() * scale
    rep += [f"### {title}", f"신호 {len(P):,}건 · {P.date.min().date()} ~ {P.date.max().date()} · 전체 평균 {yy.mean():+.3f}%", "",
            "| 게이트 | ON 비율 | ON 평균 | OFF 평균 | ON − OFF (t) |", "|---|---:|---:|---:|---:|"]
    for col, nm in GROUPS:
        x = P[col].fillna(False).to_numpy().astype(float)
        dd, t = cl_diff(yy, x, g)
        rep.append(f"| {nm} | {x.mean() * 100:.1f}% | {yy[x == 1].mean():+.3f}% | {yy[x == 0].mean():+.3f}% | {dd:+.3f} ({t:+.1f}) |")
    for nm, keep in [("A·B(하단 제외) 모두 OFF 만 남김", ~(P.gA | P.gB_noLow)), ("A OFF 만 남김", ~P.gA),
                     ("A·B(하단 제외) OFF + C1 우선 (C1 만)", ~(P.gA | P.gB_noLow) & P["C1 조용한 상승"])]:
        k = keep.fillna(False).to_numpy()
        dd, t = cl_diff(yy, k.astype(float), g)
        rep.append(f"| **{nm}** | {k.mean() * 100:.1f}% 남음 | {yy[k].mean():+.3f}% | 빠진 것 {yy[~k].mean():+.3f}% | {dd:+.3f} ({t:+.1f}) |")
    P["year"] = P.date.dt.year; keep = ~(P.gA | P.gB_noLow)
    yr = P.groupby("year").apply(lambda d: pd.Series({"전체": d[y].mean() * scale, "통과": d.loc[keep.loc[d.index], y].mean() * scale, "n": len(d)}), include_groups=False)
    rep += ["", "연도별 (전체 → 통과): " + " · ".join(f"{int(i)} {r['전체']:+.2f}→{r['통과']:+.2f} ({int(r['n'])})" for i, r in yr.iterrows()), ""]
    return rep


def main():
    out = OUT / "s29"; out.mkdir(parents=True, exist_ok=True)
    A = build(); log("게이트·수익", len(A))
    gcols = [c for c, _ in GROUPS] + ["gA", "gB_noLow"]
    G = A[["date", "ticker", "L10", "A10", "A20"] + sorted(set(gcols))]
    rep = ["# 2단계-2 — 게이트를 포트 과거 신호에 씌우기 (s29)", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
           "게이트 = s28 (사건 뒤 5거래일 ON, 신호일 종가 기준). 값 = 사건 단위 평균 (%), t = 날짜 묶음. '맞다' = A·B 는 ON − OFF 마이너스, C 는 플러스.",
           "⚠ 포트 신호는 연구 산출물로 재구성한 것 — 운영 원장(손절·슬롯·비용)이 아니라 신호 자체의 이후 수익을 본다.", ""]
    # 테느
    T = tene_scores(A[["date", "ticker"]]).merge(G, on=["date", "ticker"], how="left")
    log("테느", len(T))
    rep += ["## 테느포트 (10일 모델 상위 10 신규 진입)"]
    rep = overlay(T, "A10", rep, "산술 10일 (A10)")
    rep = overlay(T, "L10", rep, "로그 10일 (L10)")
    # 스윙
    E = pd.read_parquet(KMS / "out" / "r2yz" / "events_200_40.parquet", columns=["date", "ticker"])
    E["ticker"] = E.ticker.astype(str); E["date"] = pd.to_datetime(E.date)
    S = E.merge(G, on=["date", "ticker"], how="inner"); log("스윙", len(S))
    rep += ["## 스윙포트 (W1 눌림 onset, R²·YZR 필터 전)"]
    rep = overlay(S, "A10", rep, "산술 10일 (A10)")
    rep = overlay(S, "A20", rep, "산술 20일 (A20)")
    # 데이
    D = pd.read_parquet(MF / "mop_model" / "build" / "eh_base_ens.parquet")
    D = D.rename(columns={"Date": "date", "Ticker": "ticker"}); D["date"] = pd.to_datetime(D.date); D["ticker"] = D.ticker.astype(str)
    D["gap"] = D.open_T1 / D.Close - 1
    D["gap_rel"] = (D.gap - D.groupby("date").gap.transform("mean")) * 100
    D = D[D["rank"] <= 10].merge(G.drop(columns=["L10", "A10", "A20"]), on=["date", "ticker"], how="left"); log("데이", len(D))
    rep += ["## 데이포트 (워크포워드 rank ≤ 10, 다음 날 시가 갭 · 후보 평균 대비)",
            f"게이트 정보가 붙은 신호 {D['gA'].notna().mean() * 100:.1f}% (PIT 유니버스 밖 종목은 게이트 없음 → OFF 로 처리)", ""]
    for c in gcols:
        D[c] = D[c].fillna(False).astype(bool)
    rep = overlay(D, "gap_rel", rep, "다음 날 시가 갭 (후보 대비, %)")
    (out / "s29_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
