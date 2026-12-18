# -*- coding: utf-8 -*-
"""golden_state/s6_theory_panel.py — 나-2 재료: 이론 변수 패널 + 목표 (케인 2026-12-18).

    cd korean_mkt_study && python3 golden_state/s6_theory_panel.py

행 = 그날(t) 시점 그대로 유니버스 멤버(s0). 변수는 전부 t 장 마감까지만 쓴다 (예측 피쳐).
목표 (케인 결정: 로그수익, 5일 메인 · 10일 보조):
  y5  = ln(O[t+6] / O[t+1])  − 그날 멤버 평균,  y10 = ln(O[t+11] / O[t+1]) − 그날 멤버 평균.  t+1 시가 없으면 비움.
  st5 · st10 = s5_drive_states 의 상태 (상대 로그수익 부호로 센 드라이브 모양 — 로짓 정답).
이론 변수 (이론 부호) — 운영 코드 함수는 import (한 방향 원칙: 연구가 운영을 읽기만):
  추세    tr_dv2(+)   MagicFormula score_D_v2 (정배열30/크로스30/기울기40, 레짐 없이 원점수)
          tr_r2(+)    60일 로그가격 회귀 R² × 기울기 부호
          tr_dd20(+)  ln(종가 / 20일 고가 최고)  — 덜 빠진 쪽이 +
  모멘텀  mo_rsi(+)   RSI(14) (MagicFormula _rsi)
          mo_r5(−)    5일 상대 로그수익 — 단기 반전
          mo_r60x(+)  60일 상대 로그수익, 최근 5일 제외
          mo_sec(+)   20일 상대 로그수익 − 같은 대분류(자기 제외) 20일
  거래량  vo_v5_60(+) ln(5일 평균 거래량 / 60일 평균)
          vo_updn(+)  ln(20일 상승일 거래량 합 / 하락일 거래량 합)
          vo_chaikin(+) 체이킨(ADL EMA3 − EMA10) ÷ 20일 평균 거래량
          vo_obv(+)   OBV 5일 변화 ÷ 그 변화의 60일 표준편차 (운영 _obv_contra 의 부호 반대 = 원래 이론 방향)
          vo_effort(+) 10일 상대 로그수익 ÷ (10일/60일 거래량 비) — 노력 대비 결과
  변동성  va_p52(+)   52주 위치 (MagicFormula _pos_52w)
          va_bb(+)    BB %B 꺾임 점수 (v3 운영 매핑: >1.0→3, ≥0.8→10, ≥0.6→5, ≥0.2→0, ≥0→−3, <0→2)
          va_yz(+)    ln(YZ_10 / YZ_60) — LLV yz_k 계수로 같은 공식
          va_gap(+?)  ln(갭 분산 10일 / 60일) / 2
          va_intra(+) ln(장중(시→종·RS 결합) 분산 10일 / 60일) / 2
          va_updn(+)  ln(20일 상승일 r² 합 / 하락일 r² 합)
          va_yzlvl(−, 통제) YZ_60 수준
  수급    fl_f5·fl_f20·fl_i5·fl_i20 (+) 외국인·기관 순매수 5·20일 합 ÷ 시가총액 (시총 = 직전 월말, 다음 달부터)
기준점  m0_v3 = 운영 v3 종합점수 0.8·(RSI−50)/5 + 0.2·(0.6·(p52−0.5)·20 + 0.4·BB꺾임)   ·  b_r20 = 20일 상대 로그수익
산출 (git 밖): golden_state/out/s6/panel.parquet  (원값 · 회귀는 s7 에서 그날 순위로 표준화)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
MF = KMS.parent
LLV = MF.parent / "LongLiveVault"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(KMS)); sys.path.insert(0, str(MF)); sys.path.insert(0, str(LLV))
import kms_data as K  # noqa: E402
from s0_universe_sector import OUT  # noqa: E402
from s1_descriptors import base  # noqa: E402
from magic_formula.indicators import _rsi, _obv  # noqa: E402
from magic_formula.analysis.trend_variants import score_D_v2  # noqa: E402
from magic_formula.analysis import volatility_variants as VLV  # noqa: E402
from stolab_data.indicator_calculator import yz_k  # noqa: E402

FEATS = {"tr_dv2": +1, "tr_r2": +1, "tr_dd20": +1, "mo_rsi": +1, "mo_r5": -1, "mo_r60x": +1, "mo_sec": +1,
         "vo_v5_60": +1, "vo_updn": +1, "vo_chaikin": +1, "vo_obv": +1, "vo_effort": +1,
         "va_p52": +1, "va_bb": +1, "va_yz": +1, "va_gap": +1, "va_intra": +1, "va_updn": +1, "va_yzlvl": -1,
         "fl_f5": +1, "fl_f20": +1, "fl_i5": +1, "fl_i20": +1}
AREA = {"tr": "추세", "mo": "모멘텀", "vo": "거래량", "va": "변동성", "fl": "수급"}
OUT6 = OUT / "s6"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def bb_map(bb):
    return pd.DataFrame(np.select([bb > 1.0, bb >= 0.8, bb >= 0.6, bb >= 0.2, bb >= 0.0], [3.0, 10.0, 5.0, 0.0, -3.0], default=2.0),
                        index=bb.index, columns=bb.columns).where(bb.notna())


def per_ticker(B):
    """운영 함수(종목별 시계열 입력)를 종목마다 부른다."""
    C, H, L, V = B["C"], B["H"], B["L"], B["V"]
    out = {k: pd.DataFrame(np.nan, index=C.index, columns=C.columns) for k in ["tr_dv2", "mo_rsi", "va_p52", "bb_pctb", "obv"]}
    for t in C.columns:
        df = pd.DataFrame({"Close": C[t], "High": H[t], "Low": L[t], "Volume": V[t]}).dropna(subset=["Close"])
        if len(df) < 70:
            continue
        out["tr_dv2"].loc[df.index, t] = score_D_v2(df, (0.3, 0.3, 0.4)).to_numpy()
        out["mo_rsi"].loc[df.index, t] = _rsi(df["Close"]).to_numpy()
        out["va_p52"].loc[df.index, t] = VLV._pos_52w(df).to_numpy()
        out["bb_pctb"].loc[df.index, t] = VLV._bb_pctb(df).to_numpy()
        out["obv"].loc[df.index, t] = _obv(df["Close"], df["Volume"].fillna(0)).to_numpy()
    return out


def main():
    OUT6.mkdir(parents=True, exist_ok=True)
    B = base()
    M, e, r, C, H, L, O, V, halt = (B[k] for k in ["M", "e", "r", "C", "H", "L", "O", "V", "halt"])
    idx, cols = C.index, C.columns
    log("운영 함수 (종목별)")
    P = per_ticker(B)
    F = {}
    s = lambda X, k: X.rolling(k, min_periods=k).sum()                    # noqa: E731
    mn = lambda X, k: X.rolling(k, min_periods=max(2, int(k * .75))).mean()  # noqa: E731
    Vh = V.where(~halt)
    # 추세
    F["tr_dv2"] = P["tr_dv2"]
    lc = np.log(C.where(~halt).ffill().where(C.notna()))
    T = pd.DataFrame(np.broadcast_to(np.arange(len(idx), dtype=float)[:, None], C.shape), index=idx, columns=cols)
    cr = lc.rolling(60, min_periods=45).corr(T)
    F["tr_r2"] = cr ** 2 * np.sign(cr)
    F["tr_dd20"] = np.log(C / H.where(~halt).rolling(20, min_periods=15).max())
    # 모멘텀
    F["mo_rsi"] = P["mo_rsi"]
    F["mo_r5"] = s(e, 5)
    F["mo_r60x"] = s(e, 60).shift(0) - s(e, 5)
    F["mo_sec"] = s(e, 20) - s(B["sec_e"], 20)
    # 거래량
    F["vo_v5_60"] = np.log(mn(Vh, 5) / mn(Vh, 60))
    up = (r > 0); dn = (r < 0)
    F["vo_updn"] = np.log(s(Vh.where(up, 0), 20) / s(Vh.where(dn, 0), 20))
    rng = (H - L).where(~halt)
    mfm = (((C - L) - (H - C)) / rng).where(rng > 0).fillna(0)
    adl = (mfm * Vh.fillna(0)).cumsum()
    F["vo_chaikin"] = (adl.ewm(span=3, adjust=False).mean() - adl.ewm(span=10, adjust=False).mean()) / mn(Vh, 20)
    dob = P["obv"] - P["obv"].shift(5)
    F["vo_obv"] = dob / dob.rolling(60, min_periods=40).std()
    F["vo_effort"] = s(e, 10) / (mn(Vh, 10) / mn(Vh, 60))
    # 변동성
    F["va_p52"] = P["va_p52"]
    F["va_bb"] = bb_map(P["bb_pctb"])
    gap, intra = B["gap"], B["intra"]
    lu = np.log(H / O).where(~halt); ld = np.log(L / O).where(~halt)
    rs = lu * (lu - intra) + ld * (ld - intra)

    def comps(n):
        k = yz_k(n)
        vo = gap.rolling(n, min_periods=n).var(ddof=1)
        vi = k * intra.rolling(n, min_periods=n).var(ddof=1) + (1 - k) * rs.rolling(n, min_periods=n).mean()
        return vo, vi
    vo10, vi10 = comps(10); vo60, vi60 = comps(60)
    yz10 = np.sqrt((vo10 + vi10).clip(lower=0)); yz60 = np.sqrt((vo60 + vi60).clip(lower=0))
    F["va_yz"] = np.log(yz10 / yz60)
    F["va_gap"] = 0.5 * np.log(vo10 / vo60)
    F["va_intra"] = 0.5 * np.log(vi10.clip(lower=1e-12) / vi60.clip(lower=1e-12))
    F["va_updn"] = np.log(s((r ** 2).where(up, 0), 20) / s((r ** 2).where(dn, 0), 20))
    F["va_yzlvl"] = yz60
    # 수급
    log("수급")
    fl = K.load("investor_flow").reset_index()
    fl["date"] = pd.to_datetime(fl["date"])
    fF = fl.pivot_table(index="date", columns="ticker", values="외국인").reindex(index=idx, columns=cols)
    fI = fl.pivot_table(index="date", columns="ticker", values="기관").reindex(index=idx, columns=cols)
    meta = K.load("meta").reset_index(); meta["date"] = pd.to_datetime(meta["date"])
    cap = meta.pivot_table(index="date", columns="ticker", values="mktcap")
    cap.index = (cap.index.to_period("M") + 1)                 # 월말 값 → 다음 달부터
    capd = cap.reindex(idx.to_period("M")).set_axis(idx).reindex(columns=cols).ffill(limit=70)
    for nm, X in [("f", fF), ("i", fI)]:
        for k in (5, 20):
            F[f"fl_{nm}{k}"] = X.rolling(k, min_periods=k).sum() / capd
    # 기준점
    m0_vol = 0.6 * (P["va_p52"] - 0.5) * 20 + 0.4 * F["va_bb"]
    F["m0_v3"] = 0.8 * ((P["mo_rsi"] - 50) / 5).clip(-10, 10) + 0.2 * m0_vol.clip(-10, 10)
    F["b_r20"] = s(e, 20)
    # 목표
    lo = np.log(O.where(O > 0))
    for h in (5, 10):
        fwd = lo.shift(-(1 + h)) - lo.shift(-1)
        F[f"y{h}"] = fwd.sub(fwd.where(M).mean(axis=1), axis=0)
    keep = M & ~B["bad"]
    ix = keep.stack(); ix = ix[ix].index
    log(f"행 {len(ix):,} — 쌓기")
    d = pd.DataFrame({k: X.replace([np.inf, -np.inf], np.nan).stack(future_stack=True).reindex(ix).to_numpy() for k, X in F.items()}, index=ix)
    d = d.reset_index(); d.columns = ["date", "ticker"] + list(d.columns[2:])
    for h in (5, 10):
        st = pd.read_parquet(OUT / "s5" / f"states_h{h}.parquet")[["date", "ticker", "state"]].rename(columns={"state": f"st{h}"})
        d = d.merge(st, on=["date", "ticker"], how="left")
    d["year"] = d["date"].dt.year
    reg = pd.read_parquet(MF / "output" / "market_layer" / "archive" / "regime_history_v1.0_all.parquet")["p7"]
    d["p7"] = d["date"].map(reg)
    d["major"] = d["ticker"].map(B["sec"])
    d.to_parquet(OUT6 / "panel.parquet", index=False)
    na = d[list(FEATS) + ["m0_v3", "b_r20", "y5", "y10"]].isna().mean() * 100
    log("결측 %: " + ", ".join(f"{k} {v:.1f}" for k, v in na.items()))
    log(f"끝 — {len(d):,} 행 · {d['date'].min().date()} ~ {d['date'].max().date()}")


if __name__ == "__main__":
    main()
