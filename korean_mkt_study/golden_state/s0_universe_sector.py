# -*- coding: utf-8 -*-
"""golden_state/s0_universe_sector.py — 황금률 상태 지표 0단계: 시점 그대로 유니버스 × 유니버스 섹터(대분류) (케인 2026-12-17).

    cd korean_mkt_study && python3 golden_state/s0_universe_sector.py

모집단 = xs_horizon uni_pit 와 같은 규칙 (build_panel.pit_universe):
  와이드버스(연 1회 누적: 전년 말 시총 ≥ 1조 & 전년 일평균 거래대금 ≥ 50억) ∩ U7(만기 주 점검, 20일 평균 거래대금 ≥ 50억,
  2회 연속 미달 편출) − 우선주·스팩·코스닥 관리.
섹터 = LLV core_tickers + extend_tickers 정본 섹터의 대분류('.' 앞) — 케인 결정 (가): 유니버스 섹터, 대분류만.
  연구가 운영 분류를 '읽기만' 한다 (sector_proposal.py 와 같은 방식). 지금 분류를 과거에 소급한다는 한계가 있다.
산출 (git 밖): golden_state/out/s0_members.parquet   date × ticker 멤버 (bool)
               golden_state/out/s0_sector_map.csv     ticker → name·sector·major
               golden_state/out/s0_missing.csv        멤버였던 적이 있으나 섹터가 없는 종목 (멤버 일수 내림차순)
               golden_state/out/s0_coverage.csv       연도별 멤버 종목·일 중 섹터 없는 비중
               golden_state/sector_input.csv          (git 추적) 섹터 없는 종목에 케인이 대분류를 넣는 파일 — 처음 한 번만 만들고 덮어쓰지 않는다.
                                                      LLV extend_tickers 에 넣지 않는 이유: 상폐·합병·지금 유니버스 밖 종목이 많아 와이드버스 편입이 따라온다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
LLV = KMS.parents[1] / "LongLiveVault"
sys.path.insert(0, str(KMS)); sys.path.insert(0, str(KMS / "xs_horizon")); sys.path.insert(0, str(LLV))
import kms_data as K  # noqa: E402
from build_panel import pit_universe  # noqa: E402
from stolab_data.core_tickers import TICKER_LIST  # noqa: E402
from stolab_data.extend_tickers import EXTEND_LIST  # noqa: E402

OUT = HERE / "out"


def load_prices():
    px = K.load("prices").reset_index()
    px = px.drop_duplicates(["date", "ticker"], keep="last").set_index(["date", "ticker"]).sort_index()
    return {c: px[c].unstack("ticker").astype("float64") for c in ["open", "high", "low", "close", "volume"]}


def members(W):
    C, V = W["close"], W["volume"]
    dates, tickers = C.index, C.columns
    halt = V.isna() | (V <= 0)
    listed = C.notna()
    Cf = C.where(~halt).ffill().where(listed)
    VAL = (Cf * V).where(listed)
    val20 = VAL.rolling(20, min_periods=15).mean()
    meta = K.load("meta").reset_index()
    M, wb, _, _, _ = pit_universe(dates, tickers, VAL, val20, listed, meta)
    return M, wb, meta


def sector_map():
    rows = [(t, n, s) for t, n, s in list(TICKER_LIST) + list(EXTEND_LIST)]
    sm = pd.DataFrame(rows, columns=["ticker", "llv_name", "sector"]).drop_duplicates("ticker", keep="first")
    sm["major"] = sm["sector"].str.split(".").str[0]
    return sm


def krx_hint():
    """참고용 KRX 업종 — 그 종목이 나온 가장 최근 스냅샷에서 구성 종목 수가 가장 적은 업종 (build_panel 규칙과 같음)."""
    from build_panel import SECTOR_SKIP_CODES
    sm = K.load("krx_sector_members", set="indices")
    sm = sm[~sm["code"].astype(str).isin(SECTOR_SKIP_CODES)]
    sm = sm.assign(n=sm.groupby(["snap", "code"]).ticker.transform("size"))
    sm = sm.sort_values(["ticker", "snap", "n"], ascending=[True, False, True]).drop_duplicates("ticker")
    return sm.set_index("ticker")[["name", "snap"]].rename(columns={"name": "KRX업종_참고", "snap": "업종_스냅샷"})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    W = load_prices()
    M, wb, meta = members(W)
    M.to_parquet(OUT / "s0_members.parquet")
    sm = sector_map(); sm.to_csv(OUT / "s0_sector_map.csv", index=False, encoding="utf-8-sig")
    names = meta.sort_values("date").groupby("ticker")[["name", "market"]].last()
    days = M.sum(axis=0); days = days[days > 0]
    first = M.idxmax(axis=0)[days.index]
    last = M[::-1].idxmax(axis=0)[days.index]
    info = pd.DataFrame({"member_days": days, "first": first.dt.date, "last": last.dt.date}).join(names)
    info = info.join(sm.set_index("ticker")[["sector", "major"]])
    miss = info[info["major"].isna()].sort_values("member_days", ascending=False).drop(columns=["sector", "major"])
    miss = miss.join(krx_hint())
    miss["대분류_입력"] = ""          # 케인이 채울 칸 (LLV 대분류 어휘)
    miss.to_csv(OUT / "s0_missing.csv", encoding="utf-8-sig")
    inp = HERE / "sector_input.csv"     # 케인 입력본 — 있으면 절대 덮어쓰지 않는다 (git 추적)
    if not inp.exists():
        miss.to_csv(inp, encoding="utf-8-sig")
        print(f"입력 파일 생성: {inp}")
    else:
        done = pd.read_csv(inp, dtype={"ticker": str}).set_index("ticker")
        left = miss.index.difference(done.index[done["대분류_입력"].fillna("").astype(str).str.strip() != ""])
        print(f"입력 파일 있음 — 아직 비어 있는 종목 {len(left)} (새로 생긴 미배정 종목은 s0_missing.csv 참고)")
    has = M.columns.isin(sm["ticker"])
    cov = []
    for y in sorted(set(M.index.year)):
        My = M[M.index.year == y]
        tk = My.any(axis=0)
        cov.append({"year": y, "종목": int(tk.sum()), "섹터없음_종목": int((tk & ~has).sum()),
                    "종목일": int(My.values.sum()), "섹터없음_종목일_비중": float(My.loc[:, ~has].values.sum() / max(My.values.sum(), 1)),
                    "하루평균_멤버": float(My.sum(axis=1).mean())})
    cov = pd.DataFrame(cov); cov.to_csv(OUT / "s0_coverage.csv", index=False, encoding="utf-8-sig")
    print(f"기간 {M.index[0].date()} ~ {M.index[-1].date()} · 멤버였던 종목 {len(days)} · 섹터 없음 {len(miss)}")
    print(cov.to_string(index=False))
    print("\n대분류별 (지금 섹터 있는 멤버 종목 수):", info["major"].value_counts().to_dict())
    print("\n섹터 없는 종목 상위 40 (멤버 일수 순):")
    print(miss.head(40).to_string())


if __name__ == "__main__":
    main()
