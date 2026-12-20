"""korean_mkt_study/collect_investor_gross.py — 투자자별 매수·매도 '총액' 수집 (케인 2026-12-20).

    cd korean_mkt_study && python3 collect_investor_gross.py            # 이어받기 (받은 종목은 건너뜀)
    python3 collect_investor_gross.py --merge                           # 조각 → data_2015/investor_gross.parquet

기존 investor_flow 는 순매수(매수−매도)만 있다. 스마트머니 '참여 비중' 을 재려면 매수·매도 총액이 필요하다.
원천 = pykrx get_market_trading_value_by_date(시작, 끝, 종목, on="매수"/"매도", detail=True) — KRX 정규장, 원 단위.
열(detail): 금융투자·보험·투신·사모·은행·기타금융·연기금 (= 기관 7) · 기타법인 · 개인 · 외국인 · 기타외국인 · 전체.
'전체' = 그 종목 그날 총 거래대금 (매수 전체 = 매도 전체).
대상 = golden_state 의 PIT 유니버스(s0_members) 에 한 번이라도 든 종목. 기간 = prices 와 같은 2015-01-02 ~ 끝.
종목당 2콜 (한 콜에 전 기간, 실측 6~11초). 조각 = data_2015/_gross_parts/{종목}.parquet.
KRX 로그인 = LongLiveVault/.env 의 KRX_ID/KRX_PW (pykrx 가 import 때 읽음).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STORE = HERE / "data_2015"
PARTS = STORE / "_gross_parts"
LLV_ENV = HERE.parents[1] / "LongLiveVault" / ".env"
MEMBERS = HERE / "golden_state" / "out" / "s0_members.parquet"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def collect(start: str, end: str, sleep: float) -> int:
    from dotenv import load_dotenv
    load_dotenv(LLV_ENV)
    from pykrx import stock
    PARTS.mkdir(parents=True, exist_ok=True)
    M = pd.read_parquet(MEMBERS)
    tickers = sorted(M.columns[M.any(axis=0)])
    todo = [t for t in tickers if not (PARTS / f"{t}.parquet").exists()]
    log(f"대상 {len(tickers)} · 남음 {len(todo)}")
    fails = 0
    for i, t in enumerate(todo, 1):
        got = {}
        for side in ("매수", "매도"):
            for k in range(3):
                try:
                    df = stock.get_market_trading_value_by_date(start, end, t, on=side, detail=True)
                    got[side] = df
                    break
                except Exception as ex:  # noqa: BLE001
                    log(f"  {t} {side} 실패 {k + 1}/3: {type(ex).__name__} {ex}")
                    time.sleep(20 * (k + 1))
            time.sleep(sleep)
        if len(got) < 2:
            fails += 1
            if fails >= 5:
                log("연속 실패 5 — 중단 (다시 실행하면 이어받는다)")
                return 2
            continue
        fails = 0
        parts = []
        for side, df in got.items():
            if df is None or df.empty:
                continue
            d = df.copy(); d.index.name = "date"
            d.columns = [f"{side}_{c}" for c in d.columns]
            parts.append(d)
        out = pd.concat(parts, axis=1).reset_index() if parts else pd.DataFrame(columns=["date"])
        out.insert(1, "ticker", t)
        out.to_parquet(PARTS / f"{t}.parquet", index=False)
        if i % 20 == 0 or i == len(todo):
            log(f"{i}/{len(todo)} {t} 행 {len(out)}")
    return 0


def merge() -> None:
    files = sorted(PARTS.glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    num = [c for c in df.columns if c not in ("date", "ticker")]
    df[num] = df[num].astype("float64")
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)
    p = STORE / "investor_gross.parquet"
    df.to_parquet(p.with_suffix(".parquet.tmp"), index=False, compression="zstd"); p.with_suffix(".parquet.tmp").replace(p)
    mf = STORE / "MANIFEST.json"; m = json.loads(mf.read_text(encoding="utf-8"))
    m.setdefault("files", {})["investor_gross.parquet"] = {
        "rows": int(len(df)), "tickers": int(df["ticker"].nunique()),
        "start": str(df["date"].min().date()), "end": str(df["date"].max().date()),
        "source": "pykrx get_market_trading_value_by_date on=매수/매도 detail=True (KRX 정규장, 원)",
        "built": time.strftime("%Y-%m-%d %H:%M"), "by": "collect_investor_gross.py"}
    mf.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"저장 {p.name}: {len(df):,}행 · {df['ticker'].nunique()}종목 · {df['date'].min().date()}~{df['date'].max().date()} · 열 {len(num)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20150102")
    ap.add_argument("--end", default=None, help="기본 = prices 마지막 날")
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge(); sys.exit(0)
    sys.path.insert(0, str(HERE))
    import kms_data as K
    end = a.end or pd.to_datetime(K.manifest()["files"]["prices.parquet"]["end"]).strftime("%Y%m%d")
    sys.exit(collect(a.start, end, a.sleep))
