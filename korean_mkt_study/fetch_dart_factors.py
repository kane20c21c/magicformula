# -*- coding: utf-8 -*-
"""fetch_dart_factors.py — 연구 정본 data_2015/dart_factors 를 DART 에서 직접 다시 만든다 (케인 2026-12-07, 테느포트 4단계 ③).

왜: 옛 dart_factors 는 생성 규칙이 '미상'이고 2026-05 에서 끝나 2026-09 이후 연구 피처 opp·ag 가 비어 있었다.
    2026-12-07 규칙을 복원했다 (삼성전자·SK하이닉스 FY2024·2025 소수점 끝자리 일치):
      op_profitability = 영업이익 ÷ 자본총계 · asset_growth = 자산총계 ÷ 전년 사업보고서 자산총계 − 1 (연결 우선, 없으면 별도)
      FY Y → Y+1 년 4월 라벨부터 다음 해 3월 라벨까지 (달력 월말 라벨, 연구 관례)
    운영(LLV dart_annual)과 같은 원천·같은 정의 → 학습과 운영이 같은 값을 본다.
한 방향 원칙: LLV 데이터를 원천으로 쓰지 않는다 — DART 를 직접 부른다. 호출 코드는 운영 모듈(stolab_data.dart_annual)을 빌려 쓴다
(연구가 운영 코드를 읽는 쪽은 허용). 원자료 캐시 = _cache_dart/fy{YYYY}.parquet (연구 폴더 안).

    cd korean_mkt_study && python3 fetch_dart_factors.py [--fy-start 2014] [--dry-run]
옛 파일은 dart_factors.parquet.bak_<시각> 으로 남긴다. MANIFEST history 에 한 줄.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LLV = HERE.parents[1] / "LongLiveVault"
CACHE = HERE / "_cache_dart"
STORE = HERE / "data_2015"
os.environ["DART_ANNUAL_PATH"] = str(CACHE / "_unused.parquet")          # 운영 저장 경로를 절대 쓰지 않게
os.environ["DART_CORP_CODES_PATH"] = str(CACHE / "corp_codes.json")
sys.path.insert(0, str(LLV)); sys.path.insert(0, str(HERE))
from stolab_data import dart_annual as DA  # noqa: E402
import kms_store as KS  # noqa: E402


def fy_raw(year: int) -> pd.DataFrame:
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"fy{year}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    d = DA.collect_year(year)
    d.to_parquet(f, index=False)
    print(f"  FY{year} {len(d)}개 회사 (연결 {int((d.FsDiv == 'CFS').sum())})", flush=True)
    return d


def build(fy_start: int, fy_end: int, label_end: pd.Period) -> pd.DataFrame:
    raw = pd.concat([fy_raw(y) for y in range(fy_start - 1, fy_end + 1)], ignore_index=True)
    raw["Ticker"] = raw.Ticker.astype(str).str.zfill(6)
    a = raw.pivot_table(index="FY", columns="Ticker", values="Assets", aggfunc="last")
    r = raw.set_index(["FY", "Ticker"])
    opp = (r.OpIncome / r.Equity).unstack()
    ag = a / a.shift(1) - 1
    months = pd.period_range(f"{fy_start + 1}-04", label_end, freq="M")
    rows = []
    for m in months:
        fy = m.year - 1 if m.month >= 4 else m.year - 2
        if fy not in opp.index:
            continue
        o = opp.loc[fy]; g = ag.loc[fy] if fy in ag.index else pd.Series(dtype=float)
        df = pd.DataFrame({"op_profitability": o, "asset_growth": g.reindex(o.index)})
        df = df[df.notna().any(axis=1)]
        df["date"] = m.to_timestamp(how="end").normalize()
        df["ticker"] = df.index
        rows.append(df)
    out = pd.concat(rows, ignore_index=True).set_index(["date", "ticker"]).sort_index()
    return out.astype("float64")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fy-start", type=int, default=2015)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    today = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    fy_end = DA.target_fy(today.date())
    label_end = today.to_period("M")
    new = build(a.fy_start, fy_end, label_end)
    old = pd.read_parquet(STORE / "dart_factors.parquet")
    j = old.join(new, how="inner", lsuffix="_old")
    for c in ("op_profitability", "asset_growth"):
        x, y = j[c + "_old"].replace([np.inf, -np.inf], np.nan), j[c].replace([np.inf, -np.inf], np.nan)
        both = x.notna() & y.notna()
        same = both & np.isclose(x, y, rtol=1e-9)
        print(f"{c}: 겹침 {len(j):,} · 둘 다 값 {int(both.sum()):,} · 같음 {int(same.sum()):,} ({same.sum() / max(both.sum(), 1):.1%}) · "
              f"옛만 값 {int((x.notna() & y.isna()).sum()):,} · 새만 값 {int((x.isna() & y.notna()).sum()):,}")
    print(f"새 dart_factors: {len(new):,}행 · 라벨 {new.index.get_level_values(0).min().date()} ~ {new.index.get_level_values(0).max().date()} "
          f"(옛 {len(old):,}행 · 끝 {old.index.get_level_values(0).max().date()})")
    if a.dry_run:
        return
    b = KS._backup(STORE / "dart_factors.parquet")
    new.to_parquet(STORE / "dart_factors.parquet")
    KS._note(f"dart_factors 재생성 — DART fnlttMultiAcnt 직접 (영업이익/자본총계 · 자산총계/전년 보고서 자산총계 − 1, 연결 우선, "
             f"FY{a.fy_start}~{fy_end}, 라벨 ~{label_end}) · 옛 파일 {b.name}")
    print("저장 →", STORE / "dart_factors.parquet", "· 백업", b.name)


if __name__ == "__main__":
    main()
