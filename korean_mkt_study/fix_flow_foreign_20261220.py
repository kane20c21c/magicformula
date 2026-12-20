"""korean_mkt_study/fix_flow_foreign_20261220.py — investor_flow 외국인 0 결측 복구 (케인 2026-12-20, 1회).

    cd korean_mkt_study && python3 fix_flow_foreign_20261220.py            # 예행 (바꿀 행만 센다)
    python3 fix_flow_foreign_20261220.py --apply                           # 백업 후 교체

원인: rebuild_data_2015.flow_day 가 외국인 = 외국인 + 기타외국인 으로 더했는데, 기타외국인 거래가 없는 종목은
그 응답에서 빠져 합이 NaN → fillna(0) 으로 외국인이 0 이 됐다 (2026-12-20 코드 수정 = add(fill_value=0)).
영향 = flow_day 로 받은 구간 (2026-10-30 ~). 그 전(~06-30 pykrx 원본, 07-01~10-29 KIS)은 무관.

복구 (네트워크 없음 — KRX 는 2026-12-20 14:3x 대량 조회로 IP 1일 차단, 케인 결정):
  ① 2026-10-30 ~ 11-12 (11거래일): 고친 flow_day 로 다시 받은 캐시(_cache_2015/flow_*.pkl, 14:30 이후 생성)로
     시장 전 종목의 외국인 열을 바꾼다.
  ② 2026-11-13 ~ 12-04 (15거래일): investor_gross(431종목) 의 (외국인+기타외국인) 매수 − 매도 로 채운다.
     앞 구간에서 이 값은 flow 외국인과 원 단위 100% 일치했다. 유니버스 밖 종목은 고치지 못한다(결측 상태 그대로).
검산: 다른 세 열 불변 · 10-30 이후 investor_gross 대조 외국인 원 단위 일치율.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STORE = HERE / "data_2015"
CACHE = HERE / "_cache_2015"
START = pd.Timestamp("2026-10-30")
FIXED_AT = pd.Timestamp("2026-12-20 14:30", tz="Asia/Seoul").timestamp()   # flow_day 수정 시각 — 이후 캐시만 고친 코드로 받은 것


def gross_foreign(start):
    g = pd.read_parquet(STORE / "investor_gross.parquet")
    g = g[g["date"] >= start]
    v = (g["매수_외국인"].fillna(0) + g["매수_기타외국인"].fillna(0)) - (g["매도_외국인"].fillna(0) + g["매도_기타외국인"].fillna(0))
    return pd.Series(v.to_numpy(), index=pd.MultiIndex.from_frame(g[["date", "ticker"]]), name="외국인")


def main(apply: bool):
    p = STORE / "investor_flow.parquet"
    fl = pd.read_parquet(p)
    dates = sorted(d for d in fl.index.get_level_values("date").unique() if d >= START)
    cached, rest = [], []
    for d in dates:
        c = CACHE / f"flow_{d:%Y%m%d}.pkl"
        (cached if c.exists() and c.stat().st_mtime >= FIXED_AT else rest).append(d)
    print(f"대상 {len(dates)}일 ({dates[0].date()} ~ {dates[-1].date()}) · ① 캐시 {len(cached)}일 · ② gross {len(rest)}일")
    new = fl["외국인"].copy()
    # ① 캐시 — 시장 전 종목
    N = pd.concat([pd.read_pickle(CACHE / f"flow_{d:%Y%m%d}.pkl") for d in cached])
    c1 = new.index.intersection(N.index)
    new.loc[c1] = N.loc[c1, "외국인"].astype(new.dtype)
    oth = {k: int((fl.loc[c1, k] != N.loc[c1, k]).sum()) for k in ["개인", "기관", "기타법인"]}
    print(f"① 공통 행 {len(c1):,} · 다른 열이 캐시와 다른 행 {oth} (0 이어야 한다)")
    # ② gross — 431종목
    G = gross_foreign(START)
    G2 = G[G.index.get_level_values("date").isin(rest)]
    c2 = new.index.intersection(G2.index)
    new.loc[c2] = G2.loc[c2].round().astype(new.dtype)
    print(f"② gross 행 {len(G2):,} · flow 에 있는 행 {len(c2):,} · flow 에 없는 행 {len(G2.index.difference(new.index))}")
    old = fl["외국인"]
    chg = old != new
    seg = new.index.get_level_values("date") >= START
    print(f"외국인 바뀜 {int(chg.sum()):,} (옛 값 0 → 0 아님 {int(((old == 0) & chg).sum()):,} · 0 이 아니던 값이 바뀜 {int(((old != 0) & chg).sum()):,})")
    print(f"10-30 이후 외국인 0 인 행: 전 {int(((old == 0) & seg).sum()):,} → 후 {int(((new == 0) & seg).sum()):,}")
    rest_mask = new.index.get_level_values("date").isin(rest)
    out_univ = rest_mask & ~new.index.isin(G2.index)
    print(f"② 구간 유니버스 밖 행 {int(out_univ.sum()):,} 중 외국인 0 {int(((new == 0) & out_univ).sum()):,} (고치지 못한 행 — 결측일 수 있음)")
    a = G.reindex(new.index[seg]); ok = (a - new[seg]).abs() <= 1
    print(f"검산 investor_gross 대조 10-30 이후 (gross 에 있는 {int(a.notna().sum()):,}행): 외국인 원 단위 일치 {ok[a.notna()].mean() * 100:.2f}%")
    if not apply:
        print("예행 — --apply 로 교체"); return
    bak = p.with_name(f"investor_flow.parquet.bak_{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.copy2(p, bak); print("백업", bak.name)
    fl2 = fl.copy(); fl2["외국인"] = new
    assert (fl2.drop(columns="외국인") == fl.drop(columns="외국인")).all().all()
    tmp = p.with_suffix(".parquet.tmp"); fl2.to_parquet(tmp); tmp.replace(p)
    chk = pd.read_parquet(p)
    print(f"저장 확인: 행 {len(chk):,} (전 {len(fl):,}) · 외국인 일치 {bool((chk['외국인'] == new).all())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--apply", action="store_true")
    main(ap.parse_args().apply)
