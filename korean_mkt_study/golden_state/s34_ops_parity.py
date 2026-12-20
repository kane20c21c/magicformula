"""golden_state/s34_ops_parity.py — 운영 buy_hold 표식이 연구 정의(s28 게이트 · s33 급등)를 재현하는지 대조 (케인 2026-12-21).

    cd korean_mkt_study && python3 golden_state/s34_ops_parity.py

연구가 운영 코드를 import 한다 (한 방향 원칙). 같은 연구 데이터(data_2015 PIT 유니버스)를 운영 compute_events 에 넣고
사건 뒤 5거래일 ON 상태를 s28 gates.parquet 와 행 단위로 맞춘다. 급등(S10·S30)은 s33 정의(자기 5일 수익)를 여기서 다시 계산해 맞춘다.
산출: out/s34/s34_report.md
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from s24_flow_share import KMS, OUT, base, stack  # noqa: F401

sys.path.insert(0, str(KMS.parent))
from buy_hold import compute_events, on_frames  # noqa: E402

MAP = {"A1 역배열 진입": "INV", "A2 20/60 데드크로스": "DC2060", "A3 52주 신저가 첫 이탈": "LOW52", "A4 20일 고점 −15% 첫 이탈": "DD15",
       "B1 RSI 70 상향 돌파": "RSI70", "B3 주가·거래량 동반 상승": "VOLRISE", "B4 BB 상단 위": "BBUP", "B5 BB 하단 아래": "BBLOW", "C1 조용한 상승": "QUIET"}


def main():
    out = OUT / "s34"; out.mkdir(parents=True, exist_ok=True)
    B = base(); M, C, H, V, halt = B["M"], B["C"], B["H"], B["V"], B["halt"]
    V2 = V.where(~halt, 0)                                     # 연구의 정지 표시를 운영 규칙(거래량 0 = 정지)으로 옮김
    ev = compute_events(C, H, V2, M)
    on = on_frames(ev)
    g = pd.read_parquet(OUT / "s28" / "gates.parquet")
    idx = pd.MultiIndex.from_frame(g[["date", "ticker"]])
    rep = ["# 운영 buy_hold 표식 vs 연구 정의 (s34)", f"생성 {time.strftime('%Y-%m-%d %H:%M')} · 대조 행 {len(g):,} (s28 표본)", "",
           "| 연구 장치 | 운영 코드 | 연구 ON | 운영 ON | 일치율 | 연구 ON 중 운영도 ON |", "|---|---|---:|---:|---:|---:|"]
    for rn, code in MAP.items():
        o = stack(on[code]).reindex(idx).fillna(False).to_numpy(); r = g[rn].to_numpy()
        rep.append(f"| {rn} | {code} | {r.mean() * 100:.1f}% | {o.mean() * 100:.1f}% | {(o == r).mean() * 100:.2f}% | {(o[r]).mean() * 100:.1f}% |")
    Cc = C.where(~halt).ffill().where(C.notna()); r5 = Cc / Cc.shift(5) - 1
    for code, cond in [("S10", (r5 >= 0.10) & (r5 < 0.30)), ("S30", r5 >= 0.30)]:
        ref = cond.astype(float).rolling(5, min_periods=1).max() > 0
        rr = stack(ref).reindex(idx).fillna(False).to_numpy(); o = stack(on[code]).reindex(idx).fillna(False).to_numpy()
        rep.append(f"| s33 5일 수익 {code} | {code} | {rr.mean() * 100:.1f}% | {o.mean() * 100:.1f}% | {(o == rr).mean() * 100:.2f}% | {(o[rr]).mean() * 100:.1f}% |")
    rep += ["", "⚠ S10 은 운영에서 '+30% 미만' 사건만 — 같은 창 안에 +30% 사건이 있으면 S30 만 켜진다는 점이 s33 과 다르다 (등급 표시용)."]
    (out / "s34_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
