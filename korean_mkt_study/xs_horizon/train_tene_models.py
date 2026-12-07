# -*- coding: utf-8 -*-
"""xs_horizon/train_tene_models.py — 테느포트 운영 모델 4개를 배워 MagicFormula/tene/models/ 에 남긴다 (케인 2026-12-07, 분기 재학습).

    cd korean_mkt_study && python3 xs_horizon/train_tene_models.py --fs 2026-10-01

fs = 그 분기의 첫 거래일 (1·4·7·10월). 학습 끝 = fs 12거래일 전 (라벨 t+1 → t+11 시가가 fs 전에 확정), 학습 3년·4년.
레시피 = walkforward (LGB_PARAMS · 끝 10% 조기 멈춤 · h+2 비움) — 연구 4단계·재학습 주기 비교(§24)와 같다.
산출 = tene/models/tene_<YYYY>Q<n>/{T3_y3,T3_y4,T3k_y3,T3k_y4}.txt + meta.json (피처 순서·학습 구간·나무 수·패널 지문).
분기마다: 연구 데이터 연장(kms_store) → build_panel → 이 스크립트 → 커밋 (운영은 이 폴더만 읽는다 — 한 방향 원칙).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import pandas as pd

HERE = Path(__file__).resolve().parent
MF = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(MF))
import walkforward as WF  # noqa: E402
from tene import features as TF  # noqa: E402

H = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fs", required=True, help="분기 첫 거래일 YYYY-MM-DD")
    a = ap.parse_args()
    fs = pd.Timestamp(a.fs)
    assert fs.month in (1, 4, 7, 10), "분기 첫 달(1·4·7·10월)만"
    feats = TF.FEATURES
    P = pd.read_parquet(HERE / "out" / "panel.parquet", columns=["date", "ticker", "T3_10", "T3k_10"] + feats)
    dates = pd.DatetimeIndex(sorted(P.date.unique()))
    if fs > dates[-1]:
        raise SystemExit(f"패널 끝 {dates[-1].date()} < fs — 연구 데이터를 먼저 연장")
    i = dates.searchsorted(fs)
    tr_end = dates[i - (H + 2)]
    tag = f"tene_{fs.year}Q{(fs.month - 1) // 3 + 1}"
    out = MF / "tene" / "models" / tag
    out.mkdir(parents=True, exist_ok=True)
    meta = {"version": tag, "fs": str(fs.date()), "train_end": str(tr_end.date()), "horizon": H,
            "features": feats, "no_rank": sorted(TF.NO_RANK), "lgb_params": WF.LGB_PARAMS, "early_stop": WF.EARLY_STOP,
            "ensemble": "같은 날 백분위 평균 (4개)", "models": {},
            "panel_rows": int(len(P)), "panel_last_date": str(dates[-1].date()),
            "panel_md5": hashlib.md5((HERE / "out" / "panel.parquet").read_bytes()).hexdigest(),
            "created": time.strftime("%Y-%m-%d %H:%M")}
    for t in ("T3", "T3k"):
        for yrs in (3, 4):
            y = f"{t}_10"
            tr_start = fs - pd.DateOffset(years=yrs)
            T = P[(P.date >= tr_start) & (P.date <= tr_end) & P[y].notna()]
            td = pd.DatetimeIndex(sorted(T.date.unique()))
            cut, cut_lo = td[int(len(td) * 0.9)], td[max(0, int(len(td) * 0.9) - (H + 2))]
            A, B = T[T.date < cut_lo], T[T.date >= cut]
            m = lgb.LGBMRegressor(**WF.LGB_PARAMS)
            m.fit(A[feats], A[y], eval_set=[(B[feats], B[y])], callbacks=[lgb.early_stopping(WF.EARLY_STOP, verbose=False)])
            name = f"{t}_y{yrs}"
            m.booster_.save_model(str(out / f"{name}.txt"), num_iteration=m.best_iteration_)
            meta["models"][name] = {"target": y, "train_start": str(td[0].date()), "train_end": str(td[-1].date()),
                                    "rows": int(len(T)), "fit_rows": int(len(A)), "valid_from": str(cut.date()),
                                    "trees": int(m.best_iteration_)}
            print(f"{name}: {td[0].date()} ~ {td[-1].date()} · {len(T):,}행 · 나무 {m.best_iteration_}", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", out)


if __name__ == "__main__":
    main()
