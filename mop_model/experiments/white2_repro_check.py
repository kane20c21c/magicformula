# -*- coding: utf-8 -*-
"""
white2_repro_check.py — 유화이트 운영 경로(run_daily --target y_d20 · r_p20)가 연구 워크포워드와 같은 점수를 내는가 (케인 2026-12-29 · 지시서 §4-3)

같은 피처 파일(연구 캐시 build/white2/feat_2026-12-18.parquet)을 운영 경로에 넣고 같은 신호일의 점수를 견준다.
  묶음 첫날 = 연구와 학습 구간이 같다 → 순위 상관이 1 에 가까워야 한다.
  묶음 가운데 날 = 운영은 전날까지 배우고 연구는 묶음 첫날 전날까지 배운다 → 조금 다르다 (기준 0.95 이상).
기준: 신호일마다 순위 상관(Spearman) ≥ 0.95. 못 미치면 exit 1.
⚠ 이 확인은 '코드가 같은 계산을 하는가'다. 미니의 매일 피처(features.parquet)로 낸 실제 신호와 연구의 일치는 그림자 추적에서 본다.
사용 (에어, mop_model/ 에서): python3 experiments/white2_repro_check.py [--n 4] [--lgbm-only]
"""
import argparse, os, sys, tempfile, time, shutil
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import config as cfg                     # noqa: E402
import white2_walkforward as w1          # noqa: E402
import run_daily as rd                   # noqa: E402
import uwhite as UW                      # noqa: E402

MIN_CORR = 0.95


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="견줄 묶음 수 (묶음마다 첫날·가운데 날)")
    ap.add_argument("--lgbm-only", action="store_true")
    a = ap.parse_args()
    cache = os.path.join(w1.OUT, f"feat_{w1.END}.parquet")
    if not os.path.exists(cache):
        raise SystemExit(f"연구 피처 캐시 없음: {cache}")
    tmp = tempfile.mkdtemp(prefix="uw_repro_")
    feat = os.path.join(tmp, "features.parquet")
    shutil.copy(cache, feat)
    cfg.FEATURES = feat                                   # 운영 경로가 연구와 같은 피처를 읽게
    res = {UW.UW1: pd.read_parquet(os.path.join(w1.OUT, "wf_D20.parquet"))[["Date", "Ticker", "p"]],
           UW.UW2: pd.read_parquet(os.path.join(w1.OUT, "wf3_P20.parquet"))[["Date", "Ticker", "p"]]}
    days = np.sort(res[UW.UW1].Date.unique())
    blocks = [days[i:i + w1.EVERY] for i in range(0, len(days), w1.EVERY)]
    pick = [blocks[i] for i in np.linspace(0, len(blocks) - 1, a.n).round().astype(int)]
    rows = []
    for tgt, r in res.items():
        for blk in pick:
            for kind, day in (("묶음 첫날", blk[0]), ("묶음 가운데", blk[min(2, len(blk) - 1)])):
                if kind == "묶음 가운데" and day == blk[0]:
                    continue
                t0 = time.time()
                doc = rd.signal(today=str(pd.Timestamp(day).date()), use_ensemble=not a.lgbm_only, target=tgt, save=False)
                op = pd.DataFrame(doc["ranking"])[["ticker", "p", "rank"]].rename(columns={"ticker": "Ticker", "p": "p_op"})
                x = r[r.Date == day].merge(op, on="Ticker", how="outer", indicator=True)
                both = x[x._merge == "both"]
                top_r = set(both.sort_values("p", ascending=False).head(10).Ticker)
                top_o = set(both.sort_values("p_op", ascending=False).head(10).Ticker)
                rows.append({"목표": tgt, "신호일": pd.Timestamp(day).date(), "종류": kind, "연구 종목": int((x._merge != "right_only").sum()),
                             "운영 종목": int((x._merge != "left_only").sum()), "둘 다": len(both), "순위 상관": both.p.corr(both.p_op, method="spearman"),
                             "상위 10 겹침": len(top_r & top_o), "학습 행": doc["train_meta"].get("train_rows"), "초": round(time.time() - t0)})
    shutil.rmtree(tmp, ignore_errors=True)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\n" + "=" * 20 + " 재현 확인")
    print(R.round(4).to_string(index=False))
    R.to_csv(os.path.join(w1.OUT, "repro_check.csv"), index=False)
    bad = R[(R["순위 상관"] < MIN_CORR) | (R["연구 종목"] != R["둘 다"])]
    if a.lgbm_only:
        print("\n(LightGBM 만 — 연구는 두 학습기 평균이라 상관이 낮게 나온다. 판정에 쓰지 않는다.)")
        return
    if len(bad):
        print(f"\n✗ 기준(순위 상관 ≥ {MIN_CORR} · 종목 집합 일치)에 못 미친 날 {len(bad)}개")
        sys.exit(1)
    print(f"\n✓ 모든 날 순위 상관 ≥ {MIN_CORR} · 최소 {R['순위 상관'].min():.4f} · 상위 10 겹침 최소 {R['상위 10 겹침'].min()}")


if __name__ == "__main__":
    main()
