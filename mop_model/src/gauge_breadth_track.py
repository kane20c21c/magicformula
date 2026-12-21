# -*- coding: utf-8 -*-
"""
gauge_breadth_track.py — 섹터 게이지 v3 의 m_breadth 대체 영향 추적 (2026-12-21 케인)
=====================================================================================
15:10 에는 그날 브레드스 비율이 아직 없어서(와이드버스 잠정치는 15:33 스냅샷 뒤 19:00 에 생긴다) 게이지 v3 는
시장 피처 m_breadth 를 **전날 값**으로 채운다 (케인 (가-1)). 이 대체가 게이지 결과를 얼마나 바꾸는지 날마다 잰다.

방법 — 같은 모델·같은 오늘 행에서 브레드스만 바꿔 다시 점수를 낸다:
  1) run_gauge 가 15:10 에 학습한 모델과 오늘 점수 행을 output/gauge/track/<날짜>/ 에 남긴다.
  2) 다음 날(또는 그 뒤) 이 모듈이 그날의 실제 브레드스 값(LLV 확정 → 없으면 잠정)을 읽어
     m_breadth 를 바꾸고, 브레드스 상태가 뒤집혀 ⑦·⑤ 가 바뀌면 m_p7·m_p5 도 같이 바꾼다
     (관문 창·C2 는 15:10 에 쓴 값 그대로 — 브레드스 대체만 떼어 본다).
  3) 세트별 가중확률 차이를 output/gauge/breadth_track.csv 에 쌓는다 (날짜 × 세트 한 줄).
실행: run_gauge 가 매번 시작할 때 밀린 날짜를 처리한다 (실패해도 게이지는 계속). 수동 = python3 gauge_breadth_track.py
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys

import numpy as np
import pandas as pd

import config as cfg
import features_v3 as F3            # noqa: F401  (MF 루트를 sys.path 에 넣는다)
from gauge_core import aggregate_sets
from model import predict_models

GAUGE_DIR = os.path.join(cfg.BASE_DIR, "output", "gauge")
TRACK_DIR = os.path.join(GAUGE_DIR, "track")
TRACK_CSV = os.path.join(GAUGE_DIR, "breadth_track.csv")
KEEP_DAYS = 40                       # 추적을 마친 저장분은 40일 뒤 지운다 (모델 파일 크기 때문)


# ── 15:10 저장 ────────────────────────────────────────────────────────
def save_inputs(day, models, rows: pd.DataFrame, cols: list, market_today: dict) -> str:
    d = os.path.join(TRACK_DIR, str(pd.Timestamp(day).date()))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "models.pkl"), "wb") as f:
        pickle.dump(models, f)
    rows.to_parquet(os.path.join(d, "rows.parquet"), index=False)
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"cols": cols, "market_today": market_today}, f, ensure_ascii=False, indent=1)
    return d


# ── 브레드스 한 걸음 (market_layer.judge 와 같은 규칙) ──────────────────
def step_state(bv, br_prev: bool, mode_prev: bool, gate: bool, c2: bool, band: float) -> dict:
    """그날 브레드스 값 bv 로 상태(hyst) → 관문 모드 → ⑦·⑤ 를 한 걸음 진행. bv 가 NaN 이면 상태 유지."""
    br = br_prev
    if bv is not None and np.isfinite(bv):
        if bv >= band:
            br = True
        elif bv <= -band:
            br = False
    if not mode_prev and gate and not br:
        mode = True
    elif mode_prev and br:
        mode = False
    else:
        mode = mode_prev
    return {"breadth": br, "mode": mode, "p7": (False if mode else bool(c2)), "p5": (not mode)}


def actual_breadth(day):
    """(그날 실제 브레드스 값, 출처, 전날 상태 dict). 아직 없으면 None."""
    from market_layer import judge
    from market_layer.config import DEFAULT
    from market_layer.inputs import load_inputs, InputGapError
    day = pd.Timestamp(day)
    try:
        inp = load_inputs(str(day.date()))
    except InputGapError:
        return None
    src = inp.source.get("breadth", "")
    if "그날 없음" in src:
        return None
    J = judge(inp.k_open, inp.k_close, inp.tmi, inp.ratio)
    if day not in J.index or pd.isna(J.at[day, "breadth_value"]):
        return None
    prev = J.index[J.index < day]
    if not len(prev):
        return None
    p = prev[-1]
    return (float(J.at[day, "breadth_value"]), src,
            {"breadth": bool(J.at[p, "breadth"]), "mode": bool(J.at[p, "mode"]), "date": str(p.date())},
            DEFAULT.breadth_band)


def _sets_of(doc: dict) -> tuple[dict, dict]:
    sets, names = {}, {}
    for s in doc.get("sets", []):
        sets[s["name"]] = {m["ticker"]: float(m.get("weight_def") or 0.0) for m in s.get("members", [])}
        for m in s.get("members", []):
            names[m["ticker"]] = m.get("name", m["ticker"])
    return sets, names


def _ranked(rows: pd.DataFrame, p: pd.Series) -> pd.DataFrame:
    r = rows.copy(); r["p"] = p.values
    r = r.sort_values("p", ascending=False).reset_index(drop=True)
    r["rank"] = np.arange(1, len(r) + 1)
    return r.set_index("Ticker")


def track_day(day) -> pd.DataFrame | None:
    """한 날짜 추적 → 세트별 행 DataFrame. 재료(저장분·실제 브레드스)가 아직 없으면 None."""
    day = pd.Timestamp(day); ds = str(day.date())
    d = os.path.join(TRACK_DIR, ds)
    gpath = os.path.join(GAUGE_DIR, f"gauge_{ds}.json")
    if not (os.path.exists(os.path.join(d, "models.pkl")) and os.path.exists(gpath)):
        return None
    act = actual_breadth(day)
    if act is None:
        print(f"[track] {ds} 실제 브레드스 아직 없음 — 다음에")
        return None
    bv_act, src, prev, band = act
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    cols = meta["cols"]
    rows = pd.read_parquet(os.path.join(d, "rows.parquet"))
    models = pickle.load(open(os.path.join(d, "models.pkl"), "rb"))
    doc = json.load(open(gpath, encoding="utf-8"))

    bv_used = float(rows["m_breadth"].iloc[0]) if rows["m_breadth"].notna().any() else np.nan
    gate = bool(rows["m_gate"].iloc[0] == 1); c2 = bool(rows["m_c2"].iloc[0] == 1)
    used = {"breadth": prev["breadth"], "p7": bool(rows["m_p7"].iloc[0] == 1), "p5": bool(rows["m_p5"].iloc[0] == 1)}
    new = step_state(bv_act, prev["breadth"], prev["mode"], gate, c2, band)

    p_repro = predict_models(models, rows, cols)
    repro = float((p_repro - rows["p"]).abs().max())
    rows2 = rows.copy()
    rows2["m_breadth"] = bv_act
    rows2["m_p7"] = float(new["p7"]); rows2["m_p5"] = float(new["p5"])
    p_new = predict_models(models, rows2, cols)

    sets, names = _sets_of(doc)
    mcap = rows.set_index("Ticker")["MarketCap"] if "MarketCap" in rows else pd.Series(dtype=float)
    a_used = {s["name"]: s for s in aggregate_sets(_ranked(rows, rows["p"]), mcap, sets, names)}
    a_new = {s["name"]: s for s in aggregate_sets(_ranked(rows, p_new), mcap, sets, names)}
    top_u = set(_ranked(rows, rows["p"]).index[:10]); top_n = set(_ranked(rows, p_new).index[:10])

    out = []
    for name in sets:
        wu, wn = a_used[name]["weighted_p"], a_new[name]["weighted_p"]
        out.append({
            "date": ds, "breadth_src": src, "prev_date": prev["date"],
            "bv_used": round(bv_used, 6), "bv_actual": round(bv_act, 6), "bv_diff": round(bv_act - bv_used, 6),
            "breadth_used": used["breadth"], "breadth_actual": new["breadth"],
            "p7_used": used["p7"], "p7_actual": new["p7"], "p5_used": used["p5"], "p5_actual": new["p5"],
            "p_repro_maxdiff": round(repro, 8), "top10_same": len(top_u & top_n),
            "p_maxdiff": round(float((p_new - rows["p"]).abs().max()), 6),
            "set": name, "wp_used": wu, "wp_actual": wn,
            "wp_diff_pp": (round((wn - wu) * 100, 3) if wu is not None and wn is not None else None),
        })
    return pd.DataFrame(out)


def _append(df: pd.DataFrame) -> None:
    if os.path.exists(TRACK_CSV):
        old = pd.read_csv(TRACK_CSV, dtype={"date": str})
        old = old[~old.date.isin(df.date.unique())]
        df = pd.concat([old, df], ignore_index=True)
    tmp = TRACK_CSV + ".tmp"
    df.sort_values(["date", "set"]).to_csv(tmp, index=False)
    os.replace(tmp, TRACK_CSV)


def tracked_dates() -> set:
    if not os.path.exists(TRACK_CSV):
        return set()
    return set(pd.read_csv(TRACK_CSV, dtype={"date": str}).date.unique())


def summary(df: pd.DataFrame) -> dict:
    """메일 한 줄용 요약."""
    r = df.iloc[0]
    k = df.wp_diff_pp.abs().idxmax()
    return {"date": r["date"], "bv_used": float(r["bv_used"]), "bv_actual": float(r["bv_actual"]),
            "bv_diff": float(r["bv_diff"]), "p7_flip": bool(r["p7_used"] != r["p7_actual"]),
            "p5_flip": bool(r["p5_used"] != r["p5_actual"]), "top10_same": int(r["top10_same"]),
            "max_set": df.at[k, "set"], "max_wp_diff_pp": float(df.at[k, "wp_diff_pp"]),
            "mean_abs_wp_diff_pp": round(float(df.wp_diff_pp.abs().mean()), 3), "breadth_src": r["breadth_src"]}


def track_pending(before=None) -> dict | None:
    """저장분이 있고 아직 추적하지 않은 날짜(before 이전)를 모두 처리. 마지막으로 처리한 날의 요약을 돌려준다."""
    if not os.path.isdir(TRACK_DIR):
        return None
    done = tracked_dates()
    days = sorted(x for x in os.listdir(TRACK_DIR) if len(x) == 10)
    if before is not None:
        days = [x for x in days if x < str(pd.Timestamp(before).date())]
    last = None
    for ds in days:
        if ds in done:
            continue
        try:
            df = track_day(ds)
        except Exception as e:                       # 한 날짜 실패가 나머지를 막지 않게
            print(f"[track] {ds} 실패: {type(e).__name__}: {e}")
            continue
        if df is not None and len(df):
            _append(df); done.add(ds); last = summary(df)
            print(f"[track] {ds} m_breadth {last['bv_used']:+.4f}→{last['bv_actual']:+.4f} · "
                  f"세트 최대 차 {last['max_set']} {last['max_wp_diff_pp']:+.2f}%p")
    cut = (pd.Timestamp.today() - pd.Timedelta(days=KEEP_DAYS)).strftime("%Y-%m-%d")
    for ds in days:
        if ds < cut and ds in done:
            shutil.rmtree(os.path.join(TRACK_DIR, ds), ignore_errors=True)
    return last


def last_summary(before=None) -> dict | None:
    """breadth_track.csv 의 before 이전 마지막 날짜 요약 (메일용)."""
    if not os.path.exists(TRACK_CSV):
        return None
    df = pd.read_csv(TRACK_CSV, dtype={"date": str})
    if before is not None:
        df = df[df.date < str(pd.Timestamp(before).date())]
    if df.empty:
        return None
    return summary(df[df.date == df.date.max()].reset_index(drop=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None, help="이 날짜만 다시 추적 (기존 행 덮어씀)")
    a = ap.parse_args()
    if a.date:
        df = track_day(a.date)
        if df is None:
            raise SystemExit(f"{a.date} 재료 없음 (저장분 또는 실제 브레드스)")
        _append(df); print(df.to_string(index=False))
    else:
        print(track_pending())
