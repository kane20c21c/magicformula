# -*- coding: utf-8 -*-
"""xs_horizon/diag_tene_nov.py — 테느포트 v1.1.1.1 (5/15) 를 2026년 11월에 운영했다면 (케인 2026-12-06).

    cd korean_mkt_study && python3 xs_horizon/diag_tene_nov.py

점수 = 4단계 ② (b) 분기 재학습 예측 (ensemble('h2b'), U300 위에서 학습·백분위).
두 판:
  (A) 연구 그대로 — U300 안에서 순위.
  (B) 케인 운영안 — StoLab '유니버스' 안으로 제약: U300 예측 중 유니버스 종목만 남겨 다시 순위.
      유니버스 명단 = LLV groups/universe_2026-11-16.json (첫 명단 · 262종목). 그 전 달 명단은 없어 이 명단을 11월 내내 쓴다 (근사).
      ⚠ 명단만 읽는다 (가격·피쳐는 연구 정본). 유니버스 중 U300 밖 종목은 예측이 없어 빠진다.
운용: 상위 5 안 → 다음 날 시가 매수(슬롯 균등), 15위 밖 → 다음 날 시가 매도. 2025-10 부터 이어 굴려 11월 첫날 보유가 이어지게.
산출: 화면 출력 + out/stage5/tene_nov_{A,B}.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
sys.path.insert(0, str(KMS)); sys.path.insert(0, str(HERE))
import kms_data as K  # noqa: E402
import sim_metrics as SM  # noqa: E402
from stage4_eval import ensemble  # noqa: E402

OUT = HERE / "out"; S5 = OUT / "stage5"
UNIV = KMS.parents[1] / "LongLiveVault" / "groups" / "universe_2026-11-16.json"
N, X, RT = 5, 15, 0.0023


def run(E, oo, names):
    """장부 5/15. 이벤트 기록: 신호일, 체결일, 매수/매도, 종목, 순위, 보유 수익."""
    days = oo.index; A = oo.to_numpy(); col = {t: j for j, t in enumerate(oo.columns)}
    rank = E.assign(_r=E.groupby("date")["ENS"].rank(ascending=False, method="first"))
    by_day = {d: g.set_index("ticker")["_r"] for d, g in rank.groupby("date")}
    sig = sorted(by_day)
    pos, cash, ev, eq = {}, 1.0, [], {}
    entry = {}
    for i in range(days.get_loc(sig[0]) + 1, days.get_loc(sig[-1]) + 2):
        d = days[i]; total = cash + sum(pos.values()); r = by_day.get(days[i - 1])
        if r is not None:
            for t in list(pos):
                rr = r.get(t)
                if rr is None or rr > X:
                    v = pos.pop(t); cash += v
                    ev.append({"신호일": days[i - 1].date(), "체결일": d.date(), "구분": "매도", "종목": names.get(t, t), "티커": t,
                               "그날 순위": "명단 밖" if rr is None else int(rr), "보유수익": v / entry[t][1] - 1,
                               "보유일": i - entry[t][0]})
            for t in r[r <= N].sort_values().index:
                if len(pos) >= N: break
                if t in pos or t not in col: continue
                amt = min(cash, total / N)
                if amt <= 1e-12: break
                cash -= amt; pos[t] = amt * (1 - RT); entry[t] = (i, amt)
                ev.append({"신호일": days[i - 1].date(), "체결일": d.date(), "구분": "매수", "종목": names.get(t, t), "티커": t,
                           "그날 순위": int(r[t]), "보유수익": np.nan, "보유일": np.nan})
        for t in pos: pos[t] *= 1 + A[i, col[t]]
        eq[d] = cash + sum(pos.values())
        if i == len(days) - 2: break
    held = {t: (v / entry[t][1] - 1, i - entry[t][0]) for t, v in pos.items()}
    return pd.DataFrame(ev), pd.Series(eq), held


def main():
    oo = SM.price_matrix()
    meta = K.load("meta", columns=["name"]).reset_index()
    names = meta.dropna(subset=["name"]).groupby("ticker")["name"].last().to_dict()
    E = ensemble("h2b")[["date", "ticker", "ENS"]]
    u = set(json.load(open(UNIV))["members"])
    nov = E[(E["date"] >= "2026-11-01") & (E["date"] <= "2026-11-30")]
    per = nov.groupby("date")["ticker"].apply(set)
    both = per.apply(lambda s: len(s & u)); onlyU = per.apply(lambda s: len(s - u)); onlyV = per.apply(lambda s: len(u - s))
    print(f"11월 신호일 {len(per)}일 · U300∩유니버스 하루 평균 {both.mean():.0f} · U300에만 {onlyU.mean():.0f} · 유니버스에만(예측 없음) {onlyV.mean():.0f}")
    k2 = K.load("kospi200_daily").reset_index(); k2["Date"] = pd.to_datetime(k2["Date"])
    ko = k2.set_index("Date")["Open"]
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20); pd.set_option("display.max_rows", 200)
    for tag, EE in (("A", E), ("B", E[E["ticker"].isin(u)])):
        ev, eq, held = run(EE, oo, names)
        n = ev[(pd.to_datetime(ev["체결일"]) >= "2026-11-01") & (pd.to_datetime(ev["체결일"]) <= "2026-12-01")]
        n.to_csv(S5 / f"tene_nov_{tag}.csv", index=False)
        # eq[d] = d 시가 → 다음 거래일 시가까지 굴린 뒤의 자산 = '다음 거래일 시가' 자산
        a, b = pd.Timestamp("2026-11-02"), pd.Timestamp("2026-12-01")
        m_ret = eq[eq.index < b][-1] / eq[eq.index < a][-1] - 1
        k_ret = ko.reindex([a, b]).pipe(lambda s: s.iloc[1] / s.iloc[0] - 1)
        print(f"\n===== ({tag}) {'U300 안 (연구 그대로)' if tag == 'A' else '유니버스 안 (운영안)'} =====")
        print(f"11월 수익 (10-30 장부 → {b.date()} 시가) {m_ret:+.1%} · 코스피200 (11-02 시가 → {b.date()} 시가) {k_ret:+.1%}")
        print(f"11월 매수 {int((n['구분'] == '매수').sum())}건 · 매도 {int((n['구분'] == '매도').sum())}건")
        print(n.to_string(index=False, formatters={"보유수익": lambda v: "" if pd.isna(v) else f"{v:+.1%}",
                                                    "보유일": lambda v: "" if pd.isna(v) else f"{int(v)}"}))
        buys = ev[ev["구분"] == "매수"]
        out_u = ~buys["티커"].isin(u)
        print(f"2025-10 이후 전체 매수 {len(buys)}건 중 유니버스 밖 {int(out_u.sum())}건: " +
              ", ".join(f"{r.종목}({r.체결일})" for r in buys[out_u].itertuples()))
        print(f"2025-10 이후 누적 {eq.iloc[-1] - 1:+.1%}")
        print("데이터 끝(12-03 시가) 기준 보유 중:", ", ".join(f"{names.get(t, t)}({t}) {r:+.1%}·{d}일" for t, (r, d) in held.items()))


if __name__ == "__main__":
    main()
