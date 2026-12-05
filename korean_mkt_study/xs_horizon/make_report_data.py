# -*- coding: utf-8 -*-
"""xs_horizon/make_report_data.py — 1·2단계 결과를 보고서용 CSV 로 모은다 (out/report/).

    cd korean_mkt_study && python3 xs_horizon/make_report_data.py   (sim_metrics.py 뒤에)

원천: out/ic_scan_T{1,2,3}.md · out/wf_report.md · out/diag_stage2.md · out/checks.md · out/panel.parquet · data_2015/kospi200_daily
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import kms_data as K  # noqa: E402

OUT = HERE / "out"
REP = OUT / "report"


def md_tables(path):
    """'## N일' 절 아래 표들을 (절 제목, 표 제목, DataFrame) 로."""
    sec, sub, rows, head, out = None, None, [], None, []
    def flush():
        nonlocal rows, head
        if head and rows:
            out.append((sec, sub, pd.DataFrame(rows, columns=head)))
        rows, head = [], None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            flush(); sec, sub = line[3:].strip(), None
        elif line.startswith("### "):
            flush(); sub = line[4:].strip()
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            if head is None:
                head = cells
            else:
                rows.append(cells)
        else:
            flush()
    flush()
    return out


def num(x):
    if isinstance(x, str):
        s = x.replace("%", "").replace("+", "").replace("−", "-")
        try:
            v = float(s)
            return v / 100 if "%" in x else v
        except ValueError:
            return x
    return x


def main():
    REP.mkdir(parents=True, exist_ok=True)
    # 단일 피쳐 IC
    frames = []
    for t in ("T1", "T2", "T3"):
        for sec, sub, df in md_tables(OUT / f"ic_scan_{t}.md"):
            h = int(re.match(r"(\d+)", sec).group(1))
            df = df.rename(columns={"IC>0 날 비율": "IC양수일", "ICIR(일간)": "ICIR"})
            df = df.assign(길이=h, 타깃=t)
            frames.append(df)
    fi = pd.concat(frames).map(num)
    fi = fi.pivot_table(index=["길이", "피쳐", "묶음"], columns="타깃", values="IC").reset_index()
    fi.columns = ["길이", "피쳐", "묶음", "IC_T1", "IC_T2", "IC_T3"]
    ir = pd.concat(frames).map(num)
    ir = ir[ir["타깃"] == "T1"][["길이", "피쳐", "ICIR", "IC양수일"]]
    fi = fi.merge(ir, on=["길이", "피쳐"]).sort_values(["길이", "IC_T1"])
    fi.to_csv(REP / "feature_ic.csv", index=False)

    # Walk-Forward 요약
    w = []
    for sec, sub, df in md_tables(OUT / "wf_report.md"):
        if sub is None and "모델" in df.columns:
            h = int(re.match(r"(\d+)", sec).group(1))
            df.columns = [c if not c.startswith("Q10") else "Q10−Q1" for c in df.columns]
            w.append(df.assign(길이=h))
    wf = pd.concat(w).map(num)
    wf.to_csv(REP / "wf_summary.csv", index=False)

    # 의심 점검
    d = []
    for sec, sub, df in md_tables(OUT / "diag_stage2.md"):
        if sub and sub.startswith("3"):
            h = int(re.match(r"(\d+)", sec).group(1))
            d.append(df.assign(길이=h))
    pd.concat(d).map(num).to_csv(REP / "robust.csv", index=False)
    p = []
    for sec, sub, df in md_tables(OUT / "diag_stage2.md"):
        if sub and sub.startswith("2"):
            h = int(re.match(r"(\d+)", sec).group(1))
            p.append(df.assign(길이=h))
    pd.concat(p).map(num).to_csv(REP / "picks.csv", index=False)

    # 분기 변동성 (기간 설계 근거)
    k = K.load("kospi200_daily").reset_index()
    k["Date"] = pd.to_datetime(k["Date"])
    r = k.set_index("Date")["Close"].pct_change()
    P = pd.read_parquet(OUT / "panel.parquet", columns=["date", "R10"])
    xs = P.groupby("date")["R10"].std()
    q = pd.DataFrame({"K200_연율변동성": r.groupby(r.index.to_period("Q")).std() * np.sqrt(252),
                      "R10_횡단면표준편차": xs.groupby(xs.index.to_period("Q")).mean(),
                      "K200_분기수익": (1 + r).groupby(r.index.to_period("Q")).prod() - 1})
    q.index = q.index.astype(str)
    q.index.name = "분기"
    q["구간"] = ["확인② 고변동" if s >= "2025Q4" else ("확인① 정상" if s >= "2024Q1" else "개발") for s in q.index]
    q.reset_index().to_csv(REP / "vol_quarter.csv", index=False)

    # 점검 요약 (사실만, checks.md 에서)
    c = (OUT / "checks.md").read_text(encoding="utf-8")
    pick = lambda pat: re.search(pat, c).group(1)
    rows = [
        ("가격 구간", pick(r"가격: ([^·]+)")), ("U300 하루 평균 종목", pick(r"거래 가능 하루 평균 (\d+)종목")),
        ("U300 월 교체(새 종목) 중앙", pick(r"월 교체\(새로 들어온 종목\) 중앙 (\d+)")),
        ("거래 가능 필터로 뺀 행", pick(r"뺀 행 ([\d,]+)")), ("업종 배정률", pick(r"업종 배정률 ([\d.]+%)")),
        ("'코스닥 미분류(구분류)' 비중", pick(r"미분류\(구분류\)' ([\d.]+%)")),
        ("5일 라벨 결측", pick(r"## 라벨 5일\n- 결측 ([\d.]+%)")), ("10일 라벨 결측", pick(r"## 라벨 10일\n- 결측 ([\d.]+%)")),
        ("정지일 종가 이상 종목", pick(r"- (\d+)종목 ·")), ("패널 행", pick(r"- ([\d,]+)행 · 날짜")),
    ]
    pd.DataFrame(rows, columns=["항목", "값"]).to_csv(REP / "checks.csv", index=False)
    for f in sorted(REP.glob("*.csv")):
        print(f.name, len(pd.read_csv(f)))


if __name__ == "__main__":
    main()
