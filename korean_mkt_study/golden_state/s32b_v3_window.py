"""s32b — v3 규칙을 승격 검증 구간(2023-05-02~2026-08-24)·0.43% 로: 현재 명단(생존편향) vs PIT. 시뮬레이터 점검용 (케인 2026-12-20)."""
import sys; sys.path.insert(0, '.')
import pandas as pd, numpy as np
from s24_flow_share import OUT, base
from s32_v3_rule import sim_v3
from s30_port_sim import metrics
B = base(); M, O, H, L, C, halt = B["M"], B["O"], B["H"], B["L"], B["C"], B["halt"]; O = O.where(~halt)
d = pd.read_parquet(OUT/"s6"/"panel.parquet", columns=["date","ticker","m0_v3"])
score = d.pivot(index="date", columns="ticker", values="m0_v3").reindex(index=M.index, columns=M.columns)
tr = pd.concat({"a": H-L, "b": (H-C.shift(1)).abs(), "c": (L-C.shift(1)).abs()}).groupby(level=1).max()
ATR = tr.reindex(index=M.index, columns=M.columns).where(~halt).rolling(14).mean()
last = M.index[M.index <= "2026-08-24"][-1]
cur = M.loc[last]; cur = cur[cur].index
Mc = pd.DataFrame(False, index=M.index, columns=M.columns); Mc[cur] = C[cur].notna()
for nm, MM in [("현재 명단(생존편향)", Mc), ("PIT", M)]:
    E, T = sim_v3(score, MM, O, C, ATR, pd.Timestamp("2023-05-02"), 6.0, 0.00215)
    E = E[E.index <= "2026-08-24"]
    m = metrics(E, T); print(nm, len(cur) if nm.startswith("현재") else "", {k: round(v, 1) for k, v in m.items()})
