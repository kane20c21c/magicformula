# -*- coding: utf-8 -*-
"""golden_state/s1_descriptors.py — 황금률 상태 지표 1단계: 창 [t−kb, t+kf] 경로 묘사값 (케인 2026-12-17).
앞 길이 kb ∈ {5, 10} × 뒤 길이 kf ∈ {5, 10} — 앞뒤를 같은 길이로 묶지 않는다 (케인 의견 2026-12-17: 앞5-뒤10 · 앞10-뒤5 도 본다).

    cd korean_mkt_study && python3 golden_state/s0_universe_sector.py   # 먼저 (멤버 행렬)
    cd korean_mkt_study && python3 golden_state/s1_descriptors.py

이 값들은 '사후 상태 라벨'을 만들기 위한 묘사값이다 — 뒤 반쪽은 미래를 본다. 예측 피쳐로 쓰지 말 것.
행 = 그날(t) 시점 그대로 유니버스 멤버 · 창 안(수익 t−k+1 … t+k)에 정지·±30.5% 밖 날이 없는 날.

상대 기준 = 그날 유니버스 동일가중 (로그 일수익 e = r − 유니버스 평균 r). σ60 = e 의 직전 60일 표준편차(t 까지).
앞 반쪽 b = 수익일 t−kb+1 … t,  뒤 반쪽 f = t+1 … t+kf.  (아래 k 는 그 반쪽 길이)
  ① rb·rf         반쪽 상대수익 합 ÷ (σ60·√k)
  ② pos           창 [t−k, t+k] 고저 범위에서 t 종가 위치 (0 = 저점, 1 = 고점)
  ③ effb·efff     |Σe| ÷ Σ|e|  (1 = 한 방향, 0 = 출렁임)
  ④ lvb·lvf       반쪽 평균 거래량 ÷ 창 앞 20일 평균 (log)  — 노력 대비 결과는 군집이 ①과 함께 본다 (er 은 ③과 ρ 0.85~0.89 라 뺌, 케인 동의)
  ⑤ drvb·drvf     반쪽 안 (상승 드라이브 날 − 하락 드라이브 날) ÷ k  — 드라이브 날 = 같은 부호 연속 3일째부터 (케인 정의, 원수익)
     ovb·ovf      봉 범위 겹침률 평균 (케인 정의 o_t — 작으면 계단, 크면 미끄럼)
  ⑥a lgap         뒤 ÷ 앞 갭 변동성 (log, RMS of ln(O/C_prev))
  ⑥b lintra       뒤 ÷ 앞 장중 변동성 (log, RMS of ln(C/O))
  ⑦ secb·secf     섹터(대분류, 자기 제외 멤버 평균 e)의 반쪽 합 ÷ (섹터 σ60·√k)
  ⑨ crb·crf       반쪽 안 종목 e 와 섹터 e 의 상관 (k=5 는 5점이라 거칠다)
  (⑧ 종목−섹터 는 ①과 ρ 0.81~0.82 라 뺌, 케인 동의)
  secn          그날 같은 대분류 멤버 수 (자기 제외) — 작은 섹터 판단용
섹터 = LLV 대분류 + golden_state/sector_input.csv(케인 입력, '.' 앞만). 자기 제외 멤버 MIN_SEC 미만이면 ⑦⑨ 비움.
산출 (git 밖): golden_state/out/s1_desc_b{kb}f{kf}.parquet · s1_checks.md
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s0_universe_sector import load_prices, sector_map, OUT  # noqa: E402

KB = (5, 10)
KF = (5, 10)
MIN_SEC = 3          # s2b 점검: 실제 섹터 상관이 멤버 1~2 에서만 낮음(0.22~0.29), 커버리지 97.0% (2026-12-17)
LIM = np.log(1.305)
EPS = 1e-4


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_sectors(cols):
    sm = sector_map().set_index("ticker")["major"]
    inp = HERE / "sector_input.csv"
    if inp.exists():
        x = pd.read_csv(inp, dtype={"ticker": str}).set_index("ticker")["대분류_입력"].fillna("").astype(str).str.strip()
        x = x[x != ""].str.split(".").str[0]
        sm = pd.concat([sm, x])
        sm = sm[~sm.index.duplicated(keep="first")]
    return sm.reindex(cols)


def run_so_far(sign):
    """같은 부호가 오늘까지 며칠째 이어지는지 (부호 0·NaN 이면 끊김). 반환: 상승 연속, 하락 연속."""
    s = np.nan_to_num(sign.to_numpy(), nan=0.0)
    up = np.zeros_like(s); dn = np.zeros_like(s)
    for i in range(len(s)):
        prev_u = up[i - 1] if i else 0; prev_d = dn[i - 1] if i else 0
        up[i] = np.where(s[i] > 0, prev_u + 1, 0)
        dn[i] = np.where(s[i] < 0, prev_d + 1, 0)
    return (pd.DataFrame(up, index=sign.index, columns=sign.columns),
            pd.DataFrame(dn, index=sign.index, columns=sign.columns))


def base(min_sec=MIN_SEC):
    """일별 재료: 멤버·가격·상대수익 e·σ60·섹터 자기제외 평균 e 와 그 멤버 수."""
    M = pd.read_parquet(OUT / "s0_members.parquet")
    M = M.loc[:, M.any(axis=0)]
    W = load_prices()
    cols = M.columns
    O, H, L, C, V = (W[c].reindex(columns=cols) for c in ["open", "high", "low", "close", "volume"])
    M = M.reindex(index=C.index).fillna(False).astype(bool)
    halt = V.isna() | (V <= 0) | C.isna() | O.isna() | (O <= 0)
    Cf = C.where(~halt).ffill()
    r = np.log(C / Cf.shift(1)).where(~halt)
    B = dict(M=M, O=O, H=H, L=L, C=C, V=V, halt=halt, r=r)
    B["gap"] = np.log(O / Cf.shift(1)).where(~halt)
    B["intra"] = np.log(C / O).where(~halt)
    B["bad"] = halt | (r.abs() > LIM)
    e = r.sub(r.where(M).mean(axis=1), axis=0)
    B["e"] = e
    B["sig"] = e.rolling(60, min_periods=40).std()
    rng = (H - L).where(~halt)
    B["ov"] = ((np.minimum(H, H.shift(1)) - np.maximum(L, L.shift(1))).clip(lower=0) / rng).where(rng > 0)
    up, dn = run_so_far(np.sign(r))
    B["dflag"] = (up >= 3).astype(float) - (dn >= 3).astype(float)
    sec = load_sectors(cols); B["sec"] = sec
    em = e.where(M)
    sec_e = pd.DataFrame(np.nan, index=e.index, columns=cols); sec_n = pd.DataFrame(0, index=e.index, columns=cols)
    for g in sec.dropna().unique():
        cg = sec.index[sec == g]
        s_sum = em[cg].sum(axis=1, min_count=1); s_cnt = em[cg].notna().sum(axis=1)
        loo_sum = -em[cg].fillna(0).sub(s_sum, axis=0)
        loo_cnt = -em[cg].notna().astype(int).sub(s_cnt, axis=0)
        sec_n[cg] = loo_cnt
        sec_e[cg] = (loo_sum / loo_cnt).where(loo_cnt >= min_sec)
    B["sec_e"] = sec_e; B["sec_n"] = sec_n
    B["sig_sec"] = sec_e.rolling(60, min_periods=40).std()
    return B


def half(B, k):
    """반쪽 길이 k 의 '앞' 값 (t 에서 끝나는 k 일). 뒤 값은 .shift(-k) 로 만든다."""
    e, V, halt = B["e"], B["V"], B["halt"]
    s = lambda X: X.rolling(k, min_periods=k).sum()   # noqa: E731
    m = lambda X: X.rolling(k, min_periods=k).mean()  # noqa: E731
    Vh = V.where(~halt)
    return dict(sum_e=s(e), eff=s(e).abs() / s(e.abs()), vmean=m(Vh), drv=m(B["dflag"]), ov=m(B["ov"]),
                g_rms=np.sqrt(m(B["gap"] ** 2)), i_rms=np.sqrt(m(B["intra"] ** 2)), sum_sec=s(B["sec_e"]),
                cr=e.rolling(k, min_periods=k).corr(B["sec_e"]))


def combo(B, kb, kf, hb, hf):
    sig, sig_sec, C, H, L, halt, V = B["sig"], B["sig_sec"], B["C"], B["H"], B["L"], B["halt"], B["V"]
    fw = lambda X: X.shift(-kf)  # noqa: E731
    F = {}
    F["rb"] = hb["sum_e"] / (sig * np.sqrt(kb)); F["rf"] = fw(hf["sum_e"]) / (sig * np.sqrt(kf))
    n = kb + kf + 1
    hh = H.where(~halt).rolling(n, min_periods=n).max().shift(-kf)
    ll = L.where(~halt).rolling(n, min_periods=n).min().shift(-kf)
    F["pos"] = ((C - ll) / (hh - ll)).where(hh > ll)
    F["effb"] = hb["eff"]; F["efff"] = fw(hf["eff"])
    vbase = V.where(~halt).rolling(20, min_periods=15).mean().shift(kb)
    vb = hb["vmean"] / vbase; vf = fw(hf["vmean"]) / vbase
    F["lvb"] = np.log(vb.where(vb > 0)); F["lvf"] = np.log(vf.where(vf > 0))
    F["drvb"] = hb["drv"]; F["drvf"] = fw(hf["drv"])
    F["ovb"] = hb["ov"]; F["ovf"] = fw(hf["ov"])
    F["lgap"] = np.log((fw(hf["g_rms"]) + EPS) / (hb["g_rms"] + EPS))
    F["lintra"] = np.log((fw(hf["i_rms"]) + EPS) / (hb["i_rms"] + EPS))
    F["secb"] = hb["sum_sec"] / (sig_sec * np.sqrt(kb)); F["secf"] = fw(hf["sum_sec"]) / (sig_sec * np.sqrt(kf))
    F["crb"] = hb["cr"]; F["crf"] = fw(hf["cr"])
    badwin = B["bad"].astype(float).rolling(kb + kf, min_periods=kb + kf).max().shift(-kf)
    keep = B["M"] & (badwin == 0) & F["rf"].notna() & F["rb"].notna()
    idx = keep.stack(); idx = idx[idx].index
    out = pd.DataFrame({n_: x.stack(future_stack=True).reindex(idx) for n_, x in F.items()})
    out["rb_raw"] = hb["sum_e"].stack(future_stack=True).reindex(idx)
    out["rf_raw"] = fw(hf["sum_e"]).stack(future_stack=True).reindex(idx)
    out["sig60"] = sig.stack(future_stack=True).reindex(idx)
    out["secn"] = B["sec_n"].stack(future_stack=True).reindex(idx)
    out = out.reset_index()
    out.columns = ["date", "ticker"] + list(out.columns[2:])
    out["major"] = out["ticker"].map(B["sec"]); out["year"] = out["date"].dt.year
    for c in ["lgap", "lintra"]:
        out[c] = out[c].replace([np.inf, -np.inf], np.nan)
    return out


def main():
    t0 = time.time()
    B = base()
    log(f"가격 {B['C'].shape} · 섹터 배정 {B['sec'].notna().sum()}/{len(B['sec'])}")
    H = {k: half(B, k) for k in sorted(set(KB) | set(KF))}
    checks = ["# golden_state 1단계 점검표", f"생성 {time.strftime('%Y-%m-%d %H:%M')}", "",
              f"- 기간 {B['C'].index[0].date()} ~ {B['C'].index[-1].date()} · 멤버였던 종목 {len(B['sec'])} · 섹터 배정 {B['sec'].notna().sum()}"
              f" · 섹터 최소 멤버(자기 제외) {MIN_SEC}", ""]
    for kb in KB:
        for kf in KF:
            out = combo(B, kb, kf, H[kb], H[kf])
            out.to_parquet(OUT / f"s1_desc_b{kb}f{kf}.parquet", index=False)
            log(f"앞 {kb} · 뒤 {kf}: {len(out):,} 행")
            checks += [f"## 앞 {kb} · 뒤 {kf}", f"- 행 {len(out):,} · 날짜 {out['date'].nunique():,} · 종목 {out['ticker'].nunique()}",
                       f"- 섹터 묘사값이 비는 행 {out['secb'].isna().mean():.1%} (섹터 없음 {out['major'].isna().mean():.1%})", ""]
    (OUT / "s1_checks.md").write_text("\n".join(checks), encoding="utf-8")
    log(f"끝 {time.time() - t0:.0f}초")
    print("\n".join(checks))


if __name__ == "__main__":
    main()
