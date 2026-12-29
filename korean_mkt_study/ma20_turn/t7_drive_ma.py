# -*- coding: utf-8 -*-
"""ma20_turn/t7_drive_ma.py — 드라이브 하루 연장 확률이 이격·이평선 관계로 달라지나 (케인 2026-12-28).
드라이브·유니버스 = drive_types / crash_study.eligibility 그대로. k일차 종가까지 아는 값만. '같은 날 대비' = 그날 같은 방향·같은 k 드라이브 평균과의 차 (시장 공통 몫 제거)."""
import sys, warnings; from pathlib import Path; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
KMS=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(KMS))
import drive_types as DT; from crash_study import DATA, eligibility
pd.set_option("display.width",240,"display.max_columns",40,"display.max_rows",300)
px=DT.load_ohlcv(DATA/"prices.parquet"); print(DATA, px.date.max()); px["year"]=px.date.dt.year.astype("int16"); el=eligibility(px)
px=px[(px.volume>0)&(px.close>0)].reset_index(drop=True); g=px.groupby("ticker",sort=False,observed=True)
ma=lambda n:g.close.transform(lambda s:s.astype("float64").rolling(n).mean())
m5,m20,m60=ma(5),ma(20),ma(60); F=px[["ticker","date"]].copy()
F["D"]=(m5/m20-1)*100; F["dD"]=F.groupby("ticker",sort=False,observed=True).D.diff(); F["c20"]=(px.close/m20-1)*100; F["c60"]=(px.close/m60-1)*100
F["s20"]=px.close-g.close.shift(20); F["s60"]=px.close-g.close.shift(60); F["d2060"]=(m20/m60-1)*100
F["vol"]=g.close.transform(lambda s:s.pct_change().rolling(20).std()*100); F["no"]=g.open.shift(-1); F["x10"]=((g.open.shift(-11)/F.no-1)*100).replace([np.inf,-np.inf],np.nan)
F["ph"]=np.where(F.D>0,np.where(F.dD>0,"2 가속(위·확대)","3 감속(위·축소)"),np.where(F.dD>0,"1 회복(아래·축소)","4 하강(아래·확대)"))
al=(m5>m20).astype(int)+(m20>m60).astype(int); F["al"]=np.where((m5>m20)&(m20>m60),"정배열 5>20>60",np.where((m5<m20)&(m20<m60),"역배열 5<20<60",np.where(m5>m20,"5>20, 20<60","5<20, 20>60")))
F["pos"]=np.where((px.close>m20)&(px.close>m60),"20·60 모두 위",np.where((px.close<m20)&(px.close<m60),"20·60 모두 아래",np.where(px.close>m20,"20 위·60 아래","20 아래·60 위")))
for k in (3,4,5): F[f"was{k}"]=(px.close>m20).astype(int)-(g.close.shift(k)>pd.Series(m20).groupby(px.ticker,observed=True,sort=False).shift(k)).astype(int)
F["ticker"]=F.ticker.astype(str); el["ticker"]=el.ticker.astype(str)
A=[]
for dr in (1,-1):
    d=DT.build_pit(px[["ticker","date","open","high","low","close","volume"]].copy(),dr); d["ticker"]=d.ticker.astype(str); d=d.merge(el,on=["ticker","year"],how="left"); d=d[d.eligible.fillna(False)&(d.year>=2016)].merge(F,on=["ticker","date"],how="left"); d["dr"]=dr
    d["go"]=(~d.ended)*100.; d["up"]=(d.next_r1>0)*100.; A.append(d)
A=pd.concat(A); A=A[A.c60.notna()&A.dD.notna()]; A["nx"]=A.next_r1.clip(-.31,.31)*100
q=A.groupby(["date","dr","k"]); A["rel"]=A.go-q.go.transform("mean"); A["xr"]=A.x10-q.x10.transform("mean"); A["xn"]=A.nx-q.nx.transform("mean")
A["cross"]=np.select([A.k==3,A.k==4],[A.was3,A.was4],A.was5); A["cross"]=A.cross.map({1:"드라이브 중 20일선 돌파",0:"돌파 없음",-1:"드라이브 중 20일선 이탈"})
A["slope"]=np.char.add(np.where(A.s20>0,"20일선 상승","20일선 하락"),np.where(A.s60>0,"·60일선 상승","·60일선 하락")); A=A.reset_index(drop=True); A["Dv"]=A.D/A.vol; P1=pd.Timestamp("2021-01-01"); P2=pd.Timestamp("2026-06-01"); A["pd"]=np.where(A.date<P1,"16~20",np.where(A.date<P2,"21~26.5","26.6~"))
A.to_parquet(KMS/"ma20_turn"/"out"/"t7_events.parquet")
print("기준",A.groupby(["dr","k"]).agg(n=("go","size"),연장=("go","mean"),다음날=("nx","mean")).round(2).to_string())
def nw(x,L=5):
    x=x-0; m=x.mean(); u=x-m; n=len(x); s=(u@u)/n
    for l in range(1,L+1): s+=2*(1-l/(L+1))*(u[l:]@u[:-l])/n
    return m/(s/n)**.5
def tab(d,by,nm):
    o=d.groupby(by,observed=True).agg(n=("go","size"),연장=("go","mean"),같은날대비=("rel","mean"),다음날=("nx","mean"),다음날대비=("xn","mean"),열흘대비=("xr","mean"))
    for p in("16~20","21~26.5","26.6~"): o["대비"+p]=d[d.pd==p].groupby(by,observed=True).rel.mean()
    o["t"]=[nw(d[(by==c)].groupby("date").rel.mean().to_numpy()) for c in o.index]; print(f"\n-- {nm}"); print(o.round(2).to_string())
BD=[-99,-10,-5,-2,0,2,5,10,99]; B60=[-99,-20,-10,-5,0,5,10,20,999]
for dr in (1,-1):
    d=A[(A.dr==dr)]; print("\n########","상승" if dr==1 else "하락","드라이브 (3~5일차 합)",len(d))
    tab(d,pd.cut(d.D,BD),"5/20 이격 크기 %"); tab(d,pd.qcut(d.Dv,5),"5/20 이격 ÷ 변동성 5분위"); tab(d,d.ph,"네 단계"); tab(d,pd.cut(d.c20,BD),"종가/20일선 %"); tab(d,pd.cut(d.c60,B60),"종가/60일선 %")
    tab(d,d.al,"배열"); tab(d,d.pos,"종가 위치"); tab(d,d.cross,"20일선 통과"); tab(d,d.slope,"기울기")

# 원값이 높은 칸은 어떤 날에 몰렸나 (변수를 전부 합친 예측력은 t7b_auc.py)
for dr in (1,-1):
    d=A[A.dr==dr]; b=d[(d.D<=-10)]; c=b.groupby("date").agg(n=("go","size"),연장=("go","mean")).sort_values("n",ascending=False); print("\n이격≤−10%",dr,"건",len(b),"날",len(c),"상위 10일 비중",round(c.n.head(10).sum()/len(b)*100,1),"상위10일 뺀 연장",round(b[~b.date.isin(c.index[:10])].go.mean(),1)); print(c.head(6).round(1).to_string())
