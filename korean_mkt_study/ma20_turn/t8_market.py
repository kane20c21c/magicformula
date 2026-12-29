# -*- coding: utf-8 -*-
"""ma20_turn/t8_market.py — 전날 종가까지의 시장 상태로 다음 날 드라이브 연장 비율을 아나 (케인 2026-12-28).
UP_t = 상승 드라이브(3~5일차) 중 t+1 에도 오른 비율 · DN_t = 하락 드라이브 중 t+1 에도 내린 비율 (각 20건 이상인 날) · UPD_t = t+1 유니버스 상승 종목 비율.
설명 = t 종가까지: 브레드스(당일·3일·추세값)·코스피200 이격/이평선/단계/드라이브/낙폭/변동성·드라이브 쏠림·통일장 라벨(v1.0 동결본). ② 코스피200 자체의 드라이브(2000~)."""
import warnings; from pathlib import Path; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width",240,"display.max_columns",40,"display.max_rows",300)
H=Path(__file__).resolve().parent; K=H.parent; P1=pd.Timestamp("2021-01-01"); P2=pd.Timestamp("2026-06-01")
A=pd.read_parquet(H/"out"/"t7_events.parquet",columns=["date","dr","k","go","next_r1"])
c=A.groupby(["date","dr"]).go.agg(["mean","size"]).unstack(); Y=pd.DataFrame({"UP":c["mean"][1].where(c["size"][1]>=20),"DN":c["mean"][-1].where(c["size"][-1]>=20),"nu":c["size"][1],"nd":c["size"][-1]})
a=pd.read_parquet(K/"data_idx"/"kospi200_2000_2014.parquet")[["Open","Close"]]; b=pd.read_parquet(K/"data_2015"/"kospi200_daily.parquet")[["Open","Close"]]; Q=pd.concat([a,b]).astype(float); Q=Q[~Q.index.duplicated()].sort_index(); x=Q.Close; r=x.pct_change()*100
F=pd.DataFrame(index=Q.index); F["r"]=r; F["r5"]=x.pct_change(5)*100; F["r20"]=x.pct_change(20)*100; m=lambda n:x.rolling(n).mean(); F["D"]=(m(5)/m(20)-1)*100; F["dD"]=F.D.diff(); F["c20"]=(x/m(20)-1)*100; F["c60"]=(x/m(60)-1)*100; F["c200"]=(x/m(200)-1)*100
F["dd"]=(x/x.rolling(60).max()-1)*100; F["vol"]=r.rolling(20).std(); s=np.sign(r).fillna(0); run=[]; q=0
for v in s: q=q+v if v*q>0 else v; run.append(q)
F["run"]=run; F["nx"]=r.shift(-1); F["nin"]=(Q.Close.shift(-1)/Q.Open.shift(-1)-1)*100; F["ngap"]=(Q.Open.shift(-1)/Q.Close-1)*100
F["단계"]=np.where(F.D>0,np.where(F.dD>0,"2 가속","3 감속"),np.where(F.dD>0,"1 회복","4 하강"))
G=pd.read_parquet(K.parent/"output"/"market_layer"/"archive"/"regime_history_v1.0_all.parquet"); F=F.join(G[["breadth_ratio","breadth_value","breadth","c2"]]); F["b"]=F.breadth_ratio*100; F["b3"]=F.b.rolling(3).mean(); F["b10"]=F.b.rolling(10).mean(); F["bv"]=F.breadth_value*100; F["UPD"]=F.b.shift(-1)
F=F.join(Y); F["쏠림"]=np.log((F.nu.fillna(0)+20)/(F.nd.fillna(0)+20)); W=F[(F.index>="2016-01-01")&F.UPD.notna()].copy()
def nw(v,L=5):
    v=np.asarray(v,float); v=v[np.isfinite(v)]; mm=v.mean(); u=v-mm; n=len(v); z=u@u/n
    for l in range(1,L+1): z+=2*(1-l/(L+1))*(u[l:]@u[:-l])/n
    return mm/(z/n)**.5
print("하루 지속성: 상관(오늘 브레드스, 내일)",round(W.b.corr(W.UPD),3),"| UP·DN 상관",round(W.UP.corr(W.DN),2),"| UP↔내일 브레드스",round(W.UP.corr(W.UPD),2),round(W.DN.corr(W.UPD),2))
def tab(by,nm):
    g=W.groupby(by,observed=True); o=pd.DataFrame({"날":g.size(),"상승연장":g.UP.mean(),"하락연장":g.DN.mean(),"내일상승종목%":g.UPD.mean(),"K200다음날":g.nx.mean(),"시가→종가":g.nin.mean()})
    for p,k in(("~20",W.index<P1),("21~26.5",(W.index>=P1)&(W.index<P2)),("26.6~",W.index>=P2)): o["내일상승"+p]=W[k].groupby(by[k] if hasattr(by,"loc") else by,observed=True).UPD.mean()
    print("\n--",nm); print(o.round(2).to_string())
q5=lambda c:pd.qcut(W[c],5,duplicates="drop")
for c,nm in(("b","오늘 상승 종목 비율 5분위"),("b3","3일 평균 비율"),("bv","통일장 브레드스 값"),("D","K200 5/20 이격"),("c20","K200/20일선"),("c60","K200/60일선"),("dd","K200 60일 고점 대비"),("vol","K200 20일 변동성"),("쏠림","상승드라이브/하락드라이브 쏠림")): tab(q5(c),nm)
tab(W["단계"],"K200 네 단계"); tab(W.run.clip(-5,5).astype(int),"K200 연속일"); tab(W.breadth.astype(str)+"/"+W.c2.astype(str),"통일장 브레드스/C2")
# 예측력
V=["b","b3","b10","bv","r","r5","r20","D","dD","c20","c60","c200","dd","vol","run","쏠림"]; Z=W.dropna(subset=V); X=Z[V].clip(Z[V].quantile(.01),Z[V].quantile(.99),axis=1); tr=np.asarray(Z.index<P1); S=((X-X[tr].mean())/X[tr].std()).to_numpy()
print("\n단변량 상관 (전/후)"); print(pd.DataFrame({y:{v:f"{Z[tr][v].corr(Z[tr][y]):+.2f}/{Z[~tr][v].corr(Z[~tr][y]):+.2f}" for v in V} for y in("UP","DN","UPD","nx","nin")}).to_string())
for y in("UP","DN","UPD","nx","nin"):
    ok=Z[y].notna().to_numpy(); 
    for lam in(50,300):
        A_=S[tr&ok]; yy=Z[y].to_numpy(); mu=yy[tr&ok].mean(); w=np.linalg.solve(A_.T@A_+lam*np.eye(A_.shape[1]),A_.T@(yy[tr&ok]-mu)); p=S@w+mu; te=(~tr)&ok; e=yy[te]; pr=p[te]; hi,lo=pr>=np.quantile(pr,.8),pr<=np.quantile(pr,.2)
        print("예측",y,"λ",lam,"상관",round(np.corrcoef(pr,e)[0,1],3),"R²oos",round(1-((e-pr)**2).sum()/((e-mu)**2).sum(),3),"상위20%",round(e[hi].mean(),2),"하위20%",round(e[lo].mean(),2),"전체",round(e.mean(),2),"26.6~ 상관",round(np.corrcoef(p[(np.asarray(Z.index>=P2))&ok],yy[(np.asarray(Z.index>=P2))&ok])[0,1],3))
# K200 자체 드라이브 2000~
U=F[F.nx.notna()&(F["run"]!=0)]; U["k"]=U.run.abs().clip(upper=6).astype(int); U["cont"]=(np.sign(U.nx)==np.sign(U.run))*100.
print("\nK200 연속 k일 뒤 다음날도 같은 방향 %"); T=U.groupby([np.where(U.run>0,"상승","하락"),"k"]).agg(n=("cont","size"),연장=("cont","mean"),다음날=("nx","mean"))
for p,k in(("00~07",U.index<"2008"),("08~15",(U.index>="2008")&(U.index<"2016")),("16~20",(U.index>="2016")&(U.index<P1)),("21~",U.index>=P1)): T[p]=U[k].groupby([np.where(U[k].run>0,"상승","하락"),"k"]).cont.mean()
print(T.round(1).to_string()); print("무조건 상승일 %",round((U.nx>0).mean()*100,1),"21~",round((U.nx[U.index>=P1]>0).mean()*100,1))
