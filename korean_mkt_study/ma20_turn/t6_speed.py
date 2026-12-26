# -*- coding: utf-8 -*-
"""ma20_turn/t6_speed.py — 가설(케인 2026-12-24): 5/20 이격 사이클의 속도가 갈림길(감속→재가속/데드, 회복→골든/재하강)을 정한다.
갈림길 = 축소 첫날(종가). 속도는 그날까지 아는 것만:
  v1 직전 확대 구간 일수 · v2 마지막 교차 뒤 경과일 · v3 직전 한 바퀴 길이(같은 종류 교차 사이) · v4 최근 교차 4번의 평균 간격 · v5 이격이 벌어진 속도(최대이격÷교차 뒤 일수÷변동성)
통제 u = 이격 ÷ 첫날 축소폭 = '이 속도면 며칠 뒤 교차' (산수로 정해지는 몫). 가짜 주가 = 모든 종목의 일수익률을 같은 순서로 날짜만 섞음."""
from t1_rule import *
pd.set_option("display.width",230,"display.max_columns",40,"display.max_rows",200)
M,O,C,V=load(); dates=M.index; ok=((O>0)&(C>0)&(V>0)).to_numpy(); i0=dates.searchsorted(START); nd,nc=M.shape; Mv=M.to_numpy(); Ov,Cv=O.to_numpy(),C.to_numpy()
VN={"v1":"직전 확대 일수","v2":"교차 뒤 경과일","v3":"직전 한 바퀴 길이","v4":"최근 교차 간격 평균","v5":"벌어진 속도","u":"예상 교차까지 일수"}
def events(Oa,Ca):
    ev=[]; sp=[]; F={h:np.full((nd,nc),np.nan) for h in(5,10,20)}
    for j in range(nc):
        ii=np.where(ok[:,j])[0]
        if len(ii)<120: continue
        c,o=Ca[ii,j],Oa[ii,j]; s=pd.Series(c); so=pd.Series(o)
        for h in F: F[h][ii,j]=((so.shift(-1-h)/so.shift(-1)-1)*100).to_numpy()
        d=((s.rolling(5).mean()/s.rolling(20).mean()-1)*100).to_numpy(); dd=np.diff(d,prepend=np.nan); vol=(s.pct_change().rolling(20).std()*100).to_numpy()
        ph=np.where(d>0,np.where(dd>0,2,3),np.where(dd>0,1,4)); ph[~np.isfinite(dd)]=0
        X=[k for k in range(21,len(c)) if d[k]*d[k-1]<0]; xi=np.searchsorted(X,np.arange(len(c)),side="right")
        for a in range(1,len(X)-1): sp.append((j,1 if d[X[a]]>0 else -1,X[a]-X[a-1],X[a+1]-X[a],ii[X[a]]))
        for k in range(22,len(c)-1):
            if ii[k]<i0 or not Mv[ii[k],j]: continue
            if (ph[k]==3 and ph[k-1]==2) or (ph[k]==1 and ph[k-1]==4):
                n=xi[k]
                if n<5: continue
                b=k-1
                while ph[b-1]==ph[k-1]: b-=1
                e=k
                while e<len(c) and ph[e]==ph[k]: e+=1
                if e==len(c): continue
                x0=X[n-1]; pk=np.max(np.abs(d[x0:k+1])); cross=int(d[e]*d[k]<0)
                ev.append((ii[k],j,ph[k],k-b,k-x0+1,X[n-1]-X[n-3],(X[n-1]-X[n-5])/4,pk/(k-x0+1)/vol[k],min(abs(d[k])/max(abs(dd[k]),1e-9),999.),abs(d[k])/vol[k],1-cross if ph[k]==3 else cross))
    E=pd.DataFrame(ev,columns=["i","j","p","v1","v2","v3","v4","v5","u","g","up"])
    for h in F:
        X_=F[h]-np.nanmean(np.where(Mv,F[h],np.nan),axis=1,keepdims=True); E[f"x{h}"]=X_[E.i,E.j]
    return E,pd.DataFrame(sp,columns=["j","side","prev","this","i"])
R,SP=events(Ov,Cv)
# 가짜: 일수익률 날짜 공통 섞기 (시가비도 같이)
import warnings; warnings.filterwarnings("ignore")
Cf=pd.DataFrame(np.where(ok,Cv,np.nan)).ffill().to_numpy(); r=np.log(np.where(ok,Cv,np.nan)/np.vstack([np.full((1,nc),np.nan),Cf[:-1]])); oc=np.where(ok,Ov/Cv,np.nan)
def fake(seed):
    # 종목별 거래 가능한 날 안에서, 날짜 공통 난수 순서로 섞는다
    key=np.random.default_rng(seed).random(nd); Cn=np.full((nd,nc),np.nan); On=Cn.copy()
    for j in range(nc):
        ii=np.where(ok[:,j])[0]
        if len(ii)<120: continue
        q=ii[np.argsort(key[ii])]; Cn[ii,j]=1000*np.exp(np.cumsum(np.nan_to_num(r[q,j]))); On[ii,j]=Cn[ii,j]*oc[q,j]
    return events(On,Cn)
FK=[fake(s) for s in range(1,11)]; Z=pd.concat([f[0] for f in FK])
mon=lambda E:np.asarray(dates.year*12+dates.month)[E.i]
early=lambda E:np.asarray(dates<MID)[E.i]
def tab(E,Q,v,p):
    e=E[E.p==p]; qs=np.unique(np.quantile(e[v],[0,.2,.4,.6,.8,1])); qs[0]-=1e-9; z=Q[Q.p==p]; b=pd.cut(e[v],qs); bz=pd.cut(z[v].clip(e[v].min(),e[v].max()),qs)
    o=e.groupby(b,observed=True).agg(n=("up","size"),상승쪽=("up",lambda x:x.mean()*100),x10=("x10","mean"),x20=("x20","mean")); o["전"]=e[early(e)].groupby(b[early(e)],observed=True).x10.mean(); o["후"]=e[~early(e)].groupby(b[~early(e)],observed=True).x10.mean()
    o.insert(2,"가짜상승쪽",z.groupby(bz,observed=True).up.mean()*100); o["가짜x10"]=z.groupby(bz,observed=True).x10.mean()
    m=mon(e); hi=e[b==b.cat.categories[-1]]; lo=e[b==b.cat.categories[0]]; t=[]
    for c in("up","x10","x20"):
        w=(hi.groupby(m[(b==b.cat.categories[-1]).to_numpy()])[c].mean()-lo.groupby(m[(b==b.cat.categories[0]).to_numpy()])[c].mean()).dropna(); t.append(round(w.mean()*(100 if c=="up" else 1),2)); t.append(round(w.mean()/w.std()*len(w)**.5,2))
    return o.round(2),t
for p,nm in((3,"감속 첫날: 상승쪽 = 다시 가속"),(1,"회복 첫날: 상승쪽 = 골든크로스")):
    print("\n########",nm,"전체",round(R[R.p==p].up.mean()*100,1),"가짜",round(Z[Z.p==p].up.mean()*100,1),len(R[R.p==p]))
    for v in("v1","v2","v3","v4","v5","u"):
        o,t=tab(R,Z,v,p); print("--",VN[v],"| 가장 김−가장 짧음: 상승쪽%p,t / 10일,t / 20일,t",t); print(o.to_string())
# 통제: 상승쪽 ~ 순위들 (월별 회귀)
from itertools import chain
def reg(E,p,y,vs):
    e=E[E.p==p].dropna(subset=[y]); m=mon(e); B=[]
    K=np.column_stack([e[v].rank(pct=True)-.5 for v in vs]); Y=e[y].to_numpy()*(100 if y=="up" else 1)
    for a in np.unique(m):
        k=m==a
        if k.sum()<60: continue
        B.append(np.linalg.lstsq(np.c_[np.ones(k.sum()),K[k]],Y[k],rcond=None)[0][1:])
    B=np.array(B); return {VN.get(v,"이격/변동성"):(round(B[:,q].mean(),2),round(B[:,q].mean()/B[:,q].std(ddof=1)*len(B)**.5,1)) for q,v in enumerate(vs)}
for p in(3,1):
    for y in("up","x10","x20"): print("회귀",p,y,"실제",reg(R,p,y,["v1","v2","v4","u","g"]),"\n      가짜",reg(FK[0][0],p,y,["v1","v2","v4","u","g"]))
print("\n속도의 지속성(직전 교차 간격 ↔ 이번 간격 순위상관)","실제",round(SP[["prev","this"]].corr("spearman").iloc[0,1],3),"가짜",[round(f[1][["prev","this"]].corr("spearman").iloc[0,1],3) for f in FK],"간격 평균",round(SP.this.mean(),1),[round(f[1].this.mean(),1) for f in FK])
R.to_parquet(OUT/"t6_events.parquet")
# 가짜 10벌의 흔들림 안에 실제 차이가 있는지 (가장 김 5분위 − 가장 짧음 5분위)
def hl(E,p,v,y):
    e=E[E.p==p]; a,b=np.quantile(e[v],[.2,.8]); return e[e[v]>=b][y].mean()-e[e[v]<=a][y].mean()
print("\n5분위 차이: 실제 vs 가짜 평균±표준편차")
for p in(3,1):
    for v in("v1","v2","v3","v4","v5"):
        print("감속" if p==3 else "회복",VN[v],{y:(round(hl(R,p,v,y)*(100 if y=="up" else 1),2),"가짜",round(np.mean([hl(f[0],p,v,y) for f in FK])*(100 if y=="up" else 1),2),"±",round(np.std([hl(f[0],p,v,y) for f in FK])*(100 if y=="up" else 1),2)) for y in("up","x10","x20")})
# 교차 사이 구간의 길이와 구간 중 등락 (지나고 본 관계)
w=SP[(SP.i>=i0)]; print("위에 머문 구간/아래 머문 구간 평균 길이",w[w.side==1].this.mean().round(1),w[w.side==-1].this.mean().round(1))
