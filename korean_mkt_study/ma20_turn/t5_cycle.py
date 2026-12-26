# -*- coding: utf-8 -*-
"""ma20_turn/t5_cycle.py — 5/20 이격 네 단계 순환 (케인 2026-12-24).
1 회복 = 5일선 아래·축소 → (골든) → 2 가속 = 위·확대 → 3 감속 = 위·축소 → (데드) → 4 하강 = 아래·확대 → 1 …"""
from t1_rule import *
from collections import Counter
pd.set_option("display.width",220,"display.max_columns",40)
M,O,C,V=load(); dates=M.index; ok=(O>0)&(C>0)&(V>0); i0=dates.searchsorted(START); nd=len(dates)
NM={1:"1 회복",2:"2 가속",3:"3 감속",4:"4 하강"}
for smooth in (1,3):
    runs=[]; day=[]; turn={1:Counter(),-1:Counter()}; path=Counter(); ncyc=0
    for tk in M.columns:
        ii=np.where(ok[tk].to_numpy())[0]
        if len(ii)<80: continue
        c=C[tk].to_numpy()[ii]; o=O[tk].to_numpy()[ii]; mem=M[tk].to_numpy()[ii]&(ii>=i0); s=pd.Series(c)
        d=(s.rolling(5).mean()/s.rolling(20).mean()-1); dd=d.diff(smooth).to_numpy(); d=d.to_numpy(); n=len(c)
        ph=np.where(d>0,np.where(dd>0,2,3),np.where(dd>0,1,4)); ph[~(np.isfinite(d)&np.isfinite(dd))]=0
        st=state(raw_sign(c,"SMA20")); r1=np.full(n,np.nan); r1[:-2]=o[2:]/o[1:-1]-1; same=np.full(n,np.nan); same[1:]=c[1:]/c[:-1]-1
        for k in range(1,n):
            if mem[k] and ph[k]: day.append((ii[k],ph[k],same[k],r1[k]))
            if mem[k] and st[k]!=st[k-1] and st[k-1]!=0 and ph[k]: turn[st[k]][ph[k]]+=1
        b=0; L=[]
        for k in range(1,n+1):
            if k==n or ph[k]!=ph[b]:
                if ph[b] and k<n and b>0 and ph[b-1]:
                    L.append((ph[b],ph[k]));
                    if mem[b]:
                        later=o[k+1]/o[b+1]-1 if k+1<n else np.nan
                        runs.append((ii[b],ph[b],ph[k],k-b,c[k-1]/c[b-1]-1,later))
                elif ph[b]: L.append((ph[b],0))
                b=k
        # 골든크로스 뒤 경로: 다음 데드크로스까지 거친 단계 수
        x=[q for q in range(1,n) if mem[q] and d[q]>0 and d[q-1]<=0]
        for q in x:
            z=q
            while z<n and d[z]>0: z+=1
            if z<n:
                seq=[ph[q]]; [seq.append(ph[w]) for w in range(q+1,z) if ph[w]!=seq[-1]]; path["2→3 한 번에" if seq in([2,3],) else "2만" if seq==[2] else "3만" if seq==[3] else "2↔3 왕복"]+=1
    R=pd.DataFrame(runs,columns=["i","p","nx","len","during","later"]); Y=pd.DataFrame(day,columns=["i","p","same","fwd"])
    Y["same"]-=Y.groupby("i").same.transform("mean"); Y["fx"]=Y.fwd-Y.groupby("i").fwd.transform("mean")
    print(f"\n==== 방향 = {smooth}일 변화"); T=pd.crosstab(R.p,R.nx,normalize="index")*100; T.index=[NM[k] for k in T.index]; T.columns=[NM[k] for k in T.columns]; print(T.round(1)); print("골든 뒤 데드까지",{k:round(v/sum(path.values())*100,1) for k,v in path.items()},sum(path.values()))
    print(R.groupby("p").agg(n=("len","size"),평균일=("len","mean"),중앙일=("len","median"),구간중=("during",lambda x:x.mean()*100),구간중승=("during",lambda x:(x>0).mean()*100),알고산뒤=("later",lambda x:x.mean()*100),알고산뒤승=("later",lambda x:(x>0).mean()*100)).round(2))
    e=np.asarray(dates<MID); q=[]
    for k in (1,2,3,4):
        w=Y[Y.p==k].groupby("i").fx.mean()*100; ww=w.dropna(); h=e[ww.index]; f=Y[Y.p==k]
        q.append((NM[k],len(f)/len(Y)*100,f.same.mean()*100,f.fwd.mean()*100,ww.mean(),nw_t(ww.to_numpy(),10),ww[h].mean(),ww[~h].mean()))
    print(pd.DataFrame(q,columns=["단계","날비중","그날초과%","다음날(시가~시가)%","다음날초과%","t","전","후"]).round(3))
    for s_,l in((1,"20일선 상승전환"),(-1,"20일선 하락전환")): t=sum(turn[s_].values()); print(l,{NM[k]:round(turn[s_][k]/t*100,1) for k in (1,2,3,4)})
