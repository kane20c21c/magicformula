# -*- coding: utf-8 -*-
"""ma20_turn/t4_gap_dir.py — 5/20 이격의 크기 vs 방향(축소·확대) (케인 2026-12-24).
D = MA5/MA20−1. 축소 = 오늘 D < 어제 D. ① 모든 유니버스 날: 위치(5일선이 20일선 위/아래)×방향×연속일 → 이후 수익(그날 유니버스 평균 대비)
② 크기와 방향을 같이 넣은 회귀 ③ 매도 규칙으로 바꾸면 (매수 = 60일선 조건 A 고정) ④ 이격 방향만으로 사고파는 규칙."""
from t1_rule import *
pd.set_option("display.width",250,"display.max_columns",40,"display.max_rows",200)
M,O,C,V=load(); dates=M.index; cols=M.columns; ok=(O>0)&(C>0)&(V>0); nd,nc=M.shape
mk=lambda:np.full((nd,nc),np.nan); D,RUN,F5,F10,F20,SL=mk(),mk(),mk(),mk(),mk(),mk(); PRE=[]
for j,tk in enumerate(cols):
    ii=np.where(ok[tk].to_numpy())[0]; c=C[tk].to_numpy()[ii]; o=O[tk].to_numpy()[ii]
    if len(ii)<80: PRE.append(None); continue
    s=pd.Series(c); d=((s.rolling(5).mean()/s.rolling(20).mean()-1)*100).to_numpy(); dd=np.diff(d,prepend=np.nan)
    run_=np.zeros(len(c)); 
    for i in range(1,len(c)):
        g=np.sign(dd[i]) if np.isfinite(dd[i]) else 0; run_[i]=(run_[i-1]+g if g*run_[i-1]>0 else g)
    D[ii,j]=d; RUN[ii,j]=run_; so=pd.Series(o); SL[ii,j]=pd.Series(d).diff(3)
    for F,h in((F5,5),(F10,10),(F20,20)): F[ii,j]=((so.shift(-1-h)/so.shift(-1)-1)*100).to_numpy()
    PRE.append((ii,o,c,d,run_,state(raw_sign(c,"SMA20")),gate_up(c)))
U=M.to_numpy()&np.isfinite(D)&(RUN!=0); U[:dates.searchsorted(START)]=False
X={h:F-np.nanmean(np.where(U,F,np.nan),axis=1,keepdims=True) for h,F in((5,F5),(10,F10),(20,F20))}; early=np.asarray(dates<MID)
def line(k,nm):
    r=[nm,int(k.sum())]
    for h in(5,10,20):
        w=pd.DataFrame(np.where(k,X[h],np.nan)).mean(axis=1); e=w[early].mean(); l=w[~early].mean(); w=w.dropna(); r+= [w.mean(),nw_t(w.to_numpy(),h+5)]
        if h==10: r+=[e,l]
    return r
rows=[]
for nm,p in(("5일선 위",D>0),("5일선 아래",D<0)):
    for dn,g in(("확대",1),("축소",-1)):
        q=RUN*np.where(D>0,1,-1)*g   # 위: 증가=확대 / 아래: 감소=확대
        rows.append(line(U&p&(q>0),f"{nm} {dn} 전체"))
        for a,b in((1,1),(2,2),(3,4),(5,99)): rows.append(line(U&p&(q>=a)&(q<=b),f"  {dn} {a}~{b}일째"))
for lo,hi in((0,2),(2,5),(5,10),(10,99)):
    for dn,g in(("확대",1),("축소",-1)): rows.append(line(U&(D>lo)&(D<=hi)&(RUN*g>0),f"이격 {lo}~{hi}% {dn}"))
print("① 그날 유니버스 평균 대비 % (날짜별 평균)"); print(pd.DataFrame(rows,columns=["상태","n","5일","t","10일","t","10일~2020","10일2021~","20일","t"]).round(2).to_string())
# ② 날마다 횡단면 순위 회귀
def fm(h):
    out=[]
    for i in np.where(U.any(1))[0]:
        k=U[i]&np.isfinite(X[h][i])&np.isfinite(SL[i])
        if k.sum()<50: continue
        rk=lambda v:(pd.Series(v).rank(pct=True)-.5).to_numpy(); A_=np.c_[np.ones(k.sum()),rk(D[i][k]),rk(SL[i][k])]; b=np.linalg.lstsq(A_,X[h][i][k],rcond=None)[0]; out.append((dates[i],b[1],b[2]))
    q=pd.DataFrame(out,columns=["d","크기","방향(3일변화)"]).set_index("d"); return q
for h in(5,10,20):
    q=fm(h); print("②",h,"일 최저→최고 순위 효과%",{c:(round(q[c].mean(),2),"t",round(nw_t(q[c].to_numpy(),h+5),2),"전",round(q[c][q.index<MID].mean(),2),"후",round(q[c][q.index>=MID].mean(),2)) for c in q})
# ③④ 규칙
i0=dates.searchsorted(START); Mv=M.to_numpy(); L=C.notna().to_numpy()
Rm=np.zeros((nd,nc))
for j,q in enumerate(PRE):
    if q: Rm[q[0][1:],j]=q[2][1:]/q[2][:-1]-1
def sim(enter,leave):
    S=np.zeros((nd,nc));Kc=S.copy();P=S.copy();tr=[]
    for j,q in enumerate(PRE):
        if not q: continue
        ii,o,c,d,rn,st,g=q; n=len(ii); b=None; pk=0
        for i in range(1,n):
            if b is None:
                if ii[i]>=i0 and Mv[ii[i],j] and i+1<n and enter(i,d,rn,st,g): b=i+1; pk=d[i]; es=i
            else:
                pk=max(pk,d[i]); lv=i>=b and leave(i,d,rn,st,g,pk)
                if lv or i==n-1:
                    x=i+1 if lv and i+1<n else n-1; pe=o[x] if lv and i+1<n else c[x]; sold=lv and i+1<n
                    for z in range(b,x+1):
                        S[ii[z],j]=(c[z]/o[z] if z==b and not(z==x and sold) else pe/o[z] if z==b else pe/c[z-1] if z==x and sold else c[z]/c[z-1])-1
                    P[ii[b]:ii[x]+1,j]=1; Kc[ii[b],j]+=FEE; Kc[ii[x],j]+=FEE
                    tr.append((cols[j],dates[ii[es]],dates[ii[b]],dates[ii[x]],x-b,i-es,pe/o[b]-1,pe/o[b]*(1-FEE)/(1+FEE)-1,0,"")); b=None
    T=pd.DataFrame(tr,columns=["ticker","sig","buy","sell","hold","sigdays","gross","net","mfe","why"]); E=(np.vstack([np.zeros((1,nc),bool),Mv[:-1]])|(P>0)); E[:i0]=False; E&=L
    return T,agg(S,Kc,P,Rm,E,dates)
dn=lambda i,st:st[i]==-1 and st[i-1]==1
enA=lambda i,d,rn,st,g:st[i]==1 and st[i-1]==-1 and g[i]
RL=[("기준: A 매수, 20일선 하락 매도",enA,lambda i,d,rn,st,g,pk:dn(i,st)),
 ("축소 1일 매도",enA,lambda i,d,rn,st,g,pk:dn(i,st) or (d[i]>0 and rn[i]<=-1)),
 ("축소 3일 연속 매도",enA,lambda i,d,rn,st,g,pk:dn(i,st) or (d[i]>0 and rn[i]<=-3)),
 ("축소 5일 연속 매도",enA,lambda i,d,rn,st,g,pk:dn(i,st) or (d[i]>0 and rn[i]<=-5)),
 ("최대 이격의 절반(최대≥2%) 매도",enA,lambda i,d,rn,st,g,pk:dn(i,st) or (pk>=2 and d[i]<=pk/2)),
 ("데드크로스(이격<0) 매도",enA,lambda i,d,rn,st,g,pk:dn(i,st) or (d[i]<0 and d[i-1]>=0)),
 ("이격만: 확대 전환 매수·축소 전환 매도",lambda i,d,rn,st,g:rn[i]==1,lambda i,d,rn,st,g,pk:rn[i]<=-1),
 ("이격만: 확대 3일 매수·축소 3일 매도",lambda i,d,rn,st,g:rn[i]==3,lambda i,d,rn,st,g,pk:rn[i]<=-3),
 ("이격만: 골든 매수·데드 매도",lambda i,d,rn,st,g:d[i]>0 and d[i-1]<=0,lambda i,d,rn,st,g,pk:d[i]<0),
 ("이격만: 골든 매수·축소 3일 매도",lambda i,d,rn,st,g:d[i]>0 and d[i-1]<=0,lambda i,d,rn,st,g,pk:d[i]<0 or rn[i]<=-3)]
o_=[]
for nm,e,l in RL:
    T,A=sim(e,l); t=tstat(T); r=dict(규칙=nm,n=len(T),승률=t["win"],거래평균=t["mean"],이익=t["avgw"],손실=t["avgl"],보유=t["hold"],비중=A.expo.mean()*100)
    for pn,m in(("",A.index>=START),("전",A.index<MID),("후",A.index>=MID)):
        a=A[m]; same=a.expo.mean()*a.ew; r["규칙"+pn if pn else "CAGR"]=met(a.net)["cagr"]; r["같은비중"+pn]=met(same)["cagr"]
        if not pn: r.update(비용전=met(a.gross)["cagr"],MDD=met(a.net)["mdd"],비용전차=(a.gross-same).mean()*24550,비용전t=nw_t(a.gross-same),차t=nw_t(a.net-same))
    o_.append(r)
Z=pd.DataFrame(o_); Z.to_csv(OUT/"t4_rules.csv",index=False,encoding="utf-8-sig"); print("③④"); print(Z.round(2).to_string())
