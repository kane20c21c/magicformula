"""1단계 검산: ① 의심 3건 보정 민감도 ② 005930 독립 재계산 ③ 보유일 구간별 ④ 지수 차이 t ⑤ SMA 항등식."""
import sys; sys.path.insert(0,'ma20_turn')
from t1_rule import *
M,O,C,V=load(); dates=M.index
O2,C2=O.copy(),C.copy()
for tk,t in [("000500","2026-06-11"),("476830","2026-06-11"),("200230","2026-06-30")]:
    t=pd.Timestamp(t); ok=(V[tk]>0)&(C[tk]>0); p=C.loc[ok&(C.index<t),tk].iloc[-1]; f=O.at[t,tk]/p; print(tk,round(f,3)); 
    O2.loc[O2.index<t,tk]*=f; C2.loc[C2.index<t,tk]*=f
for kind,cf in VARS:
    T,S,Kc,P,R,E=run(kind,M,O2,C2,V,cf); D=agg(S,Kc,P,R,E,dates); same=D.expo.mean()*D.ew
    print(kind,cf,'규칙',{k:round(float(v),2) for k,v in met(D.net).items()},'동일비중',round(met(same)['cagr'],2),'보유',round(met(D.ew)['cagr'],2),'차',round((D.net-same).mean()*24550,2),round(nw_t(D.net-same),2),'거래당',round(T.net.mean()*100,3))
    if (kind,cf)==("SMA20",1):
        b=pd.cut(T.sigdays,[0,1,2,5,10,20,40,999]); g=T.groupby(b,observed=True).net.agg(['size','mean','sum',lambda x:(x>0).mean()]); g['pct']=g['size']/len(T)*100; g['mean']*=100; print(g.round(2)); T0=T
        T['y']=T.buy.dt.year; print((T.groupby('y').net.agg(['size','mean',lambda x:(x>0).mean()])*[1,100,100]).round(2))
# 독립 재계산
tk='005930'; ok=(V[tk]>0); c=C.loc[ok,tk]; o=O.loc[ok,tk]; ma=c.rolling(20).mean(); dif=ma.diff().round(6); s=np.sign(dif).replace(0,np.nan).ffill()
up=(s==1)&(s.shift()==-1); dn=(s==-1)&(s.shift()==1); print('항등식 불일치', int((np.sign(dif)[20:]!=np.sign((c-c.shift(20)).round(6))[20:]).sum()))
n=0; ret=[]; e=None
for i in range(len(c)-1):
    if e is None and up.iloc[i] and c.index[i]>=START and M.at[c.index[i],tk]: e=o.iloc[i+1]
    elif e is not None and dn.iloc[i]: ret.append(o.iloc[i+1]/e-1); e=None
t=T0[(T0.ticker==tk)&(T0.why=="전환")]; print(tk,len(ret),len(t),np.allclose(ret,t.gross)); print(T0[T0.ticker==tk].tail(4).to_string())
k2=K.load("kospi200_daily"); k2.index=pd.to_datetime(k2.index); kk=k2.reindex(dates)
for kind,cf in VARS:
    T,S,Kc,P,R,E=run(kind,pd.DataFrame(True,index=dates,columns=["K"]),kk[["Open"]].astype(float).set_axis(["K"],axis=1),kk[["Close"]].astype(float).set_axis(["K"],axis=1),kk[["Close"]].astype(float).set_axis(["K"],axis=1)*0+1,cf); D=agg(S,Kc,P,R,E,dates); x=D.net-D.same; print('K200',kind,cf,round(x.mean()*24550,2),round(nw_t(x),2),'전반',round(met(D.net[D.index<MID])['cagr'],1),round(met(D.same[D.index<MID])['cagr'],1),'후반',round(met(D.net[D.index>=MID])['cagr'],1),round(met(D.same[D.index>=MID])['cagr'],1))
