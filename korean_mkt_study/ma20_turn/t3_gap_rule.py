# -*- coding: utf-8 -*-
"""ma20_turn/t3_gap_rule.py — 60일선 조건(A) + 매수일 5/20 이격 하한. day = 전환일에 조건을 채울 때만 · wait = 조건이 다 갖춰진 첫날까지 기다림."""
import t1_rule as R1, t1_two_stocks as R2
from t1_rule import *
G0=R1.gate_up
def g_with(th):
    def f(c,n=60):
        s=pd.Series(c); d=((s.rolling(5).mean()/s.rolling(20).mean()-1)*100).to_numpy(); return G0(c)&(d>th)
    return f
M,O,C,V=load(); dates=M.index
p=pd.read_parquet(R2.PANEL,columns=["Date","Ticker","Name","Open","Close","Volume"]); p["Date"]=pd.to_datetime(p.Date)
VAR=[("A (60일선만)",None,"A"),("A+이격>0 day",0,"A"),("A+이격>2 day",2,"A"),("A+이격<0 day","neg","A"),("A+이격>0 wait",0,"B"),("A+이격>2 wait",2,"B")]
five={}
for nm,th,gate in VAR:
    if th is None: f=G0
    elif th=="neg":
        def f(c,n=60):
            s=pd.Series(c); return G0(c)&((s.rolling(5).mean()<=s.rolling(20).mean()).to_numpy())
    else: f=g_with(th)
    R1.gate_up=f; R2.gate_up=f
    T,S,Kc,P,Rr,E=R1.run("SMA20",M,O,C,V,gate=gate); D=agg(S,Kc,P,Rr,E,dates); t=tstat(T); print("\n##",nm,{k:round(float(t[k]),2) for k in ("n","win","mean","hold","whip")})
    for pn,m in [("전체",D.index>=START),("~2020",D.index<MID),("2021~",D.index>=MID)]:
        d=D[m]; same=d.expo.mean()*d.ew; dn=d.net-same; dg=d.gross-same
        print(pn,"비중",round(d.expo.mean()*100,1),"CAGR 규칙",round(met(d.net)["cagr"],2),"비용전",round(met(d.gross)["cagr"],2),"같은비중",round(met(same)["cagr"],2),"MDD",round(met(d.net)["mdd"],1),"차",round(dn.mean()*24550,2),"t",round(nw_t(dn),2),"비용전차",round(dg.mean()*24550,2),"t",round(nw_t(dg),2))
    for tk in ["005930","402340","373220","009150","207940"]:
        g,T,_=R2.one(p[p.Ticker==tk],gate); five.setdefault(g.Name.iloc[-1],{})[nm]=f"{((1+T.ret).prod()-1)*100:+.1f} ({len(T)}/{int((T.ret>0).sum())})"
print(pd.DataFrame(five).T.to_string())
