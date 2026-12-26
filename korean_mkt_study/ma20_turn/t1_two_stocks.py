# -*- coding: utf-8 -*-
"""ma20_turn/t1_two_stocks.py — 20일선 규칙을 종목 하나에 적용한 거래표 (LLV 패널 읽기 전용, 2025-01-02~)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE))
from t1_rule import raw_sign, state, FEE, gate_up, entry
PANEL=HERE.parents[2]/"LongLiveVault"/"data"/"ohlcv"/"panel.parquet"; S0=pd.Timestamp("2025-01-02")

def one(g, gate=None):
    g=g[(g.Volume>0)&(g.Open>0)&(g.Close>0)].sort_values("Date").reset_index(drop=True)
    g["MA20"]=g.Close.rolling(20).mean(); st=state(raw_sign(g.Close.to_numpy(float),"SMA20")); g60=gate_up(g.Close.to_numpy(float)); tr=[]; e=None; n=len(g)
    for i in range(1,n):
        if e is None and entry(st,g60,i,gate) and i+1<n and g.Date[i+1]>=S0: e=i
        elif e is not None and st[i]==-1 and st[i-1]==1 and i+1<n:
            tr.append((e,e+1,i,i+1,g.Open[e+1],g.Open[i+1],"매도")); e=None
    if e is not None: tr.append((e,e+1,None,n-1,g.Open[e+1],g.Close[n-1],"보유 중"))
    T=pd.DataFrame(tr,columns=["is","ib","ix","ie","pb","ps","상태"])
    T["ret"]=np.where(T.상태=="매도",T.ps/T.pb*(1-FEE)/(1+FEE),T.ps/T.pb/(1+FEE))-1
    return g,T,st

if __name__=="__main__":
    p=pd.read_parquet(PANEL,columns=["Date","Ticker","Name","Open","High","Low","Close","Volume","MarketCap"]); p["Date"]=pd.to_datetime(p.Date); print(p.Date.max(), p[p.Date==p.Date.max()].Ticker.nunique())
    last=p[p.Date==p.Date.max()].sort_values("MarketCap",ascending=False).head(40); R=[]
    for tk,nm in zip(last.Ticker,last.Name):
        g,T,_=one(p[p.Ticker==tk]); h=g[g.Date>=S0]
        if h.Date.iloc[0]>S0 or tk in("102110",): continue
        R.append((tk,nm,len(T),(T.ret>0).mean()*100,((1+T.ret).prod()-1)*100,(h.Close.iloc[-1]/h.Open.iloc[0]-1)*100))
    R=pd.DataFrame(R,columns=["tk","name","n","win","rule","hold"]); R["diff"]=R.rule-R.hold; print(R.round(1).to_string()); print((R.rule>R.hold).sum(),len(R))
