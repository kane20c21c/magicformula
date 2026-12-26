# -*- coding: utf-8 -*-
"""ma20_turn/t2_gate60.py — '60일선이 오를 때만 20일선 매수' (케인 2026-12-24). 유니버스 11년 + 최근 구간 + 5종목.
A = 20일선 상승 전환일에 60일선도 상승 중일 때만 · B = 둘 다 상승이 된 첫날 (늦게라도 산다). 매도는 모두 20일선 하락 전환."""
from t1_rule import *
from t1_two_stocks import one, PANEL, S0
pd.set_option("display.width", 250, "display.max_columns", 40)
M,O,C,V=load(); dates=M.index
for gate in (None,"A","B"):
    T,S,Kc,P,R,E=run("SMA20",M,O,C,V,gate=gate); D=agg(S,Kc,P,R,E,dates); D.to_csv(OUT/f"t2_daily_{gate}.csv"); t=tstat(T)
    print("\n##",gate,{k:round(float(t[k]),2) for k in ("n","win","mean","hold","whip","avgw","avgl")})
    for pn,m in [("전체",D.index>=START),("~2020",D.index<MID),("2021~",D.index>=MID),("2025~",D.index>=S0)]:
        d=D[m]; same=d.expo.mean()*d.ew; a=[met(x) for x in (d.net,d.gross,same,d.ew)]; dn=(d.net-same); dg=(d.gross-same)
        print(pn,"비중",round(d.expo.mean()*100,1),"CAGR 규칙/비용전/같은비중/보유",[round(float(x["cagr"]),2) for x in a],"MDD",[round(float(x["mdd"]),1) for x in a],"차/년",round(dn.mean()*24550,2),"t",round(nw_t(dn),2),"비용전 차",round(dg.mean()*24550,2),"t",round(nw_t(dg),2))
    y=lambda x:((1+x).groupby(x.index.year).prod()-1)*100
    print("이긴 해",[int(k) for k,v in (y(D.net)>y(D.expo.mean()*D.ew)).items() if v])
# 5종목 = 대분류별 시총 1위, 큰 순
import runpy  # 패키지 __init__ 의존(dotenv 등) 없이 명단 파일만 읽는다
SD=PANEL.parents[2]/"stolab_data"; TICKER_LIST=runpy.run_path(str(SD/"core_tickers.py"))["TICKER_LIST"]; EXTEND_LIST=runpy.run_path(str(SD/"extend_tickers.py"))["EXTEND_LIST"]
sec={t:s.split(".")[0] for t,_,s in list(TICKER_LIST)+list(EXTEND_LIST)}
p=pd.read_parquet(PANEL,columns=["Date","Ticker","Name","Open","High","Low","Close","Volume","MarketCap"]); p["Date"]=pd.to_datetime(p.Date); L=p[p.Date==p.Date.max()].copy(); L["sec"]=L.Ticker.map(sec)
L=L[(L.sec!="ETF")&~L.Ticker.str.endswith("5")].sort_values("MarketCap",ascending=False).drop_duplicates("sec").head(9); print(p.Date.max()); print(L[["Ticker","Name","sec","MarketCap"]].to_string())
for tk in L.Ticker:
    q=p[p.Ticker==tk]; r=[]
    for gate in (None,"A","B"):
        g,T,_=one(q,gate); h=g[g.Date>=S0]; r+= [len(T),int((T.ret>0).sum()),round(((1+T.ret).prod()-1)*100,1),round(sum(T.ie-T.ib+(T.상태=="보유 중"))/len(h)*100)]
    j=(q.sort_values("Date").Close.pct_change().abs()).loc[q.Date>=S0].max()
    print(tk,L.set_index("Ticker").Name[tk],r,"보유",round((h.Close.iloc[-1]/h.Open.iloc[0]-1)*100,1),"최대일변동",round(j*100,1),"정지일",int((q[q.Date>=S0].Volume==0).sum()),len(h))
