# -*- coding: utf-8 -*-
"""ma20_turn/t3_gap520.py — 5일선/20일선 이격도의 정보 확인 (케인 2026-12-24).
이격 D = MA5/MA20 − 1 (%). ① 매수 신호일 D 구간별 거래 성적 ② 이격 확대/축소 ③ 보유 중 D 구간별 이후 5·10일 수익(유니버스 평균 대비)."""
from t1_rule import *
pd.set_option("display.width",250,"display.max_columns",40,"display.max_rows",200)
M,O,C,V=load(); dates=M.index
ok=(O>0)&(C>0)&(V>0); D5=pd.DataFrame(np.nan,index=dates,columns=M.columns); DD=D5.copy(); VZ=D5.copy(); F5=D5.copy(); F10=D5.copy()
for tk in M.columns:
    c=C.loc[ok[tk],tk]; o=O.loc[ok[tk],tk]; d=(c.rolling(5).mean()/c.rolling(20).mean()-1)*100
    D5[tk]=d.reindex(dates); DD[tk]=d.diff(3).reindex(dates); VZ[tk]=(d/(c.pct_change().rolling(20).std()*100)).reindex(dates)
    F5[tk]=((o.shift(-6)/o.shift(-1)-1)*100).reindex(dates); F10[tk]=((o.shift(-11)/o.shift(-1)-1)*100).reindex(dates)
m5=F5.where(M).mean(axis=1); m10=F10.where(M).mean(axis=1)
BN=[-99,-4,-2,0,2,4,99]
for gate in (None,"A"):
    T,S,Kc,P,R,E=run("SMA20",M,O,C,V,gate=gate); A=agg(S,Kc,P,R,E,dates); lew=np.log1p(A.ew).cumsum().reindex(dates).ffill().fillna(0)
    ix=list(zip(T.sig,T.ticker)); g=lambda X: np.array([X.at[a,b] for a,b in ix])
    T["D"]=g(D5); T["dD"]=g(DD); T["Z"]=g(VZ); ps=dates.searchsorted(T.buy)-1; pe=np.maximum(dates.searchsorted(T.sell)-1,ps)
    T["x"]=T.net*100-(np.exp(lew.to_numpy()[pe]-lew.to_numpy()[ps])-1)*100; T["half"]=np.where(T.buy<MID,"~2020","2021~"); T["whip"]=T.sigdays<=5
    def tab(by):
        f=lambda q:pd.Series(dict(n=len(q),평균=q.net.mean()*100,시장대비=q.x.mean(),승률=(q.net>0).mean()*100,헛신호=q.whip.mean()*100,보유=q.hold.mean(),**{f"평균{h}":q[q.half==h].net.mean()*100 for h in ("~2020","2021~")},**{f"시장대비{h}":q[q.half==h].x.mean() for h in ("~2020","2021~")}))
        return T.groupby(by,observed=True).apply(f,include_groups=False).round(2)
    print("\n#### 매수",gate,"D 분포",T.D.describe().round(2).to_dict()); print(tab(pd.cut(T.D,BN)))
    print("변동성으로 나눈 이격 5분위"); print(tab(pd.qcut(T.Z,5)))
    print("이격 3일 변화"); print(tab(pd.cut(T.dD,[-99,0,1,2,4,99])))
    # 보유 중
    H=pd.DataFrame(P>0,index=dates,columns=M.columns)&M; H=H&(H.index.to_numpy()[:,None]>=np.datetime64(START))
    BH=[-99,-2,0,2,4,7,10,15,99]; r=[]
    dv,h5,h10=D5.to_numpy(),F5.sub(m5,axis=0).to_numpy(),F10.sub(m10,axis=0).to_numpy(); a5=F5.to_numpy(); hv=H.to_numpy(); yr=(dates<MID)
    for lo,hi in zip(BH[:-1],BH[1:]):
        k=hv&(dv>lo)&(dv<=hi); q=lambda X,mask=None:np.nanmean(np.where(k if mask is None else k&mask[:,None],X,np.nan))
        # 날짜별 평균 뒤 NW t
        w=pd.DataFrame(np.where(k,h10,np.nan),index=dates).mean(axis=1).dropna()
        r.append((f"{lo}~{hi}",k.sum(),q(a5),q(h5),q(h10),nw_t(w.to_numpy()),w.mean(),q(h10,yr),q(h10,~yr)))
    print("보유 중 이격별 이후 (다음날 시가→)"); print(pd.DataFrame(r,columns=["D","n","5일","5일초과","10일초과","t(날짜평균)","날짜평균10","10초과~2020","10초과2021~"]).round(2).to_string())
    if gate=="A": T.to_csv(OUT/"t3_trades_A.csv",index=False,encoding="utf-8-sig")
