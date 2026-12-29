"""t8 후속 — 오늘 상승 종목 비율 5분위 → 다음 날 유니버스(431 이력) 동일가중 수익을 밤/낮으로 나눠, 상승 드라이브 종목 수익도."""
from t1_rule import *
from pathlib import Path
P2=pd.Timestamp("2026-06-01"); M,O,C,V=load(); ok=(O>0)&(C>0)&(V>0); O,C=O.where(ok),C.where(ok); lim=lambda X:X.clip(-31,31)
gap=lim((O.shift(-1)/C-1)*100).where(M).mean(axis=1); day=lim((C.shift(-1)/O.shift(-1)-1)*100).where(M).mean(axis=1); five=lim((O.shift(-6)/O.shift(-1)-1)*100).where(M).mean(axis=1)
G=pd.read_parquet(KMS.parent/"output"/"market_layer"/"archive"/"regime_history_v1.0_all.parquet"); b=(G.breadth_ratio*100).reindex(M.index)
r=C.pct_change(fill_method=None); up3=((r>0)&(r.shift(1)>0)&(r.shift(2)>0)&M); ug=lim((O.shift(-1)/C-1)*100).where(up3).mean(axis=1); ud=lim((C.shift(-1)/O.shift(-1)-1)*100).where(up3).mean(axis=1); u10=lim((O.shift(-11)/O.shift(-1)-1)*100).where(up3).mean(axis=1)
W=pd.DataFrame(dict(b=b,nb=b.shift(-1),밤=gap,낮=day,닷새=five,드라이브밤=ug,드라이브낮=ud)); W=W[(W.index>=START)&W.nb.notna()&W.b.notna()]
W["q"]=pd.qcut(W.b,5,labels=["1 최저","2","3","4","5 최고"]); print(W.groupby("q",observed=True).mean().round(3).to_string())
for nm,k in (("~20",W.index<MID),("21~26.5",(W.index>=MID)&(W.index<P2)),("26.6~",W.index>=P2)): print(nm,W[k].groupby("q",observed=True)[["nb","밤","낮","드라이브밤","드라이브낮"]].mean().round(2).loc[["1 최저","5 최고"]].to_string())
for y in ["nb","밤","낮","닷새","드라이브밤","드라이브낮"]:
    d=W[["b",y]].dropna(); xb=(d.b-d.b.mean())/d.b.std(); a,t=[], None; X=np.c_[np.ones(len(d)),xb]; co=np.linalg.lstsq(X,d[y].to_numpy(),rcond=None)[0]; u=d[y].to_numpy()-X@co; Z=X*u[:,None]; S=Z.T@Z
    for l in range(1,6): g=Z[l:].T@Z[:-l]; S+=(1-l/6)*(g+g.T)
    I=np.linalg.inv(X.T@X); print(y,"기울기(1σ)",round(co[1],3),"t",round(co[1]/(I@S@I)[1,1]**.5,2))
h=W[(W.b>=65)]; print("오늘 65%↑ 날",len(h),"다음날",round(h.nb.mean(),1),"절반 넘는 날 비율",round((h.nb>50).mean()*100,1),"| 전체",round((W.nb>50).mean()*100,1)); l=W[W.b<=30]; print("30%↓",len(l),round(l.nb.mean(),1),round((l.nb>50).mean()*100,1))
