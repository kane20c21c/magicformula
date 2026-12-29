"""t7 후속 — 이격·이평선 변수를 모두 합친 드라이브 연장 예측력 (2016~20 학습 → 2021~ 확인)."""
from pathlib import Path; import numpy as np, pandas as pd
A=pd.read_parquet(Path(__file__).parent/"out"/"t7_events.parquet"); P1=pd.Timestamp("2021-01-01"); V=["D","dD","c20","c60","d2060","Dv"]
A=A.replace([np.inf,-np.inf],np.nan).dropna(subset=V+["rel","s20","s60"])
def auc(p,y): r=p.rank(); a,b=y.sum(),(~y).sum(); return (r[y].sum()-a*(a+1)/2)/(a*b)
for dr in(1,-1):
    d=A[A.dr==dr].reset_index(drop=True); X=d[V].astype(float).clip(d[V].quantile(.01),d[V].quantile(.99),axis=1); X=X.assign(a=np.sign(d.s20),b=np.sign(d.s60),k=d.k.astype(float),D2=X.D.abs(),c602=X.c60.abs()).astype(float); tr=(d.date<P1).to_numpy(); Z=np.c_[np.ones(len(X)),((X-X[tr].mean())/X[tr].std()).to_numpy()]
    for nm in("go","rel"):
        w=np.linalg.solve(Z[tr].T@Z[tr]+1e-3*np.eye(Z.shape[1]),Z[tr].T@d[nm].to_numpy()[tr]); p=pd.Series(Z@w)[~tr]; e=d[~tr]; y=e.go==100; hi,lo=p>=p.quantile(.9),p<=p.quantile(.1)
        print("상승" if dr==1 else "하락",nm,"AUC",round(auc(p,y),3),"상위10% 연장",round(e.go[hi].mean(),1),"하위10%",round(e.go[lo].mean(),1),"전체",round(e.go.mean(),1),"| 같은날대비",round(e.rel[hi].mean(),2),round(e.rel[lo].mean(),2),"다음날수익 상/하",round(e.nx[hi].mean(),2),round(e.nx[lo].mean(),2))
    # 날의 영향: 그날 드라이브 평균이 설명하는 정도
    m=d.groupby("date").go.agg(["mean","size"]); m=m[m["size"]>=20]; print(" 날별 연장률 분포(20건 이상인 날) 10/50/90%",m["mean"].quantile([.1,.5,.9]).round(1).tolist(),"이격 구간별 폭과 비교")
d=A[(A.dr==-1)&(A.c60>20)]; c=d.groupby("date").size().sort_values(ascending=False); print("하락·60일선+20%↑",len(d),"날",len(c),"상위10일",round(c.head(10).sum()/len(d)*100,1),"연도별 같은날대비",d.groupby(d.date.dt.year).rel.mean().round(1).to_dict())
d=A[(A.dr==1)&(A.D<=-10)]; print("상승·이격≤-10 연도별",d.groupby(d.date.dt.year).go.agg(["size","mean"]).round(1).T.to_string())
