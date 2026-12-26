"""5종목 — 매수 A 고정, 매도를 이격 축소로 바꾸면 (LLV 패널, 2025-01-02~)."""
from t1_rule import *; from t1_two_stocks import PANEL, S0
p=pd.read_parquet(PANEL,columns=["Date","Ticker","Name","Open","Close","Volume"]); p["Date"]=pd.to_datetime(p.Date); R={}
for tk in ["005930","402340","373220","009150","207940"]:
    g=p[(p.Ticker==tk)&(p.Volume>0)&(p.Open>0)].sort_values("Date").reset_index(drop=True); c,o=g.Close.to_numpy(float),g.Open.to_numpy(float); s=g.Close.astype(float)
    d=((s.rolling(5).mean()/s.rolling(20).mean()-1)*100).to_numpy(); st=state(raw_sign(c,"SMA20")); g6=gate_up(c); n=len(g); rn=np.zeros(n)
    for i in range(21,n): z=np.sign(d[i]-d[i-1]); rn[i]=rn[i-1]+z if z*rn[i-1]>0 else z
    for nm,f in {"20일선 하락":lambda i,pk:False,"축소 3일":lambda i,pk:d[i]>0 and rn[i]<=-3,"최대의 절반":lambda i,pk:pk>=2 and d[i]<=pk/2}.items():
        b=None;t=[]
        for i in range(1,n):
            if b is None:
                if st[i]==1 and st[i-1]==-1 and g6[i] and i+1<n and g.Date[i+1]>=S0: b=i+1;pk=d[i]
            else:
                pk=max(pk,d[i]); lv=i>=b and ((st[i]==-1 and st[i-1]==1) or f(i,pk))
                if lv and i+1<n: t.append((g.Date[b].date(),g.Date[i+1].date(),o[i+1]/o[b]*(1-FEE)/(1+FEE)-1)); b=None
        if b: t.append((g.Date[b].date(),"보유",c[-1]/o[b]/(1+FEE)-1))
        r=np.array([x[2] for x in t]); R.setdefault(g.Name.iloc[-1],{})[nm]=f"{((1+r).prod()-1)*100:+.1f} ({len(r)}/{(r>0).sum()})"
        if tk=="005930": print(nm,[(str(a),str(b_),round(x*100,1)) for a,b_,x in t if a>=pd.Timestamp("2025-06-01").date()])
print(pd.DataFrame(R).T)
