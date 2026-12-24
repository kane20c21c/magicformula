# -*- coding: utf-8 -*-
"""
white2_s3b_f0_overlap.py — 장중 피처 후보가 기존 피처 F0(148) 전체와 얼마나 겹치는지 (검증 전용 · 학습 없음)

white2_s3_feature_facts.py 의 관문 1 은 기존 지표 9개와만 견줬다. 여기서는 F0 148개 전부와 그날 순위 상관을 내고(3일에 하루 표본),
기존 9개 + F0 에서 가장 닮은 5개를 통제한 뒤 후보의 몫(날마다 순위 회귀 계수의 t)을 다시 잰다.
필요: build/white2/feat_2026-12-18.parquet (white2_walkforward.py 가 만든 피처 캐시) · build/white2/s3_candidates.csv
사용 (에어, mop_model/ 에서): python3 experiments/white2_s3b_f0_overlap.py  →  build/white2/s3_f0check.csv
"""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0,'src'); sys.path.insert(0,'experiments')
import white2_s3_feature_facts as s3, white2_walkforward as wf
d=s3.load()
f=pd.read_parquet('build/white2/feat_2026-12-18.parquet'); f['Ticker']=f.Ticker.astype(str).str.zfill(6)
F0=wf.f0_cols(f)
m=d.merge(f[['Date','Ticker']+F0],on=['Date','Ticker'],how='inner',suffixes=('','_f0'))
print('겹치는 행',len(m),'/',len(d),'· 날',m.Date.nunique(), m.Date.min().date(), m.Date.max().date())
cands=list(s3.CANDS)
days=sorted(m.Date.unique())[::3]            # 3일에 하루씩 (속도)
acc=None;n=0
for dt in days:
    g=m[m.Date==dt]
    R=g[cands+F0+['z']].rank(pct=True)
    c=np.nan_to_num(np.corrcoef(np.nan_to_num(R[cands].to_numpy()-0.5).T, np.nan_to_num(R[F0].to_numpy()-0.5).T)[:len(cands),len(cands):])
    acc=c if acc is None else acc+c; n+=1
C=pd.DataFrame(acc/n,index=cands,columns=F0)
T=pd.read_csv('build/white2/s3_candidates.csv').set_index('후보')
rows=[]
for c in cands:
    s=C.loc[c].abs().sort_values(ascending=False)
    top=list(s.index[:5])
    co=[]
    for dt in days:
        g=m[m.Date==dt]
        X=g[['c_id1','c_id20','c_idup20','c_gd20','c_gshare20','c_yz20','c_ret1','c_ret5','c_ret20']+top+[c]].rank(pct=True).to_numpy()-0.5
        y=g.z.rank(pct=True).to_numpy()-0.5
        k=~np.isnan(y)&~np.isnan(X[:,-1])
        if k.sum()<50: continue
        co.append(np.linalg.lstsq(np.c_[np.ones(k.sum()),np.nan_to_num(X[k])],y[k],rcond=None)[0][-1])
    co=pd.Series(co)
    rows.append({'후보':c,'판정':T.loc[c,'판정'][:8],'IC':T.loc[c,'IC(I/σ)'],'F0 최대상관 피처':s.index[0],'상관':C.loc[c,s.index[0]],'2위':s.index[1],'상관2':C.loc[c,s.index[1]],
                 '통제 뒤 t(기존9)':T.loc[c,'통제 뒤 t'],'통제 뒤 t(기존9+F0 닮은5)':co.mean()/co.std(ddof=1)*np.sqrt(len(co))})
out=pd.DataFrame(rows); out.to_csv('build/white2/s3_f0check.csv',index=False)
pd.set_option('display.width',250); print(out.round(3).to_string(index=False))
