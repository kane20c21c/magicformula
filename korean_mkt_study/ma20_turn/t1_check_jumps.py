"""가격제한폭 밖 일수익 점검 (ma20_turn 1단계 데이터 확인)."""
import sys; sys.path.insert(0,'ma20_turn')
import numpy as np, pandas as pd
from t1_rule import *
M,O,C,V=load(); d=M.index; meta=K.load("meta"); print(meta.columns.tolist())
meta=meta.reset_index(); nm=meta.drop_duplicates('ticker',keep='last').set_index('ticker')
rows=[]
for tk in M.columns:
    o,c,v=O[tk],C[tk],V[tk]; ok=(o>0)&(c>0)&(v>0); cc=c[ok]; oo=o[ok]; r=cc/cc.shift(1)-1
    for t in r.index[(np.abs(np.log(cc/cc.shift(1)))>np.log(1.305))&(r.index>=START)]:
        i=cc.index.get_loc(t); gap=d.get_loc(t)-d.get_loc(cc.index[i-1])
        rows.append((tk,nm.name_.get(tk) if 'name_' in nm else nm.get('name',pd.Series()).get(tk),t.date(),gap-1,cc.iloc[i-1],oo.iloc[i],cc.iloc[i],r[t]*100,bool(M.at[t,tk]),v[t]))
X=pd.DataFrame(rows,columns=['tk','name','date','정지일수','전종가','시가','종가','수익','멤버','거래량'])
pd.set_option('display.width',220,'display.max_rows',200); print(X.멤버.value_counts(),len(X)); print((X.정지일수>0).value_counts()); print(X.sort_values('date').to_string())
