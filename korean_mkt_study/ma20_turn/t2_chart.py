# -*- coding: utf-8 -*-
"""ma20_turn/t2_chart.py — 60일선 상승 중일 때만 20일선 매수(A). 건너뛴 신호도 표시. 사용: python3 ma20_turn/t2_chart.py 005930 402340 373220 009150 207940"""
import sys, json
import pandas as pd, numpy as np
from t1_two_stocks import one, PANEL, S0, HERE
UP,DN="#ef5350","#1976D2"
p=pd.read_parquet(PANEL,columns=["Date","Ticker","Name","Open","High","Low","Close","Volume","MarketCap"]); p["Date"]=pd.to_datetime(p.Date)
won=lambda x:f"{x:,.0f}원"; col=lambda v:UP if v>0 else DN if v<0 else "#333"; pc=lambda v:f'<b style="color:{col(v)}">{v*100:+.1f}%</b>'
sec=[]; js=[]
for k,tk in enumerate(sys.argv[1:]):
    g,B,_=one(p[p.Ticker==tk]); g,T,_=one(p[p.Ticker==tk],"A"); K=B[~B["is"].isin(T["is"])]; assert len(K)+len(T)==len(B); base=(1+B.ret).prod()-1; sk=(1+K.ret).prod()-1; nm=g.Name.iloc[-1]; g["MA5"]=g.Close.rolling(5).mean(); g["MA60"]=g.Close.rolling(60).mean(); h=g[g.Date>=S0]; ds=g.Date.dt.strftime("%Y-%m-%d")
    rule=(1+T.ret).prod()-1; hold=h.Close.iloc[-1]/h.Open.iloc[0]-1; closed=T[T.상태=="매도"]
    print(nm,tk,h.Date.iloc[0].date(),h.Date.iloc[-1].date(),"거래",len(T),"승",(T.ret>0).sum(),"규칙",round(rule*100,1),"보유",round(hold*100,1),"헛신호≤5",int(((closed.ix-closed["is"])<=5).sum()),"보유비중",round(sum(T.ie-T.ib+(T.상태=="보유 중"))/len(h)*100))
    print(T.assign(b=ds[T.ib].values,s=ds[T.ie].values,ret=(T.ret*100).round(1))[["b","pb","s","ps","ret","상태"]].to_string())
    print("건너뜀",len(K),"그중 손실",int((K.ret<=0).sum()),"이어붙임",round(sk*100,1),"20일선만",round(base*100,1),"건너뛴 최대이익",round(K.ret.max()*100,1))
    print("상태 지금",_[-1],"종가",g.Close.iloc[-1],"MA",round(g.MA20.iloc[-1]))
    x=ds[h.index].tolist()
    shp=[dict(type="rect",xref="x",yref="paper",x0=ds[r.ib],x1=ds[r.ie],y0=0,y1=1,line=dict(width=0),fillcolor=UP if r.ret>0 else DN,opacity=.10,layer="below") for r in T.itertuples()]
    sold=T[T.상태=="매도"]
    tr=[dict(x=x,y=h.Close.tolist(),name="종가",mode="lines",line=dict(color="#37474f",width=1.6),hovertemplate="종가 %{y:,.0f}원<extra></extra>"),
        dict(x=x,y=h.MA20.round(0).tolist(),name="20일선",mode="lines",line=dict(color="#f9a825",width=2.2),hovertemplate="20일선 %{y:,.0f}원<extra></extra>"),
        dict(x=x,y=h.MA5.round(0).tolist(),name="5일선",mode="lines",line=dict(color="#00a896",width=1.2),hovertemplate="5일선 %{y:,.0f}원<extra></extra>"),
        dict(x=x,y=h.MA60.round(0).tolist(),name="60일선",mode="lines",line=dict(color="#8e24aa",width=1.2),hovertemplate="60일선 %{y:,.0f}원<extra></extra>"),
        dict(x=ds[T.ib].tolist(),y=T.pb.tolist(),name="매수 (시가)",mode="markers",marker=dict(symbol="triangle-up",size=12,color=UP,line=dict(color="#fff",width=1)),hovertemplate="매수 %{y:,.0f}원<extra></extra>"),
        dict(x=ds[sold.ie].tolist(),y=sold.ps.tolist(),name="매도 (시가)",mode="markers",marker=dict(symbol="triangle-down",size=12,color=DN,line=dict(color="#fff",width=1)),text=[f"{v*100:+.1f}%" for v in sold.ret],hovertemplate="매도 %{y:,.0f}원 (%{text})<extra></extra>"),
        dict(x=ds[K.ib].tolist(),y=K.pb.tolist(),name="건너뛴 매수 신호",mode="markers",marker=dict(symbol="triangle-up-open",size=10,color="#757575",line=dict(width=1.5)),text=[f"{v*100:+.1f}%" for v in K.ret],hovertemplate="건너뜀 %{y:,.0f}원 (샀다면 %{text})<extra></extra>")]
    lo,hi=h.Close.min(),h.Close.max(); lg=bool(hi/lo>3); tv=[v for v in [m*10**e for e in range(3,7) for m in (1,1.5,2,3,5,7)] if lo*.95<v<hi*1.05] if lg else None
    ya=dict(type="log",tickvals=tv,ticktext=[won(v) for v in tv]) if lg else {}
    js.append(dict(id=f"c{k}",data=tr,shapes=shp,y=ya,x=[x[0],(h.Date.iloc[-1]+pd.Timedelta(days=8)).strftime("%Y-%m-%d")]))
    A=B.assign(ok=B["is"].isin(T["is"]))
    rows="".join(f"<tr{'' if r.ok else ' class=sk'}><td>{i+1}</td><td>{'매수' if r.ok else '건너뜀'}</td><td>{ds[r.ib]}</td><td>{won(r.pb)}</td><td>{ds[r.ie] if r.상태=='매도' else '보유 중'}</td><td>{won(r.ps)}</td><td>{r.ie-r.ib}일</td><td>{pc(r.ret)}</td></tr>" for i,r in enumerate(A.itertuples()))
    sec.append(f"""<section><h2>{nm} <small>{tk}</small></h2>
<p class="kpi"><span>60일선 조건 추가 {pc(rule)}</span><span>20일선만 {pc(base)}</span><span>계속 보유 {pc(hold)}</span><span>매수 {len(T)}번 중 이익 {(T.ret>0).sum()}번 · 건너뜀 {len(K)}번</span></p>
{"<p class=note>세로축은 비율 눈금이에요 (같은 높이 = 같은 등락률).</p>" if lg else ""}<div id="c{k}" class="ch"></div>
<details><summary>신호 내역 {len(B)}건 보기</summary><div class="tw"><table><thead><tr><th>번호</th><th>조건 판정</th><th>매수일</th><th>매수가</th><th>매도일</th><th>매도가</th><th>보유</th><th>수익률</th></tr></thead><tbody>{rows}</tbody></table></div></details></section>""")
end=p.Date.max().strftime("%Y-%m-%d")
html=f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>60일선 조건 — 다섯 종목</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-basic-dist-min@2.35.2/plotly-basic.min.js"></script><style>
:root{{color-scheme:light}}body{{margin:0;background:#fff;color:#222;font:15px/1.6 -apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif}}main{{max-width:1100px;margin:auto;padding:24px 16px}}
h1{{font-size:22px;margin:0 0 4px}}h2{{font-size:19px;margin:32px 0 4px}}small{{color:#777;font-weight:400}}.note{{color:#555;margin:0}}.kpi{{display:flex;flex-wrap:wrap;gap:4px 24px;margin:0 0 8px}}.ch{{height:500px}}
.tw{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}th,td{{text-align:right;padding:5px 10px;border-bottom:1px solid #e6e6e6;white-space:nowrap}}.sk td{{color:#999}}summary{{cursor:pointer;padding:6px 0}}
.sw{{display:inline-block;width:12px;height:12px;vertical-align:-1px;margin-right:4px}}</style></head><body><main>
<h1>60일선이 오를 때만 20일선으로 사면</h1><p class="note">2025-01-02 ~ {end}. 20일선이 오름으로 바뀐 날 60일선도 오르는 중이면 다음 거래일 시가에 사고, 20일선이 내림으로 바뀐 다음 거래일 시가에 팔아요. 왕복 비용 0.23%를 뺐어요. 빈 회색 삼각형은 60일선이 내리는 중이라 건너뛴 신호예요. 5일선은 참고용이에요.</p>
<p class="note"><span class="sw" style="background:{UP}40"></span>이익 난 보유 구간 &nbsp; <span class="sw" style="background:{DN}40"></span>손실 난 보유 구간</p>
{''.join(sec)}</main><script>
for(const c of {json.dumps(js,ensure_ascii=False)}){{Plotly.newPlot(c.id,c.data,{{shapes:c.shapes,margin:{{l:76,r:12,t:56,b:36}},hovermode:"x unified",paper_bgcolor:"#fff",plot_bgcolor:"#fff",font:{{size:12,color:"#333"}},legend:{{orientation:"h",y:1.13,x:0}},xaxis:{{type:"date",tickformat:"%y.%m",hoverformat:"%Y-%m-%d",dtick:"M2",showgrid:false,range:c.x}},yaxis:{{tickformat:",.0f",ticksuffix:"원",gridcolor:"#eee",fixedrange:true,...c.y}}}},{{responsive:true,displaylogo:false,locale:"ko",modeBarButtonsToRemove:["select2d","lasso2d"]}})}}
</script></body></html>"""
f=HERE/"out"/"ma20_gate60_five.html"; f.write_text(html,encoding="utf-8"); print(f, len(html))
