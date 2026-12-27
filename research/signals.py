"""Do simple FX signals have edge net of cost? Hourly data, positions lagged one bar, split halves."""
import sys
import numpy as np,pandas as pd
H=pd.read_pickle(sys.argv[1]); H=H[H.index.dayofweek<5]  # hourly closes, one column a pair
L=np.log(H); r=L.diff().fillna(0)
vol=r.ewm(halflife=120).std().shift(1)
cost=pd.Series(dict(EURUSD=.4,GBPUSD=.6,AUDUSD=.7,USDCAD=.7,USDCHF=.8,USDJPY=.6,EURJPY=.9,EURGBP=.8,USDMXN=2.5))*1e-4
res=[]
def ev(name,sig):
    pos=(sig/vol).replace([np.inf,-np.inf],0).fillna(0).shift(1)
    pos=pos.div(len(H.columns)); g=(pos*r).sum(axis=1); c=(pos.diff().abs()*cost).sum(axis=1)
    n=(g-c)[300:]; d=n.groupby(n.index.date).sum(); gd=g[300:].groupby(g[300:].index.date).sum(); h=len(d)//2
    s=lambda x: x.mean()/x.std()*260**.5
    res.append((name,s(gd),s(d),s(d[:h]),s(d[h:]),d.mean()/d.std()*len(d)**.5))
for k in (1,3,6,12,24,48,96,240,480):
    z=(L-L.shift(k))/(vol*k**.5); ev(f'mom{k}',np.tanh(z)); ev(f'rev{k}',-np.tanh(z))
for h0,h1 in ((0,7),(7,12),(12,16),(16,21)):
    for k in (3,24):
        z=(L-L.shift(k))/(vol*k**.5); m=((H.index.hour>=h0)&(H.index.hour<h1)).astype(float)[:,None]
        ev(f'mom{k}_h{h0}-{h1}',np.tanh(z)*m); ev(f'rev{k}_h{h0}-{h1}',-np.tanh(z)*m)
df=pd.DataFrame(res,columns='sig gross_SR net_SR half1 half2 t'.split()).set_index('sig').round(2).sort_values('net_SR',ascending=False)
print(df.head(14).to_string()); print('variants tested',len(df),' max |t| expected by luck ~',round((2*np.log(len(df)))**.5,2))
