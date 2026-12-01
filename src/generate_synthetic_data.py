import pandas as pd, numpy as np
rng=np.random.default_rng(42)
n=pd.read_csv('kathmandu_nodes_updated.csv'); e0=pd.read_csv('kathmandu_edges_updated.csv')
add=[('KTM11','Tinkune',27.6845,85.3477,'east'),('KTM12','Maitighar',27.6945,85.3207,'core'),
('KTM13','Thapathali',27.6905,85.3180,'core'),('KTM14','Putalisadak',27.7054,85.3210,'core'),
('KTM15','Thamel',27.7154,85.3123,'core'),('KTM16','Samakhusi',27.7295,85.3180,'north'),
('KTM17','Gongabu',27.7350,85.3130,'north'),('KTM18','Satdobato',27.6585,85.3250,'south'),
('KTM19','Jawalakhel',27.6730,85.3140,'south'),('KTM20','Ekantakuna',27.6660,85.3010,'south'),
('KTM21','Teku',27.6955,85.3060,'west'),('KTM22','Boudha',27.7215,85.3620,'east')]
n=pd.concat([n,pd.DataFrame(add,columns=n.columns)],ignore_index=True)
P=n.set_index('id')
def hv(a,b):
    la1,lo1,la2,lo2=map(np.radians,[P.lat[a],P.lon[a],P.lat[b],P.lon[b]])
    h=np.sin((la2-la1)/2)**2+np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
    return 6371*2*np.arcsin(np.sqrt(h))
# (a,b,class)
new=[('KTM01','KTM11','arterial'),('KTM11','KTM02','arterial'),('KTM11','KTM03','ring_road'),
('KTM02','KTM12','arterial'),('KTM12','KTM13','core'),('KTM12','KTM14','core'),('KTM14','KTM04','core'),
('KTM04','KTM15','core'),('KTM15','KTM16','arterial'),('KTM16','KTM17','ring_road'),('KTM17','KTM08','ring_road'),
('KTM16','KTM10','arterial'),('KTM13','KTM21','arterial'),('KTM21','KTM05','arterial'),('KTM21','KTM06','arterial'),
('KTM01','KTM18','ring_road'),('KTM18','KTM19','arterial'),('KTM18','KTM20','ring_road'),('KTM20','KTM06','ring_road'),
('KTM19','KTM13','arterial'),('KTM10','KTM22','arterial'),('KTM14','KTM15','core'),('KTM13','KTM04','core')]
sp={'ring_road':45,'arterial':30,'core':20}; cp={'ring_road':2000,'arterial':1500,'core':1000}
rows=[]
for a,b,c in new:
    d=round(hv(a,b)*(1.15 if c=='ring_road' else 1.3),1)
    for s,t in((a,b),(b,a)): rows.append((s,t,d,sp[c],cp[c],c))
e0['road_class']=e0.road_class.replace({'arterial':'arterial'})
e0.loc[(e0.source=='KTM04')|(e0.target=='KTM04'),'road_class']='core'
e=pd.concat([e0,pd.DataFrame(rows,columns=e0.columns)],ignore_index=True).drop_duplicates(['source','target'])
e.to_csv('kathmandu_edges_expanded.csv',index=False); n.to_csv('kathmandu_nodes_expanded.csv',index=False)
# --- synthetic traffic time series (hourly, 120 days from 2026-07-01) ---
cd=hv  # distance to core node
dist_core={i:hv(i,'KTM04') for i in P.index}
idx=pd.date_range('2026-07-01',periods=120*24,freq='h')
rain_day=rng.random(120)<np.where(np.arange(120)<92,0.55,0.12)   # monsoon until ~end Sep
holiday=set(pd.to_datetime(['2026-10-19','2026-10-20','2026-10-21','2026-10-22'])).__len__() and set()
hol_days={pd.Timestamp(x).date() for x in ['2026-10-17','2026-10-18','2026-10-19','2026-10-20','2026-10-21','2026-10-22','2026-10-23','2026-10-24']}
def g(h,mu,s): return np.exp(-0.5*((h-mu)/s)**2)
recs=[]
base=e.capacity_vph.values
for k,r in enumerate(e.itertuples()):
    inbound=dist_core[r.target]<dist_core[r.source]
    zone_load=0.55+0.35*(r.road_class=='ring_road')+0.15*(r.road_class=='core')
    for i,ts in enumerate(idx):
        h=ts.hour+ts.minute/60; dow=ts.dayofweek; day=i//24
        weekend=dow==5; hol=ts.date() in hol_days
        am=g(h,9.5,1.1)*(1.0 if inbound else 0.7); pm=g(h,17.0,1.3)*(0.7 if inbound else 1.0)
        mid=0.35*g(h,13,3); night=0.05
        prof=am+pm+mid+night
        if weekend or hol: prof=0.55*g(h,12,3.5)+0.05
        rain=rain_day[day] and 7<=h<=20
        prof*=1.12 if rain else 1.0
        vc=zone_load*prof*(1+0.0*k)
        inc=0
        if rng.random()<0.0008: inc=1
        vc*=0.55 if inc else 1.0   # incident: bottleneck lowers throughput
        vc*=np.exp(rng.normal(0,0.08))
        vol=vc*r.capacity_vph
        ratio=min(vol/r.capacity_vph,1.6) if not inc else 1.3
        tt=1+0.15*ratio**4+ (0.6 if inc else 0)+ (0.1 if rain else 0)
        spd=r.free_speed_kmph/tt*np.exp(rng.normal(0,0.04))
        recs.append((ts,r.source,r.target,round(min(vol,r.capacity_vph*1.05)),round(spd,1),round(ratio,3),int(rain),int(inc),int(weekend or hol)))
df=pd.DataFrame(recs,columns=['timestamp','source','target','volume_vph','speed_kmph','vc_ratio','rain','incident','nonworking_day'])
df.to_csv('kathmandu_traffic_synthetic.csv',index=False)
print(len(n),len(e),len(df))
# --- baseline prediction: next-hour speed, chronological split ---
from sklearn.ensemble import HistGradientBoostingRegressor as H
from sklearn.metrics import mean_absolute_error as mae
df=df.sort_values(['source','target','timestamp']).reset_index(drop=True)
g_=df.groupby(['source','target'])
df['spd_lag1']=g_.speed_kmph.shift(1); df['spd_lag24']=g_.speed_kmph.shift(24); df['vol_lag1']=g_.volume_vph.shift(1)
df['y']=g_.speed_kmph.shift(-1)
df['hour']=df.timestamp.dt.hour; df['dow']=df.timestamp.dt.dayofweek
df=df.merge(e[['source','target','capacity_vph','free_speed_kmph','distance_km']],on=['source','target'])
f=['spd_lag1','spd_lag24','vol_lag1','hour','dow','rain','nonworking_day','capacity_vph','free_speed_kmph','distance_km']
d=df.dropna(subset=f+['y']); cut=pd.Timestamp('2026-10-15')
tr,te=d[d.timestamp<cut],d[d.timestamp>=cut]
m=H(max_iter=300).fit(tr[f],tr.y)
print('persistence MAE',round(mae(te.y,te.spd_lag1),2),'GBM MAE',round(mae(te.y,m.predict(te[f])),2),'km/h')
