from pathlib import Path
import sys
import numpy as np
import pandas as pd
from earthquakes import intersections, CFG
from base import table,output
from exchange import decompose

def contrasts(data):
    answer=[]
    for v in data.itertuples():
        moment=np.array([v.dynamic5_MNm,v.dynamic8_MNm])
        recovery=np.array([[v.M55_MNm,v.M58_MNm],[v.M85_MNm,v.M88_MNm]])
        deltaD=100*(v.D5/v.D8-1)
        deltaP=100*(moment[0]/moment[1]-1)
        exchange=decompose(moment,recovery)
        answer.append(dict(event=v.event,station=v.station,group=v.group,axis=v.axis,family=v.family,
                       nf=v.nf,cut=v.cut,mesh_m=v.mesh_m,depth_grid_m=v.depth_grid_m,
                       drift_pct=deltaD,pile_pct=deltaP,screen=abs(deltaD)<=1 and abs(deltaP)>5,
                       **{k:exchange[k] for k in ('profile','trajectory','dynamic','total','dominant','both_orders')}))
    return pd.DataFrame(answer)

def table_three(contrasts):
    rows=[]
    for group,v in contrasts.groupby(['axis','family','mesh_m','depth_grid_m']):
        assert v.event.nunique()==len(v)
        axis,family,mesh,spacing=group
        rows.append(dict(axis=axis,coupling=family/100,grid=mesh,sample=spacing,n=len(v),max_drift=v.drift_pct.abs().max(),
             min_M=v.pile_pct.min(),median_M=v.pile_pct.median(),max_M=v.pile_pct.max(),both=v.screen.sum(),dominant=v.both_orders.sum()))
    z=pd.DataFrame(rows).sort_values(['axis','coupling','grid','sample'],ascending=[True,True,False,False])
    assert z.n.sum()==252 and len(z)==6
    return z

def depth_comparison(profiles,events):
    arr=[]
    for ev,df in profiles.groupby('event',sort=False):
        v=events[events.event==ev]
        z=df.pivot(index='depth_m',columns='b_m',values='peak_MNm').sort_index()
        u=z.loc[::2]
        row=df.iloc[0]
        def pair(f):
            return 100*(float(f[5])/float(f[8])-1)
        x=z.max();j=u.max()
        a,b=z.idxmax().tolist()
        c,d=u.idxmax().tolist()
        q=z.loc[6.]
        assert pair(z.loc[b])<=pair(x)+1e-10 and pair(x)<=pair(z.loc[a])+1e-10
        for dx,datum in ((.5,j),(.25,x)):
            p=v[v.depth_grid_m==dx].iloc[0]
            np.testing.assert_allclose([p.dynamic5_MNm,p.dynamic8_MNm],datum,rtol=1e-11,atol=1e-14)
        arr.append(dict(event=ev,station=row.station,group=v.group.iloc[0],z5_half=c,z8_half=d,z5_quarter=a,
                    z8_quarter=b,spacing_half=c-d,spacing_quarter=a-b,change_half=pair(j),change_quarter=pair(x),
                    fixed6=pair(q),at_z8=pair(z.loc[b]),at_z5=pair(z.loc[a])))
    assert len(arr)==59
    return pd.DataFrame(arr)

def order_comparison(q):
    data=q[['event','station','group','axis','family','nf','cut','mesh_m','depth_grid_m']].copy()
    data['fixed5_pct']=100*(q.M55_MNm/q.M85_MNm-1)
    data['fixed8_pct']=100*(q.M58_MNm/q.M88_MNm-1)
    data['own_pct']=100*(q.M55_MNm/q.M88_MNm-1)
    data['dynamic_pct']=100*(q.dynamic5_MNm/q.dynamic8_MNm-1)
    data['c5']=np.log(q.M55_MNm/q.M85_MNm)
    data['h8']=np.log(q.M85_MNm/q.M88_MNm)
    data['c8']=np.log(q.M58_MNm/q.M88_MNm)
    data['h5']=np.log(q.M55_MNm/q.M58_MNm)
    data['residual']=np.log(q.dynamic5_MNm/q.M55_MNm)-np.log(q.dynamic8_MNm/q.M88_MNm)
    c=(data.c5+data.c8)/2
    h=(data.h5+data.h8)/2
    e=data.residual
    net=np.log(q.dynamic5_MNm/q.dynamic8_MNm)
    for x,y in [(data.c5,data.h8),(data.c8,data.h5),(c,h)]:
        np.testing.assert_allclose(x+y+e,net,atol=3e-14,rtol=0)
    denom=h.abs()+e.abs()
    assert (denom>0).all()
    data['dominance_ratio']=c.abs()/denom
    data['dominant_at_5']=(data.c5*net>0)&(data.c5.abs()>data.h8.abs()+e.abs())
    data['dominant_at_8']=(data.c8*net>0)&(data.c8.abs()>data.h5.abs()+e.abs())
    return data

def derive(home):
    src=home/'results'
    folder=home/'derived'
    q=table(src/'single_axis.csv')
    assert q.event.nunique()==59 and q.station.nunique()==51 and len(q)==252
    base=contrasts(q)
    output(folder/'terms.csv',base)
    orders=order_comparison(q)
    assert base.both_orders.equals(orders.dominant_at_5 & orders.dominant_at_8)
    output(folder/'exchange_orders.csv',orders)
    path=home.parent/'Tables/Table3.csv'
    path.parent.mkdir(exist_ok=True,parents=True)
    tab=table_three(base).rename(columns={'both':'joint','dominant':'both_orders'})
    tab.to_csv(path,index=False,encoding='utf-8-sig',lineterminator='\n')
    w=contrasts(table(src/'member_mesh.csv'))
    first=base.query("axis=='Y' and mesh_m==0.5")
    mesh=w.merge(first,on=['event','station','family','group'],suffixes=('_16','_8'),validate='one_to_one')
    assert len(mesh)==50 and (mesh.nf_16==16).all() and (mesh.nf_8==8).all()
    mesh['shift']=1e6*(mesh.total_16-mesh.total_8)
    output(folder/'member_comparison.csv',mesh)
    rpz=contrasts(table(src/'RPZ.csv'))
    output(folder/'RPZ_terms.csv',rpz)
    fine=q.query("axis=='Y' and family==80 and mesh_m==0.25")
    output(folder/'depth_comparison.csv',depth_comparison(table(src/'pile16_profiles.csv'),fine))
    p=table(src/'directional_peaks.csv')
    arcs=table(src/'directional_arcs.csv')
    assert len(p)==236 and p.event.nunique()==59
    assert not p.duplicated(['event','cut']).any() and (p.nf==16).all()and(p.ns==8).all()
    assert (p.M_min_pct_lo>0).all()and(p.D_abs_upper<1).all()
    assert (p.M_min_pct_hi<=5).equals(p.state=='partial')and(p.M_min_pct_lo>5).equals(p.state=='all')
    assert (p.separate_pct>=p.M_min_pct_lo).all() and (p.separate_pct<=p.M_max_pct_hi).all()
    output(folder/'cutoffs.csv',p.groupby('cut').agg(events=('event','size'),all_count=('state',lambda a:sum(a=='all')),
        min_M_pct=('M_min_pct','min'),drift_bound_pct=('D_abs_upper','max'),min_separate_pct=('separate_pct','min')).reset_index())
    q=intersections(p,arcs)
    assert len(q)==59
    output(folder/'common_directions.csv',q)

if __name__=='__main__':
    derive(Path(__file__).resolve().parent)
