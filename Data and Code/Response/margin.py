from pathlib import Path
import sys, warnings
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
data=here.parent
dest=Path(sys.argv[1]).resolve() if __name__=='__main__' else None
def read(package,name):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='.*float_precision.*')
        return pd.read_csv(data/package/'Data and Code'/'results'/(name+'.csv'),dtype={'event':str,'station':str,'layout':str},keep_default_na=False,float_precision='round_trip')
def line(lo,hi,a,b):
    s=np.argsort(lo)
    end=a
    for q in s:
        if lo[q]>end:return False
        end=max(end,hi[q])
        if end>=b:return True
    return False
def union(lo,hi,a,b,which=2):
    if which==1:
        return line(lo[:,1],hi[:,1],a[1],b[1])
    if not len(lo):return False
    if np.any(np.all((lo<=a)&(hi>=b),axis=1)):return True
    lo=np.maximum(lo,a);hi=np.minimum(hi,b)
    ok=np.all(hi>lo,axis=1)
    lo=lo[ok];hi=hi[ok]
    if not len(lo):return False
    cuts=np.unique(np.r_[a[0],b[0],lo[:,0],hi[:,0]])
    for left,right in zip(cuts[:-1],cuts[1:]):
        s=(lo[:,0]<=left)&(hi[:,0]>=right)
        if not line(lo[s,1],hi[s,1],a[1],b[1]):return False
    return True
def check_union():
    a=np.zeros(2);b=np.ones(2)
    lo=np.array([[0,0],[0,.75],[.75,0],[.75,.75]])
    assert not union(lo,lo+.25,a,b)
    assert union(lo*.6666666666666666,lo*.6666666666666666+.5,a,b)
    assert not union(lo[:0],lo[:0],a,b)
    assert line(np.array([0,.5]),np.array([.5,1]),0,1)
def statistics(d):
    fields=['precision','coverage','joint']
    by=d.groupby(['mesh_m','layout','factor','event','station','group'],as_index=False)[fields].min()
    s=by.groupby(['mesh_m','layout','factor'],as_index=False)[fields].sum()
    c=d.groupby(['mesh_m','layout','factor'],as_index=False)[fields].sum()
    res=pd.merge(s,c,on=['mesh_m','layout','factor'],suffixes=('_events','_cases'))
    sur=[]
    for mesh,z in by.groupby('mesh_m'):
        ref=z[z.layout=='6'].set_index('event')
        for factor,r in z[z.layout=='2.5+6'].groupby('factor'):
            y=r.set_index('event').loc[ref.index]
            assert np.all(y.coverage<=ref.coverage)
            assert np.all(y.precision>=ref.precision)
            delta=y.joint-ref.joint
            sur.append(dict(mesh_m=mesh,layout='2.5+6',factor=factor,gained_over_6=int((delta>0).sum()),lost_from_6=int((delta<0).sum())))
    res=res.merge(pd.DataFrame(sur),on=['mesh_m','layout','factor'],how='left')

    by.to_csv(dest/'event_margin.csv',float_format='%.17g',index=False)
    res.to_csv(dest/'margin_curve.csv',float_format='%.17g',index=False)
    return res
def run(mode):
    check_union()
    single=read('Inference','fixed_floor')
    grid=read('Compatibility','grid')
    dyn=read('Inference','library')
    keys=['mesh_m','event','b_m']
    truth=single[single.depth_m.isin([2.5,6])].set_index(keys+['depth_m']).sort_index()
    e=read('Inference','common_tolerance').iloc[0]
    f=e.floor_Nm*1e-6
    rel=e.e
    assert np.isclose(e.h_MNm*e.e,f,atol=1e-14)
    margins=read('Inference','allowances').set_index('depth_m').loc[[2.5,6]]
    du=margins.signal_margin.to_numpy()
    v=margins.target_margin.iloc[0]
    assert v<.01
    factors=(0.,0.5,0.75,1.,1.25,1.5,2.,3.,4.,6.,8.,12.,16.,32.,64.)
    allcases=dyn[dyn.event.isin(set(grid.event))]
    records=[]
    for num,(key,m) in enumerate(allcases.groupby(keys)):
        if mode=='pilot'and num>9:break
        assert len(m)==769
        q=truth.loc[key].loc[[2.5,6]]
        y=q.signal.to_numpy()
        t=q.target.iloc[0]
        a=(1-rel)*y-f
        b=(1+rel)*y+f
        x=m[['d2p5','d6']].to_numpy()
        tar=m.target.to_numpy()
        low=(1-v)*tar;high=(1+v)*tar
        ok=(low<=t)&(t<=high)
        i,j=np.nonzero(.99*high[:,None]>1.01*low[None,:])
        l=(1-rel)*x*(1-du)-f
        h=(1+rel)*x*(1+du)+f
        common=(l[i,1]<=h[j,1])&(h[i,1]>=l[j,1])
        i=i[common];j=j[common]
        def save(layout,fac,p,c):
            records.append(dict(zip(keys,key),layout=layout,factor=fac,station=m.station.iloc[0],group=m.group.iloc[0],precision=int(p),coverage=int(c),joint=int(p and c)))
        save('6',1,len(i)==0,union(l[ok],h[ok],a,b,1))
        for fac in factors:
            l[:,0]=(1-rel)*x[:,0]*(1-du[0]*fac)-f
            h[:,0]=(1+rel)*x[:,0]*(1+du[0]*fac)+f
            p=not np.any((l[i,0]<=h[j,0])&(h[i,0]>=l[j,0]))
            c=union(l[ok],h[ok],a,b,2)
            save('2.5+6',fac,p,c)
    d=pd.DataFrame(records)
    x=d[d.factor==1].merge(grid,on=keys+['layout','station'],how='left',validate='one_to_one')
    fields=['precision','coverage','joint']
    for name in fields:
        count=(x[name+'_x']!=x[name+'_y']).sum()
        print(name,len(x),int(count))
        assert count==0,x[x[name+'_x']!=x[name+'_y']].head().to_string()
    if mode=='pilot':return
    assert len(x)==800
    d.to_csv(dest/'case_margin.csv',float_format='%.17g',index=False)
    summary=statistics(d)

def thresholds():
    F=read('Inference','fixed_floor').set_index(['mesh_m','event','b_m','depth_m']).sort_index()
    E=read('Inference','common_tolerance').iloc[0]
    r=E.e
    f=E.floor_Nm*1e-6
    allowances=read('Inference','allowances').set_index('depth_m')
    u=allowances.loc[2.5,'signal_margin']
    d=allowances.loc[6.,'signal_margin']
    v=allowances.loc[6.,'target_margin']
    O=pd.read_csv(dest/'event_margin.csv',dtype={'layout':str,'event':str})
    A=O[O.layout=='6'].set_index(['mesh_m','event'])
    data=read('Inference','library')
    runs=[]
    for key,m in data.groupby(['mesh_m','event','b_m']):
        if key[:2] not in A.index:continue
        ref=A.loc[key[:2]]
        if ref.coverage!=1:continue
        q=F.loc[key].loc[[2.5,6.]]
        y=q.signal.to_numpy();t=q.target.iloc[0]
        x=m[['d2p5','d6']].to_numpy();tar=m.target.to_numpy()
        a=(1-r)*y-f;b=(1+r)*y+f
        E=(tar*(1-v)<=t)&(tar*(1+v)>=t)
        low=x[:,1]*(1-d)*(1-r)-f;high=x[:,1]*(1+d)*(1+r)+f
        assert line(low[E],high[E],a[1],b[1])
        i,j=np.nonzero((.99*(1+v)*tar[:,None]>1.01*(1-v)*tar[None,:])&(low[:,None]<=high[None,:])&(high[:,None]>=low[None,:]))
        def cover(h):
            return union(np.stack([x[E,0]*(1-r)*(1-u*h)-f,low[E]],axis=1),
                         np.stack([x[E,0]*(1+r)*(1+u*h)+f,high[E]],axis=1),a,b)
        right=.99999/u
        assert cover(right)
        if cover(0):left=right=0
        else:
            left=0.
            for _ in range(48):
                mid=(left+right)/2
                if cover(mid):right=mid
                else:left=mid
            assert cover(right) and not cover(left)
        if len(i):
            mx=(1-r)*np.maximum(x[i,0],x[j,0])
            mn=(1+r)*np.minimum(x[i,0],x[j,0])
            first=(mx-mn-2*f)/(mx+mn)/u
            jmin=int(first.argmin())
            top=float(first[jmin])
            i0=float(m.interface_m.iloc[i[jmin]]);j0=float(m.interface_m.iloc[j[jmin]])
            relradius=(tar[i[jmin]]*(1+v)-tar[j[jmin]]*(1-v))/(tar[i[jmin]]*(1+v)+tar[j[jmin]]*(1-v))
            assert relradius>.01
        else:top=np.inf;i0=j0=relradius=np.nan
        runs.append(dict(mesh_m=key[0],event=key[1],b_m=key[2],station=ref.station,low=left,high=right,precision_exclusive=max(0.,top),conflict_first_m=i0,conflict_last_m=j0,conflict_radius=relradius))
    cases=pd.DataFrame(runs)
    cases.to_csv(dest/'critical_cases.csv',index=False,float_format='%.17g')
    T=cases.groupby(['mesh_m','event','station']).agg(coverage_lower=('low','max'),coverage_upper=('high','max'),precision_exclusive=('precision_exclusive','min')).reset_index()
    T['nonempty']=T.coverage_upper<T.precision_exclusive
    T['separated']=T.coverage_lower>T.precision_exclusive
    T['deep_precision']=[A.loc[(z.mesh_m,z.event)].precision for z in T.itertuples()]
    T.to_csv(dest/'critical_events.csv',index=False,float_format='%.17g')
    assert len(T)==82 and np.all(T.nonempty==T.deep_precision)
    for z in T.itertuples():
        a=O[(O.mesh_m==z.mesh_m)&(O.event==z.event)&(O.layout=='2.5+6')]
        assert np.all((a.factor<z.precision_exclusive)==a.precision)
        assert np.all((a.factor>=z.coverage_upper)==a.coverage)

if __name__=='__main__':
    dest.mkdir(exist_ok=True,parents=True)
    mode=sys.argv[2] if len(sys.argv)>2 else 'all'
    run(mode)
    if mode=='all':thresholds()
