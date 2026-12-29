from study import *
import dynamic_budget as db
path=home/'results/dynamic_transfer'
def critical(x,t,u,v,f,tau=.01):
    assert tau<1 and 0<=u<1 and 0<=v<1 and min(x)>0 and min(t)>0
    if v>tau:return -np.inf,0,0
    low=(tau-v)/(1-tau*v)


    p=t.argsort()
    k=t[p]
    stop=np.searchsorted(k,k*((1+low)/(1-low)),side='right')
    m=np.maximum(len(p)-stop,0)
    if not np.sum(m):return np.inf,-1,-1
    a=p[np.repeat(np.arange(len(p)),m)]
    b=p[np.arange(m.sum())+np.repeat(stop-np.r_[0,m.cumsum()[:-1]],m)]
    s=x[a]+x[b];d=abs(x[a]-x[b])
    score=((d-u*s)-2*f)/(s-u*d)
    best=score.argmin()
    return score[best],a[best],b[best]
def test():
    rng=np.random.default_rng(20261222)
    for q in range(100):
        x=rng.uniform(1,3,size=15);t=rng.uniform(1,1.15,size=15)
        u,v,f=rng.uniform(0,.01,size=3)
        e,i,j=critical(x,t,u,v,f)
        manual=[]
        for l in range(15):
            for r in range(15):
                if db.radius(t[l]*(1-v),t[r]*(1+v))>.01:
                    a=min(x[l],x[r])*(1+u);b=max(x[l],x[r])*(1-u)
                    manual.append((b-a-2*f)/(b+a))
        assert abs(e-min(manual))<1e-12
    assert np.isposinf(critical(np.ones(2),np.ones(2),0.,.005,0.)[0])
    assert np.isneginf(critical(np.ones(2),np.ones(2),0.,.015,0.)[0])
    w=np.array([1.,2.])
    assert critical(w,w,0.,0.,.5)[0]==0
    assert db.worst(w,w,0.,.5,0.,0.)[0]>.01
    print('Threshold inversion confirmed on 100 synthetic sets, empty, infeasible and equality cases.')
def run():
    small='--pilot' in sys.argv
    d=path/('pilot' if small else 'all')
    assert load_json(d/'completed.json')['complete']
    deps=[Path(__file__),home/'dynamic_budget.py',d/'decisions.csv',d/'recovered.csv']
    details={q.relative_to(home).as_posix():filehash(q)for q in deps}
    dump_json(d/'inverse.json',dict(complete=False))
    orig=pd.read_csv(d/'decisions.csv',converters={k:float for k in ['reference','signal_pct','target_pct','floor_pct']})
    r=orig[orig.rule=='both']
    arrays={c:g for c,g in pd.read_csv(d/'recovered.csv',converters={k:float for k in ['target','d2p5','d6','d19p5','d20']}).groupby('case')}
    entries=[]
    for z in r.itertuples():
        g=arrays[z.case]
        x=g[{2.5:'d2p5',6.:'d6',19.5:'d19p5',20.:'d20'}[z.depth_m]].values
        t=g['target'].values;b=g.interface_m.values
        u=z.signal_pct/100;v=z.target_pct/100;f=z.reference*z.floor_pct/100
        e,i,j=critical(x,t,u,v,f)
        assert int(e>.01)==z.pass_1pct
        assert np.isfinite(e)
        if e<=0:
            left=None;right=db.worst(x,t,0.,f,u,v)[0]
            assert right>.01
        else:
            delta=min(1e-8,e/2)
            left=db.worst(x,t,e-delta,f,u,v)[0]
            right=db.worst(x,t,e+delta,f,u,v)[0]
            assert left<=.01<right,(e,left,right,z.case)
        entries.append(dict(case=z.case,event=z.event,split=z.split,group=z.group,b_m=z.b_m,depth_m=z.depth_m,
             floor_pct=z.floor_pct,critical_pct=e*100,witness_left_m=b[i],witness_right_m=b[j],
             below=left,above=right,positive=int(e>0),pass_1pct=int(e>.01)))
    rows=output(d/'relative_limits.csv',entries)
    keys=['split','group','floor_pct','depth_m']
    stats=rows.groupby(keys,as_index=False).agg(n=('case','size'),minimum=('critical_pct','min'),
          lower=('critical_pct',lambda a:a.quantile(.25)),median=('critical_pct','median'),
          upper=('critical_pct',lambda a:a.quantile(.75)),maximum=('critical_pct','max'),
          feasible=('positive','sum'),pass_1pct=('pass_1pct','sum'))
    output(d/'limits_summary.csv',stats)
    a=r[r.depth_m==2.5].merge(r[r.depth_m==6],on=['case','event','split','group','floor_pct','b_m'],suffixes=['_shallow','_six'])
    a['common']=(a.valid_shallow==1)&(a.valid_six==1)
    a['shrink_difference']=a.shrink_pct_shallow-a.shrink_pct_six
    assert a['common'].equals(a.shrink_difference.notna())
    q=a[['case','event','split','group','floor_pct','b_m','common','shrink_pct_shallow','shrink_pct_six',
         'shrink_difference','covers_all_shallow','covers_all_six']]
    output(d/'paired_shrink.csv',q)
    print(stats[(stats.floor_pct>0)&(stats.group!='refined')].to_string(index=False))
    print(q[(q.floor_pct>0)&(q.common)].groupby(['group','split']).shrink_difference.agg(['size','min','median','max']))
    dump_json(d/'inverse.json',dict(complete=True,files=details,n=len(rows)))
if __name__=='__main__':
    if '--test'in sys.argv:test()
    else:run()
