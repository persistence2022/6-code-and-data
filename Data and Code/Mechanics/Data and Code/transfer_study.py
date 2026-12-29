import cache_guard
from study import *
import base,density,transient,pile,dynamic_budget as db,gc
import tempfile,argparse
from pathlib import Path
studyroot=home/'production/results/main'
out=home/'results'
dest=out/'dynamic_transfer'
depths=np.array([2.5,6.,19.5,20.])
def getdata(e,group,b):
    import cohorts
    src={'base':studyroot,'refined':out/'fine','dates':out/'dates','new':out/'new'}[group]
    assert load_json(src/'completed.json')['complete']
    with np.load(cohorts.history(src,'P80d'+str(b),e.event),allow_pickle=False)as f:
        return f['head'],f['pile_depth_MNm']
def recovery(h,y,op):
    true=y[:,::2] if y.shape[1]==261 else y
    assert true.shape==(3,131)
    T=np.zeros(len(op));signal=op[:,(2*depths).astype(int),:]
    check=0.
    for j in range(3):
        r=h[4*j:4*j+4];a=signal if j==0 else op
        z,_=density.envelope(r,a)
        ids=np.linspace(0,z.size-2,17,dtype=int)
        check=max(check,density.scalar_check(r,a.reshape(-1,2)[ids],z.ravel()[ids]))
        if j:np.maximum(T,z.max(axis=1),out=T)
        else:X=z.T.copy()
    return X,T,true[0,(2*depths).astype(int)],true[1:].max(),y[1:].max(),check
def samples(events,op,subset,path,key):
    old=table(out/'measurement/signals.csv');r=[];q=[];bundles={}
    with tempfile.TemporaryDirectory(prefix='transfer_')as d:
        folder=Path(d)
        for group in ['base','refined','dates']:
            sub=events[events.split.isin(dict(base=['development','evaluation'],refined=['evaluation'],dates=['earlier','later'])[group])]
            if not len(sub):continue
            for b in [5,8]:
                label='P80d'+str(b)
                system=None
                for e in sub.itertuples():
                    code=f'{e.event}_{group}_{label}'
                    temp=Path(tempfile.gettempdir())/'reading_trajectory'/key
                    temp.mkdir(parents=True,exist_ok=True)
                    cache=temp/(code+'.npz')
                    if cache_guard.signed(cache,key):
                        with np.load(cache,allow_pickle=False)as c:
                            assert str(c['key'])==key
                            X,T,y,z,z2,check=(c[k] for k in ['X','T','y','z','z2','err'])
                            z=float(z);z2=float(z2);check=float(check)
                    else:
                        h,yp=getdata(e,group,b)
                        X,T,y,z,z2,check=recovery(h,yp,op)
                        tmp=cache.with_suffix('.wip.npz')
                        np.savez(tmp,X=X,T=T,y=y,z=z,z2=z2,err=check,key=key);tmp.replace(cache);cache_guard.attach(cache,key)
                    i0=0 if b==5 else len(T)-1
                    assert np.isfinite(X).all() and np.isfinite(T).all() and min(T)>0 and X.min()>0 and check<1e-9
                    mask=subset%64==0
                    ref=float(X[1,mask].max())
                    assert mask.sum()==13
                    tag=dict(case=code,event=e.event,group=group,split=e.split if group!='dates' else 'added',
                        b_m=b,station=e.station)
                    bundles[code]=(X,T,y,z)
                    for j,dep in enumerate(depths):
                        if dep in (6.,19.5):
                            prior=old[(old.group==group)&(old.b_m==b)&(old.event==e.event)&(old.depth_m==dep)]
                            assert len(prior)==1,(tag,dep,len(prior))
                            w=prior.iloc[0]
                            priorX=np.array([w['x'+str(k)] for k in range(13)],float)
                            priorT=np.array([w['t'+str(k)] for k in range(13)],float)
                            ex=max(abs(z/w.target-1),abs(y[j]/w.signal-1),max(abs(X[j,mask]/priorX-1)),
                                   max(abs(T[mask]/priorT-1)))
                            assert ex<2e-8,(tag,dep,ex)
                        else:ex=np.nan
                        r.append(dict(**tag,depth_m=dep,signal=y[j],target=z,finer_target=z2,reference=ref,
                            signal_bias=abs(y[j]/X[j,i0]-1),target_bias=abs(z/T[i0]-1),
                            scalar_check=check,original_check=ex))
                    q.append(pd.DataFrame(dict(case=code,interface_m=density.dense[subset],target=T,
                             d2p5=X[0],d6=X[1],d19p5=X[2],d20=X[3])))
                print('Computed',group,b,len(sub),'events',flush=True)
                del system;gc.collect()
    output(path/'recovered.csv',pd.concat(q,ignore_index=True))
    return output(path/'cases.csv',r),bundles
def assess(path,records,bundles,subset,small):
    d=records[(records.group=='base')&(records.split=='development')]
    if not small:assert len(d)==72


    margins=d.groupby('depth_m',as_index=False).agg(signal=('signal_bias','max'),target=('target_bias','max'),
                                                   n=('case','size'))
    margins['signal']+=32*np.finfo(float).eps
    margins['target']+=32*np.finfo(float).eps
    output(path/'margins.csv',margins)
    results=[]
    for ind,r in enumerate(records.itertuples()):
        X,T,signals,z=bundles[r.case];i0=0 if r.b_m==5 else len(T)-1
        j=int(np.nonzero(depths==r.depth_m)[0][0]);x=X[j]
        y=signals[j];m=margins.iloc[j];assert m.depth_m==r.depth_m
        for alpha in [0.,.001]:
            f=alpha*r.reference

            vals=[]
            for lab,u,v in [('none',0.,0.),('signal',m.signal,0.),('target',0.,m.target),('both',m.signal,m.target)]:
                verify=small or (ind%13==0)
                val,(a,b)=db.worst(x,T,.01,f,u,v,verify=verify)
                res=db.consequences(x,T,.01,f,u,v,y,z,i0,direct=verify)
                vals.append(val)
                results.append(dict(case=r.case,event=r.event,station=r.station,split=r.split,group=r.group,
                       b_m=r.b_m,depth_m=r.depth_m,floor_pct=alpha*100,rule=lab,
                       signal_pct=u*100,target_pct=v*100,checked=int(verify),signal=y,target=z,reference=r.reference,
                       worst_pct=100*val,pass_1pct=int(val<=.01),arg1_m=density.dense[subset[a]],
                       arg2_m=density.dense[subset[b]],**res))
            assert vals[0]<=min(vals[1],vals[2])+1e-13 and max(vals[1],vals[2])<=vals[3]+1e-13
            if r.split=='development':assert results[-1]['covers_profile']==1
    allrows=output(path/'decisions.csv',results)
    keys=['group','split','depth_m','floor_pct','rule']
    means=allrows.groupby(keys,as_index=False).agg(n=('event','size'),events=('event','nunique'),
         median_worst_pct=('worst_pct','median'),max_worst_pct=('worst_pct','max'),
         passed=('pass_1pct','sum'),centre=('covers_centre','sum'),valid=('valid','sum'),
         retained=('includes_profile','sum'),contained=('covers_all','sum'),generating=('covers_profile','sum'),
         median_shrink=('shrink_pct','median'),minimum_shrink=('shrink_pct','min'),positive_width=('shrink_pct','count'))
    e=allrows.groupby(keys+['event'],as_index=False).agg(both_passed=('pass_1pct','min'),
         both_covered=('covers_all','min'),two_centres=('covers_centre','min'),both_valid=('valid','min'))
    assert (allrows.groupby(keys+['event']).size()==2).all()
    means=means.merge(e.groupby(keys,as_index=False)[['both_passed','both_covered','two_centres','both_valid']].sum(),on=keys)
    output(path/'summary.csv',means)
    grid=allrows[(allrows.group=='base')&(allrows['split']=='evaluation')].merge(allrows[allrows.group=='refined'],
        on=['event','depth_m','b_m','floor_pct','rule'],suffixes=['_a','_b'])
    if len(grid):
        for x in ['worst_pct','covers_all','pass_1pct','valid','target','signal']:
            grid[x+'_change']=grid[x+'_b']-grid[x+'_a']
        output(path/'mesh.csv',grid)
    t=means[(means.group!='refined')&(means.rule=='both')&(means.floor_pct==.1)]
    print(t[['split','depth_m','n','median_worst_pct','passed','valid','centre','contained','generating','median_shrink']].to_string(index=False))
    return len(allrows),int(allrows.checked.sum())
def run():
    small='--pilot' in sys.argv
    path=dest/('pilot'if small else 'all');path.mkdir(exist_ok=True,parents=True)
    ctx=configure();tic=time.perf_counter()
    assert load_json(studyroot/'completed.json')['key']==ctx['key']
    assert load_json(out/'density/all/completed.json')['complete']
    deps=[studyroot/'histories.csv',out/'density/all/profiles.csv',out/'measurement/signals.csv',
          out/'dates/fingerprint.json',out/'dates/histories.csv',out/'fine/histories.csv',home/'cohorts.py',home/'density.py',home/'dynamic_budget.py',Path(__file__)]
    deps+=sorted(x for x in(home/'external/dates').rglob('*') if x.is_file())
    params=dict(core=ctx['key'],pilot=small,sources={x.relative_to(home).as_posix():filehash(x)for x in deps})
    key=hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()
    dump_json(path/'completed.json',dict(complete=False,key=key))
    if not small:assert load_json(dest/'pilot/completed.json')['complete']
    rec=pd.concat([getmotions(),table(home/'external/dates/selection.csv')],ignore_index=True)
    rec=rec[rec['filter']=='retained'].copy()
    assert len(rec)==40 and rec.event.is_unique
    if small:rec=rec[rec.event.isin(getmotions().event.iloc[:4])]
    subset=np.arange(0,769,64 if small else 1)
    a=table(out/'density/all/profiles.csv').iloc[subset]
    ks=a[['k1','k2','k3']].values
    op,H=density.transfer(density.dense[subset],ks,.5)
    assert np.max(abs(H/pile.head(80)-1))<1e-7
    print('Inputs',len(rec),'events',len(a),'profiles',flush=True)
    records,bundles=samples(rec,op,subset,path,key)
    assert len(records)==(32 if small else 448)
    n,k=assess(path,records,bundles,subset,small)
    dump_json(path/'completed.json',dict(complete=True,settings=params,key=key,elapsed=time.perf_counter()-tic,
       checks=k,rows=n,finished=stamp()))
if __name__=='__main__':run()
