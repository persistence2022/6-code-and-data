from study import *
import cohorts, transfer_study as ts, dynamic_budget as db, density, reading_limit as rl
from types import SimpleNamespace
main=home/'production/results/main';out=home/'results'
events=[main,out/'dates',out/'new']; names=['base','dates','new']
def lower(x,y,u,f):
    assert 0<=u<1 and f>=0 and y>0 and (x>0).all()
    a=x*(1-u);b=x*(1+u)
    if ((a<=y)&(b>=y)).any():return 0.
    left=b[b<y];right=a[a>y]
    if not len(left) or not len(right):return np.inf
    B=left.max();A=right.min()
    return max(0.,(A-B-2*f)/(A+B))
def cover(x,y,e,u,f):
    a,b=db.band(x,e,f,u);l,h=db.band(y,e,f,0.)
    return db.covers(a,b,l,h)
def grid_cover(x,y,e,u,f):
    a,b=db.band(x,e,f,u);l,h=db.band(y,e,f,0.)
    pts=np.unique(np.r_[l,h,np.clip(a,l,h),np.clip(b,l,h)])
    readings=np.r_[pts,(pts[1:]+pts[:-1])/2]
    return ((a[:,None]<=readings)&(readings<=b[:,None])).any(0).all()
def fixed(x,y,u):
    return bool(((x*(1-u)<=y)&(y<=x*(1+u))).any())
def options(x,t,y,z,u,v,f):
    bot=t*(1-v)<=z;top=t*(1+v)>=z
    ii=[x,x[bot],x[top],x[bot&top]]
    lows=[lower(g,y,u,f)for g in ii]
    s,b,j=lows[0],max(lows[1:3]),lows[-1]
    assert s<=b<=j
    return ii,(s,b,j)
def inverse_check(ii,y,u,f,deep):
    n=0
    for x in ii:
        a=lower(x,y,u,f)
        if a==np.inf:ev=[(0.,False),(.01,False),(.92,False)]
        else:
            eps=min(1e-8,(1-a)/2)
            ev=[(a+eps,True),(max(0.,a-eps),a==0)]
        for e,truth in ev:
            actual=cover(x,y,e,u,f)
            assert truth==actual,(a,e,truth,actual)
            if deep:assert truth==grid_cover(x,y,e,u,f)
            n+=1
    return n
def test():
    rng=np.random.default_rng(20261222)
    count=0;checks=0
    for _ in range(600):
        n=int(rng.integers(1,30))
        x=rng.uniform(.6,1.4,n)
        t=rng.uniform(.9,1.1,n);y,z=rng.uniform(.9,1.1,2)
        u,v,f=rng.uniform(0,.04,3)
        ii,ends=options(x,t,y,z,u,v,f)
        checks+=inverse_check(ii,y,u,f,True)
        for e in [0.,.01,.2,.7]:
            g=[grid_cover(q,y,e,u,f)for q in ii]
            assert tuple(e>=a for a in ends)==(g[0],g[1]and g[2],g[3])
            count+=1
    x=np.array([.75,1.25])
    assert lower(x,1.,0.,0.)==.25 and grid_cover(x,1.,.25,0.,0.)
    assert lower(x,1.,0.,.25)==0 and grid_cover(x,1.,0.,0.,.25)
    assert not fixed(x,1.,0.) and fixed(x,.75,0.) and not fixed(x[:0],1.,0.)
    for e in [0.,.01,.25,.9]:
        assert cover(x,1.,e,0.,.25) and not any(cover(x[i:i+1],1.,e,0.,.25)for i in range(2))
    r,s=options(np.ones(2),x,1.,1.,0.,0.,0.)
    assert s==(0.,0.,np.inf)
    assert lower(x,1.5,0.,1.)==np.inf
    assert lower(np.zeros(0),1.,0.,.1)==np.inf
    assert lower(x,.75,0.,0.)==0
    print('Direct cell tests',count,'inverse-boundary checks',checks,'ties and disconnected targets passed')
def classify(x,t,y,z,u,v,f,idx,limit=.01,e=.01,deep=False):
    ii,(empty,outer,same)=options(x,t,y,z,u,v,f)
    checks=inverse_check(ii,y,u,f,deep)
    high,i,j=rl.critical(x,t,u,v,f,limit)
    flags=db.consequences(x,t,e,f,u,v,y,z,idx,direct=deep)
    exact=cover(ii[-1],y,e,u,f)
    radius,pair=db.worst(x,t,e,f,u,v,verify=deep)
    assert (radius<=limit)==(e<high)
    assert flags['valid']==int(e>=empty)
    assert flags['covers_all']==int(e>=outer)
    assert exact==(same<=e)
    unique=fixed(ii[-1],y,u)
    assert flags['covers_profile']<=int(unique)<=int(exact)<=flags['covers_all']
    if deep:
        for eval_error in (0.,e,.7):
            a,b=db.band(ii[-1],eval_error,f,u)
            l,h=db.band(y,eval_error,f,0.)
            assert unique==bool(((a<=l)&(b>=h)).any())
    if 0<high<1:
        h=min(1e-8,.5*high,(1-high)/2)
        assert db.worst(x,t,high-h,f,u,v)[0]<=limit<db.worst(x,t,high+h,f,u,v)[0]
    elif high<=0:assert db.worst(x,t,0.,f,u,v)[0]>limit
    feasible=bool(same<min(high,1.))
    if feasible:
        q=(same+min(1.,high))*.5
        assert cover(ii[-1],y,q,u,f) and db.worst(x,t,q,f,u,v)[0]<=limit


    reason=0 if feasible else 1 if not np.isfinite(same)else 2 if high<=0 else 3
    return dict(valid_lo_pct=100*empty,outer_lo_pct=100*outer,same_lo_pct=100*same,upper_pct=100*high,
             worst_pct=100*radius,met=int(radius<=limit),one_candidate=int(exact),fixed_candidate=int(unique),low_finite=int(np.isfinite(same)),
             interval=int(feasible),outer_interval=int(outer<min(high,1.)),reason=reason,
             combined=int(exact and radius<=limit),precision_possible=int(high>0),
             witness1_m=density.dense[i] if i>=0 else None,witness2_m=density.dense[j] if j>=0 else None,
             endpoint_checks=checks,**flags)
def data(source,idx):
    rec=table(source/'motions.csv')
    rec['group']=[('dates'if s in ('earlier','later')else s)for s in rec.split]
    rec['source']=idx
    return rec
flags=['valid','covers_all','one_candidate','covers_profile','includes_profile','met','combined','low_finite','precision_possible','interval','outer_interval']
def summarize(d,root):
    keys=['mesh_m','depth_m','group']
    assert (d.groupby(keys+['event']).size()==2).all()
    sums=[];pair=[]
    for key,g in d.groupby(keys+['event']):
        rec=dict(zip(keys+['event'],key))
        rec.update(station=g.station.iloc[0],lo_pct=g.same_lo_pct.max(),hi_pct=g.upper_pct.min(),
                   outer_lo_pct=g.outer_lo_pct.max(),both_feasible=int(g.same_lo_pct.max()<min(100,g.upper_pct.min())),
                   outer_feasible=int(g.outer_lo_pct.max()<min(100,g.upper_pct.min())))
        for name in flags:rec[name]=int(g[name].min())
        assert rec['combined']<=rec['both_feasible']<=rec['interval']
        pair.append(rec)
    pairs=output(root/'events.csv',pair)
    for (mesh,depth),z in d.groupby(['mesh_m','depth_m']):
        u=pairs[(pairs.mesh_m==mesh)&(pairs.depth_m==depth)]
        for label,block in [('all',z),*list(z.groupby('group')),('nondev',z[z.group!='development']),
               ('without_KUZ',z[(z.group=='new')&(z.station!='KUZ')])]:
            matched=u[u.event.isin(block.event)]
            rec=dict(mesh_m=mesh,depth_m=depth,group=label,n=len(block),events=len(matched),
                     station_count=block.station.nunique(),median_worst_pct=block.worst_pct.median(),
                     median_shrink_valid=block.shrink_pct.median(),median_upper_pct=block.upper_pct.median(),
                     max_lower_pct=block.same_lo_pct.max(),min_upper_pct=block.upper_pct.min(),
                     both_feasible=matched.both_feasible.sum(),both_outer_feasible=matched.outer_feasible.sum())
            assert len(matched)*2==len(block)
            for name in flags:
                rec[name]=block[name].sum();rec['both_'+name]=matched[name].sum()
            for i in [1,2,3]:rec['failure_'+str(i)]=sum(block.reason==i)
            sums.append(rec)
    q=output(root/'summary.csv',sums)
    ix=['event','group','station','b_m','mesh_m']
    m=d[d.depth_m==2.5].merge(d[d.depth_m==6],on=ix,validate='one_to_one',suffixes=('_short','_six'))
    m['common']=m.valid_short.astype(bool)&m.valid_six.astype(bool)
    m['paired_shrink_pp']=m.shrink_pct_short-m.shrink_pct_six
    assert (m.paired_shrink_pp.notna()==m.common).all()
    cols=ix+['common','paired_shrink_pp']+[x+'_'+y for x in ['shrink_pct','covers_all','one_candidate','covers_profile','interval','combined','met']for y in ['short','six']]
    output(root/'paired.csv',m[cols])
    summary=[]
    for mesh,t in m.groupby('mesh_m'):
        for name,s in [('all',t),*list(t.groupby('group')),('nondev',t[t.group!='development'])]:
            a=s[s.common].paired_shrink_pp
            b=s[s.common].groupby('event').paired_shrink_pp.agg(['size','min','max','mean'])
            v=b[b['size']==2]
            h=dict(mesh_m=mesh,group=name,n=len(s),common=len(a),short_wins=(a>0).sum(),ties=(a==0).sum(),
                   paired_min=a.min(),paired_median=a.median(),paired_max=a.max(),both_valid=len(v),both_wins=(v['min']>0).sum())
            for k in ['covers_all','one_candidate','met','combined','interval']:
                a1=s[k+'_short'];a2=s[k+'_six']
                h.update({k+'_short_only':sum(a1>a2),k+'_six_only':sum(a2>a1),k+'_both':sum((a1+a2)==2)})
            summary.append(h)
    output(root/'contrasts.csv',summary)
    ids=['event','group','b_m','depth_m']
    a=d[d.mesh_m==.5].merge(d[d.mesh_m==.25],on=ids,suffixes=('_a','_b'),validate='one_to_one')
    for k in flags:a[k+'_flip']=abs(a[k+'_a']-a[k+'_b'])
    a['change_worst_pp']=a.worst_pct_b-a.worst_pct_a
    a['finer_change_target_pct']=100*(a.finer_target_b/a.target_b-1)
    output(root/'mesh.csv',a[ids+['change_worst_pp','finer_change_target_pct']+[k+'_flip'for k in flags]])
    print(q[(q.mesh_m==.5)&(q.group.isin(['evaluation','new','dates']))][['group','depth_m','n','met','covers_all','one_candidate','covers_profile','interval','combined','both_feasible']].to_string(index=False))
def run(pilot):
    ctx=configure()
    place=out/'joint'/('pilot'if pilot else'all')
    place.mkdir(parents=True,exist_ok=True)
    prev=out/'dynamic_transfer/all';assert load_json(prev/'inverse.json')['complete']
    if not pilot:assert load_json(out/'joint/pilot/status.json')['complete']
    prior=table(prev/'decisions.csv')
    prior=prior[(prior.rule=='both')&(prior.floor_pct==.1)].set_index(['event','group','b_m','depth_m'])
    allrec=pd.concat([data(p,i)for i,p in enumerate(events)],ignore_index=True)
    assert len(allrec)==59 and allrec.station.nunique()==51 and allrec.event.is_unique
    rec=allrec[allrec.event.isin(CFG['pilot'])]if pilot else allrec
    margins=table(prev/'margins.csv')
    assert margins.n.eq(18).all() and np.array_equal(margins.depth_m.values,ts.depths)
    dep=[home/q for q in ['cohorts.py','transfer_study.py','dynamic_budget.py','density.py','reading_limit.py']]+[Path(__file__),
       prev/'margins.csv',prev/'decisions.csv',out/'density/all/profiles.csv']+[p/'histories.csv'for p in events+[out/'fine']]
    settings=dict(study=ctx['key'],pilot=pilot,hashes={p.relative_to(home).as_posix():filehash(p)for p in dep})
    dump_json(place/'status.json',dict(complete=False,settings=settings))
    profiles=table(out/'density/all/profiles.csv')
    np.testing.assert_allclose(profiles.interface_m,density.dense,atol=1e-13,rtol=0)
    op,H=density.transfer(density.dense,profiles[['k1','k2','k3']].values,.5)
    assert np.max(abs(H/density.pile.head(80)-1))<1e-7
    sections=[];summ=[];tested=0
    for mesh in [.5,.25]:
        for b in [5,8]:
            for n,e in enumerate(rec.itertuples()):
                fromset=names[e.source]if mesh==.5 else 'refined'
                tag=dict(event=e.event,group=e.group,station=e.station,b_m=b,mesh_m=mesh)
                h,y=ts.getdata(e,fromset,b)
                X,T,sig,z,z2,err=ts.recovery(h,y,op)
                assert min(T)>0 and X.min()>0 and err<1e-9
                ref=float(X[1,::64].max());idx=0 if b==5 else len(T)-1
                sections.append(pd.DataFrame(dict(**tag,interface_m=density.dense,target=T,d2p5=X[0],d6=X[1],d19p5=X[2],d20=X[3])))
                for j,row in enumerate(margins.itertuples()):
                    dep_m=float(row.depth_m)
                    c=classify(X[j],T,sig[j],z,row.signal,row.target,.001*ref,idx,deep=pilot or n%17==0)
                    if (e.event,fromset,b,dep_m)in prior.index:
                        prevcase=prior.loc[(e.event,fromset,b,dep_m)];tested+=1
                        for col in ['valid','worst_pct','covers_all','covers_profile','shrink_pct','includes_profile']:
                            np.testing.assert_allclose(c[col],float('nan' if prevcase[col]=='' else prevcase[col]),atol=2e-9,rtol=1e-9,equal_nan=True)
                    summ.append(dict(**tag,depth_m=dep_m,signal=sig[j],target=z,finer_target=z2,
                      reference=ref,signal_margin=row.signal,target_margin=row.target,scalar_err=err,
                      bias_x=abs(sig[j]/X[j,idx]-1),bias_t=abs(z/T[idx]-1),**c))
            print('Grid',mesh,'interface',b,'events',n+1,'checks',tested,stamp(),flush=True)
    assert len(summ)==len(rec)*16 and tested==(32 if pilot else 448)
    d=output(place/'decisions.csv',summ)
    output(place/'library.csv',pd.concat(sections,ignore_index=True))
    if not pilot:summarize(d,place)
    dump_json(place/'status.json',dict(complete=True,settings=settings,n=len(d),against_previous=tested,
           inverse_checks=int(d.endpoint_checks.sum()),time=stamp()))
if __name__=='__main__':
    if '--test'in sys.argv:test()
    else:run('--pilot'in sys.argv)
