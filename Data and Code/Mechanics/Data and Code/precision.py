from study import *
import itertools
source=home/'results/density/all';dest=home/'results/precision'
levels=np.arange(9)*.0025
target=.01
def bound(Y,T,ref,tau,eps):
    assert (Y>0).all()and(T>0).all()and ref>0
    i,j=np.triu_indices(len(T),1)
    use=abs(T[i]-T[j])>tau*(T[i]+T[j])
    p=i[use];q=j[use]
    if not len(p):return np.full((len(Y),len(eps),3),[np.inf,-1,-1])
    sol=np.zeros((len(Y),len(eps),3))
    for n,y in enumerate(Y):
        a=y[p];b=y[q];x=abs(a-b);c=a+b
        for k,u in enumerate(eps):
            v=x-u*c;ii=v.argmin()
            sol[n,k]=v[ii]/(2*ref),p[ii],q[ii]
    return sol
def test():
    rng=np.random.default_rng(CFG['seed'])
    for n in [2,3,4,13,27]:
        for trial in range(8):
            t=np.exp(rng.uniform(-.08,.08,n));y=np.exp(rng.uniform(-.5,.5,(5,n)))
            for eps in (0,.005,.01,.02):
                ans=bound(y,t,1,target,[eps])[:,0,0]
                for a,c in zip(y,ans):
                    w=[(max(a[i],a[j])*(1-eps)-min(a[i],a[j])*(1+eps))/2
                         for i,j in itertools.combinations(range(n),2)if abs(t[i]-t[j])/(t[i]+t[j])>target]
                    if w:assert abs(c-min(w))<1e-12
                    else:assert np.isinf(c)
                    for v in [0,.001,.002,.01,.02,.04]:
                        allowed=all((abs(t[i]-t[j])/(t[i]+t[j])<=target or max(a[i],a[j])*(1-eps)-v>min(a[i],a[j])*(1+eps)+v)
                                 for i,j in itertools.combinations(range(n),2))
                        assert bool(v<c)==allowed
    q=bound(np.array([[1.,3.],[1.,1.]]),np.array([1.,2.]),1.,.25,[0.,.5])
    assert q[0,0,0]==1 and q[1,0,0]==0 and q[0,1,0]==0 and q[1,1,0]<0
    print('Interval limits and closed-boundary checks passed')
def run(pilot=False):
    ctx=configure()
    checker=load_json(source/'completed.json')
    assert checker['complete']and checker['events']==40
    scope=dest/('pilot' if pilot else 'all');scope.mkdir(parents=True,exist_ok=True)
    depends={p.relative_to(home).as_posix():filehash(p)for p in [source/'envelopes.csv',source/'pairs.csv',Path(__file__)]}
    key=hashlib.sha256(json.dumps([ctx['key'],depends],sort_keys=True).encode()).hexdigest()
    dump_json(scope/'completed.json',dict(key=key,complete=False))
    tab=pd.read_csv(source/'envelopes.csv',dtype={'event':str},float_precision='round_trip')
    pairs=pd.read_csv(source/'pairs.csv',dtype={'event':str},float_precision='round_trip')
    rows=[];control=[];tm=time.perf_counter()
    for e,g in tab.groupby('event',sort=False):
        if pilot and e not in CFG['pilot']:continue
        u=pairs[(pairs.profiles==769)&(pairs.event==e)].sort_values('depth_m')
        assert len(u)==82 and len(g)==769 and u.reference.nunique()==1
        split=u.split.iloc[0]
        if pilot:assert split=='development'
        ref=u.reference.iloc[0]
        y=g[[f'signal_z{i:02d}'for i in range(41)]].values.T;t=g.target_MNm.values
        b=g.interface_m.values
        lim=bound(y,t,ref,target,levels)
        for alpha in [0,.1]:
            x=u[u.floor_pct==alpha]
            agree=(lim[:,4,0]>alpha/100)==(x.radius_pct.values<=100*target)
            assert len(agree)==41 and agree.all()
            control.append(dict(event=e,floor_pct=alpha,n=len(agree),match=int(agree.sum())))
        for i,z in enumerate(lim):
            for j,(w,m,n) in enumerate(z):
                k,h=int(m),int(n)
                assert k>=0 and h>=0 and abs(t[k]-t[h])>target*(t[k]+t[h])
                rows.append(dict(event=e,split=split,depth_m=i/2,relative_pct=100*levels[j],
                    critical_floor_pct=100*w,target_pct=100*target,reference_MNm=ref,
                    low_b_m=b[k],high_b_m=b[h],signal_1_MNm=y[i,k],signal_2_MNm=y[i,h],
                    t1_MNm=t[k],t2_MNm=t[h],radius_pct=100*abs(t[k]-t[h])/(t[k]+t[h])))
    d=output(scope/'frontier.csv',rows)
    assert len(d)==(4 if pilot else 40)*41*9
    output(scope/'inverse_check.csv',control)
    z=d[d.split.isin(['earlier','later'])].copy();z['split']='added'
    df=pd.concat([d,z],ignore_index=True)
    stat=df.groupby(['split','depth_m','relative_pct'],as_index=False).agg(n=('event','size'),
        critical_min=('critical_floor_pct','min'),median=('critical_floor_pct','median'),
        feasible_at_zero=('critical_floor_pct',lambda x:int(sum(x>0))),
        feasible_at_floor=('critical_floor_pct',lambda x:int(sum(x>.1))))
    output(scope/'envelopes.csv',stat)
    if not pilot:
        chosen=[]
        for ep,g in stat[stat.split=='development'].groupby('relative_pct'):
            best=g.sort_values(['critical_min','median','depth_m'],ascending=[False,False,True]).iloc[0]
            sel=stat[(stat.relative_pct==ep)&stat.depth_m.isin([2.5,6.,19.5,20.,best.depth_m])].copy()
            sel['selected']=(sel.depth_m==best.depth_m).astype(int)
            chosen.append(sel)
        opts=output(scope/'selection.csv',pd.concat(chosen,ignore_index=True))
        print(opts[(opts.relative_pct==1)&opts.split.isin(['development','evaluation','added'])].to_string(index=False))
    dump_json(scope/'completed.json',dict(complete=True,key=key,deps=depends,n=len(d),s=time.perf_counter()-tm,date=stamp()))
    print(len(d),sum(t['match']for t in control),'agreements',flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    test()
    if '--test' not in sys.argv:run('--pilot' in sys.argv)

