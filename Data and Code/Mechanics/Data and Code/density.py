import cache_guard
from study import *
import transient,base,pile
from scipy.optimize import root
import gc
work=home/'results/density'
main=home/'production/results/main'
dense=5+np.arange(769)/256
depths=np.arange(41)*.5
def head_sweep(ks,b):
    T=np.zeros((2,2))
    for k,h,count in ((ks[2],65-b,10),(ks[1],b-2,1),(ks[0],2.,1)):
        p=pile.propag(float(k),float(h/count))
        for i in range(count):
            f=p[2:]+T@p[:2]
            T=np.linalg.solve(f[:,2:],f[:,:2])
    return T
def match(b):
    a=pile.head(80)
    low=min(7,int(b));w=b-low
    start=np.log((1-w)*pile.spec(80,low)+w*pile.spec(80,low+1))
    def res(x):
        return (head_sweep(np.exp(x),b)/a-1)[[0,0,1],[0,1,1]]
    sol=root(res,start,tol=1e-11)
    assert abs(res(sol.x)).max()<1e-8
    return np.exp(sol.x)
def transfer(b,ks,ds):
    n=len(b);m=int(65/ds);x=np.arange(n)
    assert m*ds==65 and (2/ds)%1==0
    j=np.floor(b/ds).astype(int);shaft=(b-ds*j)
    def blocks(z,h):
        return np.stack([pile.propag(float(k),float(d))for k,d in zip(z,np.broadcast_to(h,z.shape))])
    f1,f2,f3=(blocks(k,ds)for k in ks.T)
    cut=blocks(ks[:,2],ds-shaft)@blocks(ks[:,1],shaft)
    T=np.zeros((n,m+1,2,2));inc=np.zeros((n,m,2,2))
    for i in range(m-1,-1,-1):
        if i<2/ds:p=f1
        elif i<5/ds:p=f2
        elif i>8/ds:p=f3
        else:p=np.where((i<j)[:,None,None],f2,np.where((i>j)[:,None,None],f3,cut))
        f=p[:,2:]+T[:,i+1]@p[:,:2]
        T[:,i]=np.linalg.solve(f[:,:,2:],f[:,:,:2])
        inc[:,i]=p[:,:2,:2]-p[:,:2,2:]@T[:,i]
    u=np.zeros_like(T);u[:,0]=np.eye(2)
    for i in range(m):u[:,i+1]=inc[:,i]@u[:,i]
    return -(T@u)[:,:,1,:],T[:,0]
def build(ids):
    b=dense[ids];ks=np.stack([match(x)for x in b])
    assert np.all(np.diff(ks,axis=1)>0) and (ks>0).all()
    op,H=transfer(b,ks,.125)
    scale=pile.head(80)
    residual=np.max(abs(H/scale-1),axis=(1,2))
    err=np.max(abs(H-np.array([head_sweep(k,p)for k,p in zip(ks,b)]))/abs(scale),axis=(1,2))
    assert residual.max()<1e-7 and err.max()<1e-7
    ix=np.unique(np.r_[0,len(b)-1,np.arange(1,len(b),max(1,len(b)//17))])
    z,h=transfer(b[ix],ks[ix],.0625)
    conj=np.max(abs(z[:,::2]-op[ix]))/np.max(abs(op[ix]))
    assert conj<1e-8
    old=pd.read_csv(main/'recovery.csv')
    ref=np.stack([g[['M1','M2']].values for _,g in old[old.family==80].groupby('b_m')])
    common=ids%64==0
    diff=abs(op[common]-ref[ids[common]//64]).max()/abs(ref).max()
    assert diff<1e-7
    return op,pd.DataFrame(dict(interface_m=b,k1=ks[:,0],k2=ks[:,1],k3=ks[:,2],Krel=residual,layer_error=err)),dict(old_operator=diff,grid_halving=conj,max_residual=residual.max())
def envelope(hist,op,nb=96):

    X=np.concatenate([hist[:2],hist[2:]],axis=1)
    eig,Q=np.linalg.eigh(X@X.T)
    sig=np.maximum(eig, max(np.max(eig)*1e-14,1e-300))**.5
    B=Q*sig
    invB=Q.T/sig[:,None]
    tx,rx=invB@hist[:2];ty,ry=invB@hist[2:]
    d0=tx**2+ty**2;d1=rx**2+ry**2
    c=.5*(d0+d1);u=.5*(d0-d1);v=tx*rx+ty*ry
    a=op.reshape(-1,2)@B
    keys=np.mod(np.arctan2(a[:,1],a[:,0])/np.pi,1)
    ind=np.minimum((keys*nb).astype(int),nb-1)
    pad=np.hypot(u,v)*(np.pi/nb)+64*np.finfo(float).eps*max(1e-300,c.max())
    ix=np.argsort(ind);boundary=np.r_[0,np.cumsum(np.bincount(ind,minlength=nb))]
    h=np.stack([tx,rx,ty,ry])
    z=np.zeros(len(ind));seq=[]
    for k in range(nb):
        r=ix[boundary[k]:boundary[k+1]]
        if not len(r):continue
        ang=2*np.pi*(k+.5)/nb
        center=c+u*np.cos(ang)+v*np.sin(ang)
        keep=np.nonzero(center+pad>=(center-pad).max())[0]
        seq.append(len(keep))
        l=h[:,keep]
        for start in range(0,len(keep),320):
            p=l[:,start:start+320];x=a[r]
            now=(x@p[:2])**2+(x@p[2:])**2
            z[r]=np.maximum(z[r],now.max(axis=1))
    return np.sqrt(z).reshape(op.shape[:-1]),max(seq)
def scalar_check(h,a,z):
    scale=np.max(z);err=0.
    for i in range(0,len(a),8):
        op=a[i:i+8]
        v=np.hypot(op@h[:2],op@h[2:]).max(axis=1)
        err=max(err,np.max(abs(v-z[i:i+8])))
    assert err/scale<1e-9
    return err/scale
def intervals(v,t,floor):
    import collections
    L=.99*v-floor;U=1.01*v+floor
    answer=[]
    for jj in range(len(v)):
        lo,hi=L[jj],U[jj]
        st=np.argsort(lo,kind='stable')
        a=collections.deque();b=collections.deque()
        best=0.;p=q=0
        for i in st:
            while a and hi[a[0]]<lo[i]:a.popleft()
            while b and hi[b[0]]<lo[i]:b.popleft()
            while a and t[a[-1]]>=t[i]:a.pop()
            while b and t[b[-1]]<=t[i]:b.pop()
            a.append(i);b.append(i)
            u,w=t[a[0]],t[b[0]]
            r=100*(w-u)/(w+u)
            if r>best:best,p,q=r,a[0],b[0]
        assert max(lo[p],lo[q])<=min(hi[p],hi[q])+1e-12
        answer.append((best,p,q))
    return answer
def brute(v,t,alpha):
    a,b=np.triu_indices(len(t),1)
    y=np.abs(t[b]-t[a])/(t[b]+t[a])*100
    return np.array([np.max(y*(abs(x[b]-x[a])<=.01*(x[b]+x[a])+2*alpha))for x in v])
def test():
    rs=np.random.default_rng(CFG['seed'])
    for n in [2,13,20,57,97]:
        for _ in range(8):
            v=np.round(rs.uniform(.1,.2,(41,n)),4)
            t=rs.uniform(.1,4.,n)
            for floor in [0.,.00023]:
                w=intervals(v,t,floor)
                assert max(abs(np.array([x[0]for x in w])-brute(v,t,floor)))<1e-9
    for t in [rs.normal(size=(4,1800)),np.repeat(rs.normal(size=(1,230)),4,axis=0)]:
        op=rs.normal(size=(13,39,2))
        peak,n=envelope(t,op)
        scalar_check(t,op.reshape(-1,2),peak.ravel())
    print('Checks passed for interval search and peak retrieval',flush=True)
def study_grid(pilot=False):
    run_start=time.perf_counter()
    ctx=configure()
    assert load_json(main/'completed.json')['key']==ctx['key']
    assert load_json(home/'results/measurement/completed.json')['complete']
    dest=work/('pilot' if pilot else 'all')
    dest.mkdir(exist_ok=True,parents=True)
    registry=[main/'histories.csv',home/'results/extension/expanded_pile_peaks.csv',home/'results/measurement/resolution.csv',
              home/'results/dates/fingerprint.json',home/'results/dates/histories.csv',home/'cohorts.py',Path(__file__)]
    first=table(home/'input/selection.csv');new=table(home/'external/dates/selection.csv')
    rec=pd.concat([first,new],ignore_index=True)
    rec=rec[rec['filter']=='retained'].copy().sort_values('date')
    if pilot:rec=rec[rec.event.isin(CFG['pilot'])]
    assert len(rec)==(4 if pilot else 40)
    if pilot:assert set(rec.split)=={'development'}
    fingerprint=dict(study=ctx['key'],dependencies={str(p.relative_to(home)):filehash(p)for p in registry})
    fingerprint['event_hashes']=dict(zip(rec.event,rec.sha256))
    key=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()
    dump_json(dest/'fingerprint.json',fingerprint)
    dump_json(dest/'completed.json',dict(key=key,complete=False))
    ix=np.arange(0,769,8 if pilot else 1)
    op,profiles,checks=build(ix)
    output(dest/'profiles.csv',profiles)
    print('Transfer',checks,len(ix),round(time.perf_counter()-run_start,2),flush=True)
    old=table(home/'results/extension/expanded_pile_peaks.csv')
    old=old[(old.family==80)&(old.axis=='Y')&(old['head']!=16)]
    past=table(home/'results/measurement/resolution.csv')
    B=dense[ix];ix13=ix%64==0
    obs=op[:,0:161:4,:]
    assert obs.shape==(len(B),41,2)
    rows=[];diag=[];direct=[];margins=[]
    bundle=[]
    cache=Path(tempfile.gettempdir())/'jacket_density'/key
    cache.mkdir(parents=True,exist_ok=True)
    for e in rec.itertuples():
        t0=time.perf_counter()
        target=cache/(e.event+'.npz')
        acquired=False
        if cache_guard.signed(target,key):
            with np.load(target,allow_pickle=False)as doc:
                assert str(doc['key'])==key
                Y=doc['Y'];T=doc['T'];nmax=int(doc['nmax']);trace=float(doc['trace']);hull=int(doc['samples'])
        else:
            import cohorts
            folder=home/'results/dates'if e.split in ('earlier','later')else main
            with np.load(cohorts.history(folder,'K80',e.event),allow_pickle=False)as doc:h=doc['head']
            T=np.zeros(len(B));nmax=0;trace=0.;hull=h.shape[1]
            for j in range(3):
                u=h[4*j:4*j+4];a=obs if j==0 else op
                z,n=envelope(u,a)
                nmax=max(nmax,n)
                if j:np.maximum(T,z.max(axis=1),out=T)
                else:Y=z.T.copy()

                ids=np.linspace(0,z.size-2,13,dtype=int)
                trace=max(trace,scalar_check(u,a.reshape(-1,2)[ids],z.ravel()[ids]))
            temp=target.with_suffix('.tmp.npz')
            np.savez(temp,key=key,Y=Y,T=T,nmax=nmax,trace=trace,samples=hull)
            temp.replace(target);cache_guard.attach(target,key)
            acquired=True
        assert np.isfinite(Y).all() and np.isfinite(T).all() and min(Y.ravel())>0 and min(T)>0
        scale=float(Y[12,ix13].max())
        info=dict(event=e.event,station=e.station,split=e.split)
        diff=0.;search=0.;again=0.
        if e.split in ('development','evaluation'):
            pk=old[old.event==e.event].groupby('b_m').peak_MNm.max().values
            diff=float(abs(T[ix13]/pk-1).max())
            assert diff<1.e-6
        if not pilot:
            dat={'event':np.repeat(e.event,len(B)),'interface_m':B,'target_MNm':T}
            dat.update({f'signal_z{j:02d}':v for j,v in enumerate(Y)})
            bundle.append(pd.DataFrame(dat))
        for alpha in (0.,.1):
            floor=scale*alpha/100
            prev=np.zeros(41)
            for n in [13,25,49,97]+([] if pilot else [193,385,769]):
                sub=np.arange(0,len(B),(len(B)-1)//(n-1))
                y=Y[:,sub];t=T[sub];b=B[sub]
                assert len(sub)==n
                ans=intervals(y,t,floor)
                r=np.array([m[0]for m in ans])
                assert np.all(r>=prev-1e-10)
                if n<100:
                    search=max(search,float(abs(r-brute(y,t,floor)).max()))
                    assert search<1.e-9
                elif n==769 and e.event in ('2013p124917','3528839'):
                    search=max(search,float(abs(r[[12,39]]-brute(y[[12,39]],t,floor)).max()))
                    assert search<1.e-9
                if n==13 and e.split in ('development','evaluation'):
                    ref=past[(past.event==e.event)&(past.floor_pct==alpha)].sort_values('depth_m')
                    again=max(again,float(abs(ref.radius_pct.values-r).max()))
                    assert again<1e-6
                for j,(v,p,q) in enumerate(ans):
                    l=max(y[j,p],y[j,q])*.99-floor
                    h=min(y[j,p],y[j,q])*1.01+floor
                    rows.append(dict(**info,floor_pct=alpha,profiles=n,depth_m=depths[j],radius_pct=v,
                      increase_pp=v-prev[j],before_pct=100*np.ptp(t)/(max(t)+min(t)),
                      b_low=b[p],b_high=b[q],target_low=t[p],target_high=t[q],reading_low=y[j,p],reading_high=y[j,q],
                      overlap_min=l,overlap_max=h,reference=scale))
                prev=r
        diag.append(dict(**info,samples=hull,retained_max=nmax,peak_relative=trace,reference_peak=diff,
            reference_radius_pp=again,search_pp=search))
        print(e.event,len(rows),round(time.perf_counter()-t0,3),'s',nmax,acquired,flush=True)
    if bundle:output(dest/'envelopes.csv',pd.concat(bundle,ignore_index=True))
    results=output(dest/'pairs.csv',rows);output(dest/'accuracy.csv',diag)
    assert len(results)==len(rec)*41*2*(4 if pilot else 7)
    tags=['floor_pct','profiles','depth_m']
    metrics=dict(n=('radius_pct','size'),worst=('radius_pct','max'),median=('radius_pct','median'),
           mean=('radius_pct','mean'),zero=('radius_pct',lambda x:int(sum(x==0))),
           last_max_change=('increase_pp','max'),last_median_change=('increase_pp','median'))
    stat=results.groupby(['split',*tags],as_index=False).agg(**metrics)
    if not pilot:
        extra=results[results.split.isin(['earlier','later'])].copy()
        extra['split']='added'
        stat=pd.concat([stat,extra.groupby(['split',*tags],as_index=False).agg(**metrics)],ignore_index=True)
        rows2=[]
        for (f,n),g in stat[stat.split=='development'].groupby(tags[:2]):
            best=g.sort_values(['worst','median','depth_m']).iloc[0]
            for depth in sorted(set([6.,19.5,best.depth_m])):
                for sp in ['development','evaluation','added']:
                    r=stat[(stat.split==sp)&(stat.depth_m==depth)&(stat.floor_pct==f)&(stat.profiles==n)].iloc[0]
                    rows2.append(dict(**r.to_dict(),selected=int(depth==best.depth_m)))
        output(dest/'fixed_positions.csv',rows2)
    output(dest/'summary.csv',stat)
    dump_json(dest/'completed.json',dict(key=key,complete=True,checks=checks,total_s=time.perf_counter()-run_start,
                                        events=len(rec),entries=len(results),date=stamp()))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    test()
    if '--test' not in sys.argv:study_grid('--pilot' in sys.argv)

