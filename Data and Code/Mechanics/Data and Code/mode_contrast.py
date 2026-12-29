import cache_guard
from study import *
import base,transient,assessment
from scipy.linalg import expm
main=home/'production/results/main'
out=home/'results/modal'
def inputs():
    for folder in [home/'input',home/'external/dates']:
        tab=table(folder/'selection.csv')
        for r in tab[tab['filter']=='retained'].sort_values('date').itertuples():
            old=base.IN
            try:base.IN=folder;v=base.read_motion(r)
            finally:base.IN=old
            yield v
def oscillator(w,zeta,ag,dt):
    s=np.zeros(2)
    u=np.zeros(len(ag))
    H=expm(dt*np.array([[0.,1.,0.,0.],[-w*w,-2*zeta*w,-1.,0.],[0.,0.,0.,1.],[0.,0.,0.,0.]]))
    for i in range(1,len(u)):
        s=H[:2,:2]@s+H[:2,2]*ag[i-1]+H[:2,3]*((ag[i]-ag[i-1])/dt)
        u[i]=s[0]
    return u
def spectra(data):
    rows=[];tests=[]
    T=np.sort(np.unique(np.r_[np.geomspace(.05,10,121),.2,1.,4.5]))
    w=2*np.pi/T
    for count,(m,g) in enumerate(data):
        ag,dt=transient.ground(g,m['dt_s'],1,CFG['tail_s'])
        for z in [.02,.05]:
            X=transient.modal(ag,dt,w,np.ones_like(w),z)
            if count==0:
                for tp in (.2,1.,4.5):
                    ix=np.where(T==tp)[0][0];v=oscillator(w[ix],z,ag,dt)
                    err=abs(X[ix]-v).max()/abs(v).max()
                    tests.append(dict(event=m['event'],T_s=tp,zeta=z,relative_error=err))
                    assert err<1.e-7
            y=abs(X).max(axis=1)*w*w/G
            for t,x in zip(T,y):
                rows.append(dict(event=m['event'],split=m['split'],period_s=t,damping=z,
                    pga_g=m['pga_g'],Sa_g=x,amplification=x/m['pga_g']))
            del X
    output(out/'spectra.csv',rows);output(out/'oscillator.csv',tests)
def stresses(x):
    y=x.reshape(-1,3,x.shape[-1])
    return (abs(y[:,0])+np.hypot(y[:,1],y[:,2])).max()
def examine(f,m,g):
    w=f['om'];a=f['F'][:,1];low=w<.6*(2*np.pi);assert low.sum()==2
    ag,dt=transient.ground(g,m['dt_s'],1,CFG['tail_s'])
    t0=time.perf_counter()
    V=transient.modal(ag,dt,w,a,CFG['damping'])
    mat=f['meas'][:3,1]
    z=mat@V;v=mat[:,low]@V[low]
    ma=np.zeros(3);r=f['stress'];l=r[:,low]
    for i in range(0,V.shape[1],4096):
        u=V[:,i:i+4096];s=r@u;t=l@u[low]
        ma=np.maximum(ma,[stresses(s),stresses(t),stresses(s-t)])
    rows=[]
    for key,x,pk in zip(('total','pair','rest'),(z,v,z-v),ma):
        peaks=abs(x).max(axis=1)
        rows.append(dict(event=m['event'],station=m['station'],axis='Y',split=m['split'],model=f['meta']['label'],
                    band=key,D=peaks[0],R=peaks[1],J=peaks[2],peak_MPa=pk,critical_g=m['pga_g']*FY/pk,
                    pga_g=m['pga_g'],f2=w[1]/(2*np.pi),f3=w[2]/(2*np.pi)))
    t1=time.perf_counter()
    upper,rss,modal_peaks=measures(r,V)
    elapsed=time.perf_counter()-t1
    assert upper.max()>=ma[0]*(1-1.e-10)
    rows[0].update(sum_MPa=upper.max(),rss_MPa=rss.max(),combination_s=elapsed,modes=len(w),
                   peak_mode_MPa=modal_peaks.max(),mode=int(modal_peaks.argmax()%len(w))+1,
                   rss_member=int(f['keys'][rss.argmax()][0]),rss_end=int(f['keys'][rss.argmax()][1]))
    return rows,time.perf_counter()-t0
def compare(z):
    stamps=[];preds=[];fits=[]
    for meas,stress in [('total','total'),('pair','total'),('rest','total'),('pair','pair'),('rest','rest')]:
        a=z[z.band==meas].copy().drop(columns=['peak_MPa','critical_g'])
        b=z[z.band==stress][['event','model','critical_g']]
        a=a.merge(b,on=['model','event'],validate='one_to_one')
        tr=a[a.split=='development'].copy()
        tr['D_static']=tr.D;tr['J_static']=tr.J

        keep=[]
        for model,t in tr.groupby('model'):
            for feature in 'DRJ':
                value=np.median(np.log(t[feature]*t.critical_g/t.pga_g))
                fits.append(dict(model=model,proxy_band=meas,stress_band=stress,method=feature,
                          threshold=np.exp(value),n=len(t)))
                for q in a[(a.split!='development')&(a.model==model)].itertuples():
                    pred=np.exp(value)*q.pga_g/getattr(q,feature)
                    keep.append(dict(event=q.event,split=q.split,model=model,proxy_band=meas,stress_band=stress,
                         method=feature,true_g=q.critical_g,pred_g=pred,abs_log=abs(np.log(pred/q.critical_g))))
        d=pd.DataFrame(keep);preds.extend(keep)
        for group,dat in [('initial',d[d.split=='evaluation']),('added',d[d.split!='evaluation'])]:
            p=dat.groupby(['event','method']).abs_log.mean().unstack('method')
            rng=np.random.default_rng(CFG['seed'])
            indices=rng.integers(0,len(p),(CFG['bootstrap'],len(p)))
            for k,r in [('J','D'),('J','R'),('R','D')]:
                v=(p[k]-p[r]).to_numpy()
                lo,hi=np.quantile(v[indices].mean(axis=1),[.025,.975])
                stamps.append(dict(group=group,n=len(p),proxy_band=meas,stress_band=stress,method=k,reference=r,
                         mean_abs_log=p[k].mean(),baseline=p[r].mean(),delta=v.mean(),low=lo,high=hi,wins=(v<0).sum()))
    output(out/'fits.csv',fits);p=output(out/'predictions.csv',preds)
    d=output(out/'contrasts.csv',stamps)
    full=pd.concat([pd.read_csv(q/'predictions.csv')for q in [main,home/'results/dates']])
    w=p[(p.proxy_band=='total')&(p.stress_band=='total')].merge(full[full.axis=='Y'],on=['event','model','method'])
    assert len(w)==465 and max(abs(w.pred_g_x/w.pred_g_y-1))<1.e-7
    print(d[(d.method=='J')&(d.reference=='D')][['group','proxy_band','stress_band','delta','low','high']])
def measures(r,V):
    a=r.reshape(-1,3,V.shape[0])
    q=np.maximum(V.max(1),-V.min(1))
    z=(abs(a[:,0,:])+np.hypot(a[:,1,:],a[:,2,:]))*q[None,:]
    upper=z.sum(axis=1);rss=np.linalg.norm(z,axis=1)
    return upper,rss,z
def synthetic():
    rng=np.random.default_rng(CFG['seed'])
    for n in (1,2,5,12,50):
        r=rng.normal(size=(21,n))
        V=rng.normal(size=(n,360))
        upper,rss,z=measures(r,V)
        assert (upper+1e-13>=rss).all() and upper.max()+1e-12>=stresses(r@V)
        for j in range(n):
            w=(r[:,j:j+1]@V[j:j+1]).reshape(-1,3,V.shape[1])
            np.testing.assert_allclose(z[:,j],(abs(w[:,0])+np.hypot(w[:,1],w[:,2])).max(1),rtol=1e-12)
        if n==1:assert abs(upper.max()-stresses(r@V))<1e-12
    print('Single mode equality and all-mode bounds verified')
def mainrun():
    import cohorts,cache_guard
    if '--test'in sys.argv:synthetic();return
    small='--pilot'in sys.argv
    ctx=configure()
    src=home/'results'
    d=src/'amplitude'/('pilot'if small else'all')
    d.mkdir(exist_ok=True,parents=True)
    assert load_json(main/'completed.json')['key']==ctx['key']
    if not small:assert load_json(d.parent/'pilot/completed.json')['complete']
    sources=[main]if small else [main,src/'dates',src/'new']
    assert all(load_json(g/'completed.json')['complete']for g in sources)
    params=dict(pilot=small,core=ctx['key'],entries={p.relative_to(home).as_posix():filehash(p)for p in
                  [Path(__file__),home/'cohorts.py',home/'new_records.py',home/'cache_guard.py']+
                  [g/q for g in sources for q in ['completed.json','demands.csv','motions.csv']]})
    key=hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()
    cache=Path(tempfile.gettempdir())/'jacket_records'/key;cache.mkdir(parents=True,exist_ok=True)
    dump_json(d/'completed.json',dict(key=key,complete=False))
    start=time.perf_counter()
    data=[]
    for s in (['pilot']if small else ['initial','dates','new']):data.extend(cohorts.motions(s).values())
    assert len(data)==(4 if small else 59)and len(set(m['event']for m,g in data))==len(data)
    if not small:
        out.mkdir(exist_ok=True,parents=True)
        spectra([x for x in data if x[0]['split']!='new'])
        print('Spectra checked',time.perf_counter()-start)
    rows=[];cost=[]
    for model in CFG['primary']:
        t0=time.perf_counter()
        f=frame.solve_structure(model,CFG)
        build_s=time.perf_counter()-t0
        for m,g in data:
            q=cache/(model+'_'+m['event']+'.json')
            was=cache_guard.signed(q,key)
            if was:x=load_json(q)
            else:
                r,s=examine(f,m,g)
                x=dict(rows=r,elapsed=s)
                t=q.with_suffix('.part');dump_json(t,x);t.replace(q);cache_guard.attach(q,key)
            rows.extend(x['rows'])
            cost.append(dict(event=m['event'],model=model,seconds=x['elapsed'],assembly_s=build_s,cached=int(was)))
        print(model,'finished',time.perf_counter()-start,flush=True)
    tm=output(d/'costs.csv',cost);z=output(d/'contributions.csv',rows)
    original=pd.concat([table(p/'demands.csv')for p in sources],ignore_index=True)
    u=z[z.band=='total'].merge(original[original.axis=='Y'],on=['event','model'],validate='one_to_one')
    assert len(u)==len(data)*5
    diff={k:max(abs(u[k+'_x']/u[k+'_y']-1)) for k in ('D','J','R','peak_MPa')}
    assert max(diff.values())<1.e-7 and np.all(u.sum_MPa>=u.peak_MPa_y*(1-1.e-10))
    if not small:

        a=z[z.split!='new'].copy()
        ids=set(a.event)
        output(out/'costs.csv',tm[tm.event.isin(ids)][['event','model','seconds']])
        output(out/'contributions.csv',a)
        assert len(a)==600
        compare(a)
        dump_json(out/'completed.json',dict(key=key,complete=True,diff=diff,finished=stamp()))
    dump_json(d/'completed.json',dict(key=key,settings=params,seconds=time.perf_counter()-start,complete=True,diff=diff,finished=stamp()))
if __name__=='__main__':mainrun()
