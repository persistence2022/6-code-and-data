import cache_guard
from pathlib import Path
import sys,os,tempfile,gc
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'));sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
from base import *
from study import configure
import frame,transient,assessment
from scipy.linalg import solve
def gravity_root(g0,vals):
    n,y,z=vals[:,0],vals[:,1],vals[:,2]
    xg,yg,zg=[g0[:,j,None]for j in range(3)]
    signed=abs(n)+np.hypot(y,z)
    ref=signed.max()/FY
    assert np.all(abs(xg)+np.hypot(yg,zg)<FY)
    c=n*n-y*y-z*z
    db=yg*y+zg*z
    best=0.; loc=(-1,-1)
    for s in (-1,1):
        B=FY-s*xg;A=B**2-yg**2-zg**2
        p=B*s*n+db
        disc=p*p-A*c
        r=(p+np.sqrt(np.maximum(disc,0)))/A
        r[(disc<0)|(r*B-s*n<0)]=0.
        k=np.unravel_index(np.argmax(r),r.shape)
        if r[k]>best:best=r[k];loc=k
    i,j=loc
    if best>1e-12:
        v=g0[i]+vals[i,:,j]/best
        assert abs(abs(v[0])+np.hypot(v[1],v[2])-FY)<1.e-5
    return best,loc,ref
def calc(f,m,g,zeta,gravity=None):
    w=f['om'];k=f['F'][:,1];ev=m['event'];model=f['meta']['label']
    ag,dt=transient.ground(g,m['dt_s'],1,CFG['tail_s'])
    V=transient.modal(ag,dt,w,k,zeta)
    r=f['meas'][:,1]@V
    peaks=np.abs(r).max(axis=1)
    pga=m['pga_g']; smax=0.;id0=-1;p0=-1;tmax=0.;GB=0.;eid=-1;igr=-1
    eligible=w/(2*np.pi)<.6
    rlow=f['meas'][:,1,eligible]@V[eligible]
    vlow=V[eligible]
    peaklow=0.
    for i in range(0,len(ag),4096):
        z=slice(i,min(i+4096,len(ag)))
        s1=(f['stress'][:,eligible]@vlow[:,z]).reshape(-1,3,V[:,z].shape[1])
        peaklow=max(peaklow,(abs(s1[:,0])+np.hypot(s1[:,1],s1[:,2])).max())
        s=(f['stress']@V[:,z]).reshape(-1,3,V[:,z].shape[1])
        mag=abs(s[:,0])+np.hypot(s[:,1],s[:,2]);mx=mag.max()
        if mx>smax:
            smax=mx;id0,p0=np.unravel_index(np.argmax(mag),mag.shape);p0+=i
        if gravity is not None:
            h,ij,base=gravity_root(gravity,s)
            assert abs(base-mx/FY)<1.e-8
            if h>GB:GB=h;eid=ij[0];igr=i+ij[1]
    row=dict(event=ev,station=m['station'],split=m['split'],axis='Y',model=model,zeta=zeta,pga_g=pga,
        critical_g=FY*pga/smax,member=int(f['keys'][id0,0]),end=int(f['keys'][id0,1]),peak_MPa=smax,
        peak_time=p0*dt,D=peaks[0],J=peaks[2],R=peaks[1],D_static=f['pushover'][1,0],J_static=f['pushover'][1,2])
    for j,nm in [(0,'D'),(2,'J')]:
        row[nm+'_low_rel']=abs(rlow[j]).max()/peaks[j]
        row[nm+'_residual_rel']=abs(r[j]-rlow[j]).max()/peaks[j]
    row['stress_low_rel']=peaklow/smax
    row['n_low']=int(eligible.sum())
    if gravity is not None:
        row.update(critical_gravity_g=pga/GB,gravity_member=int(f['keys'][eid,0]),gravity_end=int(f['keys'][eid,1]),
                   gravity_time_s=igr*dt,static_max_MPa=(abs(gravity[:,0])+np.hypot(gravity[:,1],gravity[:,2])).max())
    return row
def run():
    config=configure()
    key=hashlib.sha256((config['key']+filehash(__file__)).encode()).hexdigest()
    out=ROOT/'results'/'sensitivity';out.mkdir(exist_ok=True,parents=True)
    cache=Path(tempfile.gettempdir())/'jacket_damping'/key;cache.mkdir(parents=True,exist_ok=True)
    zd=load_json(ROOT/'production.json')['extra_damping']
    start=time.perf_counter();rows=[];times=[]
    events=[read_motion(r)for r in getmotions().itertuples()]
    rng=np.random.default_rng(CFG['seed']);a=rng.normal(size=(3,3,13))
    x,_,ref=gravity_root(np.zeros((3,3)),a);assert abs(x-ref)<1e-10
    for model in CFG['primary']:
        print('Starting',model,stamp(),flush=True)
        st=frame.structure(model,nf=CFG['subframes'],ns=CFG['pile_steps_m'],nt=CFG['tower_split'])
        grav=(st.stress@(st.R@solve(st.K,-G*st.P[:,2],assume_a='pos'))).reshape(-1,3)
        f=frame.modes(st,CFG['cut_hz']);del st;gc.collect()
        for i,(m,g)in enumerate(events):
            path=cache/(model+'_'+m['event']+'.json')
            if cache_guard.signed(path,key):data=load_json(path)
            else:
                t=time.perf_counter()
                calcrows=[calc(f,m,g,z,grav if z==CFG['damping']else None)for z in [*zd,CFG['damping']]]
                data=dict(rows=calcrows,cost=dict(event=m['event'],model=model,seconds=time.perf_counter()-t))
                temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,default=lambda x:x.item()));temp.replace(path);cache_guard.attach(path,key)
            times.append(data['cost']);rows+=data['rows']
            if (i+1)%5==0:print(stamp(),model,i+1,len(events),flush=True)
    d=output(out/'raw.csv',rows)
    output(out/'costs.csv',times)
    rs=[]
    for z,objs in d.groupby('zeta'):rs.append((f'damping_{z:.2f}',objs))
    gt=d[d.zeta==CFG['damping']].copy()
    gt['critical_g']=gt.critical_gravity_g
    rs.append(('gravity',gt))
    summaries=[];contrasts=[];forecast=[];fits=[]
    for tag,o in rs:

        train=o[o.split=='development'];test=o[o.split=='evaluation']
        pr,pf=assessment.fit_predict(train,test)
        if tag=='gravity':
            pr=pr[~pr.method.str.startswith('Push')].copy();pf=pf[~pf.method.str.startswith('Push')].copy()
        forecast.append(pr.assign(setting=tag));fits.append(pf.assign(setting=tag))
        b=pr.groupby(['event','method']).abs_log.mean().unstack('method')
        rng=np.random.default_rng(CFG['seed'])
        ids=rng.integers(0,len(b),(CFG['bootstrap'],len(b)))
        for m in ['J','R','DJ']:
            v=(b[m]-b.D).values;lo,hi=np.quantile(v[ids].mean(axis=1),[.025,.975])
            contrasts.append(dict(setting=tag,method=m,vs='D',n=len(b),mae=b[m].mean(),ref=b.D.mean(),mean_delta=v.mean(),
                    low=lo,high=hi,wins=int((v<0).sum())))
    output(out/'predictions.csv',pd.concat(forecast));output(out/'fits.csv',pd.concat(fits))
    output(out/'contrast.csv',contrasts)
    dump_json(out/'completed.json',dict(key=key,run_count=len(rows),target='primary Y',finished=stamp(),elapsed_s=time.perf_counter()-start))
if __name__=='__main__':run()
