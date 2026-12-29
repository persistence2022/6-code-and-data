from pathlib import Path
import os,sys,json,argparse,io,gzip,hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]=str(json.loads((ROOT/'config.json').read_text())['cpu_blas'])
import numpy as np
import pandas as pd
from scipy.linalg import solve,expm
from base import CFG,IN,G,FY,table,read_motion,output
import transient,frame,inertia

MODELS=CFG['primary']
GODS='3528839'
PARTS=('D','R','J')
ROOTS=(IN,ROOT/'external/dates',ROOT/'external/new')

def events():
    items={}
    for i,r in enumerate(ROOTS):
        z=table(r/'selection.csv')
        for rec in z[z['filter']=='retained'].sort_values('date').itertuples():
            assert rec.event not in items
            items[rec.event]=(i,rec._asdict())
    assert len(items)==len({row['sha256'] for i,row in items.values()})==59
    assert sum(row['split']=='development' for _,row in items.values())==9
    return items

@lru_cache(72)
def motion(key):
    from types import SimpleNamespace
    idx,r=events()[key]
    return read_motion(SimpleNamespace(**r),ROOTS[idx])

def check_pair(m):
    key=m['event']
    raw=gzip.decompress((ROOTS[1]/'motions'/(key+'.csv.gz')).read_bytes())
    assert hashlib.sha256(raw).hexdigest()==m['sha256']
    assert b'HN1: 240,HN2: 330' in raw[:1200]
    second=pd.read_csv(io.BytesIO(raw),comment='#',float_precision='round_trip')['Horizontal 2'].to_numpy(float)
    assert len(second)==m['n'] and np.isfinite(second).all()
    return second

def norm(sections):
    return abs(sections[:,0])+np.hypot(sections[:,1],sections[:,2])

def modal_combinations(operator,coordinates):
    r=operator.reshape(-1,3,len(coordinates))
    peaks=norm(r)*np.maximum(coordinates.max(1),-coordinates.min(1))[None,:]
    return peaks.sum(1),np.linalg.norm(peaks,axis=1),peaks

def reach(values,dt,indices,keys):
    ix=np.flatnonzero(values>=FY)
    j=int(values.argmax())
    i=int(ix[0]) if len(ix) else -1
    keys=np.asarray(keys)
    m,e,_,n=keys[indices[j]]
    u,v,_,w=keys[indices[i]] if i>=0 else (-1,-1,-1,-1)
    return dict(peak_MPa=values[j],peak_s=j*dt,member=m,end=e,node=n,hit=int(i>=0),
                first_s=i*dt if i>=0 else np.nan,prior=values[i-1] if i>0 else np.nan,
                after=values[i] if i>=0 else np.nan,first_member=u,first_end=v,first_node=w)

def primary(f,m,acc,gravity,axis='Y',zeta=CFG['damping'],div=1,detail=False,preload=False):
    ag,dt=transient.ground(acc,m['dt_s'],div,CFG['tail_s'])
    w=f['om']
    ax='XY'.index(axis)
    pair=w<CFG['modal_split_Hz']*2*np.pi
    if detail:assert pair.sum()==2
    q=transient.modal(ag,dt,w,f['F'][:,ax],zeta)
    H=f['meas'][:,ax]
    y=H@q
    np.testing.assert_allclose(y[1]+y[6],y[2],rtol=3e-10,atol=3e-15)
    if detail:y1=H[:3,pair]@q[pair]
    n=len(ag)
    nend=len(f['keys'])
    assert nend==126
    envelope=np.zeros(n)
    where=np.zeros(n,int)
    maxima=np.zeros(nend)
    stamps=np.zeros(nend,int)
    components=np.zeros((nend,3))
    row_id=np.arange(nend)
    bandmax=np.zeros(2)
    reciprocal=0.
    for i in range(0,n,CFG['stress_block']):
        sl=slice(i,min(i+CFG['stress_block'],n))
        j=q[:,sl]
        s=(f['stress']@j).reshape(nend,3,-1)
        v=norm(s)
        loc=v.argmax(0)
        envelope[sl]=v[loc,np.arange(v.shape[1])]
        where[sl]=loc
        t=v.argmax(1)
        u=v[row_id,t]
        pick=u>maxima
        maxima[pick]=u[pick]
        stamps[pick]=i+t[pick]
        components[pick]=s[row_id[pick],:,t[pick]]
        if detail:
            low=(f['stress'][:,pair]@j[pair]).reshape(s.shape)
            bandmax=np.maximum(bandmax,[norm(low).max(),norm(s-low).max()])
        if preload:
            h,(idx,jt),ref=inertia.gravity_root(gravity,s)
            if h>reciprocal:reciprocal=h;governing=idx;time_index=i+jt
    peak=reach(envelope,dt,where,f['keys'])
    k=int(maxima.argmax())
    assert abs(peak['peak_MPa']-maxima[k])<2e-12
    row=dict(event=m['event'],station=m['station'],axis=axis,split=m['split'],model=f['meta']['label'],
             pga_g=m['pga_g'],zeta=zeta,dt_s=dt,n=n,**peak,
             critical_g=m['pga_g']*FY/maxima[k],signed_axial_MPa=components[k,0],
             bending_MPa=np.linalg.norm(components[k,1:]))
    for a,label in enumerate(PARTS):
        row[label]=abs(y[a]).max()
        row[label+'_s']=dt*int(abs(y[a]).argmax())
        row[label+'_static']=f['pushover'][ax,a]
    if preload:
        row.update(critical_gravity_g=m['pga_g']/reciprocal,gravity_member=f['keys'][governing,0],
                   gravity_end=f['keys'][governing,1],gravity_time_s=dt*time_index,static_max_MPa=norm(gravity).max())
    bands=[]
    ends=[]
    passages=[]
    if detail:
        upper,rss,mp=modal_combinations(f['stress'],q)
        assert max(upper)>=maxima[k]*(1-1e-10)
        z=int(rss.argmax())
        for j,(memb,e,sec,nd) in enumerate(f['keys']):
            a,b,c=components[j]
            ends.append(dict(event=m['event'],model=row['model'],member=memb,end=e,node=nd,section=sec,
                       peak_MPa=maxima[j],time_s=stamps[j]*dt,axial_MPa=a,bend_y_MPa=b,bend_z_MPa=c,
                       rss_MPa=rss[j],sum_MPa=upper[j]))
        for name,disp,pk in zip(('total','pair','rest'),(y[:3],y1,y[:3]-y1),(maxima[k],*bandmax)):
            b={k:row[k] for k in ('event','station','axis','split','model','pga_g')}
            b.update(band=name,peak_MPa=pk,critical_g=m['pga_g']*FY/pk,f2=w[1]/(2*np.pi),f3=w[2]/(2*np.pi))
            for a,label in enumerate(PARTS):b[label]=abs(disp[a]).max()
            if name=='total':
                b.update(sum_MPa=upper.max(),rss_MPa=rss.max(),modes=len(w),peak_mode_MPa=mp.max(),
                         mode=int(mp.argmax()%len(w))+1,rss_member=f['keys'][z,0],rss_end=f['keys'][z,1])
                row.update(rss_MPa=rss.max(),sum_MPa=upper.max())
            bands.append(b)
        for level in [0]+CFG['levels_g']:
            factor=level/m['pga_g'] if level else 1.
            x=reach(envelope*factor,dt,where,f['keys'])
            assert x['hit']==int((level or m['pga_g'])>=row['critical_g'])
            passages.append(dict(event=m['event'],model=row['model'],level_g=level or m['pga_g'],
                             original=int(level==0),scale=factor,**x))
    return row,bands,ends,passages

def simultaneous(f,m,g,grav):
    h=check_pair(m)
    a,dt=transient.ground(g,m['dt_s'],1,CFG['tail_s'])
    b,td=transient.ground(h,m['dt_s'],1,CFG['tail_s'])
    assert td==dt==.005 and m['event']==GODS and m['station']=='GODS'
    w=f['om']
    u=transient.modal(a,dt,w,f['F'][:,1],CFG['damping'])
    v=transient.modal(b,dt,w,f['F'][:,0],CFG['damping'])
    hist={k:np.zeros(len(a)) for k in ('H1','H2','both','H1_preload')}
    ix={k:np.zeros(len(a),int) for k in hist}
    for i in range(0,len(a),CFG['stress_block']):
        sl=slice(i,i+CFG['stress_block'])
        A=(f['stress']@u[:,sl]).reshape(126,3,-1)
        B=(f['stress']@v[:,sl]).reshape(A.shape)
        for tag,r in zip(hist,(A,B,A+B,A+grav[:,:,None])):
            v0=norm(r)
            hist[tag][sl]=v0.max(0)
            ix[tag][sl]=v0.argmax(0)
    tab=[dict(case=k,**reach(hist[k],dt,ix[k],f['keys'])) for k in hist]
    frame0=pd.DataFrame(dict(t_s=np.arange(len(a))*dt,H1_ms2=a,H2_ms2=b,**hist))
    return tab,frame0

def event_subset(example):
    x=events()
    if not example:return list(x)
    def first(split):return [k for k,(_,r) in x.items() if r['split']==split]
    ku=next(k for k,(_,r) in x.items() if r['station']=='KUZ')
    return first('development')[:2]+first('evaluation')[:2]+[GODS,'2012p498491',ku,next(k for k in first('new') if k!=ku)]

def model_run(task):
    name,example=task
    full=name in MODELS
    selected=event_subset(example)
    old=[k for k in selected if events()[k][0]==0]
    if not full:selected=old
    st=frame.structure(name,nf=CFG['subframes'],nt=CFG['tower_split'],ns=CFG['pile_steps_m'],tm=CFG['top_mass_factor'])
    grav=(st.stress@(st.R@solve(st.K,-G*st.P[:,2],assume_a='pos'))).reshape(126,3)
    f=frame.modes(st,CFG['cut_hz'])
    del st
    results=dict(demands=[],contributions=[],ends=[],passages=[],controls=[],gods=[],models=[dict(variant='primary',**f['meta'])])
    for key in selected:
        m,acc=motion(key)
        r,b,s,p=primary(f,m,acc,grav,detail=full,preload=full and key in old,zeta=CFG['damping'])
        for label,items in zip(('demands','contributions','ends','passages'),([r],b,s,p)):
            results[label].extend(items)
        if full and key in old:
            u=primary(f,m,acc,None,'X',zeta=CFG['damping'])[0]
            results['controls'].append(dict(variant='X',**u))
        if full and (key in old or key==GODS):
            for label,zeta in [('damping1',.01),('damping5',.05)]:
                v=primary(f,m,acc,None,zeta=zeta)[0]
                if key==GODS:results['gods'].append(dict(case=label,**v))
                else:results['controls'].append(dict(variant=label,**v))
        if key==GODS:
            rec,history=simultaneous(f,m,acc,grav)
            np.testing.assert_allclose(rec[0]['peak_MPa'],r['peak_MPa'],rtol=1e-10)
            assert rec[0]['hit']==r['hit']
            if rec[0]['hit']:assert rec[0]['first_s']==r['first_s']
            results['gods'].extend([dict(model=name,**v) for v in rec])
            if name=='Head':results['trace']=history
            for label,div in [('half',2),('quarter',4)]:
                v=primary(f,m,acc,None,div=div)[0]
                results['gods'].append(dict(case=label,**v))
    del f
    if full:
        f=frame.modes(inertia.create(name,'rotor_wet'),CFG['cut_hz'])
        results['models'].append(dict(variant='rotor_wet',**f['meta']))
        for key in old+[GODS]:
            m,acc=motion(key)
            v=primary(f,m,acc,None)[0]
            if key==GODS:results['gods'].append(dict(case='rotor_wet',**v))
            else:results['controls'].append(dict(variant='rotor_wet',**v))
        del f
        if not example:
            f=frame.solve_structure(name,CFG,nf=12,ns=4,nt=2,cut=200)
            m,acc=motion(GODS)
            v=primary(f,m,acc,None)[0]
            results['models'].append(dict(variant='mesh',**f['meta']))
            results['gods'].append(dict(case='mesh',**v))
            del f
    print(name,len(selected),len(results['ends']),len(results['controls']),flush=True)
    return results

def simulate(dst,jobs=3,example=False):
    ids=event_subset(example)
    ts=[(k,example) for k in CFG['supported']]
    if jobs>1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:blocks=list(pool.map(model_run,ts))
    else:blocks=list(map(model_run,ts))
    data=dst/'response'
    output(data/'motions.csv',[motion(k)[0] for k in ids])
    for k in ('demands','contributions','ends','passages','controls','gods','models'):
        items=[s for b in blocks for s in b[k]]
        z=pd.DataFrame(items)
        if k=='gods':
            z=z[['model','case','peak_MPa','peak_s','member','end','node','hit','first_s','prior','after','first_member','first_end','first_node']]
        if k=='ends':
            assert len(z)==len(ids)*len(MODELS)*126
            np.testing.assert_allclose(z.peak_MPa,abs(z.axial_MPa)+np.hypot(z.bend_y_MPa,z.bend_z_MPa),rtol=2e-13)
        output(data/(k+'.csv'),z)
    history=next(q['trace'] for q in blocks if 'trace' in q)
    output(data/'history.csv',history)

def selftest():
    assert len(event_subset(True))==8
    rng=np.random.default_rng(CFG['seed'])
    t=rng.normal(size=(300,3))
    theta=np.linspace(0,2*np.pi,4097)
    s=abs(t[:,0,None]+t[:,1,None]*np.sin(theta)+t[:,2,None]*np.cos(theta)).max(1)
    assert np.all(norm(t)>=s-1.e-12)
    np.testing.assert_allclose(s,norm(t),rtol=4.e-7)
    v=rng.normal(size=(12,23))
    r=rng.normal(size=(15,12))
    upper,rss,_=modal_combinations(r,v)
    peaks=norm((r@v).reshape(-1,3,23)).max(1)
    assert np.all(upper>=peaks) and np.all(upper>=rss)
    a=rng.normal(size=(3,3,200))
    root,_,ref=inertia.gravity_root(np.zeros((3,3)),a)
    np.testing.assert_allclose(root,ref,rtol=1e-12)
    ag=np.r_[.01,1.,-2.,.5,np.zeros(200)]
    dt=.005
    for w in (1.47,2*np.pi*3,2*np.pi*109):
        B=np.array([[0.,1.,0.,0.],[-w*w,-2*CFG['damping']*w,-1.,0.],[0.,0.,0.,1.],[0.,0.,0.,0.]])
        M=expm(dt*B)
        x=np.zeros(2)
        ref=[0.]
        for a,b in zip(ag,ag[1:]):
            x=(M@np.r_[x,a,(b-a)/dt])[:2]
            ref.append(x[0])
        sim=transient.modal(ag,dt,np.array([w]),np.array([1.]),CFG['damping'])[0]
        np.testing.assert_allclose(sim,ref,atol=5e-10*np.max(np.abs(ref)),rtol=1e-8)
    print('Circumference, peak combinations, zero-preload root and modal propagation verified')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test',action='store_true')
    p.add_argument('--example',action='store_true')
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--output',type=Path,default=ROOT/'results')
    a=p.parse_args()
    if a.test:selftest()
    else:simulate(a.output,a.jobs,a.example)
