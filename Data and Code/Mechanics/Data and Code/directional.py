from study import *
import angular_envelope as ae
import cache_guard,transient,cohorts
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import gc,math
out=home/'results/angles'
paths=[home/'input',home/'external/dates',home/'external/new']
def records(pilot=False):
    rows=[]
    for folder in paths:
        a=table(folder/'selection.csv')
        for x in a[a['filter']=='retained'].sort_values('date').itertuples():
            if not pilot or x.event in CFG['pilot']:rows.append((folder,x._asdict()))
    assert len(rows)==(4 if pilot else 59)
    return rows
def inputs(item):
    root,r=item
    from types import SimpleNamespace
    q=SimpleNamespace(**r)
    m,g=read_motion(q,root)
    raw=gzip.decompress((root/'motions'/(q.event+'.csv.gz')).read_bytes())
    assert hashlib.sha256(raw).hexdigest()==m['sha256']
    header=raw[:1000].decode('utf8','ignore').splitlines()
    h1,h2=header[5].split(',')[-2:]
    a,b=[float(c.split(':')[-1]) for c in (h1,h2)]
    sig=math.sin(math.radians(a-b))
    assert abs(abs(sig)-1)<1e-12
    sgn=1 if sig>0 else -1
    t=pd.read_csv(io.BytesIO(raw),comment='#',float_precision='round_trip')
    g2=t['Horizontal 2'].to_numpy(float)
    assert np.isfinite(g2).all() and g2.shape==g.shape and np.any(g2)
    g2=sgn*g2
    peak=max(np.hypot(g,g2))
    m.update(h1=h1,h2=h2,az1=a,az2=b,relative_sign=sgn,h2_peak_ms2=max(abs(g2)),vector_peak_ms2=peak)
    return m,g,g2
def reduce_block(u,v,best,i0,n,ns,all_direct):


    x=u[:,0];y=u[:,1];a=v[:,0];b=v[:,1]
    xx=x*x+y*y;yy=a*a+b*b
    peak0=xx.max();peak90=yy.max()
    check=0.
    if all_direct:
        t=np.deg2rad(31.37)
        check=((x*math.cos(t)+a*math.sin(t))**2+(y*math.cos(t)+b*math.sin(t))**2).max()
    z=xx+yy
    rc=np.empty((0,6))
    scale=max(best,z.max())
    if not scale>0:return rc,best,[peak0,peak90,check]


    if z.max()>best:
        ii=np.flatnonzero(z.ravel()>=z.max()*.9)
        sampling=ii[::max(1,len(ii)//40)]
        p=xx.ravel()[sampling];q=yy.ravel()[sampling]
        cross=x.ravel()[sampling]*a.ravel()[sampling]+y.ravel()[sampling]*b.ravel()[sampling]
        mat=np.column_stack([.5*(p+q),.5*(p-q),cross])
        _,best=ae.lower_and_keep(mat,best)
    keep=np.nonzero(z>=best-1e-12*scale)
    if len(keep[0]):
        xc,yc=xx[keep],yy[keep];cov=x[keep]*a[keep]+y[keep]*b[keep]
        rc=np.column_stack([.5*(xc+yc),.5*(xc-yc),cov,16+keep[0],keep[1]/ns,i0+keep[2]])
        rc,best=ae.lower_and_keep(rc,best)
    return rc,best,[peak0,peak90,check]
def direct(f,g,k,dt,theta):

    a=f['F'];w=f['om']
    Q=transient.modal(g*math.cos(theta)-k*math.sin(theta),dt,w,a[:,0],CFG['damping'])
    Q+=transient.modal(g*math.sin(theta)+k*math.cos(theta),dt,w,a[:,1],CFG['damping'])
    t=np.linalg.norm(f['meas'][0]@Q,axis=0).max()
    p=0.
    for i in range(0,len(g),2048):
        u=Q[:,i:i+2048];b=(f['mom']@u).reshape(3,2,-1,u.shape[1])
        p=max(p,(b[:,0]**2+b[:,1]**2).max())
    return t,math.sqrt(p)
def compute(f,data,ns,check):
    m,g1,g2=data
    g,dt=transient.ground(g1,m['dt_s'],1,CFG['tail_s'])
    k,_=transient.ground(g2,m['dt_s'],1,CFG['tail_s'])
    w=f['om'];x,y=f['F'].T[:2];n=len(g)
    u=transient.modal(g,dt,w,np.ones_like(w),CFG['damping'])
    v=transient.modal(k,dt,w,np.ones_like(w),CFG['damping'])
    dn=[];bn=[];lower=lowerD=0.;brute=np.zeros(3)
    t_mat=f['meas'][0];mom=f['mom'];nd=65*ns+1
    assert mom.shape==(3*2*nd,len(w))

    step=2048
    blocks=[(float(abs(u[:,i:i+step]).max()+abs(v[:,i:i+step]).max()),i)for i in range(0,n,step)]
    for _,i in sorted(blocks,reverse=True):
        sl=slice(i,i+step)
        U=x[:,None]*u[:,sl]+y[:,None]*v[:,sl];V=y[:,None]*u[:,sl]-x[:,None]*v[:,sl]
        nc=U.shape[1]
        d=ae.coefs(t_mat@U,t_mat@V)
        if np.any(d):
            mat=np.column_stack([d,np.full(nc,-1),np.zeros(nc),np.arange(i,i+nc)])
            d,lowerD=ae.lower_and_keep(mat,lowerD)
            if len(d):dn.append(d)
        pu=(mom@U).reshape(3,2,nd,nc);pv=(mom@V).reshape(3,2,nd,nc)
        b,lower,actual=reduce_block(pu,pv,lower,i,n,ns,check)
        np.maximum(brute,actual,out=brute)
        if len(b):bn.append(b)
    del u,v
    summaries=[];res=[]
    for name,seq,lb in [('drift',dn,lowerD),('moment',bn,lower)]:
        q=np.vstack(seq);rows,_=ae.lower_and_keep(q,lb)
        grid,win=ae.build(rows)
        res.append((grid,win))


        a=np.unique(np.r_[grid,np.arange(180)*np.pi/90])
        err=0.
        for i in range(0,len(a),90):
            ind=a[i:i+90]
            s=ae.values(q[:,None,:3],ind).max(0)
            err=max(err,abs(s/ae.eval2((grid,win),ind)-1).max())
        assert err<1e-9
        summaries.append(dict(channel=name,rows=n if name=='drift'else n*nd*3,block_candidates=len(q),
                   retained=len(rows),arcs=len(win),error=err))
    angle=np.deg2rad(31.37)
    pe=np.sqrt(ae.eval2(res[1],2*np.array([0.,np.pi/2,angle])))
    count=3 if check else 2
    emax=abs(pe[:count]/np.sqrt(brute[:count])-1).max()
    assert emax<1e-9,emax
    errs=None
    if check:
        td,bd=direct(f,g,k,dt,angle)
        errs=max(abs(math.sqrt(ae.eval2(res[0],2*angle))/td-1),abs(pe[2]/bd-1))
        assert errs<1e-8
    return dict(records=[(a.tolist(),b.tolist())for a,b in res],audits=summaries,erp=emax,
        direct=errs,dt=dt,event=m['event'],station=m['station'],split=m['split'],ns=ns)
def models(job):
    from types import SimpleNamespace
    mode,b,ns,conf,cache,key=job
    CFG.update(conf)
    fac='P80d'+str(b)
    tic=time.perf_counter()
    f=frame.solve_structure(fac,CFG,ns=ns)
    grouped=[];count=0
    for j,item in enumerate(records(mode=='pilot')):
        e=item[1]['event']
        q=cache/(fac+'_'+e+'.json')
        if cache_guard.signed(q,key):info=load_json(q)
        else:
            info=compute(f,inputs(item),ns,mode=='pilot' or e in CFG['pilot'])
            info['key']=key
            p=q.with_suffix('.part')
            p.write_text(json.dumps(info,default=lambda r:r.item()),encoding='utf8')
            p.replace(q);cache_guard.attach(q,key);count+=1
        assert e==info['event'] and info['key']==key and info['ns']==ns
        grouped.append(info)
        if (j+1)%5==0 or mode=='pilot':
            print(mode,fac,j+1,e,'computed',count,'elapsed',round(time.perf_counter()-tic,1),flush=True)
        gc.collect()
    return grouped
def report(mode,ns,arr,root):
    rows=[];parts=[];diagnostics=[];detail=[];angles=[]
    for d5,d8 in zip(*arr):
        assert d5['event']==d8['event']
        tag=dict(event=d5['event'],station=d5['station'],group='dates' if d5['split']in ('earlier','later')else d5['split'],mesh_m=1/ns)
        x=[]
        for depth,r in zip([5,8],[d5,d8]):
            for s,t in zip(r['records'],r['audits']):
                ab,q=map(np.array,s)
                x.append((ab,q))
                diagnostics.append(dict(**tag,b_m=depth,**t,brute_rel=r['erp'],rotated_rel=r['direct']))
                for k,(a,b,c,h,z,it) in enumerate(q):
                    detail.append(dict(**tag,b_m=depth,channel=t['channel'],left_deg=np.rad2deg(ab[k])*.5,
                         right_deg=np.rad2deg(ab[k+1])*.5,A=a,B=b,C=c,head=h,depth_m=z,sample=it,time_s=it*r['dt']))
        vals,steps=ae.analyse(x[0],x[2],x[1],x[3])
        for a,b,state in steps:parts.append(dict(**tag,from_deg=a,to_deg=b,interior_pass=int(state)))
        t=np.arange(181)
        drift=ae.ratio(x[0],x[2],np.deg2rad(2*t));moment=ae.ratio(x[1],x[3],np.deg2rad(2*t))
        np.testing.assert_allclose([drift[0],moment[0]],[drift[-1],moment[-1]],atol=1e-9)
        for angle,v,m in zip(t,drift,moment):angles.append(dict(**tag,deg=angle,drift_pct=v,moment_pct=m))
        rows.append(dict(**tag,**vals))
    data=output(root/'extrema.csv',rows);output(root/'arcs.csv',parts)
    output(root/'winners.csv',detail);output(root/'checks.csv',diagnostics);output(root/'angles.csv',angles)
    agg=[]
    for label,d in [('all',data),*list(data.groupby('group'))]:
        agg.append(dict(group=label,n=len(d),entire=d.all_angles.sum(),partial=d.any_open_arc.sum()-d.all_angles.sum(),
          none=len(d)-d.any_open_arc.sum(),minimum=d.M_min_pct.min(),maximum=d.M_max_pct.max(),
          min_abs=d.M_min_abs_pct.min(),max_drift=d.D_max_abs_pct.max(),
          median_fraction=d.success_fraction.median(),min_fraction=d.success_fraction.min(),avg_fraction=d.success_fraction.mean()))
    z=output(root/'summary.csv',agg);print(z.to_string(index=False))
    if mode=='fine':
        q=table(out/'all/extrema.csv').merge(data,on=['event','group','station'],validate='one_to_one',suffixes=('_a','_b'))
        assert len(q)==59
        keep=['event','group','station']
        for k in ['D_max_abs_pct','M_min_pct','M_max_pct','success_fraction','all_angles','any_open_arc']:
            q[k+'_delta']=q[k+'_b']-q[k+'_a'];keep+=[k+'_a',k+'_b',k+'_delta']
        output(root/'mesh.csv',q[keep])
def run():
    ctx=configure()
    if '--qc'in sys.argv:
        meta=[inputs(x)[0]for x in records()]
        d=output(out/'inputs.csv',meta)
        assert d.event.nunique()==59 and set(d.relative_sign)=={-1,1}
        print('Orthogonal pairs',d.groupby('relative_sign').size());return
    mode='pilot'if '--pilot'in sys.argv else 'fine'if '--fine'in sys.argv else 'all'
    ns=4 if mode=='fine'else 2
    root=out/mode;root.mkdir(exist_ok=True,parents=True)
    assert len(table(out/'inputs.csv'))==59
    if mode!='pilot':assert load_json(out/'pilot/completed.json')['complete']
    if mode=='fine':assert load_json(out/'all/completed.json')['complete']
    deps=[Path(__file__),home/'angular_envelope.py',home/'cache_guard.py',out/'inputs.csv']+[p/'selection.csv'for p in paths]
    deps.extend(sorted(m for part in paths[1:]for m in (part/'motions').glob('*.gz')))
    p=dict(core=ctx['key'],ns=ns,mode=mode,files={j.relative_to(home).as_posix():filehash(j)for j in deps})
    key=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
    cache=Path(tempfile.gettempdir())/'orientation'/key;cache.mkdir(exist_ok=True,parents=True)
    dump_json(root/'completed.json',dict(complete=False,key=key))
    start=time.perf_counter()
    args=[(mode,b,ns,dict(CFG),cache,key)for b in (5,8)]
    n=min(2,pipeline.number_workers())
    if n==1:r=list(map(models,args))
    else:
        with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn'))as pool:
            r=list(pool.map(models,args))
    report(mode,ns,r,root)
    dump_json(root/'completed.json',dict(complete=True,key=key,settings=p,workers=n,time_s=time.perf_counter()-start))
if __name__=='__main__':run()
