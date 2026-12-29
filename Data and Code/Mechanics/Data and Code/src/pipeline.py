from base import *
import frame,transient,checks,assessment,pile
from datetime import datetime
from scipy import sparse
def packed(v):
    return json.dumps(v,default=lambda x:x.item() if isinstance(x,np.generic)else str(x),sort_keys=False,ensure_ascii=True,separators=(',',':'))
def checksum(data):
    return hashlib.sha256(packed(data).encode()).hexdigest()
def cached_case(js,npz,key,name):
    if not js.is_file() or not npz.is_file():return None
    try:
        c=load_json(js)
        sig=c.pop('checksum')
        if not (sig==checksum(c) and c['key']==key and c['case']==name and c['file']==filehash(npz)):return None
        a=c['content']
        if len(a)!=5 or len(a[1])!=1+len(CFG['levels_g']) or len(a[2])!=126:return None
        if any('_'.join(str(k[x]) for x in ('model','axis','event'))!=name for k in [a[0],a[4],*a[1],*a[2],*a[3]]):return None
        return c
    except (OSError,ValueError,KeyError,TypeError):return None
def solve_group(args):
    import threadpoolctl
    model,data,ids,paths,key,cfg=args
    CFG.update(cfg)
    with threadpoolctl.threadpool_limits(limits=CFG['cpu_blas'],user_api='blas'):
        t0=time.perf_counter()
        f=frame.solve_structure(model,CFG)
        pars=f['meta'];pars['assembly_seconds']=time.perf_counter()-t0
        modal=[];allrows=[[]for _ in range(5)];tt=[]
        for j,w in enumerate(f['om']):
            modal.append(dict(model=model,mode=j+1,frequency_Hz=w/(2*np.pi),gamma_x=f['F'][j,0],gamma_y=f['F'][j,1]))
        for ax in ('Y','X'):
            for eq,(meta,g) in data.items():
                name=model+'_'+ax+'_'+eq
                npz=paths/(name+'.npz');js=ids/(name+'.json')
                rec=cached_case(js,npz,key,name)
                status='cached' if rec is not None else 'computed'
                if rec is None:
                    pieces=transient.transient(f,meta,g,ax,CFG['damping'],tail=CFG['tail_s'],save=npz)
                    rec=dict(key=key,case=name,file=filehash(npz),content=pieces)
                    rec['checksum']=checksum(rec)
                    tmp=js.with_suffix('.tmp');tmp.write_text(packed(rec),encoding='utf8');tmp.replace(js)
                else:pieces=rec['content']
                for outs,v in zip(allrows,pieces):outs.extend(v if isinstance(v,list)else [v])
                tt.append(dict(stem=name,case=status,digest=rec['file']))
    return pars,modal,allrows,tt,round(time.perf_counter()-t0,4)
def number_workers():
    import psutil
    requested=int(os.getenv('JACKET_WORKERS',CFG['worker_count']))
    if requested<1:raise ValueError('Positive worker count required')
    cores=psutil.cpu_count(logical=False)or os.cpu_count()or 1
    cap=max(1,cores//int(CFG['cpu_blas']))

    memory=max(1,int((psutil.virtual_memory().available/2**30-5)//3))
    return min(requested,cap,memory,len(CFG['supported']))
def grouped_solve(data,ids,paths,key):
    args=[(m,data,ids,paths,key,dict(CFG)) for m in CFG['supported']]
    n=number_workers()
    jobs=[];print('Model workers',n,'BLAS threads each',CFG['cpu_blas'],flush=True)
    if n==1:result=list(map(solve_group,args))
    else:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=n,mp_context=mp.get_context('spawn')) as pool:

            futures={pool.submit(solve_group,t):i for i,t in reversed(list(enumerate(args)))}
            result=[None]*len(args)
            for future in as_completed(futures):
                val=future.result()
                print('Completed',stamp(),val[0]['label'],len(val[3]),'cases',val[-1],'s',flush=True)
                result[futures[future]]=val
    return n,result

def verify_products(dest):
    a=table(dest/'demands.csv');u=table(dest/'members.csv');sig=table(dest/'first_passage.csv')
    common=['event','model','axis']
    assert not a.duplicated(common).any()
    assert not u.duplicated(common+['member','end']).any()
    assert not sig.duplicated(common+['level_g','original']).any()
    hist=table(dest/'histories.csv')
    expected={f"{r.model}_{r.axis}_{r.event}" for r in a.itertuples()}
    assert len(hist)==len(a) and set(hist.stem)==expected
    for r in hist.itertuples():
        if filehash(dest/'histories'/(r.stem+'.npz'))!=r.digest:raise ValueError('Trace checksum '+r.stem)
    assert len(u)==126*len(a) and len(sig)==(1+len(CFG['levels_g']))*len(a)
    np.testing.assert_allclose(u.groupby(common).peak_MPa.max().sort_index(),
                     a.set_index(common).peak_MPa.sort_index(),rtol=1e-11)
    assert np.all((sig.above>0)==(sig.peak_ratio>=1))
    z=sig[sig.above>0];assert ((z.before_MPa.astype(float)<FY)&(z.after_MPa.astype(float)>=FY)).all()
    assert (abs(a.signed_D-a.tilt_at_D-a.flex_at_D)<1.e-10).all()
    bb=table(dest/'classifications.csv')
    w=bb.merge(sig[common+['level_g','original','above']],on=common+['level_g','original'])
    assert len(w)==len(bb) and not bb.duplicated(common+["method","level_g","original"]).any()
    assert np.all(w.true.to_numpy(dtype=bool)==w.above.to_numpy(dtype=bool))
    ob=table(dest/'observation.csv')
    assert (ob.after_pct<=ob.before_pct+1e-10).all()
    for _,t in ob.groupby(['event','axis','family']):
        assert np.all(np.diff(t.sort_values('obs_pct').after_pct)>=-1.e-13)
    cc=table(dest/'decisions.csv')
    assert (cc.misses+cc.false_alarms+cc.review<=cc.n).all()
    assert np.all((cc.npositive>=cc.misses+cc.review_positive)&
             (cc.negative>=cc.false_alarms+cc.review-cc.review_positive))
    return dict(runs=len(a),members=len(u),crossings=len(sig),test_calls=len(bb),
                traces=len(list((dest/'histories').glob('*.npz'))))
def experiment(mode,identity_data,cache):
    mini=mode=='small';dest=ROOT/'results'/mode
    dest.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    key=identity_data['key'];stampfile=dest/'completed.json'

    dump_json(stampfile,dict(key=key,mode=mode,complete=False,start=stamp()))
    dump_json(dest/'fingerprint.json',identity_data)
    if mode=='test':
        checks.tests(dest);motions=qc(dest);assessment.legacy(dest)
        pile.static(dest)
        summary={'modules':len(table(dest/'module_checks.csv')),'records':len(motions)}
    else:
        prev='test' if mini else 'small'
        proof=load_json(ROOT/'results'/prev/'completed.json')
        if not proof.get('complete') or proof.get('key')!=key: raise ValueError('Run '+prev+' with these inputs first')
        motions=qc(dest,CFG['pilot']if mini else None)
        assessment.legacy(dest);pile.static(dest)
        data={};imp=[]
        for r in getmotions().itertuples():
            if r.event in set(motions.event):data[r.event]=read_motion(r)
        for fam in (75,80):
            for b in (5,8):imp.extend(transient.impedance_control(fam,b,CFG['pile_steps_m']))
        output(dest/'impedance.csv',imp)
        assembly=[];modal=[];summary=[];allrows=[[]for _ in range(5)];tt=[]
        ids=cache/key/mode;ids.mkdir(parents=True,exist_ok=True)
        paths=dest/'histories';paths.mkdir(exist_ok=True,parents=True)
        workers,groups=grouped_solve(data,ids,paths,key)
        loads=[]
        for pars,modes,output_rows,items,seconds in groups:
            assembly.append(pars);modal.extend(modes);tt.extend(items)
            for combined,new in zip(allrows,output_rows):combined.extend(new)
            loads.append(dict(label=pars['label'],total_s=seconds,workers=workers,
                              computed=sum(q['case']=='computed' for q in items),cases=len(items)))
        output(dest/'worker_costs.csv',loads)
        for nm,rr in [('model',assembly),('modes',modal),('histories',tt)]:
            output(dest/(nm+'.csv'),rr)
        frames=[output(dest/(name+'.csv'),items)for name,items in zip(
                  ('demands','first_passage','members','pile_peaks','costs'),allrows)]
        assessment.profile_analysis(dest,frames[0],frames[3])
        assessment.evaluation(dest,frames[0],mini=mini)
        summary=verify_products(dest)
        assert summary['runs']==len(CFG['supported'])*len(motions)*2==summary['traces']
    info=dict(key=key,mode=mode,complete=True,finished=stamp(),elapsed_s=time.perf_counter()-start,summary=summary)
    dump_json(stampfile,info)
    print(stamp(),mode,info,flush=True)
    return info