from study import *
import temporal as tp, time_enclosure as te, angle_refine as ar, directional as d
import cache_guard, gc, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
out=home/'results/frame_time'
def worker(job):
    nf,b,conf,items,cache,key=job
    CFG.update(conf)
    direct=[];detail=[]
    tic=time.perf_counter()
    f=None
    for item in items:
        event=item[1]['event']
        p=cache/f'{nf}_{b}_{event}.json'
        if not cache_guard.signed(p,key):
            if f is None:f=frame.solve_structure('P80d'+str(b),CFG,ns=8,nf=nf)
            res=tp.solve(f,item,8)
            if nf==16:
                z=d.compute(f,d.inputs(item),8,False)
                z.update(freq_count=len(f['om']),eigen_error=f['meta']['eig_error'])
                res.update(verification=z)
            res.update(nf=nf,b=b,key=key)
            r=p.with_suffix('.part');r.write_text(json.dumps(res,default=lambda x:x.item()),encoding='utf8')
            r.replace(p);cache_guard.attach(p,key)
        a=load_json(p)
        assert a['key']==key and a['nf']==nf and a['b']==b and a['event']==event
        if nf==16:direct.append(a.pop('verification'))
        detail.append(a)
        print('Frame',nf,b,event,len(detail),round(time.perf_counter()-tic,1),flush=True)
        gc.collect()
    return direct,detail
def run(pilot):
    ctx=configure()
    stage='pilot'if pilot else'all';dest=out/stage
    assert load_json(tp.out/'all/status.json')['complete']
    if not pilot:assert load_json(out/'pilot/status.json')['complete']
    src=ar.out/'all/frame'
    files=[Path(__file__),home/'temporal.py',home/'time_enclosure.py',home/'angle_refine.py',home/'cache_guard.py',
         home/'directional.py',home/'angular_envelope.py',src/'extrema.csv',tp.out/'all/critical.csv',d.out/'fine/mesh.csv']
    files+=[p/'selection.csv'for p in d.paths[1:]]+[p for folder in d.paths[1:] for p in sorted((folder/'motions').glob('*.gz'))]
    opts=dict(stage=stage,source={v.relative_to(home).as_posix():filehash(v)for v in files},ctx=ctx['key'],tol=te.TOL)
    key=pipeline.checksum(opts)
    dump_json(dest/'status.json',dict(complete=False,inputs=opts))
    cache=Path(tempfile.gettempdir())/'time_frame'/key;cache.mkdir(parents=True,exist_ok=True)
    keep=['2020p391429']if pilot else ar.subset()
    assert len(keep)==(1 if pilot else 9)
    items=[v for v in d.records()if v[1]['event']in keep]
    frames=[];ref=table(tp.out/'all/eighth/extrema.csv')
    for nf in [12,16]:
        jobs=[(nf,b,dict(CFG),items,cache,key)for b in (5,8)]
        proc=min(2,pipeline.number_workers())
        if proc==1:data=list(map(worker,jobs))
        else:
            with ProcessPoolExecutor(max_workers=proc,mp_context=mp.get_context('spawn'))as pool:data=list(pool.map(worker,jobs))
        target=dest/str(nf)
        if nf==16:

            ar.study['frame16']=(8,8,1,16)
            ar.record('frame16',[v[0]for v in data],dest)
        v=tp.merge([v[1]for v in data],target,8,src if nf==12 else dest/'frame16')
        frames.append(v.assign(subdivisions=nf))
    q=ref[ref.event.isin(keep)].assign(subdivisions=8)
    results=pd.concat([q]+frames,ignore_index=True)
    assert len(results)==len(keep)*3
    output(dest/'levels.csv',results)
    changes=[]
    for a,b in [(8,12),(12,16),(8,16)]:
        for eid in keep:
            x=results[(results.event==eid)&(results.subdivisions==a)].iloc[0]
            y=results[(results.event==eid)&(results.subdivisions==b)].iloc[0]
            changes.append(dict(event=eid,station=x.station,from_n=a,to_n=b,
                min_change_pp=y.M_min_pct-x.M_min_pct,max_change_pp=y.M_max_pct-x.M_max_pct,
                D_change_pp=y.D_max_abs_pct-x.D_max_abs_pct,pass_share_change=y.success_fraction-x.success_fraction,
                previous=x.state,current=y.state,changed=int(x.state!=y.state)))
    output(dest/'paired.csv',changes)
    dump_json(dest/'status.json',dict(complete=True,inputs=opts,finished=stamp()))
if __name__=='__main__':run('--pilot'in sys.argv)
