from study import *
import angle_refine as ar, directional as d, angular_envelope as ae, time_enclosure as te
import cache_guard, transient, gc
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
out=home/'results/temporal'
def solve(f,item,n):
    m,a,b=d.inputs(item);dt=m['dt_s']
    g=np.array([transient.ground(t,dt,1,CFG['tail_s'])[0]for t in (a,b)]).T
    h=te.History(f['om'],CFG['damping'],f['F'],dt,g)
    t=f['meas'][0][None,:,:]
    p=f['mom'].reshape(3,2,65*n+1,-1).transpose(0,2,1,3).reshape(-1,2,len(f['om']))
    data=[]
    for label,C in [('drift',t),('moment',p)]:
        init,env,r=te.bound(C,h)
        data.append(dict(name=label,initial=[a.tolist()for a in init],envelope=[a.tolist()for a in env],
             details=dict(r,time_segments=h.n,channels=len(C),dt=dt)))
    return dict(event=m['event'],station=m['station'],split=m['split'],data=data)
def process(req):
    ns,b,items,params,cfg,cache,key=req
    CFG.update(cfg)
    results=[];f=None
    start=time.perf_counter()
    for it in items:
        event=it[1]['event']
        p=cache/f'{ns}_{b}_{event}.json'
        if cache_guard.signed(p,key):r=load_json(p)
        else:
            if f is None:
                f=frame.solve_structure('P80d'+str(b),CFG,ns=ns,nf=8)
                print('Modal basis',ns,b,len(f['om']),round(time.perf_counter()-start,1),flush=True)
            r=solve(f,it,ns)
            r.update(key=key,ns=ns,b=b)
            s=p.with_suffix('.part')
            s.write_text(json.dumps(r,default=lambda x:x.item()),encoding='utf8')
            s.replace(p);cache_guard.attach(p,key)
        assert r['key']==key and r['event']==event and r['ns']==ns and r['b']==b
        results.append(r)
        print('Time',ns,b,len(results),event,r['station'],round(time.perf_counter()-start,1),
            [q['details']['added']for q in r['data']],[q['details']['max_initial_rel']for q in r['data']],flush=True)
        gc.collect()
    return results
def merge(outcome,base,ns,src):
    ref=table(src/'extrema.csv').set_index('event')
    rows=[];match=[];stats=[];arcrows=[];wins=[];curves=[]
    for f,g in zip(*outcome):
        assert f['event']==g['event']
        group='dates' if f['split']in ['earlier','later']else f['split']
        tag=dict(event=f['event'],station=f['station'],group=group,pile_m=1/ns)
        old=[];env=[]
        for b,u in zip([5,8],[f,g]):
            for t in u['data']:
                old.append(tuple(map(np.asarray,t['initial'])))
                A=tuple(map(np.asarray,t['envelope']));env.append(A)
                stats.append(dict(**tag,b_m=b,channel=t['name'],**t['details']))
                for ll,rr,q in zip(A[0][:-1],A[0][1:],A[1]):
                    wins.append(dict(**tag,b_m=b,channel=t['name'],from_deg=ll*90/np.pi,to_deg=rr*90/np.pi,a=q[0],b=q[1],c=q[2]))
                u0=np.unique(np.r_[A[0],old[-1][0],np.linspace(0,2*np.pi,721)])
                assert np.min(ae.eval2(A,u0)/ae.eval2(old[-1],u0))>=1-1e-9
        sampled,_=ae.analyse(old[0],old[2],old[1],old[3])
        now,arcs=te.analyse(env)
        rows.append(dict(**tag,**now))
        r=ref.loc[f['event']]
        for k in ('D_max_abs_pct','M_min_pct','M_max_pct','success_fraction'):
            err=abs(r[k]-sampled[k])
            assert err<2e-6,(k,f['event'],err)
            match.append(dict(**tag,quantity=k,real_sampled=r[k],complex_sampled=sampled[k],implementation=err,
                         refined=now[k],change=now[k]-sampled[k]))
        for s,t,w in arcs:arcrows.append(dict(**tag,from_deg=s,to_deg=t,interior_pass=int(w)))
        angle=np.arange(0,180.01,.25);t=np.deg2rad(2*angle)
        curves.append(pd.DataFrame(dict(**tag,deg=angle,drift_pct=ae.ratio(env[0],env[2],t),moment_pct=ae.ratio(env[1],env[3],t))))
    output(base/'comparison.csv',match);output(base/'diagnostics.csv',stats);output(base/'arcs.csv',arcrows)
    output(base/'harmonics.csv',wins);output(base/'angles.csv',pd.concat(curves,ignore_index=True))
    a=output(base/'extrema.csv',rows)
    print(ns,a.groupby('state').size().to_dict(),a.M_min_pct.min(),max(x['implementation']for x in match),flush=True)
    return a
def run(pilot):
    ctx=configure()
    stage='pilot'if pilot else'all'
    dest=out/stage
    folders={8:ar.out/'all/eighth',16:ar.out/'all/sixteenth'}
    if not pilot:assert load_json(out/'pilot/status.json')['complete']
    deps=[Path(__file__),home/'angle_refine.py',home/'time_enclosure.py',home/'directional.py',home/'angular_envelope.py',home/'cache_guard.py',
          d.out/'inputs.csv',d.out/'fine/mesh.csv',folders[8]/'extrema.csv']
    if not pilot:deps.append(folders[16]/'extrema.csv')
    deps+=sorted(m for p in d.paths[1:]for m in (p/'motions').glob('*.gz'))
    deps+=[p/'selection.csv' for p in d.paths[1:]]
    spec=dict(stage=stage,study=ctx['key'],tolerance=te.TOL,code={p.relative_to(home).as_posix():filehash(p) for p in deps})
    key=pipeline.checksum(spec)
    cache=Path(tempfile.gettempdir())/'temporal'/key
    cache.mkdir(exist_ok=True,parents=True)
    dump_json(dest/'status.json',dict(complete=False,settings=spec))
    tables=[]
    for ns in ([8]if pilot else [8,16]):
        keep=([CFG['pilot'][0],'2020p391429','2026p336037'] if pilot else
              list(table(d.out/'inputs.csv').event) if ns==8 else ar.subset())
        items=[q for q in d.records()if q[1]['event']in keep]
        assert len(items)==len(keep)
        jobs=[(ns,b,items,spec,dict(CFG),cache,key)for b in [5,8]]
        num=min(pipeline.number_workers(),2)
        if num==1:results=list(map(process,jobs))
        else:
            with ProcessPoolExecutor(max_workers=num,mp_context=mp.get_context('spawn'))as pool:
                results=list(pool.map(process,jobs))
        tables.append(merge(results,dest/('eighth' if ns==8 else 'sixteenth'),ns,folders[ns]))
    if not pilot:
        x,y=tables
        assert len(x)==59 and len(y)==9
        table0=x.merge(y,on=['event','station','group'],suffixes=('_8','_16'),validate='one_to_one')
        output(dest/'critical.csv',table0)
    dump_json(dest/'status.json',dict(complete=True,settings=spec,finished=stamp()))
if __name__=='__main__':run('--pilot'in sys.argv)
