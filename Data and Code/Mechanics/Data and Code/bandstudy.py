from study import *
import temporal as tp, time_enclosure as te, angle_refine as ar, directional as d, angular_envelope as ae
import cache_guard, gc, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
out=home/'results/bands'
op=home/'results/frame_time/all'
near=['2020p391429','2026p336037','2023p707798','1612426']
def worker(task):
    nf,ns,b,cut,items,cfg,folder,key,check=task
    CFG.update(cfg)
    t0=time.perf_counter()
    data=[];f=None
    for item in items:
        e=item[1]['event']
        p=folder/f'{nf}_{ns}_{b}_{cut}_{e}.json'
        if not cache_guard.signed(p,key):
            if f is None:
                f=frame.solve_structure('P80d'+str(b),CFG,nf=nf,ns=ns,cut=cut)
                assert f['om'][-1]/(2*np.pi)<=cut*(1+1.e-12)
            q=tp.solve(f,item,ns)
            q.update(nf=nf,ns=ns,cut=cut,b=b,key=key,meta=f['meta'])
            if check:
                base=d.compute(f,d.inputs(item),ns,True)
                for channel,pair in zip(q['data'],base['records']):
                    a=tuple(map(np.array,channel['initial']));z=tuple(map(np.array,pair))
                    theta=np.unique(np.r_[a[0],z[0],np.arange(3601)*np.pi/1800])
                    err=np.max(np.abs(ae.eval2(a,theta)/ae.eval2(z,theta)-1.))
                    assert err<1.e-8
                    channel.update(relerr=err,direct=base['direct'])
            tmp=p.with_suffix('.writing');tmp.write_text(json.dumps(q,default=lambda x:x.item()),encoding='utf8')
            tmp.replace(p);cache_guard.attach(p,key)
        q=load_json(p)
        assert (q['key'],q['nf'],q['ns'],q['cut'],q['b'],q['event'])==(key,nf,ns,cut,b,e)
        data.append(q)
        print('Band',nf,ns,b,cut,len(data),e,round(time.perf_counter()-t0,2),flush=True)
        gc.collect()
    return data
def extract(u,v):
    seq=[];meta=[];h=[]
    assert u['event']==v['event'] and u['b']==5 and v['b']==8
    for item in (u,v):
        assert (item['nf'],item['ns'],item['cut'])==(u['nf'],u['ns'],u['cut'])
        for c in item['data']:
            tup=tuple(map(np.asarray,c['envelope']))
            seq.append(tup)
            meta.append(dict(b_m=item['b'],n_modes=item['meta']['nmode'],top_hz=item['meta']['fmax_Hz'],
                         fraction_x=item['meta']['participation_X'],fraction_y=item['meta']['participation_Y'],
                         eigen_error=item['meta']['eig_error'],channel=c['name'],real_rel=c.get('relerr',''),
                         direct_rel=c.get('direct',''),**c['details']))
            if c['name']=='moment':
                r=tup[1]
                h.append(np.sqrt(np.max(r[:,0]+np.hypot(r[:,1],r[:,2]))))
    ans,arcs=te.analyse(seq)
    separate=100*(h[0]/h[1]-1)
    assert ans['M_min_pct_lo']-1.e-8<=separate<=ans['M_max_pct_hi']+1.e-8
    ans.update(separate_pct=separate)
    return ans,arcs,meta
def source(folder,events,nf,ns):
    g=table(folder/'extrema.csv')
    z=table(folder/'harmonics.csv')
    pick=z[(z.channel=='moment')&z.event.isin(events)].copy()
    pick['norm']=np.sqrt(pick.a+np.hypot(pick.b,pick.c))
    q=pick.groupby(['event','b_m']).norm.max().unstack()
    rows=[]
    for _,r in g[g.event.isin(events)].iterrows():
        rows.append(dict(r,nf=nf,ns=ns,cut=110,separate_pct=100*(q.loc[r.event,5]/q.loc[r.event,8]-1)))
    assert len(rows)==len(events)
    return rows
def run(step):
    ctx=configure()
    dest=out/step
    assert load_json(op/'status.json')['complete']
    allitems=d.records()
    selected=ar.subset()
    rest=[v[1]['event'] for v in allitems if v[1]['event'] not in selected]
    assert len(selected)==9 and len(rest)==50 and CFG['pilot'][0] in rest
    deps=[Path(__file__),home/'time_enclosure.py',home/'temporal.py',home/'angular_envelope.py',home/'directional.py',
        home/'angle_refine.py',home/'cache_guard.py',d.out/'fine/mesh.csv',op/'levels.csv']
    deps+=[p/'selection.csv' for p in d.paths[1:]]+[q for p in d.paths[1:]for q in sorted((p/'motions').glob('*.gz'))]
    for a in (tp.out/'all/eighth',op/'16'):
        deps.extend([a/'extrema.csv',a/'harmonics.csv',a/'arcs.csv'])
    if step!='pilot':
        assert load_json(out/'pilot/status.json')['complete']
    if step=='probe':
        assert load_json(out/'screen/status.json')['complete']
        deps.append(out/'screen/contrasts.csv')
    conf=dict(stage=step,ctx=ctx['key'],content={q.relative_to(home).as_posix():filehash(q) for q in deps},
              tol=te.TOL)
    key=pipeline.checksum(conf)
    cache=Path(tempfile.gettempdir())/'bandtest'/key;cache.mkdir(exist_ok=True,parents=True)
    dump_json(dest/'status.json',dict(complete=False,inputs=conf))
    if step=='pilot':
        cases=[(16,8,110,[CFG['pilot'][0]])]
    elif step=='screen':
        cases=[(16,8,110,rest)]
    else:
        changes=table(out/'screen/contrasts.csv')
        four=sorted(set(near)|set(changes[changes.changed==1].event))
        sel=sorted(set(selected)|set(four))
        cases=[(16,16,110,sel)]+[(nf,8,cut,four) for nf in [8,16] for cut in (80,150,200)]+[(16,16,200,four)]
    results=[];cells=[];refs=[]
    for nf,ns,cut,labels in cases:
        items=[v for v in allitems if v[1]['event']in labels]
        assert len(items)==len(labels)
        jobs=[(nf,ns,b,cut,items,dict(CFG),cache,key,step=='pilot') for b in (5,8)]
        if pipeline.number_workers()>1:
            with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:payload=list(pool.map(worker,jobs))
        else:payload=list(map(worker,jobs))
        for a,b in zip(*payload):
            group='dates' if a['split']in ['earlier','later']else a['split']
            tag=dict(event=a['event'],station=a['station'],group=group,nf=nf,ns=ns,cut=cut,pile_m=1/ns)
            y,arcs,meta=extract(a,b)
            results.append(dict(**tag,**y))
            cells.extend(dict(**tag,from_deg=x,to_deg=t,interior_pass=int(st))for x,t,st in arcs)
            refs.extend(dict(**tag,**m)for m in meta)
    output(dest/'diagnostics.csv',refs)
    if step=='screen':
        orig=source(tp.out/'all/eighth',selected+rest,8,8)
        results+=source(op/'16',selected,16,8)
        cells+=table(op/'16/arcs.csv').assign(nf=16,ns=8,cut=110).to_dict('records')
        q=pd.DataFrame(orig).merge(pd.DataFrame(results),on=['event','station','group'],suffixes=('_8','_16'),validate='one_to_one')
        q['changed']=(q.state_8!=q.state_16).astype(int)
        for col in ('D_abs_upper','M_min_pct','M_max_pct','success_fraction','separate_pct'):
            q['delta_'+col]=q[col+'_16']-q[col+'_8']
        output(dest/'contrasts.csv',q)
        assert len(q)==59
    elif step=='probe':
        results+=source(tp.out/'all/eighth',four,8,8)
        z=table(out/'screen/extrema.csv')
        results+=z[z.event.isin(four)].to_dict('records')
    output(dest/'arcs.csv',cells)
    a=output(dest/'extrema.csv',results)
    assert not a.duplicated(['event','nf','ns','cut']).any()
    stats=a.groupby(['nf','ns','cut']).agg(events=('event','nunique'),all_count=('state',lambda v:(v=='all').sum()),
        partial_count=('state',lambda v:(v=='partial').sum()),ambiguous=('state',lambda v:(v=='unresolved').sum()),
        minimum=('M_min_pct','min'),max_drift_bound=('D_abs_upper','max'),min_separate=('separate_pct','min')).reset_index()
    print(output(dest/'summary.csv',stats).to_string(index=False))
    dump_json(dest/'status.json',dict(complete=True,inputs=conf,finished=stamp()))
if __name__=='__main__':
    assert sys.argv[1] in ['pilot','screen','probe']
    run(sys.argv[1])

