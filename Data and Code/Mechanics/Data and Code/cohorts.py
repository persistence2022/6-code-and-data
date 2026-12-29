from study import *
import base,pipeline,assessment,transient,new_records
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
out=home/'results'
main=home/'production/results/main'
def workload(item):
    model,events,d,cache,key,options=item
    CFG.update(options)
    start=time.perf_counter()
    f=frame.solve_structure(model,CFG)
    meta=f['meta'];meta['assembly_seconds']=time.perf_counter()-start
    rows=[[]for _ in range(5)];audit=[]
    for e,(m,g) in events.items():
        name=model+'_Y_'+e
        js=cache/(name+'.json');p=d/'histories'/(name+'.npz')
        rec=pipeline.cached_case(js,p,key,name)
        status='cached' if rec else 'computed'
        if rec is None:
            pieces=transient.transient(f,m,g,'Y',CFG['damping'],tail=CFG['tail_s'],save=p)
            rec=dict(key=key,case=name,file=filehash(p),content=pieces)
            rec['checksum']=pipeline.checksum(rec)
            tmp=js.with_suffix('.part');tmp.write_text(pipeline.packed(rec),encoding='utf8');tmp.replace(js)
        for x,y in zip(rows,rec['content']):x.extend(y if isinstance(y,list)else [y])
        audit.append(dict(stem=name,case=status,digest=rec['file']))
    return meta,rows,audit,time.perf_counter()-start
def solve(events,d,key,models=None,ns=2):
    (d/'histories').mkdir(exist_ok=True,parents=True)
    names=models or CFG['primary'];cfg=dict(CFG,pile_steps_m=ns)
    cache=Path(tempfile.gettempdir())/'cohort_models'/key;cache.mkdir(parents=True,exist_ok=True)
    a=[(m,events,d,cache,key,cfg)for m in names]
    n=min(len(a),pipeline.number_workers())
    if n==1:result=list(map(workload,a))
    else:
        result=[None]*len(a)
        with ProcessPoolExecutor(max_workers=n,mp_context=mp.get_context('spawn')) as pool:
            slots={pool.submit(workload,v):i for i,v in reversed(list(enumerate(a)))}
            for future in as_completed(slots):
                idx=slots[future];r=future.result()
                print(d.name,names[idx],len(events),round(r[-1],3),stamp(),flush=True)
                result[idx]=r
    rows=[[]for _ in range(5)];hist=[];parts=[]
    for meta,tbl,audit,elapsed in result:
        parts.append(meta);hist.extend(audit)
        for x,y in zip(rows,tbl):x.extend(y)
    output(d/'histories.csv',hist);output(d/'model.csv',parts)
    data=[output(d/(k+'.csv'),x) for k,x in zip(('demands','first_passage','members','pile_peaks','costs'),rows)]
    a,c,u,b,t=data
    n0=len(names)*len(events);ids=['event','model','axis']
    assert len(a)==len(hist)==n0 and len(c)==7*n0 and len(u)==n0*126
    assert not u.duplicated(ids+['member','end']).any() and not b.duplicated(ids+['b_m','head']).any()
    assert not a.duplicated(ids).any() and np.all(c.above==(c.peak_ratio>=1))
    np.testing.assert_allclose(u.groupby(ids).peak_MPa.max().sort_index(),a.set_index(ids).peak_MPa.sort_index(),rtol=1e-11)
    assert all(filehash(d/'histories'/(r['stem']+'.npz'))==r['digest'] for r in hist)
    return data
def motions(group):
    d=home/('input' if group in ['pilot','initial'] else 'external/'+group)
    if group=='new':new_records.verify(d)
    src=table(d/'selection.csv')
    src=src.loc[src['filter']=='retained'].copy()
    if group=='pilot':src=src[src.event.isin(CFG['pilot'])]
    assert src.event.is_unique and src.sha256.is_unique
    return {e.event:read_motion(e,d) for e in src.sort_values('date').itertuples()}
def register(ctx,d,kind,events,ns,extra=()):
    sources=[Path(__file__),home/'new_records.py',home/'acquire.py',*extra]
    for group in ['new','dates']:
        if kind in ('new','fine') or group==kind:sources+=sorted(p for p in (home/'external'/group).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    record=dict(main=ctx['key'],group=kind,pile_cells_per_m=ns,events=[(k,v[0]['sha256'])for k,v in events.items()],
                sources={q.relative_to(home).as_posix():filehash(q)for q in sources})
    key=pipeline.checksum(record)
    dump_json(d/'fingerprint.json',record)
    dump_json(d/'completed.json',dict(key=key,complete=False))
    return key
def history(d,model,e,axis='Y'):
    stem=model+'_'+axis+'_'+e
    rows=table(d/'histories.csv')
    record=rows[rows.stem==stem];assert len(record)==1
    p=d/'histories'/(stem+'.npz')
    if filehash(p)!=record.iloc[0].digest:raise ValueError('Invalid history '+stem)
    return p
def verify_pilot(d):

    a,b=[table(z/'demands.csv') for z in [d,main]]
    test=a.merge(b,on=['event','axis','model'],validate='one_to_one')
    assert len(test)==20
    rv=[]
    for k in ['peak_MPa','D','R','J','critical_g','bending_pile_MNm','signed_axial_MPa','member','end','peak_s']:
        x,y=[pd.to_numeric(test[k+'_'+z],errors='coerce').values for z in ['x','y']]
        np.testing.assert_allclose(x,y,atol=1e-11,rtol=1e-9,equal_nan=True)
        rv.append(dict(quantity=k,n=int(np.isfinite(x).sum()),max_absolute=float(np.nanmax(abs(x-y)))))
    output(d/'match.csv',rv)
def apply(d,results):
    primary=table(main/'demands.csv')
    dev=primary[(primary.split=='development')&(primary.axis=='Y')]
    a=results[0]
    assert len(dev)==9*8 and set(a.station).isdisjoint(primary.station)
    pred,fit=assessment.fit_predict(dev,a)
    target=table(main/'fits.csv')
    ix=['axis','model','method']
    q=fit.merge(target,on=ix,validate='one_to_one')
    assert len(q)==35 and len(pred)==len(a)*7
    np.testing.assert_allclose(q.threshold_x,q.threshold_y,rtol=1e-12,atol=0.)
    for k in ['x','y']:q['slope_'+k]=pd.to_numeric(q['slope_'+k],errors='coerce')
    np.testing.assert_allclose(q.slope_x,q.slope_y,rtol=1e-10,atol=1e-12,equal_nan=True)
    output(d/'fit_comparison.csv',q);output(d/'predictions.csv',pred)
    output(d/'contrasts.csv',assessment.contrast(pred,'Y','new'))
    tables=[]
    for lvl in [0]+CFG['levels_g']:
        r=pred.copy();r['level_g']=lvl if lvl else r.pga_g
        r['original']=int(lvl==0);r['scale']=r.level_g/r.pga_g
        r['true']=r.level_g>=r.true_g;r['guess']=r.level_g>=r.pred_g
        r['relative_distance']=abs(r.level_g/r.pred_g-1)
        tables.append(r)
    c=output(d/'classifications.csv',pd.concat(tables,ignore_index=True))
    z=c.merge(results[1],on=['event','model','axis','level_g','original'],validate='many_to_one')
    assert len(z)==len(c) and (z.true==z.above).all()
    decisions=[]
    for scope,part in [('grid',c[c.original==0]),('recorded',c[c.original==1]),('le5',c[(c.original==0)&(c.scale<=5)])]:
        for method,y in part.groupby('method'):
            for e in CFG['review_pct']:
                mask=(y.relative_distance<=e/100).values if e else np.zeros(len(y),bool)
                decisions.append(assessment.counts(y,mask,'band',e,scope))
    output(d/'decisions.csv',decisions)
def mainrun(kind):
    tic=time.perf_counter();ctx=configure()
    d=out/('new_pilot' if kind=='pilot' else kind);d.mkdir(exist_ok=True,parents=True)
    if kind=='qc':
        inputset=motions('new')
        output(d/'new_motions.csv',[t[0]for t in inputset.values()]);return
    prior=load_json(main/'completed.json');assert prior['complete'] and prior['key']==ctx['key']
    if kind in ('new','fine'):
        saved=load_json(out/'new_pilot/completed.json');assert saved['complete'] and saved['study']==ctx['key']
    ns=4 if kind=='fine'else 2
    obj={}
    for g in (['initial','dates','new'] if kind=='fine' else [kind]):
        entries=motions(g);assert not set(obj)&set(entries);obj.update(entries)
    n=dict(pilot=4,new=19,fine=59)[kind]
    assert len(obj)==n and len({m['sha256']for m,x in obj.values()})==n
    extra=[main/'demands.csv',main/'fits.csv']
    key=register(ctx,d,kind,obj,ns,extra)
    output(d/'motions.csv',[x[0]for x in obj.values()])
    results=solve(obj,d,key,models=['P80d5','P80d8']if ns==4 else None,ns=ns)
    if kind=='pilot':verify_pilot(d)
    if kind=='new':
        assessment.profile_analysis(d,results[0],results[3])
        apply(d,results)
    dump_json(d/'completed.json',dict(key=key,study=ctx['key'],complete=True,finished=stamp(),events=n,
                                     runs=len(results[0]),elapsed_s=time.perf_counter()-tic))
    print('Complete',kind,n,stamp(),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('part',choices=['qc','pilot','new','fine'])
    mainrun(a.parse_args().part)

