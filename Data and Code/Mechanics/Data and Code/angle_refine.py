from study import *
import directional as d, angular_envelope as ae, cache_guard, transient, gc
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
out=home/'results/angle_refine'

study={'collocate':(4,2,1,8),'eighth_common':(8,4,1,8),'eighth':(8,8,1,8),
       'half_time':(8,8,2,8),'quarter_time':(8,8,4,8),'frame':(8,8,1,12),'sixteenth':(16,16,1,8)}
def subset():
    z=table(d.out/'fine/mesh.csv')
    return list(z.loc[z[['M_min_pct_a','M_min_pct_b']].min(axis=1)<=5.25,'event'])
def shift(data,factor):
    if factor==1:return data
    m,g,h=data;dt=m['dt_s']
    r,step=transient.ground(g,dt,factor,0)
    t,s=transient.ground(h,dt,factor,0)
    assert step==s and step*factor==dt and t[-1]==0 and r[-1]==0
    np.testing.assert_array_equal(r[:-1:factor],g)
    np.testing.assert_array_equal(t[:-1:factor],h)
    return dict(m,dt_s=step),r[:-1],t[:-1]
def task(args):
    cfg,ident,params,path,group,interface,selected,pilot=args
    CFG.update(cfg)
    a=path/ident;a.mkdir(parents=True,exist_ok=True)
    results={k:[]for k in group}
    s=[study[k]for k in group];n,depth,dt,nf=s[0];tic=time.perf_counter()
    assert all(row[0]==n and row[3]==nf for row in s)
    label='P80d'+str(interface)
    f=frame.solve_structure(label,CFG,ns=n,nf=nf)
    obs=f['mom'].reshape(3,2,65*n+1,-1)
    print(label,'pile elements/m',n,'jacket',nf,'assembly seconds',time.perf_counter()-tic,flush=True)
    built={k:dict(f,mom=obs[:,:,::n//study[k][1],:].reshape(-1,len(f['om']))) for k in group}
    count=0
    for item in d.records():
        event=item[1]['event']
        if event not in selected:continue
        data=None
        for k in group:
            n,depth,dt,nf=study[k]
            record=a/(k+'_'+label+'_'+event+'.json')
            if cache_guard.signed(record,ident):r=load_json(record)
            else:
                if data is None:data=d.inputs(item)
                val=shift(data,dt)
                r=d.compute(built[k],val,depth,check=pilot)
                r.update(key=ident,model=label,event=event,setting=k,elements_per_m=n,jacket=nf,
                         dt_div=dt,sections_per_m=depth,freq_count=len(f['om']),eigen_error=f['meta']['eig_error'])
                p=record.with_suffix('.part')
                p.write_text(json.dumps(r,default=lambda y:y.item()),encoding='utf8')
                p.replace(record);cache_guard.attach(record,ident)
            assert r['key']==ident and r['model']==label and r['event']==event and r['setting']==k
            results[k].append(r)
        count+=1
        if count%5==0 or len(selected)<=10:print(label,str(group),count,event,round(time.perf_counter()-tic,1),flush=True)
        gc.collect()
    assert all(len(x)==len(selected)for x in results.values())
    return results
def record(setting,arr,dest):
    rows=[];aud=[];signals=[];regions=[];n,m,s,nf=study[setting]
    for a,b in zip(*arr):
        assert a['event']==b['event']
        tag=dict(event=a['event'],station=a['station'],group='dates'if a['split']in ['earlier','later']else a['split'],
                  setting=setting,pile_m=1/n,sample_m=1/m,jacket=nf,dt_div=s,dt_s=a['dt'])
        x=[]
        for depth,entry in zip([5,8],[a,b]):
            for v,r in zip(entry['records'],entry['audits']):
                ab,q=map(np.array,v);x.append((ab,q))
                aud.append(dict(**tag,b_m=depth,n_modes=entry['freq_count'],eigen_error=entry['eigen_error'],
                           **r,brute_rel=entry['erp'],direct_rel=entry['direct']))
        nums,arcs=ae.analyse(x[0],x[2],x[1],x[3])
        rows.append(dict(**tag,**nums))
        t=np.arange(0.,180.01,.25)
        drift=ae.ratio(x[0],x[2],np.deg2rad(2*t))
        moment=ae.ratio(x[1],x[3],np.deg2rad(2*t))
        signals.append(pd.DataFrame(dict(**tag,deg=t,drift_pct=drift,moment_pct=moment)))
        for left,right,state in arcs:regions.append(dict(**tag,from_deg=left,to_deg=right,interior_pass=int(state)))
    output(dest/setting/'checks.csv',aud);output(dest/setting/'arcs.csv',regions)
    output(dest/setting/'angles.csv',pd.concat(signals,ignore_index=True))
    return output(dest/setting/'extrema.csv',rows)
def compare():
    names={'primary':(2,2,1,8),'fine':(4,4,1,8),**study}
    a=[]
    for key,(n,m,s,nf)in names.items():
        p={'primary':d.out/'all','fine':d.out/'fine'}.get(key,out/'all'/key)
        b=table(p/'extrema.csv')
        b=b.assign(setting=key,pile_m=1/n,sample_m=1/m,dt_div=s,jacket=nf)
        a.append(b)
    z=pd.concat(a,ignore_index=True)
    z['success_fraction']=z.success_fraction.clip(0.,1.)
    cols='event group station setting pile_m sample_m dt_div jacket D_max_abs_pct M_min_pct M_max_pct M_min_deg M_max_deg success_fraction all_angles any_open_arc grid_extreme_gap_pp'.split()
    output(out/'merged.csv',z[cols])
    risks=set(subset())
    q=z[~z.event.isin(risks)]
    assert q.groupby('event').all_angles.min().min()==1, 'Additional borderline cases must be examined'
    rows=[];ind=[]
    for u,v in [('primary','collocate'),('collocate','fine'),('fine','eighth_common'),('eighth_common','eighth'),
          ('primary','fine'),('fine','eighth'),('eighth','sixteenth'),('eighth','half_time'),('half_time','quarter_time'),('eighth','frame')]:
        g=z[z.setting==u].merge(z[z.setting==v],on=['event','station'],validate='one_to_one',suffixes=('_u','_v'))
        r=dict(previous=u,later=v,n=len(g),flips=(g.all_angles_u!=g.all_angles_v).sum(),prior=g.all_angles_u.sum(),now=g.all_angles_v.sum())
        tag=g[['event','station']].copy();tag['previous']=u;tag['later']=v
        for col in ['D_max_abs_pct','M_min_pct','M_max_pct','success_fraction']:
            h=g[col+'_v']-g[col+'_u'];r[col+'_max']=abs(h).max();r[col+'_median']=abs(h).median()
            r[col+'_witness']=g.loc[abs(h).idxmax(),'event'];tag[col+'_change']=h
        rows.append(r);ind.append(tag)
    output(out/'paired_differences.csv',pd.concat(ind,ignore_index=True))
    output(out/'comparisons.csv',rows)
    output(out/'critical.csv',z[z.event.isin(risks)][cols])
    result=[]
    for k,g in z.groupby('setting'):
        result.append(dict(setting=k,n=len(g),all_angles=g.all_angles.sum(),any_open_arc=g.any_open_arc.sum(),
           min_moment=g.M_min_pct.min(),max_moment=g.M_max_pct.max(),max_drift=g.D_max_abs_pct.max(),
           min_fraction=g.success_fraction.min(),threshold_distance=abs(g.M_min_pct-5).min()))
    print(output(out/'summary.csv',result).to_string(index=False))
def run():
    ctx=configure()
    arg='pilot' if '--pilot'in sys.argv else 'all'
    dest=out/arg
    assert load_json(d.out/'fine/completed.json')['complete']
    if arg=='all':assert load_json(out/'pilot/status.json')['complete']
    deps=[Path(__file__),home/'directional.py',home/'angular_envelope.py',home/'cache_guard.py',
          d.out/'all/completed.json',d.out/'fine/completed.json',d.out/'inputs.csv',d.out/'fine/mesh.csv']
    deps+=sorted(m for p in d.paths[1:]for m in (p/'motions').glob('*.gz'))
    options=dict(stage=arg,study=ctx['key'],code={p.relative_to(home).as_posix():filehash(p)for p in deps})
    mark=pipeline.checksum(options)
    selected=list(table(d.out/'inputs.csv').event);assert len(selected)==59 and len(subset())==9
    tmp=Path(tempfile.gettempdir())/'refine_angles'
    dump_json(dest/'status.json',dict(complete=False,settings=options))
    if arg=='pilot':work=[(['collocate'],CFG['pilot']),(['eighth_common','eighth'],CFG['pilot'])]
    else:work=[(['collocate'],selected),(['eighth_common','eighth'],selected),(['half_time','quarter_time'],subset()),
               (['frame'],subset()),(['sixteenth'],subset())]
    for batch,keep in work:
        jobs=[(dict(CFG),mark,options,tmp,batch,b,keep,arg=='pilot')for b in [5,8]]
        num=min(2,pipeline.number_workers())
        if num==1:q=list(map(task,jobs))
        else:
            with ProcessPoolExecutor(max_workers=num,mp_context=mp.get_context('spawn'))as pool:
                q=list(pool.map(task,jobs))
        for k in batch:
            data=record(k,[y[k]for y in q],dest)
            print(k,'full angular range',data.all_angles.sum(),'of',len(keep),'min gap',data.M_min_pct.min(),flush=True)
    if arg=='all':compare()
    dump_json(dest/'status.json',dict(complete=True,settings=options,finished=stamp()))
if __name__=='__main__':run()
