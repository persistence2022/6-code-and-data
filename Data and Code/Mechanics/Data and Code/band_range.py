from study import *
import bandstudy as bs, directional as di, time_enclosure as te
import itertools,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
base=home/'results/bands'
cuts=(80,110,150,200)
def category(states):
    assert len(states)==4 and set(states)<={'all','partial','unresolved'}
    if 'all' in states and 'partial' in states:return 'changes'
    if 'unresolved' in states:return 'unresolved'
    return 'always' if 'all'in states else 'never'
def direct(a,b):
    if a>5:return 'all'
    if b<=5:return 'partial'
    return 'unresolved'
def verify(t):
    assert (t.nf==16).all()and(t.ns==8).all()and(t.pile_m==.125).all()
    assert not t.duplicated(['event','cut']).any()
    assert (t.M_min_pct_lo>0).all()and(t.M_min_pct_lo<=t.M_min_pct).all()and(t.M_min_pct<=t.M_min_pct_hi).all()
    assert (t.D_abs_upper<1.).all()
    assert (t.separate_pct+1.e-8>=t.M_min_pct_lo).all() and (t.separate_pct-1.e-8<=t.M_max_pct_hi).all()
    assert (t.success_fraction+1.e-10>=t.success_fraction_lo).all()and(t.success_fraction-1.e-10<=t.success_fraction_hi).all()
    assert [direct(r.M_min_pct_lo,r.M_min_pct_hi) for r in t.itertuples()]==list(t.state)
def panel(t):
    verify(t)
    rows=[]
    for event,v in t.groupby('event'):
        w=v.sort_values('cut');assert tuple(w.cut)==cuts
        assert w.station.nunique()==w.group.nunique()==1
        p=w.M_min_pct.to_numpy();s=list(w.state)
        assert np.isfinite(p).all()
        rows.append(dict(event=event,station=w.station.iat[0],group=w.group.iat[0],classification=category(s),
             approved=sum(q=='all'for q in s),span_pp=np.ptp(p),minimum=p.min(),maximum=p.max(),
             lower=w.M_min_pct_lo.min(),upper=w.M_min_pct_hi.max(),share_min=w.success_fraction.min(),
             **{f'min_{k}':x for k,x in zip(cuts,p)},**{f'state_{k}':x for k,x in zip(cuts,s)}))
    return pd.DataFrame(rows)
def paired(p):
    ans=[]
    for a,b in itertools.combinations(cuts,2):
        A=p[f'state_{a}'];B=p[f'state_{b}']
        delta=p[f'min_{b}']-p[f'min_{a}']
        ans.append(dict(first_hz=a,second_hz=b,events=len(p),to_all=((A=='partial')&(B=='all')).sum(),
            to_partial=((A=='all')&(B=='partial')).sum(),unresolved=((A=='unresolved')|(B=='unresolved')).sum(),
            median_pp=delta.median(),median_abs_pp=delta.abs().median(),max_abs_pp=delta.abs().max(),
            minimum_pp=delta.min(),maximum_pp=delta.max(),max_event=p.event.iloc[np.argmax(delta.abs().to_numpy())]))
    return pd.DataFrame(ans)
def test():
    for x in itertools.product(['all','partial','unresolved'],repeat=4):
        c=category(x)
        assert (c=='changes')==any((a=='all'and b=='partial')for a in x for b in x)
        assert (c=='always')==all(a=='all' for a in x)
        assert (c=='never')==all(a=='partial'for a in x)
    assert direct(5.,5.)=='partial'and direct(5.,5.1)=='unresolved'and direct(5.01,5.1)=='all'
    near=table(base/'probe/extrema.csv')
    p=panel(near[(near.nf==16)&(near.ns==8)])
    assert len(p)==4 and len(paired(p))==6
    print('81 four-cutoff cases, equality and four archived paired records verified.')
def run(pilot):
    ctx=configure();dest=base/('span_pilot'if pilot else 'span')
    done=base/'span_pilot/status.json'
    src=[];files={'study.py','bandstudy.py','cache_guard.py','time_enclosure.py','directional.py','temporal.py',
                  'angular_envelope.py','band_range.py','angle_refine.py','cohorts.py'}
    for lab in ('screen','probe'):
        f=base/lab
        v=load_json(f/'status.json');assert v['complete']
        assert v['inputs']['ctx']==ctx['key'] and v['inputs']['tol']==te.TOL
        src.append(f/'extrema.csv')
        for k in v['inputs']['content']:
            if k.startswith(('input/','external/')):assert filehash(home/k)==v['inputs']['content'][k]
    src.extend(home/z for z in sorted(files))
    src.extend(m for path in di.paths[1:]for m in [path/'selection.csv',*sorted((path/'motions').glob('*.gz'))])
    meta=dict(model=ctx['key'],tol=te.TOL,nf=16,ns=8,cuts=list(cuts),dependencies={m.relative_to(home).as_posix():filehash(m)for m in src})
    key=pipeline.checksum(meta)
    prev=table(base/'screen/extrema.csv');near=table(base/'probe/extrema.csv')
    near=near[(near.nf==16)&(near.ns==8)].copy()
    assert len(prev)==59 and set(prev.cut)=={110}
    panel(near);assert len(near)==16
    pick=prev[prev.event.isin(near.event)].sort_values('event')
    z=near[near.cut==110].sort_values('event')
    for c in ('M_min_pct','M_max_pct','D_abs_upper','success_fraction','separate_pct','event','station','group','state'):
        np.testing.assert_array_equal(pick[c].to_numpy(),z[c].to_numpy())
    items=[v for v in di.records()if v[1]['event']not in set(near.event)]
    assert len(items)==55
    if pilot:
        items=[q for q in items if q[1]['event']==CFG['pilot'][0]]
        assert len(items)==1 and items[0][1]['event'] in set(prev[prev.group=='development'].event)
        levels=[80]
    else:
        info=load_json(done)
        assert info['complete']and info['key']==key
        levels=[80,150,200]
    dump_json(dest/'status.json',dict(complete=False,key=key,settings=meta))
    cache=Path(tempfile.gettempdir())/'spectral_range'/key;cache.mkdir(parents=True,exist_ok=True)
    rows=[];aux=[];all_arcs=[]
    for cut in levels:
        tasks=[(16,8,b,cut,items,dict(CFG),cache,key,pilot)for b in [5,8]]
        if pipeline.number_workers()>1:
            with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
                vals=list(pool.map(bs.worker,tasks))
        else:vals=list(map(bs.worker,tasks))
        for L,R in zip(*vals):
            s='dates' if L['split']in ('earlier','later')else L['split']
            t=dict(event=L['event'],station=L['station'],group=s,nf=16,ns=8,cut=cut,pile_m=.125)
            r,arcs,check=bs.extract(L,R)
            assert len(check)==4
            if pilot:assert max(z['real_rel']for z in check)<1e-8
            rows.append(dict(**t,**r))
            aux.extend(dict(**t,**q)for q in check)
            all_arcs.extend(dict(**t,from_deg=x,to_deg=y,interior_pass=int(p))for x,y,p in arcs)
    output(dest/'diagnostics.csv',aux)
    output(dest/'arcs.csv',all_arcs)
    t=pd.DataFrame(rows);verify(t)
    if pilot:output(dest/'extrema.csv',t)
    else:
        assert len(t)==165
        allrows=pd.concat([prev,near[near.cut!=110],t],ignore_index=True)
        assert len(allrows)==236
        w=output(dest/'extrema.csv',allrows.sort_values(['event','cut']))
        p=output(dest/'records.csv',panel(w))
        print(output(dest/'differences.csv',paired(p)).to_string(index=False))
        a=w.groupby('cut').agg(events=('event','size'),all_count=('state',lambda r:(r=='all').sum()),
           partial=('state',lambda r:(r=='partial').sum()),ambiguous=('state',lambda r:(r=='unresolved').sum()),
           minimum=('M_min_pct','min'),max_drift_bound=('D_abs_upper','max'),min_separate=('separate_pct','min')).reset_index()
        print(output(dest/'summary.csv',a).to_string(index=False))
        print(p.groupby('classification').size())
    dump_json(dest/'status.json',dict(complete=True,key=key,settings=meta,finished=stamp()))
if __name__=='__main__':
    if '--test'in sys.argv:test()
    else:run('--pilot'in sys.argv)
