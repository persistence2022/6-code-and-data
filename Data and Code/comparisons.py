from pathlib import Path
import itertools,argparse
import numpy as np
import pandas as pd

base=Path(__file__).resolve().parent
def table(group,name):
    return pd.read_csv(base/('Screening' if group=='Stress' else group)/'Data and Code'/(name+'.csv'),dtype={'layout':str,'event':str,'station':str})
def plot(i,name):
    return pd.read_csv(base/'Screening'/'Data and Code'/'plot_data'/('Fig'+str(i))/(name+'.csv'),dtype={'event':str})
def one(rows):
    if len(rows)!=1:raise ValueError('Expected one record')
    return rows.iloc[0]
def pile():
    k=one(table('Pile','results/certificate/all/constants').query('family==80'))
    K=np.array([[k.K11,k.K12],[k.K12,k.K22]])
    q=np.linalg.solve(np.linalg.cholesky(K).T,[0.,1.])
    assert abs((K@q)[0])<1e-12 and abs(q@K@q-1)<1e-12
    profiles=table('Pile','production/results/main/recovery')
    moments=[]
    for b in (5.,8.):
        r=profiles.query('family==80 and b_m==@b').sort_values('z_m')
        z=r.z_m.to_numpy()
        assert np.allclose(z,np.arange(521)*.125)
        v=r[['M1','M2']].to_numpy()@q
        assert np.argmax(abs(v))==0
        moments.append(v)
    gap=abs(moments[1]-moments[0])
    maxima=[abs(v).max()for v in moments]
    assert abs(maxima[0]-maxima[1])<1e-9
    minimum=table('Pile','results/section_check/all/minima')
    assert minimum.groupby('family').size().to_list()==[78,78]
    case=one(minimum.query('family==80 and b1_m==5 and b2_m==8'))
    assert case.couple_lower_MNm-1e-10<=gap.max()<=case.couple_upper_MNm+1e-10
    assert z[gap.argmax()]==case.couple_z_m
    pads=table('Pile','results/section_check/all/profiles')
    assert len(pads)==26 and (pads[['near_head_minus_u_lower_m','near_head_minus_M_lower_MNm','deep_aggregate_margin_lower_MNm']]>0).all().all()
    assert (minimum.couple_continuous_peak_gap_MNm==0).all()
    yield 'Pure couple','depth of greatest sampled difference',z[gap.argmax()],'m'
    yield 'Pure couple','absolute difference in signed moments',gap.max(),'MN m'
    yield 'Pure couple','common head magnitude',maxima[0],'MN m'
    s=table('Pile','results/section_check/all/optima').query("family=='both'")
    for _,r in s.iterrows():
        assert r.lower>r.other_upper
        label='Static '+r.objective
        yield label,'shallow depth',r.shallow_m,'m'
        yield label,'deep depth',r.deep_m,'m'
        yield label,'minimum separation lower bound',1e3*r.min_lower_MNm,'kN m'
        yield label,'retained fraction lower bound',100*r.fraction_lower,'%'
        if r.objective=='absolute':
            yield label,'critical half width lower bound',500*r.min_lower_MNm,'kN m'
            yield label,'critical half width upper bound',500*r.min_upper_MNm,'kN m'
            assert .8796<500*r.min_lower_MNm<500*r.min_upper_MNm<.8797
    yield 'Static','within family pairs',len(minimum),'pairs'
def inference():
    group='Inference'
    settings=one(table(group,'results/common_tolerance'))
    yield 'Instrument','relative tolerance',settings.e*1e6,'ppm'
    yield 'Instrument','absolute floor',settings.floor_Nm,'N m'
    r=one(table(group,'results/issued').query("mesh_m==.5 and station=='TUWZ' and b_m==8 and layout=='2.5+6'"))
    assert r.hi<r.target
    est=2*r.lo*r.hi/(r.lo+r.hi)
    assert abs(est-r.worst_estimate)<1e-12
    yield 'TUWZ 8 m','local radius',100*(r.hi-r.lo)/(r.hi+r.lo),'%'
    yield 'TUWZ 8 m','absolute relative error',100*abs(1-est/r.target),'%'
    g=table('Compatibility','results/grid')
    c=table('Compatibility','results/continuous')
    keys=['mesh_m','event','station','b_m','layout']
    dif=g.merge(c,on=keys,validate='one_to_one',suffixes=('_grid','_continuous'))
    assert len(dif)==len(c)==800
    changed=dif[dif.coverage_grid!=dif.coverage_continuous]
    fx=one(changed)
    assert fx.coverage_continuous==1
    yield 'Continuous recovery','changed cases',len(changed),'cases'
    yield 'Continuous recovery',fx.station+' at '+str(fx.b_m)+' m',fx.event,'event'
    for mesh in (.5,.25):
        box=g[g.mesh_m.eq(mesh)].pivot(index=['event','b_m'],columns='layout',values=['coverage','precision','joint'])
        assert box.shape==(200,9) and set(box.index.get_level_values(1))=={5,6,7,8}
        ev=box.groupby(level='event').min()
        assert len(ev)==50
        paired='2.5+6'
        for layout in ('6',paired):
            for measure in ['precision','coverage','joint']:
                yield f'Grid {mesh} m layout {layout}',measure,int(ev[measure][layout].sum()),'events'
        lc=box['coverage']
        separate=(lc['6']==1)&(lc['2.5']==1)&(lc[paired]==0)
        events=lc.index[separate].get_level_values('event').unique()
        assert ((ev['coverage'].loc[events,['2.5','6']].min(axis=1))==0).all()
        lost=(ev['joint']['6']==1)&(ev['joint'][paired]==0)
        assert ev['coverage']['2.5'][lost].eq(0).all()
        assert not ((ev['joint']['6']==0)&(ev['joint'][paired]==1)).any()
        yield f'Grid {mesh} m','separately covered but jointly unsupported',int(separate.sum()),'cases'
        yield f'Grid {mesh} m','events containing such cases',len(events),'events'
        yield f'Grid {mesh} m','lost events failing shallow coverage',int(lost.sum()),'events'
        keep=c[c.mesh_m.eq(mesh)]
        for layout in ['6',paired]:
            u=keep[keep.layout.eq(layout)].pivot(index='event',columns='b_m',values='joint')
            assert u.shape==(50,4) and not u.isna().any().any()
            yield f'Continuous {mesh} m layout {layout}','both tests',int(u.min(axis=1).sum()),'events'
        assert one(keep[(keep.event==fx.event)&(keep.b_m==5)&(keep.layout==paired)]).coverage==0
    summary=table('Compatibility','results/subset_summary')
    evs=table('Compatibility','results/subset_events')
    keys=['mesh_m','mask']
    freqs=evs.groupby(keys).setting.agg(['count','sum']).reset_index()
    a=summary.merge(freqs,on=keys,validate='one_to_one')
    assert len(a)==126 and (a['count']==50).all() and (a.setting==a['sum']).all()
    universe=list(itertools.combinations([2.5,6,19.5,20],2))
    for mesh,options in a.groupby('mesh_m'):
        assert set(options['mask'])==set(range(1,64))
        opt=options.loc[options.setting==options.setting.max()]
        best=one(opt.loc[opt.pairs==opt.pairs.min()])
        z=[pair for i,pair in enumerate(universe) if (int(best['mask'])>>i)&1]
        assert len(z)==best.pairs
        yield f'Compatible signals {mesh} m','largest covered set',int(best.setting),'events'
        yield f'Compatible signals {mesh} m','minimum number of pairs',len(z),'pairs'
        yield f'Compatible signals {mesh} m','distinct depths required',len(set(sum(z,()))),'depths'
def centrifuge():
    profiles=table('Centrifuge','results/interpretation/constrained_profiles')
    for force,f in profiles.groupby('force'):
        assert f.level_pct.eq(6).all() and len(f)==14
        s=f.set_index('depth_mm')
        for series in ['reference_Nm','constrained_Nm']:
            v=s[series]
            depth=abs(v).idxmax()
            shear=-(v.loc[30]-v.loc[24])/(.030-.024)
            yield force+' '+series,'peak depth',depth,'mm'
            yield force+' '+series,'mean shear between stations',shear,'N'
        assert abs(s.constrained_Nm.abs().max()-s.reference_Nm.abs().max())<1e-9
def earthquake():
    t=table('Direction','derived/terms').query("axis=='Y' and mesh_m==.5 and cut==110 and nf==8")
    assert np.allclose(t.total,t.profile+t.trajectory+t.dynamic,rtol=0,atol=1e-13)
    assert np.allclose(t.pile_pct,np.expm1(t.total)*100,rtol=0,atol=1e-10)
    y=t[t.family.eq(80)]
    assert len(y)==y.event.nunique()==59
    q=y.profile.abs()/(y.trajectory.abs()+y.dynamic.abs())
    yield 'Coupling 0.80','minimum ratio of contribution magnitudes',q.min(),'ratio'
    yield 'Coupling 0.80','dominant in both orders',int(y.both_orders.sum()),'events'
    same=table('Direction','results/governing_sections')
    assert set(same.event)==set(y.event)
    keep=(same.pile5==same.pile8)&(same.depth5_m==same.depth8_m)&(same.sample5==same.sample8)
    assert keep.eq(same.same_section_and_time).all()
    yield 'Coupling 0.80','coincident governing samples',int(keep.sum()),'events'
    misses=y.loc[y.pile_pct.lt(5)]
    assert set(misses.station)=={'APPS','GRZ'}
    for _,r in misses.iterrows():
        assert r.dynamic<0
        yield r.station,'change before dynamic residual',100*np.expm1(r.profile+r.trajectory),'%'
        yield r.station,'change after dynamic residual',r.pile_pct,'%'
    sub=t[t.family.eq(75)]
    assert len(sub)==25 and set(sub.event).issubset(set(y.event))
    raw=table('Direction','results/single_axis').query(
        "axis=='Y' and mesh_m==.5 and cut==110 and nf==8 and group in ['development','evaluation']")
    assert set(raw.event)==set(sub.event)
    for family,part in raw.groupby('family'):
        assert len(part)==part.event.nunique()==25
        act=100*(part.dynamic5_MNm/part.dynamic8_MNm-1.)
        ref=t[t.family.eq(family)].set_index('event').loc[part.event].pile_pct
        np.testing.assert_allclose(act.to_numpy(),ref.to_numpy(),atol=1.e-10,rtol=0.)
        yield 'Family %.2f'%(family/100.),'median change for the original 25 events along Y',act.median(),'%'
    yield 'Coupling 0.75','largest absolute change along Y',sub.pile_pct.abs().max(),'%'
    y2=table('Direction','results/directional_peaks').query("station=='WCDS' and nf==16 and pile_m==.125")
    v=one(y2[y2.cut==110])
    yield 'WCDS','separate maxima',v.separate_pct,'%'
    yield 'WCDS','shared minimum',v.M_min_pct,'%'
    yield 'WCDS','angle at minimum',v.M_min_deg,'degrees'
    yield 'WCDS','cutoffs with some increase below five percent',int((y2.M_min_pct_hi<5).sum()),'cutoffs'
def stress():
    same=table('Stress','results/sensitivity/indicator_ratios').query("band=='pair'")
    assert same['count'].eq(59).all() and len(same)==5
    yield 'First two modes','largest logarithmic span',same.log_span.abs().max(),'log ratio'
    q=table('Stress','results/resampling/modal').query("group=='evaluation' and method=='J' and reference=='D' and target_band=='total'")
    for _,v in q.iterrows():
        assert v.n==16
        yield 'Holdout '+v.proxy_band,'decrease in mean absolute log error',v.ref_loss-v.loss,'log ratio'
    u=table('Stress','results/resampling/contrasts').query("bootstrap=='stations' and method=='J' and group in ['evaluation','dates','new']")
    for label in ['D','R','PGA','RSSfit']:
        s=u[u.reference==label]
        assert len(s)==3 and s.replicates.eq(5000).all()
        yield 'Station intervals against '+label,'strictly negative',int(s.upper.lt(0).sum()),'groups'
        yield 'Station intervals against '+label,'include zero',int((s.lower.le(0)&s.upper.ge(0)).sum()),'groups'
    recorded=plot(18,'recorded')
    assert len(recorded)==250 and recorded.event.nunique()==50
    pos=recorded[recorded.peak_MPa.ge(355)]
    d=table('Stress','results/response/demands')
    loc=d.merge(pos[['model','event','station']],on=['model','event','station'],validate='many_to_one')
    assert set(loc.member)=={10} and set(loc.node)=={13} and set(loc.zeta)=={.02}
    yield 'Recorded','earthquake with a crossing',one(pos[['event']].drop_duplicates()).event,'event'
    yield 'Recorded','cases reaching threshold',len(pos),'cases'
    yield 'Recorded','estimated below threshold',int(pos.pred_MPa.lt(355).sum()),'cases'
    gods=table('Stress','results/response/gods')
    for label in ('H1','mesh','damping5','rotor_wet'):
        x=gods[gods.case.eq(label)]
        assert len(x)==5
        yield 'GODS '+label,'cases reaching threshold',int(x.peak_MPa.ge(355).sum()),'cases'
    fx=one(plot(18,'positive_calls').query("event=='2012p498491' and station=='FXBS' and model=='Head' and level_g==1.50"))
    assert fx.true_g<fx.level_g and fx.level_g/fx.pred_g<.90
    yield 'FXBS at 1.50 g','direct critical acceleration',fx.true_g,'g'
    yield 'FXBS at 1.50 g','estimated ratio',fx.level_g/fx.pred_g,'ratio'
    bound=table('Stress','results/operating/modal_bound_cases')
    assert (bound.upper_MPa+1e-9>=bound.peak_MPa).all()
    for scope,cases in bound.groupby('scope'):
        yield 'Threshold '+scope,'total',len(cases),'cases'
        yield 'Threshold '+scope,'excluded by sum',int(cases.upper_MPa.lt(355).sum()),'cases'
        yield 'Threshold '+scope,'direct crossings',int(cases.peak_MPa.ge(355).sum()),'cases'
def results():
    for part in (pile,inference,centrifuge,earthquake,stress):
        yield from part()
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Recover the comparisons used in the discussion from the distributed numerical results.')
    p.add_argument('out',type=Path,help='New CSV file outside the manuscript folder')
    a=p.parse_args()
    if a.out.resolve().is_relative_to(base.parent)or a.out.exists():p.error('Choose a new output path outside the source tree')
    if not __debug__:p.error('Enable assertions')
    body=pd.DataFrame(list(results()),columns=['comparison','measure','value','unit'])
    a.out.parent.mkdir(exist_ok=True,parents=True)
    body.to_csv(a.out,index=False,encoding='utf-8-sig',lineterminator='\n')
    print(len(body),'quantities')
