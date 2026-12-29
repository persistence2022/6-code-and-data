from artwork import *
from functools import lru_cache

@lru_cache(None)
def df(key):
    return pd.read_csv(out/(key+'.csv'),dtype={'station':str,'event':str,'layout':str})
def codename(d):
    return d.assign(split=d.group.replace({'dates':'added'}))
def state(d):
    return codename(d).assign(group=np.where(d.mesh_m==.25,'refined',np.where(d.group=='dates','dates','base')))
def compare_tol():
    d=df('at_six_metres')
    q=d[d.group.isin(['evaluation','development'])].groupby(['profiles','error_pct'],as_index=False).agg(
        n=('event','size'),before=('before','median'),after=('after','median'))
    return q.assign(domain=q.profiles.map({4:'four',13:'thirteen'}))
@lru_cache(None)
def depth_signal():
    d=df('condensed')
    i,j=np.triu_indices(13,1)
    data=[]
    for event,u in d[d.group.isin(['development','evaluation'])].groupby('event'):
        g=u.sort_values('interface_m').iloc[::64]
        y=g[[f'signal_z{k:02d}'for k in range(41)]].to_numpy().T
        t=g.target_MNm.to_numpy();ref=y[12].max();dr=100*abs(t[i]-t[j])/(t[i]+t[j])
        for alpha in [0.,.05,.1,.25,.5,1.]:
            meet=abs(y[:,i]-y[:,j])<=.01*(y[:,i]+y[:,j])+2*alpha*.01*ref
            for z,r in enumerate((meet*dr).max(axis=1)):
                data.append(dict(event=event,split=g.group.iat[0],depth_m=z*.5,floor_pct=alpha,radius_pct=r,
                                 maximum=100*y[z].max()/ref,minimum=100*y[z].min()/ref))
    return pd.DataFrame(data).groupby(['split','depth_m','floor_pct'],as_index=False).agg(n=('event','size'),
        median=('radius_pct','median'),worst=('radius_pct','max'),min_signal=('minimum','min'),max_signal=('maximum','max'))
def central():
    d=state(df('central_reading'))
    d=d[(d.split!='new')&((d.group!='refined')|(d.split=='evaluation'))]
    return d.groupby(['group','split','depth_m','rule'],as_index=False).agg(
        n=('event','size'),empty=('none','sum'),included=('true_in','sum'),contained=('contains','sum'),
        outside=('outside','sum'),width_median=('relative_halfwidth','median'),width_max=('relative_halfwidth','max'))
def refined():
    d=df('fixed_floor')
    d=d[(d.group=='evaluation')&d.b_m.isin([5,8])&d.depth_m.isin([6,19.5])]
    g=d[d.mesh_m==.5].merge(d[d.mesh_m==.25],on=['event','depth_m','b_m'],validate='1:1')
    return g.assign(signal_diff_pct=100*(g.signal_x/g.signal_y-1),target_diff_pct=100*(g.target_x/g.target_y-1),
                    target_grid_pct=100*(g.finer_target_y/g.target_y-1))[['event','depth_m','b_m','signal_diff_pct','target_diff_pct','target_grid_pct']]
def levels():
    d=codename(df('critical_floor'))
    env=d.groupby(['split','depth_m','relative_pct'],as_index=False).agg(n=('event','size'),critical_min=('critical_floor_pct','min'),
           median=('critical_floor_pct','median'),feasible_at_zero=('critical_floor_pct',lambda x:sum(x>0)),
           feasible_at_floor=('critical_floor_pct',lambda x:sum(x>.1)))
    best=env[env.split=='development'].sort_values(['critical_min','median','depth_m'],ascending=[False,False,True]).drop_duplicates('relative_pct')
    return env,env.merge(best[['relative_pct','depth_m']],on=['relative_pct','depth_m']).assign(selected=1)
def intersections():
    d=df('fixed_floor')
    sub=d[d.group!='development']
    records=[];cases=[]
    for label,ints in [('end',[5,8]),('inner',[6,7]),('all',[5,6,7,8])]:
        z=sub[sub.b_m.isin(ints)]
        s=z.groupby(['mesh_m','depth_m','group','station','event'],as_index=False).agg(
            common_low_pct=('same_lo_pct','max'),common_high_pct=('upper_pct','min'),
            n=('b_m','size'),paired=('one_candidate','min'),retained=('covers_profile','min'))
        s['shared']=(s.common_low_pct<np.minimum(s.common_high_pct,100)).astype(int)
        s['set']=label;cases.append(s)
        for (mesh,dep),t in z.groupby(['mesh_m','depth_m']):
            h=s[(s.mesh_m==mesh)&(s.depth_m==dep)]
            assert len(h)==50 and len(t)==50*len(ints)
            records.append(dict(mesh_m=mesh,depth_m=dep,set=label,group='nondev',n=len(t),events=len(h),shared=h.shared.sum(),
                      valid=t.valid.sum(),one_candidate=t.one_candidate.sum(),fixed=t.fixed_candidate.sum(),
                      covers_profile=t.covers_profile.sum(),compensated=(t.one_candidate-t.covers_profile).sum(),
                      bias_only=(t.valid-t.one_candidate).sum(),empty_one=len(t)-t.valid.sum(),met=t.met.sum(),
                      interval=t.interval.sum(),outer_only=(t.covers_all-t.one_candidate).sum(),paired=h.paired.sum()))
    return pd.DataFrame(records),pd.concat(cases,ignore_index=True)
def endpoints():
    z=df('fixed_floor')
    return state(z[(z.mesh_m==.5)&z.group.isin(['dates','evaluation'])&z.b_m.isin([5,8])].copy())
def full_coverage():
    z=endpoints()
    t=z.groupby(['group','split','depth_m'],as_index=False).agg(n=('event','size'),centre=('covers_centre','sum'),
          valid=('valid','sum'),contained=('covers_all','sum'),source=('covers_profile','sum'),
          median_worst_pct=('worst_pct','median'),signal=('signal_margin','first'))
    e=z.groupby(['split','depth_m','event']).covers_all.min().groupby(level=[0,1]).sum().reset_index(name='both')
    return t.merge(e,on=['split','depth_m']).assign(rule='both',floor_pct=.1)
def narrowing():
    d=endpoints()
    k=['event','station','split','group','b_m']
    m=d[d.depth_m==2.5].merge(d[d.depth_m==6],on=k,validate='1:1',suffixes=('_s','_l'))
    return m.assign(common=(m.valid_s+m.valid_l==2),floor_pct=.1,shrink_difference=m.shrink_pct_s-m.shrink_pct_l)[k+['common','floor_pct','shrink_difference','shrink_pct_s','shrink_pct_l']]
def order():
    b=df('depth_change')
    d=b[b.mesh_m==b.spacing_m].merge(df('fixed_floor')[['event','group']].drop_duplicates(),on='event')
    v=d[['M5','M6','M7','M8']].to_numpy()
    d['max_increase_pct']=100*(v[:,1:]/v[:,:-1]-1).max(axis=1)
    return d.rename(columns={'M'+str(i):'P'+str(i)+'_MNm'for i in range(5,9)})
def contrasts():
    d=df('layout_events')
    return d[(d.group!='development')&(d.mesh_m==.5)].groupby(['mesh_m','layout'],as_index=False).agg(
        events=('event','size'),covers=('common_covers','sum'),precise=('common_precise','sum'),both=('common_joint','sum')).assign(group='nondev',rule='common')
def motion():
    r=df('fixed_motion')
    u=r.groupby(['mesh_m','event'],as_index=False).agg(min_rise=('total','min'),max_rise=('total','max'),
          n_rises=('rise','sum'),max_endpoint=('endpoint_pct','max'),max_four=('four_pct','max'))
    d=df('depth_change')
    return d[(d.target=='other')&(d.spacing_m==.5)].merge(u,on=['mesh_m','event'],validate='1:1')
