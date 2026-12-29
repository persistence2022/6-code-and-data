from study import *
import assessment
base=home/'production/results/main'
out=home/'results/operating'
def read(name,p=base):return pd.read_csv(p/(name+'.csv'),dtype={'event':str})
def compress(c):
    return dict(n=len(c),events=c.event.nunique(),supports=c.model.nunique(),pos=int(c.true.sum()),
           positive_events=c.loc[c.true,'event'].nunique(),stations=c.station.nunique())
def run():
    ctx=configure()
    assert load_json(base/'completed.json')['key']==ctx['key']
    out.mkdir(parents=True,exist_ok=True)
    dump_json(out/'completed.json',dict(complete=False))
    events=[];bins=[];calls=[];sc=[];cons=[];diag=[];pred=[];cost=[];risk=[]
    dev=read('demands');dev=dev[(dev.axis=='Y')&dev.model.isin(CFG['primary'])&(dev.split=='development')]
    thresholds=[]
    for name,fd in [('holdout',base),('added',home/'results/dates')]:
        u=read('demands',fd);z=u[(u.axis=='Y')&u.model.isin(CFG['primary'])&(u.split!='development')].copy()
        c=read('classifications',fd);c=c[(c.axis=='Y')&c.model.isin(CFG['primary'])].copy()
        a=read('predictions',fd);a=a[(a.axis=='Y')&a.model.isin(CFG['primary'])].copy()
        comp=assessment.contrast(a,'Y',name)
        cons.extend(comp)
        for method,g in a.groupby('method'):
            ee=g.groupby('event').abs_log.mean()
            ids=np.random.default_rng(CFG['seed']).integers(0,len(ee),(CFG['bootstrap'],len(ee)))
            lo,hi=np.quantile(ee.values[ids].mean(axis=1),[.025,.975])
            sc.append(dict(group=name,method=method,n=len(ee),cases=len(g),mean=ee.mean(),low=lo,high=hi,
                   median=g.abs_log.median(),signed=g.log_error.mean(),p95=g.abs_log.quantile(.95),maximum=g.abs_log.max()))
        for k,g in z.groupby('model'):
            for feature in ('D','J','R'):
                tr=dev[dev.model==k]
                vals=tr[feature]*FY/tr.peak_MPa
                u=g[feature]*FY/g.peak_MPa
                for e,x in zip(g.event,u):
                    thresholds.append(dict(group=name,model=k,feature=feature,event=e,level=x,
                              train_lo=vals.min(),train_hi=vals.max(),covered=vals.min()<=x<=vals.max()))
                for label,arr in [('development',vals),('retrospective',pd.concat([u,vals]))]:
                    lo,hi=arr.min(),arr.max()
                    for x in g.itertuples():
                        for pg in [0]+CFG['levels_g']:
                            v=pg if pg else x.pga_g
                            measure=getattr(x,feature)*v/x.pga_g
                            state='clear' if measure<lo else 'flag' if measure>=hi else 'review'
                            truth=v>=x.critical_g
                            err=(state=='clear' and truth)or(state=='flag'and not truth)
                            calls.append(dict(group=name,basis=label,model=k,event=x.event,
                               station=x.station,method=feature,pga=v,scale=v/x.pga_g,original=int(not pg),observed=measure,
                               lower=lo,upper=hi,truth=truth,decision=state,wrong=err))
        g=c[c.method=='J']
        for m,tab in [('grid',g[g.original==0]),('raw',g[g.original==1]),
                  ('le5',g[(g.original==0)&(g.scale<=5)]),('gt5',g[(g.original==0)&(g.scale>5)])]:
            bins.append(dict(group=name,stratum=m,**compress(tab),minimum=tab.scale.min(),maximum=tab.scale.max()))
        for event,tab in g.groupby('event'):
            a=tab[tab.original==0]
            events.append(dict(group=name,event=event,station=tab.station.iloc[0],recorded=int(tab[tab.original==1].true.sum()),
                    scaled=int(a.true.sum()),le5=int(a[a.scale<=5].true.sum()),min_ratio=a[a.true].scale.min()))
        for method,g in c[c.original==0].groupby('method'):
            ranked=g.sort_values(['relative_distance','event','model','level_g'])
            for q in range(len(g)+1):
                if q>round(len(g)*.35) and q<len(g):continue
                mask=np.arange(len(g))<q
                cost.append(assessment.counts(ranked,mask,'count',q,name))
            for e in CFG['review_pct']:
                mask=(g.relative_distance<=e/100).values if e else np.zeros(len(g),bool)
                a=g.assign(reviewed=mask)
                a['miss']=(a.true&~a.guess&~a.reviewed)
                a['false_alarm']=(~a.true&a.guess&~a.reviewed)
                risk.append(dict(group=name,method=method,band=e,**compress(a),misses=int(a.miss.sum()),
                     missed_events=a.loc[a.miss,'event'].nunique(),alarms=int(a.false_alarm.sum()),
                     alarm_events=a.loc[a.false_alarm,'event'].nunique(),reviews=int(a.reviewed.sum()),
                     reviewed_events=a.loc[a.reviewed,'event'].nunique()))
        for r in z.itertuples():
            diag.append(dict(group=name,event=r.event,model=r.model,member=r.member,end=r.end,node=r.node,
                  bending=r.bending_MPa/r.peak_MPa,lag_D=abs(r.D_s-r.peak_s),lag_J=abs(r.J_s-r.peak_s),
                  lag_R=abs(r.R_s-r.peak_s),D_at_tilt=r.tilt_at_D,D_at_flex=r.flex_at_D,signed_D=r.signed_D))
    ca=output(out/'interval_calls.csv',calls)
    assert not ca[(ca.basis=='retrospective')&ca.wrong].shape[0]
    intervals=[]
    for (g,b,k,raw),a in ca.groupby(['group','basis','method','original']):
        intervals.append(dict(group=g,basis=b,method=k,original=raw,n=len(a),miss=(a.truth&a.wrong).sum(),
               alarm=(~a.truth&a.wrong).sum(),review=(a.decision=='review').sum()))
    th=output(out/'thresholds.csv',thresholds)
    assert len(th)==465
    z=output(out/'diagnostics.csv',diag)
    assert np.max(abs(z.D_at_tilt+z.D_at_flex-z.signed_D))<1.e-10
    for file,rows in [('interval_summary',intervals),('cartesian_cases',bins),('event_outcomes',events),
         ('method_estimates',sc),('common_contrasts',cons),('budget',cost),('review',risk)]:
        output(out/(file+'.csv'),rows)
    fixed=read('decisions')
    frozen=fixed[(fixed.group=='primary')&(fixed.axis=='Y')&(fixed.rule=='budget')&(fixed.band<=34)].copy()
    frozen['number']=np.round(frozen.n*frozen.band/100)
    rebuilt=pd.DataFrame(cost)
    w=frozen.merge(rebuilt[rebuilt.group=='holdout'],left_on=['method','number'],right_on=['method','band'])
    for k in ['misses','false_alarms','review']:assert len(w)==126 and (w[k+'_x']==w[k+'_y']).all()
    dump_json(out/'completed.json',dict(study=ctx['key'],key=filehash(__file__),
             added=load_json(home/'results/dates/completed.json')['key'],complete=True,finished=stamp()))
if __name__=='__main__':run()
