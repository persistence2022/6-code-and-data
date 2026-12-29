from inference import *

def changes(raw):
    key=['event','model','axis']
    ret=[]
    for label,a in raw.groupby('variant'):
        t=a[a.split=='development']
        z=a[a.split=='evaluation']
        p,_=fit_predict(t,z)
        if label in ('X','Y'):
            for model,g in p.groupby('model'):
                ret.extend(contrast(g,label,model))
            w=p[p.model.isin(MODELS)]
            ret.extend(contrast(w,label,'primary'))
            if label=='Y':
                ret.extend(contrast(p,label,'all_models'))
                ret.extend(contrast(w[~w.station.isin(t.station)],label,'new_station'))
        else:ret.extend(contrast(p,'Y',label))
    return pd.DataFrame(ret)

def variants(dest):
    out=dest/'sensitivity'
    data=dest/'response'
    raw,primary,by_band=input_data(dest)
    v=table(data/'controls.csv')
    earlier=raw[raw.split.isin(['development','evaluation'])]
    gravity=earlier[earlier.model.isin(MODELS)].copy()
    gravity['critical_gravity_g']=gravity.critical_gravity_g.astype(float)
    z=gravity.rename(columns={'split':'split_main','member':'member_main','end':'end_main'}).copy()
    z['gravity_member']=z.gravity_member.astype(int)
    z['gravity_end']=z.gravity_end.astype(int)
    z['bending_share']=z.bending_MPa/z.peak_MPa
    z['gravity_factor']=z.critical_gravity_g/z.critical_g
    output(out/'mechanism.csv',z)
    gravity['critical_g']=gravity.critical_gravity_g
    valid=pd.concat([earlier.assign(variant='Y'),v,gravity.assign(variant='gravity')],ignore_index=True)
    u=changes(valid)
    u=u[(u.method=='J')&(u.reference=='D')]
    output(out/'contrasts.csv',u)
    ans=pd.read_csv(data/'gods.csv')
    check=[]
    for model,d in ans.groupby('model'):
        u=d.set_index('case')
        for x,y,dt in [('H1','mesh',.005),('H1','half',.0025),('half','quarter',.00125)]:
            a=u.loc[x];b=u.loc[y];same=a.hit==b.hit
            change=100*(a.peak_MPa/b.peak_MPa-1);delta=abs(a.first_s-b.first_s)
            site=bool(a.first_member==b.first_member and a.first_end==b.first_end)
            check.append(dict(model=model,coarse=x,fine=y,difference_pct=change,changed=not same,delta_s=delta,
                same_end=site,ok=bool(same and site and abs(change)<=1 and (not b.hit or delta<=dt*2+1.e-10))))
    output(out/'convergence.csv',check)
    if not all(k['ok'] for k in check):raise ArithmeticError('Check refinement at GODS')
    rows=[]
    for mod,g in earlier[earlier.split=='development'].groupby('model'):
        y=dict(model=mod,static_J_pct=100*g.J_static.iloc[0])
        for k in PARTS:
            u=np.log(g[k]*g.critical_g/g.pga_g)
            tr=np.exp(np.median(u))
            y[k+'_pct']=100*tr
            y[k+'_floor']=.5*(u.max()-u.min())
            c=.5*(u.max()+u.min())
            np.testing.assert_allclose(max(abs(u-c)),y[k+'_floor'])
        rows.append(y)
    output(out/'threshold_floors.csv',rows)
    pairs=[]
    for band,z in by_band.groupby('band'):
        for mod,t in z.groupby('model'):
            rat=t.J/t.D
            pairs.append(dict(band=band,model=mod,count=len(t),lo=rat.min(),hi=rat.max(),
                              log_span=np.log(rat.max()/rat.min())))
    output(out/'indicator_ratios.csv',pairs)

def alternatives(dest):
    all_data,primary,b=input_data(dest)
    training=all_data[all_data.split=='development']
    dev=primary[primary.group=='development']
    groups={}
    checks=[]
    for group,name in [('evaluation','holdout'),('dates','added')]:
        z=primary[primary.group==group].copy()
        a,f=fit_predict(training,z)
        if name=='holdout':
            output(dest/'operating/weights.csv',f[f.method=='DJ'][['model','n_train','unconstrained_slope','slope','threshold']])
        for mod,fit in f[f.method=='DJ'].groupby('model'):
            if fit.slope.iloc[0]==1:
                u=a[a.model==mod].pivot(index='event',columns='method',values='pred_g')
                np.testing.assert_array_equal(u.DJ,u.J)
        b5,_=fit_predict(dev,z)
        five=b5[b5.method=='PoolD'].copy()
        five['method']='Pool5'
        a=pd.concat([a,five],ignore_index=True)
        standard=table(dest/'resampling/forecasts.csv')
        match=standard[standard.group==group].merge(a,on=['event','model','method'],validate='one_to_one')
        assert len(match)==len(z)*3
        np.testing.assert_allclose(match.pred_g_x,match.pred_g_y,rtol=1e-11,atol=1e-13)
        allcalls=[]
        for prop in [0]+CFG['levels_g']:
            u=a.copy()
            u['level_g']=prop or a.pga_g
            u['original']=int(not prop)
            u['scale']=u.level_g/u.pga_g
            u['true']=u.level_g>=u.true_g
            u['guess']=u.level_g>=u.pred_g
            u['relative_distance']=abs(u.level_g/u.pred_g-1)
            allcalls.append(u)
        c=pd.concat(allcalls,ignore_index=True)
        groups[name]=(z,a,c)
    operating(dest,dev,groups)
    stress(dest,groups)
    sites(dest,groups)
    return groups

def compress(c):
    return dict(n=len(c),events=c.event.nunique(),supports=c.model.nunique(),pos=int(c.true.sum()),
           positive_events=c.loc[c.true,'event'].nunique(),stations=c.station.nunique())
def operating(dest,dev,groups):
    out=dest/'operating'
    decisions=[]
    events=[];bins=[];calls=[];sc=[];cons=[];diag=[];pred=[];cost=[];risk=[]
    thresholds=[]
    for name,(z,a,c) in groups.items():
        comp=contrast(a,'Y',name)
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
            if method in PARTS:
                for band in (0,int(100*CFG['review_band'])):
                    mask=(g.relative_distance<=band/100).values if band else np.zeros(len(g),bool)
                    decisions.append(counts(g,mask,'band',band,name))
                if name=='holdout':
                    for keep in range(0,101,2):
                        mask=np.arange(len(g))<round(keep*.01*len(g))
                        decisions.append(counts(ranked,mask,'budget',keep,name))
            if method not in PARTS:continue
            for q in range(len(g)+1):
                if q>round(len(g)*.35) and q<len(g):continue
                mask=np.arange(len(g))<q
                cost.append(counts(ranked,mask,'count',q,name))
        for r in z.itertuples():
            diag.append(dict(group=name,event=r.event,model=r.model,member=r.member,end=r.end,node=r.node,
                             bending=r.bending_MPa/r.peak_MPa,lag_D=abs(r.D_s-r.peak_s),
                             lag_J=abs(r.J_s-r.peak_s),lag_R=abs(r.R_s-r.peak_s)))
    ca=output(out/'interval_calls.csv',calls)
    assert not ca[(ca.basis=='retrospective')&ca.wrong].shape[0]
    intervals=[]
    for (g,b,k,raw),a in ca.groupby(['group','basis','method','original']):
        intervals.append(dict(group=g,basis=b,method=k,original=raw,n=len(a),miss=(a.truth&a.wrong).sum(),
               alarm=(~a.truth&a.wrong).sum(),review=(a.decision=='review').sum()))
    th=output(out/'thresholds.csv',thresholds)
    assert len(th)==465
    z=output(out/'diagnostics.csv',diag)
    for file,rows in [('interval_summary',intervals),('cartesian_cases',bins),('event_outcomes',events),
         ('method_estimates',sc),('common_contrasts',cons),('budget',cost)]:
        output(out/(file+'.csv'),rows)
    output(out/'grid_decisions.csv',decisions)

def stress(dest,groups):
    out=dest/'operating'
    rows=[];result=[];interval=[];archive=[]
    for group,(d,v,c) in groups.items():
        p=v.merge(d[['event','model','axis','critical_g','peak_MPa','member','end']],on=['event','model','axis'],validate='many_to_one')
        p['pred_MPa']=FY*p.pga_g/p.pred_g
        p['signed_MPa']=p.pred_MPa-p.peak_MPa;p['absolute_MPa']=p.signed_MPa.abs()
        p['abs_ln_check']=abs(np.log(p.pred_MPa/p.peak_MPa))
        p['signed_pct']=100*p.signed_MPa/p.peak_MPa
        p['true_hit']=p.peak_MPa>=FY;p['pred_hit']=p.pred_MPa>=FY
        p['group']=group
        assert max(abs(p.abs_ln_check-p.abs_log))<1.e-10
        archive.append(p)
        for method,t in p.groupby('method'):
            x=t.groupby('event').absolute_MPa.mean().values
            z=t.iloc[t.absolute_MPa.argmax()]
            result.append(dict(group=group,method=method,n=len(t),events=len(x),mean_MPa=x.mean(),
             median_MPa=t.absolute_MPa.median(),max_MPa=t.absolute_MPa.max(),worst_event=z.event,
             worst_model=z.model,mean_signed_MPa=t.signed_MPa.mean(),median_signed_pct=t.signed_pct.median(),
             true_hits=t.true_hit.sum(),misses=(t.true_hit&~t.pred_hit).sum(),alarms=(~t.true_hit&t.pred_hit).sum()))
        b=p.drop(columns='abs_log').rename(columns={'absolute_MPa':'abs_log'})
        rows.extend(contrast(b,'Y',group))
        calls=pd.read_csv(out/'interval_calls.csv',dtype={'event':str})
        q=calls[(calls.group==group)&(calls.basis=='development')&(calls.original==1)]
        a=q.merge(p[['event','model','method','peak_MPa']],on=['event','model','method'],validate='one_to_one')
        a['estimate_low']=FY*a.observed/a.upper;a['estimate_high']=FY*a.observed/a.lower
        a['inside']=(a.estimate_low<=a.peak_MPa)&(a.estimate_high>=a.peak_MPa)
        assert ((a.estimate_high<FY)==(a.decision=='clear')).all()
        assert ((a.estimate_low>=FY)==(a.decision=='flag')).all()
        interval.append(a)
    output(out/'stress_recorded.csv',pd.concat(archive,ignore_index=True))
    output(out/'stress_intervals.csv',pd.concat(interval,ignore_index=True))
    output(out/'stress_metrics.csv',result)
    output(out/'stress_contrasts_MPa.csv',rows)

def sites(dest,groups):
    out=dest/'sites'
    rng=np.random.default_rng(CFG['seed'])
    nboot=CFG['bootstrap']
    all0=table(dest/'operating/stress_recorded.csv')
    rows=[];series=[];loo=[];sss=[]
    m=table(dest/'response/motions.csv')
    for g,(q0,p,c) in groups.items():
        p=p[p.method!='Pool5']
        p=p[(p.axis=='Y')&p.model.isin(CFG['primary'])]
        original=p[p.method=='J'].copy()
        st=all0[all0.group==g].groupby(['event','method']).absolute_MPa.mean().unstack()
        ev=p.groupby(['station','event','method']).abs_log.mean().unstack().reset_index().sort_values(['station','event'])
        ev=ev.merge(m[['event','event_date','split']],on='event',validate='one_to_one')
        assert len(ev)==(16 if g=='holdout'else 15)
        assert len(original)==len(ev)*5
        assert np.allclose(p.abs_log,abs(np.log(p.pred_g/p.true_g)),rtol=1e-9,atol=2.e-14)
        q=ev.groupby('station').size();names=q.index
        iid=rng.integers(0,len(q),size=(nboot,len(q)))
        count=q.values[iid].sum(axis=1)
        for ref in ['D','R']:
            t=ev.copy()
            t['delta']=t.J-t[ref]
            t['MPa']=t.event.map(st.J-st[ref])
            t['reference']=ref
            t['group']=g
            series.append(t[['group','event','event_date','station','split','reference','delta','MPa']])
            for metric in ['delta','MPa']:
                assert t[metric].notna().all()
                u=t.groupby('station')[metric].agg(['mean','sum','size'])
                assert list(u.index)==list(names)
                obs=t[metric].mean()
                local=[]
                for k,row in u.iterrows():
                    v=(t[metric].sum()-row['sum'])/(len(t)-row['size'])
                    assert abs(v-t.loc[t.station!=k,metric].mean())<1e-9
                    local.append(v)
                    loo.append(dict(group=g,metric=metric,reference=ref,omitted=k,events=int(row['size']),kept=len(t)-int(row['size']),delta=v))
                draws=u['sum'].values[iid].sum(axis=1)/count
                low,high=np.quantile(draws,[.025,.975])
                rows.append(dict(group=g,metric=metric,reference=ref,n_events=len(t),n_stations=len(q),
                     paired_mean=obs,station_mean=u['mean'].mean(),low=low,high=high,leave_min=min(local),leave_max=max(local),
                     station_wins=int(sum(u['mean']<0)),resamples=nboot))
        for group,ids in [('full',st.index),('without_GODS_record',st.index[st.index!='3528839'])]:
            if g=='holdout' and group!='full':continue
            for method in ('D','J','R'):
                x=st.loc[ids,method]
                sss.append(dict(group=g,selection=group,n=len(x),method=method,mean_MPa=x.mean(),median_MPa=x.median(),
                        largest_MPa=x.max(),leading_event=x.idxmax(),share_pct=100*x.max()/x.sum()))
    z=output(out/'summary.csv',rows);output(out/'leave_station.csv',loo)
    output(out/'paired.csv',pd.concat(series));output(out/'concentration.csv',sss)
   
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'results')
    args=p.parse_args()
    variants(args.output)
    alternatives(args.output)
