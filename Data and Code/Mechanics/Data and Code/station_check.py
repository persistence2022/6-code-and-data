from study import *
def run():
    ctx=configure()
    main=home/'production/results/main'
    out=home/'results/sites'
    out.mkdir(exist_ok=True,parents=True)
    a=home/'results/dates'
    source=[main/'predictions.csv',a/'predictions.csv',main/'motions.csv',a/'motions.csv',home/'results/operating/stress_recorded.csv',Path(__file__)]
    deps={p.relative_to(home).as_posix():filehash(p)for p in source}
    key=hashlib.sha256(json.dumps([ctx['key'],deps],sort_keys=True).encode()).hexdigest()
    rng=np.random.default_rng(CFG['seed'])
    nboot=CFG['bootstrap']
    all0=table(home/'results/operating/stress_recorded.csv');all0.event=all0.event.astype(str)
    rows=[];series=[];loo=[];sss=[]
    for g,path in [('holdout',main),('added',a)]:
        m=table(path/'motions.csv')
        m.event=m.event.astype(str)
        p=table(path/'predictions.csv');p.event=p.event.astype(str)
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
    dump_json(out/'completed.json',dict(complete=True,key=key,dependencies=deps,stamp=stamp(),seed=CFG['seed']))
    print(z[['group','metric','reference','paired_mean','low','high','leave_min','leave_max']].to_string(index=False))
if __name__=='__main__':run()
