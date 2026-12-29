from base import *
def legacy(dest):
    a=table(OLD/'enumeration.csv')
    p=table(OLD/'points.csv')
    assert len(p)==11009 and len(a)==270 and (a.K<=a.Kworst).all()
    summary=[]
    for k,d in a.groupby(['state','axis']):
        g=d[d['full']==1]
        summary.append(dict(state=k[0],axis=k[1],n=len(d),Kpos=(d.K>0).sum(),maxK=d.K.max(),
               n_complete=len(g),Kpos_complete=(g.K>0).sum(),upperpos=(d.Kworst>0).sum()))
    assert (a[a.state=='DS2'].K>0).sum()==61
    output(dest/'legacy.csv',a)
    output(dest/'legacy_groups.csv',summary)
    q=p[(p.axis=='Y')&(p.IM=='AvgSa')&(p.level==.5)]
    assert len(q)==150
    output(dest/'legacy_witness.csv',q)
def profile_analysis(dest,summary,heads):
    rows=[];obv=[];out=[];kset=[]
    for (event,axis,model),h in heads.groupby(['event','axis','model']):
        if not model.startswith('K'):continue
        fam=int(model[1:3])
        A=h.pivot(index='b_m',columns='head',values='peak_MNm')
        y=h[h['head']==16].sort_values('b_m').obs_MNm.to_numpy()
        x=A[[17,18]].max(axis=1).to_numpy()
        assert len(y)==len(x)==4


        for e in CFG['bounds_pct']:
            radius=e*.01
            pairs=[]
            for i in range(4):
                for j in range(i+1,4):
                    dx=100*abs(x[i]-x[j])/(x[i]+x[j])
                    dy=100*abs(y[i]-y[j])/(y[i]+y[j])
                    yes=dy<=e
                    if yes:pairs.append(dx)
                    obv.append(dict(event=event,axis=axis,family=fam,obs_pct=e,left=i+5,right=j+5,
                        compatible=yes,signal_gap_pct=dy,target_halfwidth_pct=dx))
            out.append(dict(event=event,axis=axis,family=fam,obs_pct=e,n_pairs=len(pairs),
                before_pct=100*np.ptp(x)/(x.max()+x.min()),after_pct=max([0.]+pairs)))
        for target,a in [('H16',A[16].values),('Others',x),('All',A.max(axis=1).values)]:
            assert len(a)==4
            lo=a.min();hi=a.max()
            kset.append(dict(event=event,axis=axis,family=fam,target=target,
                  low_MNm=lo,high_MNm=hi,halfwidth_MNm=(hi-lo)/2.,relative_floor_pct=100*(hi-lo)/(hi+lo),
                  spread_pct=100*(hi/lo-1),critical_low_m=np.argmin(a)+5,critical_high_m=np.argmax(a)+5))
        d=summary[(summary.axis==axis)&(summary.event==event)].set_index('model')
        z1,z2='P%dd5'%fam,'P%dd8'%fam
        if z1 not in d.index or z2 not in d.index:continue
        u,v=d.loc[z1],d.loc[z2]
        def gap(a,b):return 100*(a/b-1)
        for target,cols in [('H16',[16]),('Others',[17,18]),('All',[16,17,18])]:
            hh=heads[(heads.event==event)&(heads.axis==axis)&heads['head'].isin(cols)]
            peak=hh.groupby('model').peak_MNm.max()
            c=A[cols].max(axis=1)
            dy=gap(u.D,v.D);dp=gap(peak[z1],peak[z2])
            rows.append(dict(event=event,axis=axis,family=fam,target=target,drift_pct=dy,
                stress_pct=gap(u.peak_MPa,v.peak_MPa),pile_dynamic_pct=dp,
                pile_recovered_pct=gap(c[5],c[8]),ratio5_pct=gap(peak[z1],c[5]),ratio8_pct=gap(peak[z2],c[8]),
                head_angle_pct=gap(u.mud_angle_rad,v.mud_angle_rad),screen=abs(dy)<=1 and abs(dp)>5,
                critical5=u.critical_g,critical8=v.critical_g,section_change=(u.member!=v.member)or(u.end!=v.end)))
    for name,items in [('paired',rows),('obs_pairs',obv),('observation',out),('ambiguity',kset)]:
        output(dest/(name+'.csv'),items)
    if rows:
        z=pd.DataFrame(rows)
        stat=[]
        for kk,t in z.groupby(['axis','family','target']):
            x=dict(axis=kk[0],family=kk[1],target=kk[2],n=len(t),screen=t.screen.sum(),changed=t.section_change.sum())
            for key in ['drift_pct','stress_pct','pile_dynamic_pct','pile_recovered_pct','ratio5_pct','ratio8_pct','head_angle_pct']:
                x[key+'_median']=t[key].median()
                x[key+'_q05']=t[key].quantile(.05);x[key+'_q95']=t[key].quantile(.95)
                x[key+'_absmax']=t[key].abs().max()
            stat.append(x)
        output(dest/'paired_summary.csv',stat)
def fit_predict(train,new):
    assert set(train.event).isdisjoint(new.event)
    assert train.axis.nunique()==new.axis.nunique()==1 and train.axis.iloc[0]==new.axis.iloc[0]
    assert set(new.model).issubset(train.model)
    for block in (train,new):
        assert not block.duplicated(['model','event']).any()
        assert block.groupby('event').size().eq(block.model.nunique()).all()
        x=block[['critical_g','pga_g','D','R','J']].to_numpy(float)
        assert np.isfinite(x).all() and (x>0).all()
    pooled=np.median(np.log(train.critical_g*train.D/train.pga_g))
    fits=[];pred=[]
    for model,g in train.groupby('model'):
        q=new[new.model==model].copy()
        if q.empty:continue
        t=np.log(g.critical_g/g.pga_g)
        x=np.log(g.J/g.D);y=-t-np.log(g.D)
        sl=np.sum((x-x.mean())*(y-y.mean()))/max(np.sum((x-x.mean())**2),1.e-20)
        slope=float(np.clip(sl,0,1))
        for name in ('PoolD','D','R','J','DJ','PushD','PushJ'):
            a='D' if name in ('D','PoolD','PushD') else 'R' if name=='R' else 'J'
            if name=='DJ':
                f=lambda v:np.log(v.D)+slope*np.log(v.J/v.D)
            else:f=lambda v:np.log(v[a])
            if name=='PoolD': k=pooled
            elif name.startswith('Push'):k=np.log(g.iloc[0][a+'_static'])
            else:k=float(np.median(t+f(g)))
            fit=dict(axis=g.axis.iloc[0],model=model,method=name,n_train=g.event.nunique(),
                     threshold=np.exp(k),slope=slope if name=='DJ'else np.nan)
            fits.append(fit)
            for r,p in zip(q.itertuples(),np.exp(k-f(q))*q.pga_g):
                err=np.log(p/r.critical_g)
                pred.append(dict(event=r.event,station=r.station,axis=r.axis,model=model,method=name,
                    pga_g=r.pga_g,true_g=r.critical_g,pred_g=p,log_error=err,abs_log=abs(err),pct_err=100*np.expm1(err)))
    return pd.DataFrame(pred),pd.DataFrame(fits)
def contrast(z,axis,scope):
    s=z.groupby(['event','method']).abs_log.mean().unstack('method')
    assert not s.isna().any().any()
    rng=np.random.default_rng(CFG['seed'])
    indices=rng.integers(0,len(s),(CFG['bootstrap'],len(s)))
    df=[]
    for m,ref in [('J','D'),('J','R'),('R','D'),('D','PoolD'),('J','PoolD'),('DJ','D'),('DJ','J'),('D','PushD'),('J','PushJ')]:
        v=(s[m]-s[ref]).values
        l,h=np.quantile(v[indices].mean(axis=1),[.025,.975])
        loo=(v.sum()-v)/(len(v)-1) if len(v)>1 else np.array([np.nan])
        df.append(dict(scope=scope,axis=axis,method=m,reference=ref,mean_difference=v.mean(),lo=l,hi=h,
                mean_test=s[m].mean(),mean_ref=s[ref].mean(),wins=(v<0).sum(),ties=(v==0).sum(),n=len(v),
                loo_min=loo.min(),loo_max=loo.max()))
    return df
def counts(c,mask,scheme,epsilon,group):

    positive=c.true.to_numpy();guess=c.guess.to_numpy()
    nn=len(c);w=(1/c.groupby('event').event.transform('size')).to_numpy()/c.event.nunique()
    fn=positive&~guess&~mask;fp=~positive&guess&~mask
    decision=~mask
    def ratio(a,b):return a/b if b else np.nan
    return dict(group=group,axis=c.axis.iloc[0],method=c.method.iloc[0],rule=scheme,band=epsilon,
        n=nn,nevent=c.event.nunique(),npositive=positive.sum(),negative=(~positive).sum(),misses=fn.sum(),false_alarms=fp.sum(),
        review=mask.sum(),review_positive=(mask&positive).sum(),review_pct=100*w[mask].sum(),
        miss_pct=ratio(100*w[fn].sum(),w[positive].sum()),false_pct=ratio(100*w[fp].sum(),w[~positive].sum()),
        wrong_pct=100*w[fn|fp].sum(),risk_called_pct=ratio(100*w[fn|fp].sum(),w[decision].sum()))
def evaluation(dest,summary,mini=False):
    allpred=[];allfit=[];contr=[];classes=[];cuts=[];cal=[]
    for axis,u in summary.groupby('axis'):
        if mini:
            names=sorted(u.event.unique());train=u[u.event.isin(names[:2])];new=u[u.event.isin(names[2:])]
        else:train=u[u.split=='development'];new=u[u.split=='evaluation']
        assert train.event.nunique() in ([2] if mini else [9]) and new.event.nunique() in ([2] if mini else [16])
        pred,fit=fit_predict(train,new)
        allpred.append(pred);allfit.append(fit)
        main=pred[pred.model.isin(CFG['primary'])]
        groups={'primary':main,'new_station':main[~main.station.isin(train.station)],'all_models':pred}
        groups.update({k:d for k,d in pred.groupby('model')})
        for scope,z in groups.items():
            if z.empty:continue
            contr.extend(contrast(z,axis,scope))
            for meth,dd in z.groupby('method'):
                cal.append(dict(axis=axis,scope=scope,method=meth,events=dd.event.nunique(),n=len(dd),
                    mean_abs_log=dd.abs_log.mean(),median_abs_log=dd.abs_log.median(),log_bias=dd.log_error.mean(),
                    p95_abs_log=dd.abs_log.quantile(.95),max_abs_log=dd.abs_log.max(),median_pct=dd.pct_err.median()))
        for lvl in [0]+CFG['levels_g']:
            d=pred[['event','station','axis','model','method','true_g','pred_g']].copy()
            d['level_g']=lvl if lvl else pred.pga_g
            d['original']=int(lvl==0);d['scale']=d.level_g/pred.pga_g;d['true']=d.level_g>=d.true_g
            d['guess']=d.level_g>=d.pred_g;d['relative_distance']=abs(d.level_g/d.pred_g-1)
            classes.append(d)
    c=pd.concat(classes,ignore_index=True)
    for (axis,meth),d in c.groupby(['axis','method']):
        prim=d[d.model.isin(CFG['primary'])]
        grid=prim[prim.original==0];gsets={'primary':grid,'recorded':prim[prim.original==1],'amplification_le_5':grid[grid.scale<=5]}
        gsets.update({k:r for k,r in d[d.original==0].groupby('model')})
        gsets.update({'PGA_'+str(i):r for i,r in grid.groupby('level_g')})
        for name,z in gsets.items():
            if z.empty:continue
            for e in CFG['review_pct']:
                mask=(z.relative_distance<=e/100).values if e else np.zeros(len(z),bool)
                cuts.append(counts(z,mask,'band',e,name))
        ranked=grid.sort_values(['relative_distance','event','model','level_g'])
        for keep in range(0,101,2):
            mask=np.arange(len(grid))<round(keep*.01*len(grid))
            cuts.append(counts(ranked,mask,'budget',keep,'primary'))
    output(dest/'predictions.csv',pd.concat(allpred,ignore_index=True))
    output(dest/'fits.csv',pd.concat(allfit,ignore_index=True))
    output(dest/'contrasts.csv',contr);output(dest/'calibration.csv',cal)
    output(dest/'classifications.csv',c);output(dest/'decisions.csv',cuts)
    print('Primary contrasts',[(x['axis'],x['n'],x['mean_difference'],x['lo'],x['hi'])for x in contr
                               if x['method']=='J'and x['reference']=='D'and x['scope']=='primary'])