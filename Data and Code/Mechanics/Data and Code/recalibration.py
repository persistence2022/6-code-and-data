from study import *
import assessment
main=home/'production/results/main';out=home/'results'
names=['D','R','J','PGA','RSSfit','RSS','Sum']
comparison=[('J','D'),('J','R'),('R','D'),('J','PGA'),('J','RSSfit'),('J','RSS'),('R','RSSfit'),('RSSfit','RSS'),('RSS','Sum')]
def medians(x,w):
    assert w.ndim==2 and x.shape[0]==w.shape[1] and w.min()>=0 and np.all(w.sum(1)>0)
    order=np.argsort(x,axis=0)
    a=np.take_along_axis(x,order,axis=0)
    weights=w[:,order]
    sums=np.cumsum(weights,axis=1)
    n=sums[:,-1:]
    lower=(sums>=(n+1)//2).argmax(axis=1)
    upper=(sums>=(n+2)//2).argmax(axis=1)
    return (np.take_along_axis(a,lower,axis=0)+np.take_along_axis(a,upper,axis=0))*.5
def resample(n,sites,groups,rng):
    if sites:

        a,b=groups;o,ids=np.unique(np.r_[a,b],return_inverse=True)
        keep=[];excluded=0;count=0
        while count<n:
            draw=rng.multinomial(len(o),np.full(len(o),1/len(o)),size=n-count)[:,ids]
            valid=(draw[:,:len(a)].sum(1)>0)&(draw[:,len(a):].sum(1)>0)
            keep.append(draw[valid]);count+=valid.sum();excluded+=(~valid).sum()
        v=np.vstack(keep)
        return v[:,:len(a)],v[:,len(a):],excluded
    a,b=groups
    tr,te=[rng.multinomial(len(q),np.full(len(q),1/len(q)),size=n)for q in (a,b)]
    return tr,te,0
def validate():
    rng=np.random.default_rng(CFG['seed'])
    x=rng.normal(size=(9,5,5));m=0.
    for n in [3,5,8,9,20]:
        w=rng.multinomial(n,np.ones(9)/9,size=300)
        a=medians(x,w);b=np.stack([np.median(np.repeat(x,q,axis=0),axis=0)for q in w])
        np.testing.assert_allclose(a,b,atol=1e-14);m=max(m,np.max(abs(a-b)))
    g,h,d=resample(300,True,(np.array(['A','B','C','C']),np.array(['B','C','D','A'])),rng)
    assert (g[:,[1,2,0]]==h[:,[0,1,3]]).all()and(g[:,2]==g[:,3]).all()
    f=forecasts(pd.DataFrame(np.ones((15,6)),columns=fields),np.zeros((5,5)))
    np.testing.assert_array_equal(f[:,:,:4],np.ones((3,5,4)))
    np.testing.assert_array_equal(f[:,:,4:],np.full((3,5,3),FY))
    print('1500 weighted-median comparisons. Maximum error',m,'and station coupling verified')
def load():
    sources=[main,out/'dates',out/'new']
    a=pd.concat([table(q/'demands.csv')for q in sources],ignore_index=True)
    a=a[(a.axis=='Y')&a.model.isin(CFG['primary'])].sort_values(['event','model']).copy()
    b=table(out/'amplitude/all/contributions.csv')
    x=b[b.band=='total'][['event','model','rss_MPa','sum_MPa','peak_mode_MPa','mode']]
    a=a.merge(x,on=['event','model'],validate='one_to_one')
    a['group']=a.split.replace({'earlier':'dates','later':'dates'})
    for k in ['rss_MPa','sum_MPa','peak_mode_MPa']:a[k]=a[k].astype(float)
    assert len(a)==295 and a.event.nunique()==59 and (a.sum_MPa>=a.peak_MPa*(1-1e-9)).all()
    assert a.groupby('event').size().eq(5).all()
    p=pd.concat([table(q/'predictions.csv')for q in sources],ignore_index=True)
    p=p[(p.axis=='Y')&p.model.isin(CFG['primary'])&p.method.isin(['D','J','R'])]
    return a,b,p
def cube(x):
    x=x.sort_values(['event','model'])
    assert not x.duplicated(['event','model']).any()
    q=x.critical_g.to_numpy();p=x.pga_g.to_numpy()
    z=np.column_stack([np.log(q*x[c]/p)for c in ('D','R','J')]+[np.log(q),np.log(q*x.rss_MPa/(FY*p))])
    z=z.reshape(-1,5,5)
    k=x.drop_duplicates('event');station=k.station.to_numpy(dtype=str)
    return z,station,k.event.to_numpy(dtype=str)
def fixed_and_draws(dev,g,n):
    A,ss,tr=cube(dev);B,tt,te=cube(g)
    assert not set(tr)&set(te)
    rss=-B[:,:,4]
    sum_error=np.log(g.peak_MPa/g.sum_MPa).to_numpy().reshape(-1,5)
    assert sum_error.max()<1e-9
    raw=np.stack([rss,sum_error],axis=2)
    fit=np.median(A,axis=0)
    def losses(z):
        d=z[:,None,:,:]-B
        return np.concatenate([d,np.broadcast_to(raw,(len(z),)+raw.shape)],axis=3)
    errors=losses(fit[None])[0];obs=np.mean(abs(errors),axis=1)
    rng=np.random.default_rng(CFG['seed'])
    sample={}
    for mode in ['fixed','events','stations']:
        if mode=='fixed':
            j=rng.integers(0,len(B),size=(n,len(B)))
            z=obs[j].mean(axis=1);discard=0
        else:
            v,q,discard=resample(n,mode=='stations',(ss,tt),rng)
            m=medians(A,v)
            a=abs(losses(m)).mean(axis=2)
            z=np.einsum('bnk,bn->bk',a,q)/q.sum(1)[:,None]
            for i in [0,n-1]:
                p=np.repeat(A,v[i],axis=0)
                est=np.median(p,axis=0);ref=abs(losses(est[None])[0]).mean(axis=1)
                np.testing.assert_allclose(z[i],np.repeat(ref,q[i],axis=0).mean(axis=0),rtol=2e-12,atol=1e-13)
        sample[mode]=(z,discard)
    omit=[];all_sites=np.unique(np.r_[ss,tt])
    for name in all_sites:
        keep=ss!=name;keep_b=tt!=name
        if not keep_b.any()or not keep.any():continue
        est=np.median(A[keep],axis=0)
        loss=abs(losses(est[None])[0])[keep_b].mean(axis=(0,1))
        omit.append((name,keep.sum(),keep_b.sum(),loss))
    return obs,errors,ss,tt,te,sample,omit,fit
fields=['D','R','J','pga_g','rss_MPa','sum_MPa']
def data_order(g,models):
    return list(g.sort_values(['event','model']).model)==list(models)*g.event.nunique()
def forecasts(features,fit):
    assert list(features.columns)==fields and np.shape(fit)==(5,5)
    z=features.to_numpy(dtype=float).reshape(-1,5,6)
    assert np.all(np.isfinite(z)) and np.all(z>0)
    p=z[:,:,3];rss=FY*p/z[:,:,4]
    scales=np.exp(fit)
    pred=np.empty((len(z),5,len(names)))
    pred[:,:,:3]=scales[None,:,:3]*p[:,:,None]/z[:,:,:3]
    pred[:,:,3]=scales[None,:,3]
    pred[:,:,4]=rss*scales[None,:,4]
    pred[:,:,5]=rss
    pred[:,:,6]=FY*p/z[:,:,5]
    assert np.all(np.isfinite(pred)) and np.all(pred>0)
    return pred
def scoring(dev,test,group,n):
    test=test.sort_values(['event','model'])
    obs,errors,ss,tt,ev,samples,omit,fit=fixed_and_draws(dev,test,n)
    assert np.array_equal(ev,test.drop_duplicates('event').event)
    pred=[];contrasts=[];leave=[];conf=[];features=[]
    models=sorted(dev.model.unique())
    assert data_order(test,models) and data_order(dev,models)
    projected=forecasts(test[fields],fit)
    for k,name in enumerate(names[:5]):
        for a,label in enumerate(models):features.append(dict(group=group,model=label,method=name,log_scale=fit[a,k],train=len(ss)))
    for k,name in enumerate(names):
        q=test[['event','model','station','critical_g','pga_g','peak_MPa']].copy()
        q=q.rename(columns={'critical_g':'true_g'})
        q['method']=name;q['group']=group;q['axis']='Y'
        q['log_error']=errors[:,:,k].ravel();q['abs_log']=abs(q.log_error)
        q['pred_g']=projected[:,:,k].ravel()
        np.testing.assert_allclose(np.log(q.pred_g/q.true_g),q.log_error,rtol=2.e-12,atol=5.e-14)
        q['pred_MPa']=q.pga_g*FY/q.pred_g;q['abs_MPa']=abs(q.pred_MPa-q.peak_MPa)
        pred.append(q)
    for method,reference in comparison:
        a,b=[names.index(k)for k in (method,reference)]
        x=obs[:,a]-obs[:,b]
        k=dict(group=group,method=method,reference=reference)
        unseen=~np.isin(tt,ss)
        by=pd.DataFrame(dict(site=tt,error=x)).groupby('site').error.mean()
        v=[]
        for site,ntrain,ntest,loss in omit:
            diff=loss[a]-loss[b];v.append(diff)
            leave.append(dict(**k,drop=site,train=ntrain,test=ntest,delta=diff))
        loo=(x.sum()-x)/(len(x)-1)
        common=dict(**k,n=len(ev),train=len(ss),train_sites=len(set(ss)),test_sites=len(set(tt)),
            shared_sites=len(set(ss)&set(tt)),unseen_n=unseen.sum(),unseen_delta=x[unseen].mean()if unseen.any()else np.nan,
            test_loss=obs[:,a].mean(),reference_loss=obs[:,b].mean(),delta=x.mean(),wins=(x<0).sum(),ties=(x==0).sum(),
            site_equal=by.mean(),omit_low=min(v),omit_high=max(v),drop_event_low=loo.min(),drop_event_high=loo.max(),
            largest_loss=ev[x.argmax()],largest_difference=x.max(),largest_gain=ev[x.argmin()],smallest_difference=x.min())
        for kind,(draws,invalid)in samples.items():
            sample=draws[:,a]-draws[:,b]
            lo,hi=np.quantile(sample,[.025,.975])
            contrasts.append(dict(**common,bootstrap=kind,lower=lo,upper=hi,replicates=n,rejected=invalid))
            conf.append(pd.DataFrame(dict(**k,bootstrap=kind,rep=np.arange(1,n+1),delta=sample)))
    return pd.concat(pred),contrasts,leave,pd.concat(conf),features
def classify(p):
    values=[];summ=[];events=[]
    for level in [0]+CFG['levels_g']:
        z=p.copy();z['original']=int(level==0)
        z['level_g']=level if level else z.pga_g
        z['true']=z.level_g>=z.true_g;z['guess']=z.level_g>=z.pred_g;z['scale']=z.level_g/z.pga_g
        z['distance']=abs(z.level_g/z.pred_g-1);values.append(z)
    x=pd.concat(values,ignore_index=True)
    for (group,method),r in x.groupby(['group','method']):
        for name,t in [('recorded',r[r.original==1]),('grid',r[r.original==0]),
                       ('le5',r[(r.original==0)&(r.scale<=5)])]:
            for band in [0,10]:
                q=t.copy();mask=q.distance<=band/100 if band else np.zeros(len(q),bool)
                q['routed']=mask;q['miss']=~mask&q.true&~q.guess;q['alarm']=~mask&~q.true&q.guess
                q['called']=~mask;q['called_positive']=~mask&q.true
                q['abnormal']=q.alarm|q.miss
                q['grid_scale']=q.scale.where(q.true)
                e=q.groupby(['event','station'],as_index=False).agg(n=('event','size'),routed=('routed','sum'),
                     true_n=('true','sum'),miss=('miss','sum'),alarm=('alarm','sum'),called=('called','sum'),called_positive=('called_positive','sum'),
                     positives_min_scale=('grid_scale','min'),positives_max_scale=('grid_scale','max'))
                e['group']=group;e['method']=method;e['scope']=name;e['band']=band
                events.append(e)
                n=q.true.sum();s=n and e.true_n.max()/n
                summ.append(dict(group=group,method=method,scope=name,band=band,N=len(q),events=len(e),positives=n,
                     positive_events=(e.true_n>0).sum(),misses=e.miss.sum(),missed_events=(e.miss>0).sum(),
                     called_positive=e.called_positive.sum(),false_alarms=e.alarm.sum(),alarmed_events=(e.alarm>0).sum(),
                     review=e.routed.sum(),reviewed_events=(e.routed>0).sum(),routed_true=(q.routed&q.true).sum(),
                     max_share_pct=100*s if n else np.nan,min_positive_scale=e.positives_min_scale.min(),
                     max_positive_scale=e.positives_max_scale.max(),review_pct=100*mask.mean()if len(q)else np.nan,
                     called_miss_pct=100*e.miss.sum()/e.called_positive.sum() if e.called_positive.sum()else np.nan))
    return x,pd.concat(events),summ
def bands(dev):
    rows=[];a=dev.copy()
    a['group']=a.split.replace({'earlier':'dates','later':'dates'})
    for band in ['total','pair','rest']:
        z=a[a.band==band]
        for target in (['total']if band=='total'else ['total',band]):
            y=a[a.band==target][['event','model','critical_g','peak_MPa']].copy()
            b=z.drop(columns=['critical_g','peak_MPa']).merge(y,on=['event','model'],validate='one_to_one')
            for key,g in b[b.group!='development'].groupby('group'):
                cand=[]
                for mod,k in b[b.group=='development'].groupby('model'):
                    w=g[g.model==mod].copy()
                    for col in ['D','R','J']:
                        tr=np.median(np.log(k.critical_g*k[col]/k.pga_g))
                        w[col]=abs(tr-np.log(w.critical_g*w[col]/w.pga_g))
                    cand.append(w)
                e=pd.concat(cand).groupby('event')[['D','R','J']].mean()
                for ref in ['D','R']:
                    d=e.J-e[ref]
                    rng=np.random.default_rng(CFG['seed']);ii=rng.integers(0,len(e),size=(CFG['bootstrap'],len(e)))
                    lo,hi=np.quantile(d.to_numpy()[ii].mean(1),[.025,.975])
                    rows.append(dict(group=key,method='J',reference=ref,proxy_band=band,target_band=target,n=len(e),
                      loss=e.J.mean(),ref_loss=e[ref].mean(),delta=d.mean(),lo=lo,hi=hi))
    return rows
def mainrun(pilot):
    configure()
    d=out/'resampling'/('pilot'if pilot else'all')
    a,b,r=load()
    if not pilot:assert load_json(d.parent/'pilot/completed.json')['complete']
    dev=a[a.group=='development']
    n=100 if pilot else CFG['bootstrap']
    groups=[('pilot',dev[dev.event.isin(CFG['pilot'][2:])])]if pilot else [(g,a[a.group==g])for g in ['evaluation','dates','new']]
    if pilot:dev=dev[dev.event.isin(CFG['pilot'][:2])]
    else:groups.append(('without_KUZ',a[(a.group=='new')&(a.station!='KUZ')]))
    predictions=[];contr=[];leave=[];draws=[];fits=[]
    for name,g in groups:
        p,s,v,u,f=scoring(dev,g,name,n)
        predictions.append(p);contr.extend(s);leave.extend(v);draws.append(u);fits.extend(f)
    z=output(d/'forecasts.csv',pd.concat(predictions,ignore_index=True))
    y=output(d/'contrasts.csv',contr);output(d/'delete_station.csv',leave);output(d/'calibration.csv',fits)
    output(d/'samples.csv',pd.concat(draws,ignore_index=True))
    calls,t,counts=classify(z)
    output(d/'event_decisions.csv',t);output(d/'decisions.csv',counts)
    output(d/'flagged.csv',calls[(calls.true|calls.guess|(calls.distance<=.1))&(calls.group!='without_KUZ')])
    m=output(d/'metrics.csv',z.groupby(['group','method'],as_index=False).agg(
           n=('event','size'),events=('event','nunique'),log_loss=('abs_log','mean'),bias=('log_error','mean'),
           critical_90=('abs_log',lambda x:x.quantile(.9)),MPa_loss=('abs_MPa','mean'),MPa_median=('abs_MPa','median')))
    if not pilot:
        key=['event','method','model']
        q=z[z.group!='without_KUZ'].merge(r,on=key,validate='one_to_one',suffixes=('_a','_b'))
        assert len(q)==750
        np.testing.assert_allclose(q.pred_g_a,q.pred_g_b,rtol=1e-10,atol=1e-13)
        s=output(d/'modal.csv',bands(b))
        w=s[(s.proxy_band=='total')&(s.target_band=='total')].merge(y[y.bootstrap=='fixed'],on=['group','method','reference'])
        assert len(w)==6
        np.testing.assert_allclose(w.delta_x,w.delta_y,atol=2e-11)
        assert y[y.group=='new'].shared_sites.eq(0).all()
        pred=table(out/'new/decisions.csv')
        for row in pred[pred.method.isin(['D','R','J'])&pred.band.isin([0,10])].itertuples():
            new=next(t for t in counts if t['group']=='new'and t['method']==row.method and t['scope']==row.group and t['band']==row.band)
            assert (new['misses'],new['review'],new['false_alarms'])==(row.misses,row.review,row.false_alarms)
        print(y[(y.method=='J')&(y.bootstrap=='stations')][['group','reference','delta','lower','upper']].to_string(index=False))
    dump_json(d/'completed.json',dict(seed=CFG['seed'],n=n,complete=True,finished=stamp(),code=filehash(__file__)))
if __name__=='__main__':
    if '--test'in sys.argv:validate()
    else:mainrun('--pilot'in sys.argv)
