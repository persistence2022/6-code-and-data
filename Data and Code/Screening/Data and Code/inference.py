from response import *
import numpy as np
import pandas as pd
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
            largest_loss='|'.join(ev[np.abs(x-x.max())<=CFG['extremum_tolerance']]),
            largest_difference=x.max(),largest_gain='|'.join(ev[np.abs(x-x.min())<=CFG['extremum_tolerance']]),
            smallest_difference=x.min())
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
                       ('le5',r[(r.original==0)&(r.scale<=CFG["maximum_factor"])])]:
            for band in [0,int(100*CFG['review_band'])]:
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
                if slope==1.0:f=lambda v:np.log(v.J)
                elif slope==0.0:f=lambda v:np.log(v.D)
                else:f=lambda v:np.log(v.D)+slope*np.log(v.J/v.D)
            else:f=lambda v:np.log(v[a])
            if name=='PoolD': k=pooled
            elif name.startswith('Push'):k=np.log(g.iloc[0][a+'_static'])
            else:k=float(np.median(t+f(g)))
            fit=dict(axis=g.axis.iloc[0],model=model,method=name,n_train=g.event.nunique(),
                     threshold=np.exp(k),slope=slope if name=='DJ'else np.nan,unconstrained_slope=sl if name=='DJ' else np.nan)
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

def input_data(dest):
    data=dest/'response'
    z=table(data/'demands.csv')
    raw=z[z.model.isin(MODELS)].sort_values(['event','model']).copy()
    b=table(data/'contributions.csv')
    for j in ('sum_MPa','rss_MPa','peak_mode_MPa'):
        b[j]=pd.to_numeric(b[j],errors='coerce')
    for j in ('rss_MPa','sum_MPa'):
        raw[j]=raw[j].astype(float)
    raw['group']=raw.split.replace({'earlier':'dates','later':'dates'})
    assert raw.groupby('event').size().eq(5).all()
    assert raw.groupby('event').group.nunique().eq(1).all()
    assert not raw.duplicated(['event','model']).any()
    assert (raw.sum_MPa>=raw.peak_MPa*(1-1.e-10)).all()
    np.testing.assert_allclose(raw.pga_g*FY,raw.peak_MPa*raw.critical_g)
    return z,raw,b

def evaluate(dest,example=False):
    z,a,b=input_data(dest)
    d=dest/'resampling'
    dev=a[a.group=='development']
    if not example:
        assert a.shape[0]==295 and dev.station.nunique()==7
        assert dev.event.nunique()==9 and a[a.group!='development'].station.nunique()==45
        assert set(dev.station)&set(a[a.group!='development'].station)=={'TBAS'}
    groups=[(g,a[a.group==g])for g in ['evaluation','dates','new']]
    if not example:groups.append(('without_KUZ',a[(a.group=='new')&(a.station!='KUZ')]))
    n=200 if example else CFG['bootstrap']
    predictions=[];contr=[];leave=[];draws=[];fits=[]
    for name,g in groups:
        p,s,v,u,f=scoring(dev,g,name,n)
        predictions.append(p);contr.extend(s);leave.extend(v);draws.append(u);fits.extend(f)
    z=output(d/'forecasts.csv',pd.concat(predictions,ignore_index=True))
    y=output(d/'contrasts.csv',contr);output(d/'delete_station.csv',leave);output(d/'calibration.csv',fits)
    output(d/'samples.csv',pd.concat(draws,ignore_index=True))
    calls,t,counts=classify(z)
    output(d/'event_decisions.csv',t);output(d/'decisions.csv',counts)
    output(d/'flagged.csv',calls[(calls.true|calls.guess|(calls.distance<=CFG['review_band']))&(calls.group!='without_KUZ')])
    m=output(d/'metrics.csv',z.groupby(['group','method'],as_index=False).agg(
           n=('event','size'),events=('event','nunique'),log_loss=('abs_log','mean'),bias=('log_error','mean'),
           critical_90=('abs_log',lambda x:x.quantile(.9)),MPa_loss=('abs_MPa','mean'),MPa_median=('abs_MPa','median')))
    np.testing.assert_allclose(z.log_error,-np.log(z.pred_MPa/z.peak_MPa),atol=4e-13)
    if example:return
    s=output(d/'modal.csv',bands(b))
    w=s[(s.proxy_band=='total')&(s.target_band=='total')].merge(y[y.bootstrap=='fixed'],on=['group','method','reference'])
    assert len(w)==6
    np.testing.assert_allclose(w.delta_x,w.delta_y,atol=2e-11)
    assert y[y.group=='new'].shared_sites.eq(0).all()
    reference=table(dest/'response/passages.csv')
    cases=calls[(calls.method=='J')&(calls.group!='without_KUZ')]
    direct=reference[~reference.event.isin(dev.event)]
    k=['event','model','original','level_g']
    zz=cases.merge(direct,on=k,validate='one_to_one')
    assert len(zz)==len(cases)==len(direct)==1750
    assert (zz.true.astype(int)==zz.hit).all()
    print(y[(y.method=='J')&(y.bootstrap=='stations')][['group','reference','delta','lower','upper']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test',action='store_true')
    p.add_argument('--example',action='store_true')
    p.add_argument('--output',type=Path,default=ROOT/'results')
    a=p.parse_args()
    if a.test:validate()
    else:evaluate(a.output,a.example)
