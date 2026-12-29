from study import *
import pile,transient
base=home/'production/results/main'
dest=home/'results/local'
old=home/'results/extension'
ds=.0625
depths=np.arange(0.,20.1,.5)
tol=np.array([0.,.1,.25,.5,.75,1.,1.5,2.,3.,4.,5.])
j,k=np.triu_indices(13,k=1)
bgrid=np.arange(5.,8.1,.25)
def maxima(t,op):
    u=t[:,transient.hull(t)]
    a=op.reshape(-1,2);peak=np.zeros(len(a))
    for i in range(0,u.shape[1],850):
        x=u[:,i:i+850]
        h=(a@x[:2])**2+(a@x[2:])**2
        np.maximum(peak,h.max(axis=1),out=peak)
    return np.sqrt(peak).reshape(op.shape[:-1])
def gap(x):
    return 100*abs(x[...,j]-x[...,k])/(x[...,j]+x[...,k])
def response(h,op):
    return np.array([maxima(h[4*p:4*p+4],op) for p in range(3)])
def load(f,ax,event):
    return np.load(base/'histories'/f'{f}_{ax}_{event}.npz',allow_pickle=False)
def exercise():
    ctx=configure()
    assert load_json(base/'completed.json')['key']==ctx['key']==load_json(old/'completed.json')['scientific_key']
    dest.mkdir(parents=True,exist_ok=True)
    dump_json(dest/'completed.json',dict(complete=False))
    inputs=[base/'profiles.csv',base/'motions.csv',old/'expanded_pile_peaks.csv',base/'histories.csv',Path(__file__)]
    key={q.relative_to(home).as_posix():filehash(q)for q in inputs}
    dump_json(dest/'fingerprint.json',dict(study=ctx['key'],files=key))
    original=pd.read_csv(old/'expanded_pile_peaks.csv')
    q=pd.read_csv(base/'profiles.csv')
    events=pd.read_csv(base/'motions.csv')
    ref=pd.read_csv(old/'expanded_observation.csv')
    results=[];test=[];place=[];loss=[];cross=[];kern=[];ratio=[]
    for fam in [80,75]:
        op=np.array([pile.recovery([r.k1,r.k2,r.k3],r.interface_m,ds)[:,3,:] for r in
                    q[q.family==fam].sort_values('interface_m').itertuples()])
        H=pile.head(fam)
        for step in [1,2,4,8]:
            o=op[:,::step]
            for il,ir in zip(j,k):
                norm,_=pile.energy_kernel(o[il],o[ir],H)
                kern.append(dict(family=fam,left=bgrid[il],right=bgrid[ir],step_m=ds*step,
                                  bound_MNm=norm.max(),depth_m=ds*step*norm.argmax()))
        for ax in 'YX':
            for row in events.itertuples():
                e=row.event
                with load('K%d'%fam,ax,e) as hist:h=hist['head']

                z=response(h,op)
                tab=original[(original.family==fam)&(original.axis==ax)&(original.event==e)]
                pk=tab.pivot(index='head',columns='b_m',values='peak_MNm').values
                assert max(abs((z[:,:,::2].max(axis=2)/pk-1).ravel()))<1.e-7
                common=dict(family=fam,event=e,axis=ax,split=row.split)
                for step in [1,2,4,8]:
                    x=z[:,:,::step].max(axis=(0,2))
                    ratio.append(dict(**common,step_m=step*ds,p5=x[0],p8=x[-1],effect_pct=100*(x[0]/x[-1]-1),
                             worst_under_pct=100*max(1-x/z.max(axis=(0,2)))))
                y=z[0,:,np.rint(depths/ds).astype(int)]
                assert y.shape==(41,13)
                s=gap(y);u=gap(pk[1:].max(axis=0))
                for it,depth in enumerate(depths):
                    for err in tol:
                        ind=s[it]<=err
                        results.append(dict(**common,depth_m=depth,error_pct=err,before_pct=u.max(),
                                      residual_pct=u[ind].max(initial=0),compatible=ind.sum()))
                if ax=='Y' and row.split=='development' and row.event==events.event.iloc[0]:
                    ix=12
                    brute=np.array([np.sqrt((h[:2].T@a)**2+(h[2:4].T@a)**2).max()
                            for a in op[:,int(depths[ix]/ds)]])
                    err=max(abs(y[ix]/brute-1))
                    test.append(dict(**common,depth_m=depths[ix],operator_error=err))
                    assert err<1.e-9
        allr=pd.DataFrame(results)
        d=allr[(allr.family==fam)&(allr.split=='development')&(allr.axis=='Y')&(allr.error_pct==1)]
        score=d.groupby('depth_m',as_index=False).agg(worst=('residual_pct','max'),typical=('residual_pct','median'))
        rank=score.sort_values(['worst','typical','depth_m']);best=rank.iloc[0].depth_m
        place.extend(rank.assign(family=fam,rank=range(1,42)).to_dict('records'))
        print(fam,'K selected',best,'m',flush=True)


        for ax in 'YX':
            for row in events.itertuples():
                for b in [5,8]:
                    with load(f'P{fam}d{b}',ax,row.event) as hist:
                        h=hist['head'];true=hist['pile_depth_MNm']
                    assert true.shape==(3,131)
                    truth=true[1:].max()

                    y=response(h,op[:,::8,:]);u=y[1:].max(axis=(0,2))
                    jj=0 if b==5 else 12
                    common=dict(family=fam,event=row.event,axis=ax,split=row.split,true_b=b)
                    for kind,depth in [('fixed',6.),('training',best)]:
                        ix=int(round(depth*2));measured=true[0,ix];x=y[0,:,ix]
                        error=100*abs(measured/x-1)
                        for err in tol:
                            kept=error<=err;select=u[kept]
                            ok=len(select)>0
                            low=min(select) if ok else np.nan;high=max(select) if ok else np.nan
                            inside=bool(ok and low<=truth<=high)
                            loss.append(dict(**common,depth_rule=kind,depth_m=depth,error_pct=err,reading_MNm=measured,
                                target_MNm=truth,model_obs_pct=error[jj],model_target_pct=100*(u[jj]/truth-1),
                                surviving=kept.sum(),true_retained=kept[jj],low=low,high=high,inside=inside,
                                empty=not ok,excluded_true=(not kept[jj]),outside_nonempty=ok and not inside,
                                miss_pct=max(0,low/truth-1,1-high/truth)*100 if ok else np.nan))
        print(fam,'transfer finished',flush=True)
    d=output(dest/'depth_sweep.csv',results);c=output(dest/'transfer.csv',loss)
    sample=d[d.depth_m==6].merge(ref[ref.domain=='thirteen'],on=['axis','family','event','error_pct'])
    assert len(sample)==1100 and max(abs(sample.residual_pct-sample.after_pct))<1.e-7
    output(dest/'depth_rank.csv',place);output(dest/'direct_check.csv',test)
    output(dest/'grid_effect.csv',ratio);output(dest/'kernel_grid.csv',kern)
    agg=d.groupby(['family','axis','split','depth_m','error_pct'],as_index=False).agg(
      n=('event','size'),before=('before_pct','median'),median=('residual_pct','median'),
      maximum=('residual_pct','max'),p90=('residual_pct',lambda x:x.quantile(.9)))
    output(dest/'depth_summary.csv',agg)
    res=c.groupby(['family','axis','split','depth_rule','depth_m','error_pct'],as_index=False).agg(
        n=('event','size'),empty=('empty','sum'),excluded=('excluded_true','sum'),outside=('outside_nonempty','sum'),
        contained=('inside','sum'),max_miss=('miss_pct','max'),obs_error=('model_obs_pct','median'),
        max_obs_error=('model_obs_pct','max'))
    assert (res.n==res['empty']+res.outside+res.contained).all()
    output(dest/'transfer_summary.csv',res)
    dump_json(dest/'completed.json',dict(finished=stamp(),complete=True,study=ctx['key'],n=len(c),depths=len(d)))
if __name__=='__main__':exercise()
