from pathlib import Path
import sys,os,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'));sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
from base import *
from study import configure
import frame,transient,pile,assessment
base=ROOT/'production'/'results'/'main'
out=ROOT/'results'/'extension'
def read(name,fd=base):return pd.read_csv(fd/(name+'.csv'),float_precision='round_trip')
def run_interval(d):
    rows=[];bounds=[]
    for (axis,model),u in d.groupby(['axis','model']):
        for key in ('D','R','J'):
            for train in (True,False):
                v=u[u.split=='development']if train else u
                crit=v[key]*FY/v.peak_MPa
                lo,hi=crit.min(),crit.max()
                b=dict(axis=axis,model=model,proxy=key,basis=('development' if train else 'all'),
                     low=lo,high=hi,ratio=hi/lo,center=np.sqrt(hi*lo),
                     minimax_log=.5*np.log(hi/lo),minimax_pct=100*(hi-lo)/(hi+lo),
                     event_low=crit.idxmin(),event_high=crit.idxmax())
                b['event_low']=v.loc[b['event_low'],'event'];b['event_high']=v.loc[b['event_high'],'event']
                bounds.append(b)
                for r in u[u.split=='evaluation'].itertuples():
                    threshold=getattr(r,key)*FY/r.peak_MPa
                    for pg in CFG['levels_g']:
                        val=pg/r.pga_g*getattr(r,key);truth=pg>=r.critical_g
                        state='clear' if val<lo else 'exceed'if val>=hi else 'review'
                        rows.append(dict(axis=axis,model=model,proxy=key,basis=b['basis'],event=r.event,
                            critical_level=threshold,contained=lo<=threshold<=hi,pga=pg,observed=val,
                            lower=lo,upper=hi,truth=truth,call=state,wrong=(state=='clear'and truth)or(state=='exceed'and not truth)))
    a=output(out/'threshold_calls.csv',rows);output(out/'threshold_ranges.csv',bounds)

    assert not a[(a.basis=='all')&a.wrong].shape[0]
    h=[]
    for (ax,k,b),t in a[a.model.isin(CFG['primary'])].groupby(['axis','proxy','basis']):
        h.append(dict(axis=ax,proxy=k,basis=b,n=len(t),covered_event_models=t.loc[t.contained,['event','model']].drop_duplicates().shape[0],
                      reviews=(t.call=='review').sum(),misses=(t.wrong&t.truth).sum(),alarms=(t.wrong&(~t.truth)).sum()))
    output(out/'threshold_sweep.csv',h)
def diagnostics(d,ref):
    sub=d[(d.axis=='Y')&d.model.isin(CFG['primary'])]
    z=read('raw',ROOT/'results/sensitivity')
    z2=z[np.isclose(z.zeta,.02)]
    y=z2.merge(sub,on=['model','event'],suffixes=('_alt','_main'))
    assert len(y)==len(sub)==125
    maxerr=max(abs(y[k+'_alt']/y[k+'_main']-1).max()for k in ['D','J','R','critical_g','peak_MPa'])
    assert maxerr<2e-7
    u=d.merge(ref,on=['event','axis','model'],suffixes=('_fine','_base'))
    for v in ['D','J','peak_MPa','bending_pile_MNm','critical_g']:
        u[v+'_diff_pct']=100*(u[v+'_base']/u[v+'_fine']-1)
    output(out/'initial_vs_refined.csv',u[['event','axis','model','D_diff_pct','J_diff_pct',
                                  'peak_MPa_diff_pct','bending_pile_MNm_diff_pct','critical_g_diff_pct']])
    output(out/'mechanism.csv',y.assign(peak_lag_D=abs(y.peak_s-y.D_s),peak_lag_J=abs(y.peak_s-y.J_s),
        bending_share=y.bending_MPa/y.peak_MPa_main,gravity_factor=y.critical_gravity_g/y.critical_g_main))
    print('Independent trace recombination',maxerr)
    c=read('decisions');g=c[(c.group=='primary')&(c.rule=='budget')].copy()
    g['loss']=g.false_alarms+g.misses;results=[]
    for (ax,m),r in g.groupby(['axis','method']):
        for loss in [1,5,10]:
            y=r.false_alarms+loss*r.misses
            for nr,fn in zip(r.band,y):
                results.append(dict(axis=ax,method=m,review_pct=nr,weight=loss,charged_calls=fn))
    output(out/'tradeoff.csv',results)
    P=read('predictions')
    a=P[P.model.isin(CFG['primary'])].groupby(['event','axis','method'],as_index=False).agg(
         mean_abs_log=('abs_log','mean'),max_abs_log=('abs_log','max'),mean_signed_log=('log_error','mean'))
    output(out/'event_errors.csv',a)

    contrasts=[]
    for ax in 'YX':
        sub=P[(P.axis==ax)&P.model.isin(CFG['primary'])]
        for lab,t in [('primary',sub),('without_fixed',sub[sub.model!='Fix']),
                    ('single_support',sub[sub.model=='Head'])]:
            v=t.groupby(['event','method']).abs_log.mean().unstack()
            from scipy.stats import binomtest
            for alt,k in [('J','D'),('R','D'),('J','R'),('J','PushJ'),('DJ','J')]:
                delta=(v[alt]-v[k]).values
                nc=np.sum(abs(delta)>1.e-11);nw=np.sum(delta<-1.e-11)
                contrasts.append(dict(axis=ax,scope=lab,method=alt,ref=k,n=len(v),non_ties=nc,wins=nw,
                     mean=delta.mean(),median=np.median(delta),sign_two_sided=binomtest(nw,nc).pvalue if nc else np.nan))
    output(out/'directional_contrasts.csv',contrasts)
def ties():
    members=read('members')
    a=members.sort_values('peak_MPa',ascending=False)
    rows=[]
    for (event,axis),u in a.groupby(['event','axis']):
        for fam in [75,80]:
            vv=[]
            for b in [5,8]:
                h=u[u.model==f'P{fam}d{b}'].reset_index(drop=True)
                top=h.peak_MPa[0]
                vv.append((h.member[0],h.end[0],100*(top-h.peak_MPa[1])/top,
                     {(r.member,r.end)for r in h.itertuples()if r.peak_MPa>=.99*top}))
            A,B=vv
            rows.append(dict(event=event,axis=axis,family=fam,first5=A[0],end5=A[1],margin5=A[2],
                      first8=B[0],end8=B[1],margin8=B[2],switch=A[:2]!=B[:2],overlap_1pct=len(A[3]&B[3])))
    output(out/'ties.csv',rows)
def dense():
    lib=read('recovery')
    clean=read('pile_peaks')
    obs=[];profiles=[];errors=[]
    for f in [75,80]:
        cells=[(b,h[['M1','M2']].values)for b,h in lib[lib.family==f].groupby('b_m')]
        r=clean[clean.model=='K'+str(f)]
        q0=read('motions')
        for event in q0.event:
            for axis in 'XY':
                with np.load(base/'histories'/f'K{f}_{axis}_{event}.npz')as npz:
                    h=npz['head']
                q=np.zeros((3,len(cells)));y=np.zeros(len(cells));s=np.zeros_like(q)
                for p in range(3):
                    hd=h[p*4:p*4+4];idx=transient.hull(hd);v=hd[:,idx]
                    for j,(b,op) in enumerate(cells):
                        r2=(op@v[:2])**2+(op@v[2:])**2
                        it,ix=np.unravel_index(r2.argmax(),r2.shape);q[p,j]=np.sqrt(r2[it,ix])
                        s[p,j]=np.sqrt(r2[int(6/CFG['output_step_m'])].max())
                        profiles.append(dict(event=event,axis=axis,family=f,b_m=b,head=16+p,peak_MNm=q[p,j],
                           depth_m=it*CFG['output_step_m'],index=int(idx[ix]),obs_MNm=s[p,j]))
                y=s[0];u=q[1:].max(axis=0)
                for lab,sel in [('four',np.arange(0,13,4)),('thirteen',np.arange(13))]:
                    for pct in [0,.1,.25,.5,.75,1.,1.5,2.,3.,4.,5.]:
                        j1,j2=np.triu_indices(len(sel),k=1);ii=sel[j1];jj=sel[j2]
                        a=abs(y[ii]-y[jj])/(y[ii]+y[jj])*100
                        b=abs(u[ii]-u[jj])/(u[ii]+u[jj])*100
                        mask=a<=pct
                        obs.append(dict(event=event,axis=axis,family=f,domain=lab,error_pct=pct,
                            compatible=mask.sum(),n=len(mask),before_pct=max(b),
                            after_pct=max(b[mask],default=0.),all_informative_pct=min(a)))
        print('Nested grid family',f,flush=True)
    full=output(out/'expanded_pile_peaks.csv',profiles)
    o=output(out/'expanded_observation.csv',obs)
    u=full[full.b_m%1==0].merge(clean[clean.model.isin(['K75','K80'])],on=['event','axis','family','b_m','head'])
    assert len(u)==1200 and max(abs(u.peak_MNm_x/u.peak_MNm_y-1))<1e-8
    g=o[o.domain=='four'].merge(read('observation'),left_on=['event','axis','family','error_pct'],
                                     right_on=['event','axis','family','obs_pct'])
    assert len(g)==500 and abs(g.after_pct_x-g.after_pct_y).max()<1e-8
    m=o.groupby(['axis','family','domain','error_pct']).agg(n=('event','size'),before=('before_pct','median'),
            after=('after_pct','median'),maximum=('after_pct','max'),p90=('after_pct',lambda x:x.quantile(.90)),
            compatible=('compatible','median')).reset_index()
    output(out/'observation_summary.csv',m)
def supports():
    g=read('paired');h=[]
    for (ax,f),t in g[g.target=='All'].groupby(['axis','family']):
        for ed in [.001,.005,.01,.05,.1,.5,1.]:
            for ep in [0.01,.05,.1,.5,1.,2.,3.,4.,5.,6.,7.,8.]:
                flag=(abs(t.drift_pct)<=ed)&(abs(t.pile_dynamic_pct)>ep)
                h.append(dict(axis=ax,family=f,tower_pct=ed,pile_pct=ep,number=flag.sum(),n=len(t)))
    output(out/'tolerance.csv',h)

    p=read('pile_peaks')
    v=p.groupby(['event','axis','family','model','b_m']).peak_MNm.max().reset_index()
    obs=[]
    for (event,axis,f),t in v.groupby(['event','axis','family']):
        k=t[t.model=='K%d'%f].set_index('b_m').peak_MNm
        h=t[t.model.str.startswith('P')].set_index('b_m').peak_MNm
        split=h[5]-h[8];stat=k[5]-k[8]
        residual=(h[5]-k[5])-(h[8]-k[8])
        assert abs(split-stat-residual)<1e-10
        obs.append(dict(axis=axis,event=event,family=f,delta_dynamic=split,delta_massless=stat,
                  interaction=residual,scale=h[8],interaction_pct=100*residual/h[8]))
    output(out/'peak_decomposition.csv',obs)
def run():
    out.mkdir(exist_ok=True,parents=True);ctx=configure()
    assert load_json(base/'completed.json')['complete'] and load_json(base/'completed.json')['key']==ctx['key']
    d=read('demands')
    ref=read('demands',ROOT/'results/main')
    run_interval(d);diagnostics(d,ref);ties();supports();dense()
    dump_json(out/'completed.json',dict(scientific_key=ctx['key'],file=filehash(__file__),time=stamp()))
if __name__=='__main__':run()
