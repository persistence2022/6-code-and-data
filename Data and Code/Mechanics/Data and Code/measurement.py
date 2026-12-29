from study import *
import base,transient
from local_observation import maxima, response, load, depths, j, k, gap
main=home/'production/results/main';out=home/'results/measurement'
trial=home/'results/local'
def refined_sensors(op,events,points):
    import cohorts
    sensors=[]
    for group,ns in [('base',2),('refined',4),('dates',2)]:
        src={'base':main,'refined':home/'results/fine','dates':home/'results/dates'}[group]
        assert load_json(src/'completed.json')['complete']
        for b in [5,8]:
            f='P80d'+str(b)
            for r in events.itertuples():
                isnew=r.split in ('earlier','later')
                if isnew!=(group=='dates') or (group=='refined' and r.split=='development'):continue
                p=cohorts.history(src,f,r.event)
                with np.load(p,allow_pickle=False) as data:
                    h=data['head'];actual=data['pile_depth_MNm']
                    ref=actual[:,::(ns//2)]
                    assert ref.shape==(3,131)
                true_t=ref[1:].max();true_f=actual[1:].max()
                pred=response(h,op)
                t=pred[1:].max(axis=(0,2));idx=0 if b==5 else 12
                for dep in points:
                    m=int(2*dep);y=ref[0,m];x=pred[0,:,m]
                    q=dict(group=group,event=r.event,split=r.split,b_m=b,depth_m=dep,signal=y,target=true_t,
                         target_finer=true_f,station_error=100*abs(y/x[idx]-1),target_error=100*abs(true_t/t[idx]-1))
                    q.update({'x'+str(i):val for i,val in enumerate(x)})
                    q.update({'t'+str(i):val for i,val in enumerate(t)})
                    sensors.append(q)
            print(group,b,len(sensors),flush=True)
    return output(out/'signals.csv',sensors)
def compare(s):
    a=s[s.group=='base'].merge(s[s.group=='refined'],on=['event','b_m','depth_m'])
    assert len(a)==64
    for q in ('signal','target'):
        a[q+'_diff_pct']=100*(a[q+'_x']/a[q+'_y']-1)
    a['target_grid_pct']=100*(a.target_finer_y/a.target_y-1)
    output(out/'grid_check.csv',a[['event','b_m','depth_m','signal_diff_pct','target_diff_pct','target_grid_pct']])
    train=s[(s.group=='base')&(s.split=='development')].groupby('depth_m',as_index=False).agg(
       rho_s=('station_error','max'),rho_t=('target_error','max'),n=('event','size'))
    output(out/'radii.csv',train)
    results=[]
    for row in s.to_dict('records'):
        a=train[train.depth_m==row['depth_m']].iloc[0]
        y=row['signal'];u=row['target'];k0=0 if row['b_m']==5 else 12
        x=np.array([row['x'+str(i)] for i in range(13)]);t=np.array([row['t'+str(i)] for i in range(13)])
        for obs,target,label in [(0,0,'none'),(1,0,'signal'),(0,1,'target'),(1,1,'both')]:
            rs=obs*a.rho_s/100.;rt=target*a.rho_t/100.
            yes=(y>=x*(1-rs)*.99)&(y<=x*(1+rs)*1.01)
            nn=yes.sum()
            low=t[yes].min()*(1-rt) if nn else np.nan
            high=t[yes].max()*(1+rt)if nn else np.nan
            within=nn>0 and low-1.e-12<=u<=high+1.e-12
            results.append(dict(**{q:row[q]for q in ['group','event','split','b_m','depth_m','signal','target']},
                rule=label,signal_margin=rs*100,target_margin=rt*100,retained=nn,true_in=yes[k0],none=nn==0,
                contains=within,outside=nn>0 and not within,lo=low,hi=high,
                relative_halfwidth=100*(high-low)/(high+low),miss_distance=100*max(0,low/u-1,1-high/u)if nn else np.nan))
    d=output(out/'coverage.csv',results)
    g=d.groupby(['group','split','depth_m','rule'],as_index=False).agg(n=('event','size'),empty=('none','sum'),
        included=('true_in','sum'),contained=('contains','sum'),outside=('outside','sum'),
        width_median=('relative_halfwidth','median'),width_max=('relative_halfwidth','max'),
        max_excess=('miss_distance','max'))
    assert (g.n==g['empty']+g.contained+g.outside).all()
    output(out/'summary.csv',g)
def resolution(op,motions):
    pk=pd.read_csv(home/'results/extension/expanded_pile_peaks.csv')
    pk=pk[(pk.family==80)&(pk.axis=='Y')&(pk['head']!=16)]
    stats=[]
    for e in motions.itertuples():
        with load('K80','Y',e.event)as h:
            v=maxima(h['head'][:4],op[:,0:41,:]).T
        u=pk[pk.event==e.event].groupby('b_m').peak_MNm.max().values
        t=gap(u)
        scale=v[12].max()
        for alpha in (0.,.05,.1,.25,.5,1.):
            compatible=abs(v[:,j]-v[:,k])<=.01*(v[:,j]+v[:,k])+2*alpha*.01*scale
            r=np.max(compatible*t[None,:],axis=1)
            for i,z in enumerate(depths):
                stats.append(dict(event=e.event,split=e.split,depth_m=z,floor_pct=alpha,
                                  min_signal=100*v[i].min()/scale,max_signal=100*v[i].max()/scale,
                                  radius_pct=r[i],baseline=t.max()))
    d=output(out/'resolution.csv',stats)
    g=d.groupby(['split','depth_m','floor_pct'],as_index=False).agg(
       n=('event','size'),median=('radius_pct','median'),worst=('radius_pct','max'),
       min_signal=('min_signal','min'),max_signal=('max_signal','max'))
    output(out/'resolution_summary.csv',g)
def run():
    ctx=configure();out.mkdir(parents=True,exist_ok=True)
    assert load_json(trial/'completed.json')['study']==ctx['key']
    assert load_json(home/'results/dates/completed.json')['complete']
    deps=[main/'histories.csv',main/'recovery.csv',trial/'depth_rank.csv',home/'local_observation.py',
     home/'results/dates/fingerprint.json',home/'results/dates/histories.csv',home/'results/fine/histories.csv',home/'cohorts.py',Path(__file__)]
    desc={q.relative_to(home).as_posix():filehash(q)for q in deps}
    dump_json(out/'completed.json',dict(complete=False))
    records=pd.concat([getmotions(),table(home/'external/dates/selection.csv')],ignore_index=True)
    records=records[records['filter']=='retained']
    assert len(records)==40 and records.event.is_unique
    rank=table(trial/'depth_rank.csv');best=float(rank[(rank.family==80)&(rank['rank']==1)].iloc[0].depth_m)
    rec=pd.read_csv(main/'recovery.csv')
    op=np.stack([a[['M1','M2']].values[::4] for _,a in rec[rec.family==80].groupby('b_m')])
    assert op.shape==(13,131,2)
    resolution(op,getmotions())
    signals=refined_sensors(op,records,[6.,best])
    compare(signals)
    dump_json(out/'completed.json',dict(study=ctx['key'],deps=desc,finished=stamp(),complete=True))
if __name__=='__main__':run()