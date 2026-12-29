from study import *
import assessment
base=home/'production/results/main'
out=home/'results/operating'
def run():
    ctx=configure()
    assert load_json(out/'completed.json')['study']==ctx['key']
    rows=[];result=[];interval=[];archive=[]
    for group,path in [('holdout',base),('added',home/'results/dates')]:
        v=pd.read_csv(path/'predictions.csv')
        v=v[(v.axis=='Y')&v.model.isin(CFG['primary'])]
        d=pd.read_csv(path/'demands.csv')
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
        rows.extend(assessment.contrast(b,'Y',group))
        calls=pd.read_csv(out/'interval_calls.csv')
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
    dump_json(out/'stress_complete.json',dict(study=ctx['key'],dependency=filehash(out/'completed.json'),
                  code=filehash(__file__),finished=stamp(),complete=True))
if __name__=='__main__':run()
