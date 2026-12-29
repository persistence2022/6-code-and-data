from study import *
import base,assessment,transient
folder=home/'external'/'dates'
out=home/'results'/'dates'
main=home/'production/results/main'
def screen():
    out.mkdir(parents=True,exist_ok=True)
    tab=table(folder/'selection.csv');orig=table(main/'motions.csv')
    tab['event']=tab.event.astype(str)
    assert not tab['filter'].str.startswith('retrieval failed').any()
    chosen=tab[tab['filter']=='retained']
    assert not chosen.event.duplicated().any() and not chosen.sha256.duplicated().any()
    assert set(orig.event).isdisjoint(chosen.event) and set(orig.sha256).isdisjoint(chosen.sha256)
    d=pd.to_datetime(pd.concat([orig.event_date,chosen.date])).sort_values()
    assert d.diff().dropna().dt.days.min()>30
    save=base.IN;base.IN=folder
    data={};results=[];audit=[]
    try:
        for row in chosen.itertuples():
            try:
                info,g=base.read_motion(row)
                assert info['rank']==1
                data[row.event]=(info,g)
                results.append(dict(**info,seen_in_training=info['station'] in set(orig[orig.split=='development'].station),
                      seen_in_initial=info['station'] in set(orig.station)))
                audit.append(dict(event=row.event,status='valid'))
            except (AssertionError,ValueError) as exc:
                audit.append(dict(event=row.event,status='requires inspection '+repr(exc)))
    finally:base.IN=save
    print(output(out/'audit.csv',audit).to_string(index=False))
    assert len(data)==len(chosen)
    return data,output(out/'motions.csv',results)
def summary(pred,allmo):
    rows=[];classes=[];cuts=[]
    p=pred.merge(allmo[['event','split','seen_in_training','seen_in_initial']],on='event',validate='many_to_one')
    for lvl in [0]+CFG['levels_g']:
        d=p.copy();d['level_g']=lvl if lvl else p.pga_g
        d['original']=int(lvl==0);d['scale']=d.level_g/d.pga_g;d['true']=d.level_g>=d.true_g
        d['guess']=d.level_g>=d.pred_g;d['relative_distance']=abs(d.level_g/d.pred_g-1)
        classes.append(d)
    full=output(out/'classifications.csv',pd.concat(classes,ignore_index=True))
    for key,r in [('combined',p),('earlier',p[p.split=='earlier']),('later',p[p.split=='later']),
                  ('seen_training',p[p.seen_in_training]),('unseen_training',p[~p.seen_in_training]),
                  ('seen_initial',p[p.seen_in_initial]),('unseen_initial',p[~p.seen_in_initial])]:
        if not len(r):continue
        for c in assessment.contrast(r,'Y',key):
            if c['n']<8:c['lo']=c['hi']=np.nan
            rows.append(c)
        u=full[full.event.isin(r.event)]
        for name,part in [('grid',u[u.original==0]),('recorded',u[u.original==1]),
                          ('scale_le_5',u[(u.original==0)&(u.scale<=5)])]:
            for method,z in part.groupby('method'):
                for e in CFG['review_pct']:
                    mask=(z.relative_distance<=e/100).values if e else np.zeros(len(z),bool)
                    cuts.append(assessment.counts(z,mask,'band',e,key+'_'+name))
    output(out/'contrasts.csv',rows);output(out/'decisions.csv',cuts)
    output(out/'event_errors.csv',p.groupby(['event','station','split','method'],as_index=False).agg(
        mean_abs_log=('abs_log','mean'),mean_signed_log=('log_error','mean')))
    print([(r['scope'],r['n'],r['mean_difference'],r['lo'],r['hi']) for r in rows if r['method']=='J' and r['reference']=='D'])
def run():
    ctx=configure()
    assert load_json(main/'completed.json')['key']==ctx['key']
    data,motions=screen()
    if '--qc' in sys.argv:return
    import cohorts
    first=time.perf_counter()
    fingerprint=dict(primary=ctx['key'],files={p.relative_to(home).as_posix():filehash(p) for p in
          [Path(__file__),home/'cohorts.py',folder/'selection.csv',main/'fits.csv',main/'demands.csv',*sorted((folder/'motions').glob('*.gz'))]})
    key=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()
    dump_json(out/'fingerprint.json',fingerprint)
    dump_json(out/'completed.json',dict(key=key,complete=False))
    result=cohorts.solve(data,out,key)
    assert len(result[0])==5*len(data)
    assessment.profile_analysis(out,result[0],result[3])
    old=table(main/'demands.csv')
    pred,fit=assessment.fit_predict(old[(old.split=='development')&(old.axis=='Y')],result[0])
    frozen=pd.read_csv(main/'fits.csv',float_precision='round_trip')
    u=frozen.merge(fit,on=['model','method','axis'])
    assert len(u)==35 and max(abs(u.threshold_x/u.threshold_y-1))<1.e-10
    assert np.allclose(u.slope_x.fillna(-1),u.slope_y.fillna(-1),atol=1e-9,rtol=0.)
    output(out/'fit_comparison.csv',u);output(out/'predictions.csv',pred)
    summary(pred,motions)
    dump_json(out/'completed.json',dict(key=key,nevents=len(data),runs=len(result[0]),
      seconds=time.perf_counter()-first,finished=stamp(),complete=True))
if __name__=='__main__':run()