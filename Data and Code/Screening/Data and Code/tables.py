import sys,csv
from pathlib import Path
import numpy as np
import pandas as pd

def summary(root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    def read(f):
        return pd.read_csv(root/(f+'.csv'),dtype={'event':str})
    def save(n,names,rows):
        z=pd.DataFrame(rows,columns=names.split())
        z.to_csv(dest/('Table'+str(n)+'.csv'),index=False,encoding='utf-8-sig',lineterminator='\n',float_format='%.17g')
    groups=[('evaluation','Holdout'),('dates','Dates'),('new','Sites')]
    methods=['D','R','J','PGA','RSS','RSSfit','Sum']
    loss=read('resampling/metrics')
    rows=[]
    for group,key in groups+[('without_KUZ','Excl. KUZ')]:
        z=loss[loss.group==group].set_index('method')
        rows.append([key,int(z.events.iloc[0])]+[z.loc[t,'log_loss'] for t in methods])
    save(7,'Set Events '+' '.join(methods),rows)
    z=read('sensitivity/threshold_floors')
    cols=['model','D_pct','R_pct','J_pct','static_J_pct','D_floor','J_floor']
    save('S16',' '.join(cols),z[cols].to_numpy().tolist())
    t=read('sites/summary')
    rows=[]
    for key,name in [('holdout','Holdout'),('added','Dates')]:
        for label in ('D','R'):
            for metric,unit in [('delta','Log'),('MPa','MPa')]:
                a=t[(t.group==key)&(t.reference==label)&(t.metric==metric)]
                assert len(a)==1
                v=a.iloc[0]
                rows.append([name,unit,label,v.n_stations,v.paired_mean,v.low,v.high,v.leave_min,v.leave_max])
    save('S17','Set Loss Reference Stations Mean Lower Upper Minimum_omitted Maximum_omitted',rows)
    t=read('resampling/contrasts')
    rows=[]
    for key,name in groups:
        for ref in ('D','R','PGA','RSSfit'):
            a=t[(t.group==key)&(t.method=='J')&(t.reference==ref)&(t.bootstrap=='stations')]
            assert len(a)==1
            v=a.iloc[0]
            rows.append([name,ref,v.test_sites,v.shared_sites,v.unseen_n,v.wins,v.delta,v.lower,v.upper,v.rejected])
    save('S18','Set Reference Stations Shared Other_events Wins Mean Lower Upper Redraws',rows)
    t=read('resampling/decisions')
    rows=[]
    for key,name in groups:
        for k,scope in [('recorded','Record'),('le5','Up to 5'),('grid','Grid')]:
            a=t[(t.group==key)&(t.method=='J')&(t.scope==k)&(t.band==10)]
            assert len(a)==1
            v=a.iloc[0]
            rows.append([name,scope,v.N,v.events,v.positives,v.positive_events,v.review,v.routed_true,v.misses,v.false_alarms])
    save('S19','Set Input Cases Events Crossings Positive_events Referred Referred_crossings Misses False_alarms',rows)
    d=read('response/demands')
    t=d[d.event=='3528839'].copy()
    assert len(t)==5 and t.station.eq('GODS').all()
    rows=[]
    for v in t.itertuples():
        assert not v.hit or (v.first_member,v.first_end,v.first_node)==(10,1,13)
        rows.append([v.model,v.peak_MPa,v.critical_g]+([v.first_s,v.prior,v.after,int(v.first_node)] if v.hit else ['NA']*4))
    save('S20','Model Peak_MPa Critical_g First_s Before_MPa At_crossing_MPa First_node',rows)
    print('Six tables generated')

if __name__=='__main__':
    summary(Path(sys.argv[1]),Path(sys.argv[2]))
