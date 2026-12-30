import json
from pathlib import Path
import numpy as np
import pandas as pd
from margin import read
import sys
here=Path(sys.argv[1]).resolve()
here.mkdir(exist_ok=True,parents=True)
r={}
def read_csv(k,path):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return read(k,path)
def source():
    s=read_csv('Direction','single_axis')
    paired=s[(s.axis=='Y') & (s.mesh_m==.5) & (s.depth_grid_m==.5)].copy()
    paired['peak_pct']=(paired.dynamic5_MNm/paired.dynamic8_MNm-1)*100
    p=paired.pivot(index=['event','station'],columns='family',values='peak_pct').dropna()
    assert len(p)==25
    p['difference_pp']=p[80]-p[75]
    p.to_csv(here/'matched_Y.csv',float_format='%.17g')
    r['paired_Y']=p.median().to_dict()
    keys=['axis','family','mesh_m','depth_grid_m']
    output=[]
    for key,d in s.groupby(keys):
        d=d.copy()
        C5=np.log(d.M55_MNm/d.M85_MNm)
        C8=np.log(d.M58_MNm/d.M88_MNm)
        H5=np.log(d.M55_MNm/d.M58_MNm)
        H8=np.log(d.M85_MNm/d.M88_MNm)
        C=(C5+C8)/2;H=(H5+H8)/2
        E=np.log(d.dynamic5_MNm/d.M55_MNm)-np.log(d.dynamic8_MNm/d.M88_MNm)
        P=np.log(d.dynamic5_MNm/d.dynamic8_MNm)
        D=(d.D5/d.D8-1)*100
        A=np.expm1(P)*100
        R=abs(C)/(abs(H)+abs(E))
        def dominant(c,h):
            assert np.max(abs(c+h+E-P))<2e-12
            return (c*P>0)&(abs(c)>abs(h)+abs(E))
        B=dominant(C5,H8)&dominant(C8,H5)
        row=dict(zip(keys,key),events=len(d),min_dom=R.min(),dominance=dominant(C,H).sum(),both=B.sum(),median=A.median(),minimum=A.min(),maximum=A.max(),max_drift=abs(D).max(),joint=((abs(D)<=1)&(abs(A)>5)).sum())
        output.append(row)
        if key==('Y',80,.5,.5):
            assert B.sum()==59 and round(R.min(),4)==12.9739
            r['base']=row
            r['splits']=d.groupby(['group']).size().to_dict()
            d['drift_pct']=D;d['moment_pct']=A;d['C']=C;d['H']=H;d['E']=E;d['ratio']=R;d['both']=B
            d.to_csv(here/'exchange.csv',index=False,float_format='%.17g')
            t=d.assign(gain=A).groupby('station').gain.agg(['mean','count'])
            rng=np.random.default_rng(8433)
            ids=rng.integers(0,len(t),(20000,len(t)))
            r['station_weighted_median']=float(t['mean'].median())
            r['station_resampling_quantiles']=np.quantile(np.median(t['mean'].to_numpy()[ids],axis=1),[.025,.975]).tolist()
    pd.DataFrame(output).to_csv(here/'models.csv',index=False,float_format='%.17g')
    q=read_csv('Direction','directional_peaks')
    a=[]
    for f,h in q.groupby('cut'):
        assert len(h)==59
        valid=(h.M_min_pct>5)&(h.D_max_abs_pct<=1)
        assert np.all(valid==h.all_angles)
        a.append(dict(cut=f,separate=(h.separate_pct>5).sum(),all_angles=valid.sum(),mixed=h.loc[~valid,'station'].tolist(),min_D=h.D_min_pct.min(),max_D=h.D_max_pct.max()))
    r['directions']=a
    c=read_csv('Direction','layer_cases')
    c=c[(c.family==80)&(c.trajectory=='P8')&(c.axis=='Y')&(c.peak_profile_m==5)&(c.mesh_m=='0.5')]
    if len(c)==0:
        c=read_csv('Direction','layer_cases')
        c=c[(c.family==80)&(c.trajectory=='P8')&(c.axis=='Y')&(c.peak_profile_m==5)&(c.mesh_m==.5)]
    assert len(c)==59,len(c)
    x=(c.z0_2_pct+c.z2_5_pct+c.z5_6_pct+c.head_pct)
    r['layer']={'positive':(c.z2_5_pct>0).sum(),'negative_top':(c.z0_2_pct<0).sum(),'negative_bottom':(c.z5_6_pct<0).sum(),'closure_pp':abs(x-c.same_time_pct).max(),'min_pct':x.min(),'max_pct':x.max()}
    assert r['layer']['closure_pp']<2e-6
def gauge():
    cases=pd.read_csv(here.parent/'margin/event_margin.csv',dtype={'event':str,'layout':str})
    d=cases[(cases.mesh_m==.5)&(cases.factor==1.)]
    x=d.pivot(index=['event','station','group'],columns='layout',values='joint').reset_index()
    x['diff']=x['6']-x['2.5+6']
    sta=x.groupby('station')['diff'].mean().to_numpy()
    assert len(sta)==45 and len(x)==50
    rng=np.random.default_rng(8181)
    ids=rng.integers(0,len(sta),(20000,len(sta)))
    s={'advantage_by_group':x.groupby('group')['diff'].sum().to_dict(),'events':len(x),'stations':len(sta),'station_mean_pp':100*np.mean(sta),'equal_station_percentiles_pp':np.quantile(np.mean(sta[ids],axis=1)*100,[.025,.975]).tolist()}
    r['sensor']=s
    x.to_csv(here/'paired_events.csv',index=False)
    np.savetxt(here/'station_sample.csv',np.mean(sta[ids],axis=1)*100,header='advantage_pp',comments='',fmt='%.17g')
    u=read_csv('Compatibility','continuous')
    r['continuous']=[]
    for (l,mesh),g in u.groupby(['layout','mesh_m']):
        a=g.groupby('event')[['coverage','precision','joint']].min()
        r['continuous'].append(dict(layout=l,mesh=mesh,events=a.sum().to_dict(),cases=g[['coverage','precision','joint']].sum().to_dict()))
    v=read_csv('Inference','events')
    r['accurate_issued']=v[(v.group!="development")&(v.mesh_m==.5)&v.layout.isin(['6','2.5+6'])].groupby('layout')[['every_good','guaranteed']].sum().to_dict()
    assert r['accurate_issued']['every_good']=={'6':38,'2.5+6':20}
    assert r['accurate_issued']['guaranteed']=={'6':36,'2.5+6':20}
def centrifuge():
    d=read_csv('Centrifuge','solve/section/profiles')
    t=read_csv('Centrifuge','interpretation/Table4')
    y=d[(d.form=='power')&(d['mode']=='load')&(d.force=='LoadCell')]
    assert len(y)==98
    arr=[]
    for lev,z in y.groupby('level_pct'):
        m=z.observed_Nm.to_numpy();pred=z.reference_Nm.to_numpy(dtype=float);ref=z.M1_Nm.to_numpy()
        rms=lambda a:100*np.sqrt(np.mean((a-m)**2))/m.max()
        row=dict(level=lev,M2_Nm=m.max(),pred_Nm=pred.max(),error_pct=100*(pred.max()/m.max()-1),rms_pct=rms(pred),repeat_rms_pct=rms(ref),z2_mm=z.depth_mm.iloc[m.argmax()],zfit_mm=z.depth_mm.iloc[pred.argmax()])
        arr.append(row)
    new=pd.DataFrame(arr)
    delta=abs(t[new.columns].to_numpy()-new.to_numpy()).max()
    r['table4']=dict(max_diff=delta,peak2=arr[[w['level'] for w in arr].index(2)])
    assert delta<1e-7,(delta,arr[2])
    g=read_csv('Centrifuge','interpretation/interval_shear')
    g=g[(g.start_mm==24)&(g.end_mm==30)]
    assert np.allclose(-g.measured_delta_Nm/.006,g.M2_implied_N)
    assert np.allclose(-g.constrained_delta_Nm/.006,g.constrained_N)
    r['shear']=g[['force','M2_implied_N','constrained_N','measured_delta_Nm','constrained_delta_Nm']].to_dict('records')
def screen():
    t=read_csv('Screening','response/demands')
    t=t[t.model.isin(['Fix','Head','K80','P80d5','P80d8'])].copy()
    assert len(t)==295 and t.groupby('event').model.nunique().min()==5
    for col in ['rss_MPa','sum_MPa']:t[col]=pd.to_numeric(t[col],errors='raise')
    assert np.allclose(t.critical_g,355*t.pga_g/t.peak_MPa)
    t['direct']=t.pga_g*355/t.peak_MPa
    q=t.split=='development'
    assert q.sum()==45
    for a in ['D','R','J']:
        slope=np.log(t[a]*355/t.peak_MPa)
        fit=slope[q].groupby(t.model[q]).median()
        t[a+'_est']=t.pga_g*np.exp(t.model.map(fit))/t[a]
    t['PGA_est']=t.model.map(t[q].groupby('model').direct.median())
    t['RSS_est']=355*t.pga_g/t.rss_MPa
    t['RSSfit_est']=t.RSS_est/t.model.map((t.peak_MPa[q]/t.rss_MPa[q]).groupby(t.model[q]).median())
    t['Sum_est']=355*t.pga_g/t.sum_MPa
    t=t[~q].copy()
    group=read_csv('Direction','single_axis').set_index('event').groupby('event')['group'].first()
    t['group']=t.event.map(group)
    assert np.all(t.sum_MPa>=t.peak_MPa-1e-7)
    metrics=['D','R','J','PGA','RSS','RSSfit','Sum']
    for k in metrics:t[k+'_loss']=abs(np.log(t[k+'_est']/t.direct))
    L=t.groupby(['event','station','group'])[[k+'_loss' for k in metrics]].mean().reset_index()
    L['J_D']=L.J_loss-L.D_loss;L['J_R']=L.J_loss-L.R_loss
    r['screen_split']=t.groupby('group').size().to_dict()
    r['loss']=L.groupby('group').mean(numeric_only=True).to_dict('index')
    L.to_csv(here/'stress.csv',index=False,float_format='%.17g')
    r['under_RSSfit']=int((t.RSSfit_est>t.direct).sum())
    A=np.array([.1,.25,.5,.75,1.,1.5])[None,:]
    new={}
    for key,a in [('scaled',A),('recorded',t.pga_g.to_numpy()[:,None]),('cap5',A)]:
        ratios=a/t.pga_g.to_numpy()[:,None]
        mask=ratios<=5 if key=='cap5' else ratios>=0
        cross=(ratios*t.peak_MPa.to_numpy()[:,None]>=355)&mask
        need=(ratios*t.sum_MPa.to_numpy()[:,None]>=355)&mask
        assert np.all(~cross|need)
        h=a/t.J_est.to_numpy()[:,None]
        flag=(h>1.10)&mask;review=(h>=.9)&(h<=1.1)&mask
        new[key]=dict(all=mask.sum(),pairs=mask.any(axis=1).sum(),events=t[mask.any(axis=1)].event.nunique(),cross=cross.sum(),events_with_cross=t[cross.any(axis=1)].event.nunique(),still_test=need.sum(),still_pairs=need.any(axis=1).sum(),review=review.sum(),flag=flag.sum(),miss=(cross&(h<.9)).sum(),false_flag=(~cross&flag).sum(),flagged_cross=(flag&cross).sum())
    r['screens']=new
    assert new['scaled']['cross']==91 and new['scaled']['still_pairs']==146
if __name__=='__main__':
    for x in [source,gauge,centrifuge,screen]:
        x()
        print(x.__name__,'done',flush=True)
    (here/'comparisons.json').write_text(json.dumps(r,indent=2,default=lambda x:x.item()),encoding='utf-8')
