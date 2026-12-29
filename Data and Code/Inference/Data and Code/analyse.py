import sys,os
sys.dont_write_bytecode=True
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import argparse,concurrent.futures as cf
from mechanics import home,data,read_table,save,process_history,operator
import numpy as np,pandas as pd
import diagnostics as ds,layouts as fr,readings as rr,rectangle
from pathlib import Path

def run(folder,workers=2,example=False):
    folder.mkdir(exist_ok=True,parents=True)
    events=read_table(data/'earthquakes.csv')
    if example:
        events=events[(events.group=='development')|events.station.isin(['TUWZ','KIKS','KUZ'])]
    assert events['event'].is_unique and events[events.group=='development'].shape[0]==9
    jobs=[(*x,False)for x in events[['event','station','group']].itertuples(index=False,name=None)]
    print('Earthquakes',len(events),flush=True)
    accumulated=[];cases=[];depth=[];control=[];cond=[]
    with cf.ProcessPoolExecutor(max_workers=workers)as pool:
        for lib,records,reversal,frozen,static in pool.map(process_history,jobs):
            accumulated.append(lib);cases+=records;depth+=reversal;control+=frozen
            if static:cond.append(static)
    save(folder,'depth_change',depth);save(folder,'fixed_motion',control)
    lib=save(folder,'library',pd.concat(accumulated,ignore_index=True))
    assert len(lib)==len(events)*8*769 and not lib.duplicated(fr.keys+['interface_m']).any()
    print('Static candidates',len(lib),flush=True)
    ds.resolution(cond,folder)
    dec=ds.dynamics(pd.DataFrame(cases),lib,folder)
    print('Inertial observations',len(dec),flush=True)
    assert len(dec)==len(events)*32 and not dec.duplicated(fr.keys+['depth_m']).any()
    cal=dec[(dec.group=='development')&(dec.mesh_m==.5)&dec.b_m.isin([5,8])][fr.design_cols].copy()
    training=lib[(lib.mesh_m==.5)&lib.event.isin(cal.event)&lib.b_m.isin([5,8])].copy()
    scale,hist,selection,sel=fr.design(cal,training)
    e=sel[1][1];h=.1*scale
    save(folder,'calibration',hist);save(folder,'selection',selection)
    save(folder,'common_tolerance',[dict(scale_MNm=scale,h_MNm=h,e=e,ppm=e*1e6,floor_Nm=e*h*1e6)])
    settings={'common':e}
    rec,nc,nu=fr.evaluate(dec,lib,scale,settings)
    print('Channel tests',nc,nu,flush=True)
    save(folder,'layouts',rec);save(folder,'layout_events',fr.collapse(rec,settings))
    ref=rec.set_index(['mesh_m','event','b_m','layout'])
    rows=[]
    for ix,(key,z,A,B,t,v,y,ok)in enumerate(fr.units(dec,lib)):
        mesh,event,b=key
        for k in [(0,),(1,),(0,1)]:
            c=list(k);name=fr.tags[k];tag=ref.loc[(*key,name)]
            target=z.target.iat[0]
            result=rr.evaluate(A[c],B[c],t,v,y[c],np.repeat(h,len(k)),e,target,ix%29==0)
            assert result['all_explained']==tag.common_covers
            assert not tag.common_precise or not result['too_wide']
            assert not tag.common_joint or result['every_good']
            if result['some']:
                r=result['predicted_pct']/100
                d=max(0.,result['lo']/target-1,1-result['hi']/target)
                if d>0:
                    expected=r+(1+r if target<result['lo'] else 1-r)*d
                    assert abs(expected-result['max_error_pct']/100)<2e-14
                result['miss_pct']=100*d
            rows.append(dict(mesh_m=mesh,event=event,station=z.station.iat[0],group=z.group.iat[0],b_m=b,
                layout=name,target=target,precise=tag.common_precise,guaranteed=tag.common_joint,**result))
    outputs=save(folder,'issued',rows)
    cols=['mesh_m','event','station','group','layout']
    joint=outputs.groupby(cols,as_index=False)
    minima='precise all_explained guaranteed every every_good none'.split()
    maxima='any_empty any_miss any_gap some too_wide uncovered_issue any_error interior_error max_error_pct'.split()
    ev=save(folder,'events',joint.agg({**{k:'min'for k in minima},**{k:'max'for k in maxima}}))
    transitions=[]
    for level,x,ids in [('event',ev,['event']),('case',outputs,['event','b_m'])]:
        for mesh,sub in x[x.group!='development'].groupby('mesh_m'):
            for cohort,q in [('all',sub),('separate_stations',sub[~sub.station.isin(events[events.group=='development'].station)]),*sub.groupby('group')]:
                for key in ['precise','all_explained','guaranteed','every_good','some','any_empty','too_wide','any_error']:
                    z=q.pivot(index=ids,columns='layout',values=key)
                    a=z['6'].astype(bool);b=z['2.5+6'].astype(bool)
                    if key=='precise':assert not (a&~b).any()
                    if key=='all_explained':assert not (b&~a).any()
                    transitions.append(dict(level=level,mesh_m=mesh,cohort=cohort,metric=key,n=len(z),single=a.sum(),pair=b.sum(),
                          retained=(a&b).sum(),lost=(a&~b).sum(),gained=(~a&b).sum(),neither=(~a&~b).sum()))
    contrasts=save(folder,'changes',transitions)
    print(contrasts.query("level=='event' and mesh_m==0.5 and cohort=='all'").to_string(index=False))
    print('Total cells',outputs.cells.sum(),'explicit cell comparisons',outputs.verified_cells.sum())
    if not example:assert len(rows)==1416 and len(ev)==354 and len(cond)==40
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run with Python assertions enabled.')
    p=argparse.ArgumentParser(description='Reconstruct peak inference from the numerical pile histories.')
    p.add_argument('--test',action='store_true');p.add_argument('--example',action='store_true')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.test:
        rr.test();rectangle.test()
        for ds0 in [.5,.125]:print('Matrix residual',ds0,operator(ds0)[1])
    else:
        dest=args.output or home/('example'if args.example else 'results')
        run(dest,args.workers,args.example)
