from pathlib import Path
import sys
import pandas as pd
import numpy as np
import warnings
import math


def read(p):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='.*float_precision.*')
        return pd.read_csv(p, dtype={'event':str,'station':str,'layout':str},float_precision='round_trip')


def save(t,p):
    t.to_csv(p,index=False,float_format='%.17g',lineterminator='\n')


def motion(d,out):
    a=pd.concat([read(d/'mass'/('response_'+f+'.csv')) for f in ('point','rotor','wet')])
    assert len(a)==354 and a.event.nunique()==59 and a.groupby(['event','mass','zeta']).size().max()==1
    assert (a.pile5==16).all() and (a.pile8==16).all()
    rows=[]
    for (k,z),x in a.groupby(['mass','zeta']):
        f=x.P_pct
        assert (abs(x.D_pct)<=1.).all() and np.array_equal(x.joint.to_numpy(),(f>5).astype(int).to_numpy())
        rows.append(dict(inertia=k,damping_pct=z*100,minimum_pct=f.min(),median_pct=f.median(),
                         maximum_pct=f.max(),max_abs_drift_pct=x.D_pct.abs().max(),
                         median_other_pct=x.other_pct.median(),above=int((f>5).sum())))
    save(pd.DataFrame(rows),out/'TableS27.csv')
    per_event=a.groupby(['event','station'],as_index=False).agg(minimum=('P_pct','min'),maximum=('P_pct','max'),
              joint_count=('joint','sum'),min_other=('other_pct','min'),max_other=('other_pct','max'))
    save(per_event,out/'envelope.csv')


def layouts(d,out):
    data=read(d/'roles/counts.csv')
    rows=[]
    events=read(d/'roles/events.csv')
    for (ds,g,t,method),x in events.groupby(['mesh_m','gauge','target','allowances']):
        y=x.pivot(index='event',columns='layout',values='joint')
        assert len(y)==50 and y.shape[1]==10 and not y.isna().any().any()
        delta=y['2.5+6']-y['6']
        rows.append(dict(mesh_m=ds,gauge=g,target=t,setting=method,shallow=int(y['2.5'].sum()),deep=int(y['6'].sum()),
                         both=int(y['2.5+6'].sum()),gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                         different_from_shallow=int((y['2.5+6']!=y['2.5']).sum())))
    records=pd.DataFrame(rows)
    save(records,out/'joint_by_role.csv')
    keys=['gauge','target','setting']
    cols=['shallow','deep','both','gained','lost','different_from_shallow']
    assert (records.groupby(keys)[cols].nunique()==1).all().all()
    a=records[(records.mesh_m==.5)&(records.gauge!=18)]
    save(a[keys+cols[:5]],out/'TableS28.csv')
    y=data[(data.target=='other')&(data.gauge!=16)].copy()
    assert (y.groupby(['mesh_m','allowances','layout'])[['precision','coverage','joint']].nunique()==1).all().all()
    m=read(d/'margin/critical_events.csv')
    f=m[(m.deep_precision==0)].copy()
    assert len(f)==10 and not f.nonempty.any()
    p=f.pivot(index=['event','station'],columns='mesh_m',values=['coverage_upper','precision_exclusive'])
    p=p[[('coverage_upper',.5),('precision_exclusive',.5),('coverage_upper',.25),('precision_exclusive',.25)]]
    p.columns=['cover_50','precision_50','cover_25','precision_25']
    save(p.reset_index(),out/'TableS29.csv')
    a=m[m.deep_precision==1]
    assert len(a)==72 and a.nonempty.all()
    threshold=a.groupby('mesh_m',as_index=False).agg(recover_all=('coverage_upper','max'))
    save(threshold,out/'recovery_threshold.csv')


def instrument(out):
    root=Path(__file__).resolve().parent.parent
    c=read(root/'Pile/Data and Code/results/certificate/all/constants.csv')
    tol=read(root/'Inference/Data and Code/results/common_tolerance.csv').iloc[0]
    radius=1.5
    inner=radius-.05
    modulus=210e3
    inertia=math.pi*(radius**4-inner**4)/4
    rigidity=modulus*inertia
    np.testing.assert_allclose(c.EI_MNm2,rigidity,rtol=1.e-12,atol=0)
    rows=[]
    for gauge,h,e in [(16,tol.h_MNm,tol.e),(17,None,None)]:
        if gauge==17:
            settings=read(out.parent/'roles/calibration.csv')
            x=settings[(settings.gauge==gauge)&(settings.target=='other')].iloc[0]
            h,e=x.h_MNm,x.e
        for y in (0.,10*h):
            a=e*(y+h)
            eps=a*radius/rigidity
            stress=a*radius/inertia
            assert math.isclose(eps,stress/modulus,rel_tol=1.e-13)
            rows.append(dict(measured_pile=gauge,scale_MNm=h,reference_MNm=y,relative_ppm=e*1.e6,
                             halfwidth_Nm=a*1.e6,outer_radius_m=radius,inertia_m4=inertia,
                             EI_MNm2=rigidity,microstrain=eps*1.e6))
    save(pd.DataFrame(rows),out/'instrument.csv')


def main(d):
    out=d/'aggregates'
    out.mkdir(exist_ok=True,parents=True)
    motion(d,out)
    layouts(d,out)
    instrument(out)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
