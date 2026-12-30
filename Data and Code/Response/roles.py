from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from margin import read

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent / 'Inference' / 'Data and Code'))
import mechanics as me
import layouts as lay
import rectangle as rr

indices = np.array([5,12,39,40])
metrics = ['precision','coverage','joint']
keys = ['mesh_m','gauge','target','allowances','layout','selected']


def cases(events, op):
    for m in events.itertuples():
        with np.load(me.data/'peaks'/(m.event+'.npz'),allow_pickle=False) as archive:
            for ds,label in [(.5,'P50'),(.25,'P25')]:
                for b in [5,6,7,8]:
                    if m.group=='development' and (ds!=.5 or b not in (5,8)):
                        continue
                    key=label+'_'+str(b)
                    d=archive[key+'_moment'][:,::int(.5/ds)]
                    assert d.shape==(3,131) and d.argmax()//131==0
                    P=[]
                    X=[]
                    for pile in (16,17,18):
                        H=archive[key+'_head_'+str(pile)]
                        u=op[:,indices].reshape(-1,2)
                        X.append(np.hypot(u@H[:2],u@H[2:]).max(axis=1).reshape(769,4).T)
                        full,_=me.envelope(H,op)
                        np.testing.assert_allclose(X[-1].T,full[:,indices],rtol=1.e-10,atol=1.e-13)
                        P.append(full.max(axis=1))
                    P=np.array(P)
                    for j,targets,tag in [(0,[1,2],'other'),(1,[0,2],'other'),(2,[0,1],'other'),
                                          (0,[2],'pile18'),(1,[2],'pile18')]:
                        z=dict(event=m.event,b_m=b,mesh_m=ds,gauge=j+16,station=m.station,group=m.group,target=tag)
                        yield z,X[j],P[targets].max(axis=0),d[j,indices],d[targets].max()


def training(train,scale,device):
    scores=[]
    errors=[]
    fit={}
    for tag,g in [('other',16),('other',17),('other',18),('pile18',16),('pile18',17)]:
        c=[row for row in train if row[0]['gauge']==g and row[0]['target']==tag]
        assert len(c)==18 and len(set(r[0]['event'] for r in c))==9
        u=np.max([abs(y/x[:,256*(z['b_m']-5)]-1) for z,x,t,y,truth in c],axis=0)
        v=np.max([abs(truth/t[256*(z['b_m']-5)]-1) for z,x,t,y,truth in c])
        u+=32*np.finfo(float).eps
        v+=32*np.finfo(float).eps
        assert v<.01 and u.max()<1
        h=np.median([x[1,::64].max() for z,x,t,y,truth in c])*.1 if tag=='other' else scale
        ceilings={k:np.inf for k in lay.channels}
        fixed={k:np.inf for k in lay.channels}
        for z,x,t,y,truth in c:
            lower,upper=rr.edges(x,u[:,None])
            ok=(t*(1-v)<=truth)&(truth<=t*(1+v))
            assert np.any(ok & ((lower<=y[:,None])&(upper>=y[:,None])).all(axis=0))
            for k,(p,ia,ib) in rr.limits(lower,upper,t,v,np.full(4,h)).items():
                ceilings[k]=min(ceilings[k],p)
            for k,(p,ia,ib) in rr.limits(lower,upper,t,v,np.full(4,scale)).items():
                fixed[k]=min(fixed[k],p)
        selected={q:max([k for k in ceilings if len(k)==q],key=ceilings.get) for q in (1,2)}
        same_scale={q:max([k for k in fixed if len(k)==q],key=fixed.get) for q in (1,2)}
        if tag=='other':
            assert selected==same_scale
        e=min(ceilings[selected[1]],ceilings[selected[2]])*.5
        for k in ceilings:
            scores.append(dict(gauge=g,target=tag,layout=lay.tags[k],bound_ppm=ceilings[k]*1e6,
                               fixed_scale_ppm=fixed[k]*1e6,positive=ceilings[k]>0,chosen=(tag=='other' and k in selected.values() and ceilings[k]>0),
                               scale_MNm=h,common_e_ppm=1.e6*e if e>0 else None))
        errors.append(dict(gauge=g,target=tag,signal_2p5=u[0],signal_6=u[1],signal_19p5=u[2],
                           signal_20=u[3],target_margin=v,h_MNm=h,e=e,floor_Nm=1.e6*h*e if e>0 else None))
        fit[tag,g]=(u,v,h,e,selected)
    u,v,h,e,sel=fit['other',16]
    f=read('Inference','allowances').sort_values('depth_m')
    assert np.max(abs(u-f.signal_margin.to_numpy()))<1e-10
    assert abs(v-f.target_margin.iloc[0])<1e-10 and abs(scale-h)<1e-9 and abs(e-device)<1e-10
    return fit,pd.DataFrame(scores),pd.DataFrame(errors)


def radius(z,x,t,margins,tm,col):
    s=x[col]
    L=s*(1-margins[col])
    U=s*(1+margins[col])
    high=t*(1+tm)
    low=t*(1-tm)
    overlap=(L[:,None]<=U[None,:])&(L[None,:]<=U[:,None])
    rad=np.where(overlap,(high[:,None]-low[None,:])/(high[:,None]+low[None,:]),-1.)
    i,j=np.unravel_index(rad.argmax(),rad.shape)
    return dict(**z,depth_m=lay.depths[col],signal_range_pct=100*(s.max()/s.min()-1),
                target_range_pct=100*(t.max()/t.min()-1),max_radius_zero_pct=rad[i,j]*100,
                first_b=5+i/256,second_b=5+j/256,x1=s[i],x2=s[j],lo_signal_overlap=max(L[i],L[j]),
                hi_signal_overlap=min(U[i],U[j]),t1=t[i],t2=t[j],lo_target=low[j],hi_target=high[i],
                increasing=np.all(np.diff(s)>=0),decreasing=np.all(np.diff(s)<=0))


def evaluate(dest,short):
    dest.mkdir(parents=True,exist_ok=True)
    eq=me.read_table(me.data/'earthquakes.csv').sort_values('event')
    assert len(eq)==eq.event.nunique()==59
    op,err=me.operator(.5)
    assert err<1.e-8
    r=read('Inference','common_tolerance').iloc[0]
    fixed=read('Inference','allowances').sort_values('depth_m')
    dref=fixed.signal_margin.to_numpy()
    tref=fixed.target_margin.iloc[0]
    train=list(cases(eq[eq.group=='development'],op))
    test=eq[eq.group!='development']
    assert set(test.event).isdisjoint(set(z[0]['event'] for z in train))
    fit,scores,errors=training(train,r.h_MNm,r.e)
    out=[]
    zero=[]
    from itertools import chain
    for z,x,t,y,truth in chain(train,cases(test.iloc[:1] if short else test,op)):
        g=z['gauge']
        tag=z['target']
        u,v,h,e,sel=fit[tag,g]
        if tag=='other':
            settings=[('frozen',dref,tref,r.h_MNm,r.e)]
            if g!=16:
                settings.append(('recalibrated',u,v,r.h_MNm,r.e))
                if e>0:
                    settings.append(('redesigned',u,v,h,e))
        else:
            pooled=np.maximum(fit[tag,16][0],fit[tag,17][0])
            settings=[('recalibrated',u,v,r.h_MNm,r.e),('pooled',pooled,v,r.h_MNm,r.e)]
        if z['group']!='development' and g!=18 and z['mesh_m']==.5:
            zero.extend(radius(z,x,t,u,v,col) for col in (0,1))
        for mode,margins,tm,hn,en in settings:
            A,B=rr.edges(x,margins[:,None])
            H=np.full(4,hn)
            I=(t*(1-tm)<=truth)&(truth<=t*(1+tm))
            precise=rr.precision_direct(A,B,t,tm,H,en)
            for k in lay.channels:
                kk=list(k)
                covered=rr.direct(A[kk][:,I],B[kk][:,I],y[kk],H[kk],en)
                chosen=(fit['other',16][-1] if mode=='frozen' else sel)[len(k)]
                out.append(dict(**z,allowances=mode,layout=lay.tags[k],selected=(tag=="other" and k==chosen),
                                precision=int(precise[k]),coverage=int(covered),joint=int(precise[k] and covered)))
    tab=pd.DataFrame(out)
    training_cases=tab[tab.group=='development'].copy()
    assert len(training_cases)==18*110
    tab=tab[tab.group!='development'].copy()
    events=tab.groupby(keys+['event','station','group'],as_index=False)[metrics].min()
    result=events.groupby(keys,as_index=False)[metrics].sum()
    assert len(tab)==(1 if short else 50)*4*2*110
    origin=tab[(tab.gauge==16)&(tab.target=='other')&tab.layout.isin(['6','2.5+6'])]
    check=origin.merge(read('Compatibility','grid'),on=['mesh_m','event','station','b_m','layout'],validate='one_to_one')
    assert len(check)==len(origin)
    for c in metrics:
        assert np.all(check[c+'_x']==check[c+'_y'])
    for k,df in [('training_cases',training_cases),('layouts',scores),('calibration',errors),('cases',tab),('events',events),
                 ('counts',result),('model_only',pd.DataFrame(zero))]:
        df.to_csv(dest/(k+'.csv'),index=False,float_format='%.17g')


if __name__=='__main__':
    with threadpool_limits(1):
        evaluate(Path(sys.argv[1]).resolve(),'--example' in sys.argv[2:])
