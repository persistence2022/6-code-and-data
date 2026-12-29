from study import *
import rectangle as rr
from itertools import combinations
path=home/'results'
depths=(2.5,6.,19.5,20.)
cols=['d2p5','d6','d19p5','d20']
channels=[(i,)for i in range(4)]+list(combinations(range(4),2))
keys=['mesh_m','event','b_m']
design_cols=['mesh_m','event','b_m','group','depth_m','reference','target_margin','signal_margin','target','signal']
tags={k:'+'.join('%g'%depths[i]for i in k)for k in channels}
def data():
    blocks=[path/q/'all'for q in ('joint','interior_test')]
    for q in blocks:assert load_json(q/'status.json')['complete']
    dec=pd.concat([table(q/'decisions.csv')for q in blocks],ignore_index=True)
    lib=pd.concat([table(q/'library.csv')for q in blocks],ignore_index=True)
    assert len(dec)==1888 and len(lib)==472*769
    assert not dec.duplicated(keys+['depth_m']).any()and not lib.duplicated(keys+['interface_m']).any()
    assert dec.event.nunique()==59 and dec.groupby('event').group.nunique().max()==1
    cal=dec[(dec.group=='development')&(dec.mesh_m==.5)&dec.b_m.isin([5,8])][design_cols].copy()
    assert cal.event.nunique()==9 and len(cal)==72 and len(cal.groupby(keys))==18

    cal_lib=lib[(lib.mesh_m==.5)&lib.event.isin(cal.event)&lib.b_m.isin([5,8])].copy()
    return cal,cal_lib,dec,lib
def units(d,g):
    index=g.groupby(keys,sort=False)
    for key,q in d.groupby(keys,sort=True):
        tab=index.get_group(key).sort_values('interface_m')
        np.testing.assert_array_equal(tab.interface_m.to_numpy(),5.+np.arange(769)/256)
        z=q.sort_values('depth_m');r=z.iloc[0]
        assert tuple(z.depth_m)==depths and len(tab)==769
        v=float(r.target_margin);assert v<.01 and z.target_margin.nunique()==1 and z.target.nunique()==1
        assert z.reference.nunique()==1 and r.reference==tab.d6.to_numpy()[::64].max()
        t=tab.target.to_numpy(float);x=tab[cols].to_numpy(float).T
        a,b=rr.edges(x,z.signal_margin.to_numpy(float)[:,None])
        signal=z.signal.to_numpy(float)
        assert (x>0).all()and (t>0).all()and (signal>0).all()
        ok=(t*(1.-v)<=r.target)&(t*(1.+v)>=r.target)
        yield key,z,a,b,t,v,signal,ok
def design(cal,cal_lib):
    assert set(cal.group)=={'development'}and set(cal.b_m)=={5,8}and set(cal.mesh_m)=={.5}
    assert set(cal.event)==set(cal_lib.event) and len(cal_lib)==18*769
    R=float(cal.groupby(keys).reference.first().median())
    h=np.repeat(.1*R,4)
    rows=[]
    for key,z,A,B,t,v,y,ok in units(cal,cal_lib):
        mesh,event,actual=key
        idx=int(256*(actual-5))
        assert ok[idx]and ((A[:,idx]<=y)&(B[:,idx]>=y)).all()
        m=rr.limits(A,B,t,v,h)
        for k,(value,i,j)in m.items():
            rows.append(dict(event=event,b_m=actual,channels=len(k),layout=tags[k],a_m=depths[k[0]],
                b2_m=depths[k[1]]if len(k)>1 else 0.,precision_high_pct=value*100,
                first_m=5+i/256 if i>=0 else None,second_m=5+j/256 if j>=0 else None))
    a=pd.DataFrame(rows)
    scores=[];selected={}
    for nc in [1,2]:
        group=a[a.channels==nc].groupby('layout')
        best=None;high=-np.inf
        for k in channels:
            if len(k)!=nc:continue
            q=group.get_group(tags[k]);assert len(q)==18

            r=q.loc[q.precision_high_pct.idxmin()]
            bound=r.precision_high_pct
            if best is None or bound>high:high=bound;best=k
            scores.append(dict(channels=nc,layout=tags[k],min_high_pct=bound,event=r.event,b_m=r.b_m,
                 first_m=r.first_m,second_m=r.second_m,scale_MNm=R,per_unit_MNm=.1*R))
        if high>0:selected[nc]=(tags[best],.5*min(high/100,1.))
    for r in scores:
        sel,e=selected.get(r['channels'],('',0.))
        r.update(chosen=int(sel==r['layout']),setting_pct=100*e if sel==r['layout']else None,
                 floor_kNm=1000*e*h[0]if sel==r['layout']else None)
    return R,a,pd.DataFrame(scores),selected
def evaluate(dec,lib,R,settings):
    h=np.repeat(.1*R,4);rows=[];nc=0;nu=0
    for m,(key,z,A,B,t,v,y,ok)in enumerate(units(dec,lib)):
        mesh,event,actual=key
        if m%40==0:print('Observation cases',m,'of',len(dec)//4,stamp(),flush=True)
        base=dict(mesh_m=mesh,event=event,station=z.station.iat[0],group=z.group.iat[0],b_m=actual)
        idx=int(256*(actual-5))
        assert 0<=idx<769
        high=rr.limits(A,B,t,v,h)
        for e in set(settings.values()):
            truth=rr.precision_direct(A,B,t,v,h,e)
            for k,(upper,_,_) in high.items():
                assert truth[k]==(e<upper),(event,key,k,upper,e)
                nu+=1
        last={}
        for k in channels:
            ch=list(k)
            a=A[ch][:,ok];b=B[ch][:,ok];w=y[ch];floor=h[ch]
            lower=rr.floor_threshold(a,b,w,floor)
            upper,i,j=high[k]
            if len(ch)==2:
                assert lower>=max(last[(r,)][0]for r in ch) and upper>=max(last[(r,)][1]for r in ch)
                lo0=max(last[(r,)][0]for r in ch);hi0=max(last[(r,)][1]for r in ch)
            else:lo0=lower;hi0=upper
            together=bool(((a<=w[:,None])&(b>=w[:,None])).all(axis=0).any())
            generator=bool(ok[idx]and ((A[ch,idx]<=w)&(B[ch,idx]>=w)).all())
            assert int(generator)<=int(together)<=int(lower==0)
            if len(ch)==1:
                assert int(z.fixed_candidate.iat[ch[0]])==int(together)
                assert int(z.covers_profile.iat[ch[0]])==int(generator)
            if m%17==0 and len(ch)==2:
                assert lower==rr.floor_threshold(a[::-1],b[::-1],w[::-1],floor[::-1])
            tests=set(settings.values())
            if not np.isfinite(lower):tests.add(.99)
            else:
                eps=min(1e-7,(1-lower)*.25)
                tests.update([max(0.,lower-eps),lower+eps])
            for e in sorted(tests):
                actual_match=rr.direct(a,b,w,floor,e)
                assert actual_match==(e>=lower),(key,k,e,lower)
                nc+=1
            last[k]=(lower,upper)
            rec=dict(**base,channels=len(k),layout=tags[k],lower_pct=100*lower,upper_pct=100*upper,
                 feasible=int(lower<min(1.,upper)),single_low_pct=100*lo0,single_high_pct=100*hi0,
                 strict_precision_gain=int(upper>hi0+1e-12),strict_coverage_cost=int(lower>lo0+1e-12),
                 fixed=int(together),generating=int(generator),target_candidates=ok.sum(),
                 first_m=5+i/256 if i>=0 else None,second_m=5+j/256 if j>=0 else None)
            for name,e in settings.items():
                rec[name+'_covers']=int(lower<=e)
                rec[name+'_precise']=int(e<upper)
                rec[name+'_joint']=int(lower<=e<upper)
            rows.append(rec)
    return pd.DataFrame(rows),nc,nu
def collapse(d,settings):
    groups=['event','mesh_m','station','group','channels','layout']
    rows=[]
    for key,q in d.groupby(groups):
        assert sorted(q.b_m)==[5,6,7,8]
        record=dict(zip(groups,key))
        l=q.lower_pct.max();u=q.upper_pct.min()
        record.update(lo_pct=l,hi_pct=u,any_setting=int(l<min(100.,u)),fixed=q.fixed.min(),
            generating=q.generating.min(),precision_gain=q.strict_precision_gain.max(),coverage_cost=q.strict_coverage_cost.max(),
            worst_bound_b_m=q.loc[q.upper_pct.idxmin(),'b_m'],coverage_bound_b_m=q.loc[q.lower_pct.idxmax(),'b_m'])
        for name,e in settings.items():
            for suffix in ['covers','precise','joint']:
                c=name+'_'+suffix;record[c]=q[c].min()
            assert record[name+'_joint']==int(l<=e*100<u)
        rows.append(record)
    return pd.DataFrame(rows)
def pool(p,settings):
    rows=[]
    for (mesh,nc,scheme),q in p.groupby(['mesh_m','channels','layout']):
        for name,z in [('nondev',q[q.group!='development']),*q.groupby('group')]:
            if len(z)==0:continue
            for key,e in settings.items():
                rows.append(dict(mesh_m=mesh,channels=nc,layout=scheme,group=name,rule=key,e_pct=e*100,events=len(z),
                    covers=z[key+'_covers'].sum(),precise=z[key+'_precise'].sum(),both=z[key+'_joint'].sum(),
                    feasible=z.any_setting.sum(),generating=z.generating.sum(),fixed=z.fixed.sum(),
                    absent=int(np.isinf(z.lo_pct.to_numpy()).sum()),max_low_pct=z.lo_pct.max(),min_high_pct=z.hi_pct.min(),
                    common=int(z.lo_pct.max()<min(100.,z.hi_pct.min()))))
    return pd.DataFrame(rows)
def run(pilot):
    cfg=configure()
    via=['joint/all/decisions.csv','interior_test/all/decisions.csv','joint/all/library.csv','interior_test/all/library.csv']
    src=[path/s for s in via]+[Path(__file__),home/'rectangle.py']
    meta=dict(study=cfg['key'],threshold=.01,reference_ratio=.1,fixed=[.01,.001],channels=depths,
              hashes={p.relative_to(home).as_posix():filehash(p)for p in src})
    root=path/'paired_sensors';dest=root/('pilot'if pilot else 'all')
    if not pilot:
        info=load_json(root/'pilot/status.json')
        assert info['complete']and info['key']==pipeline.checksum(meta)
    dump_json(dest/'status.json',dict(complete=False,inputs=meta))
    cal,train,dec,lib=data()
    R,source,scores,sel=design(cal,train)
    output(dest/'selection.csv',scores)
    output(dest/'training.csv',source)
    if not pilot:
        assert filehash(dest/'training.csv')==filehash(root/'pilot/training.csv')
        assert filehash(dest/'selection.csv')==filehash(root/'pilot/selection.csv')
    settings={'nominal':.01,'tight':.001}
    settings.update({'fitted'+str(i):t[1] for i,t in sel.items()})
    output(dest/'settings.csv',[dict(rule=k,e_pct=100*e,floor_kNm=.1*R*e*1000,scale_MNm=R)for k,e in settings.items()])
    if pilot:
        dec=dec[dec.event.isin(CFG['pilot'])].copy()
        lib=lib[lib.event.isin(CFG['pilot'])].copy()
        assert set(dec.group)=={'development'}
    d,nc,nu=evaluate(dec,lib,R,settings)
    assert len(d)==(320 if pilot else 4720)
    s=output(dest/'cases.csv',d)
    e=output(dest/'events.csv',collapse(s,settings))
    p=output(dest/'summary.csv',pool(e,settings))
    print('Fixed scale (MN m)',R,'selection',sel,'rectangle and precision checks',nc,nu)
    assert e.event.nunique()==(4 if pilot else 59)
    dump_json(dest/'status.json',dict(complete=True,key=pipeline.checksum(meta),inputs=meta,geometry_checks=nc,
         precision_checks=nu,finished=stamp()))
if __name__=='__main__':run('--pilot'in sys.argv)
