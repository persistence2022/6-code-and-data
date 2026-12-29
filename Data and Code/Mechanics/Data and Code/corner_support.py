from study import *
from fractions import Fraction
from itertools import product
import rectangle as rect, fixed_readings as fr
parent=home/'results/paired_sensors'
def signmask(A,B,y):
    return np.stack((A<=y[:,None],B>=y[:,None]),axis=1)
def ranks(A,B,x,y):
    metric=[]
    for a,b,z,t in zip(A,B,x,y,strict=True):
        n=len(a)
        ratios=[float(w).as_integer_ratio()for w in [t,*a,*b,*z]]
        top=max(d for num,d in ratios)
        Y,*rr=[num*(top//d)for num,d in ratios]
        X=rr[2*n:]
        metric.extend(Fraction(q-Y,r) if q>Y else 0 for q,r in zip(rr[:n],X,strict=True))
        metric.extend(Fraction(Y-q,r) if Y>q else 0 for q,r in zip(rr[n:2*n],X,strict=True))
    ordered=sorted(set(metric)|{0})
    loc={v:i for i,v in enumerate(ordered)}
    order=np.fromiter((loc[v]for v in metric),int,count=len(metric)).reshape(len(A),2,-1)
    assert np.array_equal(order==0,signmask(A,B,y))
    return order,ordered
def diagnostic(order,keep):
    indices=np.flatnonzero(keep)
    signed=[]
    for which in product((0,1),repeat=len(order)):
        loss=order[np.arange(len(which)),which].max(axis=0)
        valid=loss[indices]
        pos=int(indices[np.argmin(valid)]) if len(indices) else -1
        signed.append(dict(side=''.join('LH'[r]for r in which),
            candidates=int((valid==0).sum()),all_targets=int((loss==0).sum()),
            shortfall=int(loss[pos]) if pos>=0 else None,first=pos))
    fixed=order.max(axis=(0,1))
    bound=max(x['shortfall']for x in signed) if len(indices) else None
    single=int(fixed[indices].min()) if len(indices) else None

    if bound is not None:
        assert bound<=single
        if bound>0:assert any(x['shortfall']>bound-1 for x in signed)
    return signed,bound,single
def construction(x,y,h):
    d=np.max(np.abs(np.log((x+h[:,None])/(y+h)[:,None])))
    e=.5*(1.+np.tanh(d))
    assert 0.<e<1.
    return float(e)
def witness_grid(A,B,y,h,e):
    domain=np.array([y-e*(y+h),y+e*(y+h)])
    lower=A-e*(A+h[:,None]);upper=B+e*(B+h[:,None])
    vectors=[]
    for k,(l,r)in enumerate(domain.T):
        knots=np.unique(np.clip(np.r_[l,r,lower[k],upper[k]],l,r))
        c=np.r_[knots,.5*(knots[1:]+knots[:-1])]
        vectors.append(((lower[k]<=c[:,None])&(upper[k]>=c[:,None])))
    return all(np.logical_and.reduce(flags).any()for flags in product(*vectors))
def tests():
    x=np.array([[.75,.75,1.25,1.25],[.75,1.25,.75,1.25]])
    y=np.ones(2);h=np.zeros(2);ok=np.ones(4,bool)
    r,by=ranks(x,x,x,y)
    for n in (3,4):
        s,b,f=diagnostic(r[:,:,:n],ok[:n])
        assert by[b]==(Fraction(1,3)if n==3 else 0)
        assert by[f]==(Fraction(1,3)if n==3 else Fraction(1,5))
        val=rect.bivariate(x[:,:n],x[:,:n],y,h)
        assert (np.isposinf(val)if n==3 else val==.25)
        assert witness_grid(x[:,:n],x[:,:n],y,h,.25)==(n==4)
        assert all(a['all_targets']==a['candidates']for a in s)

    a=np.array([[1.],[.50]]);b=np.array([[1.5],[1.]])
    r,by=ranks(a,b,.5*(a+b),y)
    assert diagnostic(r,np.ones(1,bool))[1:]==(0,0)
    assert diagnostic(r,np.zeros(1,bool))[1:]==(None,None)
    gen=np.random.default_rng(20261223);tests=0
    for m in [1,2,3,4]:
        for j in range(50):
            n=1+j%5
            z=gen.uniform(.45,1.5,(m,n));u=gen.uniform(0,.11,(m,1))
            y=gen.uniform(.8,1.1,m);h=gen.uniform(0,.75,m)
            if j%4==1:z[:,0]=y
            a,b=z*(1-u),z*(1+u)
            keep=gen.uniform(size=n)>.12
            rank,by=ranks(a,b,z,y)
            w,g,s=diagnostic(rank,keep)
            e=construction(z,y,h)
            assert (g==0)==witness_grid(a[:,keep],b[:,keep],y,h,e)
            if g is not None:
                assert (s==0)==witness_grid(a[:,keep],b[:,keep],y,h,0.)
                d=float(by[g])
                if 0<d and d+u.max()<1.-1e-7:
                    al=a[:,keep];bl=b[:,keep];xx=z[:,keep]
                    assert witness_grid(al-(d+1e-8)*xx,bl+(d+1e-8)*xx,y,h,e)
                    assert not witness_grid(al-(d-1e-8)*xx,bl+(d-1e-8)*xx,y,h,e)
            if m<=2:
                lo=rect.floor_threshold(a[:,keep],b[:,keep],y,h)
                assert np.isfinite(lo)==(g==0)
            tests+=1
    print('Four-sign construction, closed ties and empty sets checked.',tests,'additional settings in one to four dimensions')
def classify(group,signed,bound,fixed):
    if bound is None:return 'No target'
    if bound>0:
        if any(z for z in group):return 'Single'
        return 'Joint'
    assert all(d['candidates']>0 for d in signed)
    return 'Switch' if fixed else 'Fixed'
def allowance(by,order):
    return float(by[order])*100 if order is not None else np.inf
def analyze(d,g,H,source):
    cases=[];signs=[];n=0
    libindex=g.groupby(fr.keys,sort=False)
    for q,(key,z,A,B,t,v,y,ok)in enumerate(fr.units(d,g)):
        mesh,event,actual=key
        x=libindex.get_group(key).sort_values('interface_m')[fr.cols].to_numpy(float).T
        margin=z.signal_margin.to_numpy(float)
        assert x.shape==A.shape==B.shape and np.array_equal((1-margin[:,None])*x,A)
        assert np.array_equal((1+margin[:,None])*x,B)
        h=np.full(len(A),H)
        order,by=ranks(A,B,x,y)
        sides=signmask(A,B,y)
        fails=~sides[:,:,ok].any(axis=2).all(axis=1)
        lift=construction(x,y,h)

        for k in fr.channels:
            tag=fr.tags[k];ch=list(k)
            prior=source.loc[(*key,tag)]
            stamp0=dict(mesh_m=mesh,event=event,group=z.group.iat[0],station=z.station.iat[0],b_m=actual,layout=tag)
            signed,bound,fixed=diagnostic(order[ch],ok)
            finite=bool(bound==0)
            state=classify(fails[ch],signed,bound,fixed)
            assert finite==np.isfinite(prior.lower_pct)
            assert (fixed==0)==(prior.lower_pct==0.)==bool(prior.fixed)
            assert int(ok.sum())==int(prior.target_candidates)

            for shift,e in [(h,lift),(h*0.,construction(x,y,h*0.))]:
                confirmed=rect.direct(A[ch][:,ok],B[ch][:,ok],y[ch],shift[ch],e)
                assert finite==confirmed
                n+=1
            additions=allowance(by,bound);locked=allowance(by,fixed)
            assert additions<=locked
            for a in signed:
                trial=a['first'];rank=a['shortfall']
                num=by[rank] if rank is not None else None
                signs.append(dict(**stamp0,side=a['side'],candidates=a['candidates'],
                    all_targets=a['all_targets'],best_interface_m=5.+trial/256. if trial>=0 else None,
                    deficit_pct=allowance(by,rank),numerator=str(num.numerator)if num is not None else '',
                    denominator=str(num.denominator)if num is not None else ''))

            allow=(margin[ch].max()+additions*.01<1.)
            if allow and bound:
                m=additions*.01
                gap=min(m*.25,(1-margin[ch].max()-m)*.25,1.e-8)
                if gap<=1.e-13:raise ArithmeticError('Inspect a threshold within rounding uncertainty')
                for dv in (-gap,gap):
                    da=x[ch]*(m+dv)
                    new=rect.direct((A[ch]-da)[:,ok],(B[ch]+da)[:,ok],y[ch],h[ch],lift)
                    assert new==(dv>0)
                    n+=1
            assert finite or state in ('Joint','Single','No target')
            missing=sum(a['candidates']==0 for a in signed)
            unconditional=sum(a['all_targets']==0 for a in signed)
            assert missing>=unconditional and bool(missing)==(not finite)
            cases.append(dict(**stamp0,channels=len(k),candidates=ok.sum(),state=state,
                losing_axes=int(fails[ch].sum()),unavailable_signs=missing,without_target_misses=unconditional,
                finite=int(finite),both_single_finite=int(not any(fails[ch])),fixed=int(fixed==0),
                no_target=int(not ok.any()),missing_marginal=int(ok.any()and any(fails[ch])),
                missing_joint=int(state=='Joint'),any_target_possible=int(unconditional==0),
                lower_pct=prior.lower_pct,upper_pct=prior.upper_pct,configured_coverage=prior.fitted1_covers,
                configured_precision=prior.fitted1_precise,configured_joint=prior.fitted1_joint,
                repair_pct=additions,constant_profile_pct=locked,repair_in_domain=int(allow),
                finite_more_than_zero=int(finite and fixed!=0),different_repairs=int(bound!=fixed),
                construct_pct=100.*lift))
        if q%80==0:print('Cases',q+1,stamp(),flush=True)
    return pd.DataFrame(cases),pd.DataFrame(signs),n
def event_summary(cases):
    rows=[];out=[]
    idx=['mesh_m','event','station','group','layout']
    for lab,a in cases.groupby(idx):
        assert sorted(a.b_m)==[5,6,7,8]
        x=dict(zip(idx,lab))
        lower=a.lower_pct.max();upper=a.upper_pct.min()
        state=('No target' if a.no_target.any() else 'Single' if a.missing_marginal.any()else 'Joint' if a.missing_joint.any() else 'Switch' if lower>0 else 'Fixed')
        assert np.isfinite(lower)==bool(a.finite.min())
        assert np.isfinite(lower)==(state in ('Switch','Fixed'))
        flags={k:int(a[k].min())for k in ['finite','fixed','any_target_possible','configured_coverage','configured_precision','configured_joint','both_single_finite','repair_in_domain']}
        rows.append(dict(**x,state=state,lower_pct=lower,upper_pct=upper,
            any_setting=int(lower<min(100.,upper)),no_target=a.no_target.max(),
            has_single_gap=a.missing_marginal.max(),has_joint_gap=a.missing_joint.max(),**flags,
            repair_pct=a.repair_pct.max(),constant_profile_pct=a.constant_profile_pct.max()))
    events=pd.DataFrame(rows)
    for unit,ref in [('case',cases),('event',events)]:
        for (mesh,layout),base in ref.groupby(['mesh_m','layout']):
            for group in ['development','evaluation','dates','new','nondev']:
                v=base[base.group!='development'] if group=='nondev' else base[base.group==group]
                if not len(v):continue
                pos=v[v.repair_pct.gt(0)&v.repair_pct.lt(np.inf)]
                single=((v.finite==0)&(v.any_target_possible==1))
                parts={n:int((v.state==n).sum())for n in ['No target','Single','Joint','Switch','Fixed']}
                assert sum(parts.values())==len(v)
                out.append(dict(unit=unit,mesh_m=mesh,layout=layout,group=group,n=len(v),
                    **{n.replace(' ','_'):j for n,j in parts.items()},
                    impossible=int((v.finite==0).sum()),missing_without_target=int((v.any_target_possible==0).sum()),
                    possible_if_ignore_target=int(single.sum()),configured_misses=int((v.configured_coverage==0).sum()),
                    joint_pass=int(v.configured_joint.sum()),positive_in_domain=int(pos.repair_in_domain.sum()),
                    median_positive_pct=pos.repair_pct.median()if len(pos)else None,
                    max_positive_pct=pos.repair_pct.max()if len(pos)else None))
    return events,pd.DataFrame(out)
def run(pilot):
    cfg=configure()
    out=parent/('signs_pilot' if pilot else 'signs')
    fields=[home/'results'/sub/'all'/file for sub in ['joint','interior_test']for file in ['library.csv','decisions.csv']]
    fields.extend(parent/'all'/k for k in ['settings.csv','cases.csv','events.csv'])
    fields.extend(home/k for k in ['rectangle.py','fixed_readings.py','corner_support.py'])
    meta=dict(core=cfg['key'],files={p.relative_to(home).as_posix():filehash(p)for p in fields})
    key=pipeline.checksum(meta)
    if not pilot:
        a=load_json(parent/'signs_pilot/status.json')
        assert a['complete'] and a['key']==key
    dump_json(out/'status.json',dict(complete=False,key=key,inputs=meta))
    _,_,d,g=fr.data()
    if pilot:d=d[d.event.isin(CFG['pilot'])]
    H=.1*table(parent/'all/settings.csv').set_index('rule').loc['fitted1','scale_MNm']
    src=table(parent/'all/cases.csv').set_index(['mesh_m','event','b_m','layout'])
    cases,signs,n=analyze(d,g,H,src)
    events,summary=event_summary(cases)
    assert len(cases)==(320 if pilot else 4720)
    assert len(signs)==len(cases)*32//10 and len(events)*4==len(cases)
    ref=table(parent/'all/events.csv').set_index(['mesh_m','event','layout'])
    for r in events.itertuples():
        ref0=ref.loc[(r.mesh_m,r.event,r.layout)]
        assert r.any_setting==ref0.any_setting and r.configured_joint==ref0.fitted1_joint
        assert r.lower_pct==ref0.lo_pct and r.upper_pct==ref0.hi_pct
    for name,rows in [('cases',cases),('signs',signs),('events',events),('summary',summary)]:output(out/(name+'.csv'),rows)
    if not pilot:
        print(summary[(summary.mesh_m==.5)&(summary.group=='nondev')].to_string(index=False))
    print('Direct union checks',n,'cases',len(cases),'corner records',len(signs))
    dump_json(out/'status.json',dict(complete=True,key=key,inputs=meta,direct_checks=n,finished=stamp()))
if __name__=='__main__':
    if '--test'in sys.argv:tests()
    else:run('--pilot'in sys.argv)

