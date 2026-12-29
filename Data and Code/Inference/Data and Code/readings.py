import numpy as np, itertools
import rectangle as rr
def indexer(A,B,y,h,e):
    w,L,R=rr.coords(A,B,y,h,e)
    assert (w>0.).all()
    use=((R>=0)&(L<=w[:,None])).all(0)
    L=np.maximum(L[:,use],0.);R=np.minimum(R[:,use],w[:,None])
    assert ((L==0)|(R==w[:,None])).all()

    axes=[];lb=[];ub=[];orientation=[]
    for s,l,r in zip(w,L,R):
        p=np.unique(np.r_[0.,s,l,r]);u=np.empty(2*len(p)-1)
        u[::2]=p;u[1::2]=(p[:-1]+p[1:])*.5
        axes.append(u)
        lb.append(p.searchsorted(l)*2);ub.append(p.searchsorted(r)*2)
        orientation.append(l!=0)
    return axes,np.array(lb),np.array(ub),np.array(orientation),np.flatnonzero(use)
def extrema(axes,lb,ub,side,t,v):
    dims=tuple(map(len,axes))
    lo=np.full(dims,np.inf);hi=np.zeros(dims)

    for corner in itertools.product([False,True],repeat=len(axes)):
        take=(side==np.array(corner)[:,None]).all(axis=0)
        if not take.any():continue
        idx=tuple((lb[k]if upper else ub[k])[take]for k,upper in enumerate(corner))
        bot=np.full(dims,np.inf);top=np.zeros(dims)
        np.minimum.at(bot,idx,t[take]*(1.-v));np.maximum.at(top,idx,t[take]*(1.+v))
        for k,upper in enumerate(corner):
            if upper:
                bot=np.minimum.accumulate(bot,axis=k);top=np.maximum.accumulate(top,axis=k)
            else:
                bot=np.flip(np.minimum.accumulate(np.flip(bot,k),axis=k),k)
                top=np.flip(np.maximum.accumulate(np.flip(top,k),axis=k),k)
        lo=np.minimum(lo,bot);hi=np.maximum(hi,top)
    return lo,hi
def issue(lo,hi,tau=.01):
    valid=np.isfinite(lo)
    radius=np.full(lo.shape,np.nan);estimate=np.full(lo.shape,np.nan)
    l=lo[valid];u=hi[valid]
    assert np.all(u>=l) and (l>0.).all()
    radius[valid]=(u-l)/(u+l)
    send=radius<=tau
    estimate[send]=2.*lo[send]*hi[send]/(lo[send]+hi[send])
    return valid,radius,send,estimate
def check_cell(idx,lo,hi,lb,ub,t,v):
    ok=((lb<=np.asarray(idx)[:,None])&(ub>=np.asarray(idx)[:,None])).all(axis=0)
    if ok.any():
        assert lo[idx]==t[ok].min()*(1.-v)and hi[idx]==t[ok].max()*(1.+v)
    else:assert np.isinf(lo[idx])and hi[idx]==0.
def evaluate(A,B,t,v,y,h,e,z,deep=False):
    axes,lb,ub,side,use=indexer(A,B,y,h,e)
    lo,hi=extrema(axes,lb,ub,side,t[use],v)
    valid,radius,send,estimate=issue(lo,hi)

    err=np.abs(estimate/z-1.)
    bracket=(lo<=z)&(z<=hi)
    assert not ((err>radius+2e-14)&bracket&send).any()
    eligible=(t[use]*(1.-v)<=z)&(t[use]*(1.+v)>=z)
    admissible=extrema(axes,lb[:,eligible],ub[:,eligible],side[:,eligible],t[use][eligible],v)[1]>0.
    assert not (admissible&~bracket).any()
    unsafe=(err>.01)&send
    assert not (unsafe&bracket).any()
    good=send&~unsafe
    outcome=dict(cells=lo.size,active=len(use),all_explained=int(admissible.all()),
             any_empty=int(not valid.all()),all_empty=int(not valid.any()),
             any_miss=int((valid&~bracket).any()),any_gap=int((bracket&~admissible).any()),
             some=int(send.any()),every=int(send.all()),none=int(not send.any()),
             too_wide=int((valid&~send).any()),uncovered_issue=int((send&~bracket).any()),
             any_error=int(unsafe.any()),every_good=int(good.all()),selective_good=int(send.any()and not unsafe.any()),
             interior_error=int(unsafe[(slice(1,None,2),)*len(axes)].any()),
             max_radius_pct=100*np.nanmax(radius) if valid.any()else None)
    picks=set()
    if send.any():
        idx=np.unravel_index(np.nanargmax(err),lo.shape)
        picks.add(idx)

        offset=np.array([x[j]for x,j in zip(axes,idx)])
        inputs=y+offset-e*(y+h)
        _,L,R=rr.coords(A,B,y,h,e)
        present=((L<=offset[:,None]+2e-14*y[:,None])&(R>=offset[:,None]-2e-14*y[:,None])).all(0)
        assert present.any()
        assert abs(t[present].min()*(1.-v)/lo[idx]-1.)<1e-10
        assert abs(t[present].max()*(1.+v)/hi[idx]-1.)<1e-10
        outcome.update(max_error_pct=100*err[idx],worst_estimate=estimate[idx],predicted_pct=100*radius[idx],
            lo=lo[idx],hi=hi[idx],index_1=idx[0],index_2=idx[-1]if len(idx)>1 else None,
            offset_1=offset[0],offset_2=offset[1]if len(idx)>1 else None,
            reading_1=inputs[0],reading_2=inputs[1]if len(idx)>1 else None)
    else:outcome.update({k:None for k in 'max_error_pct worst_estimate predicted_pct lo hi index_1 index_2 offset_1 offset_2 reading_1 reading_2'.split()})
    if deep:picks.update(np.ndindex(lo.shape))
    else:
        picks.update(itertools.product(*[(0,len(x)//2,len(x)-1)for x in axes]))
        for f in [unsafe,~valid,send,bracket&~admissible,valid&~bracket]:
            if f.any():picks.add(np.unravel_index(np.argmax(f),f.shape))
    for ix in picks:
        check_cell(ix,lo,hi,lb,ub,t[use],v)
        inc=((lb<=np.asarray(ix)[:,None])&(ub>=np.asarray(ix)[:,None])).all(axis=0)
        assert (inc&eligible).any()==admissible[ix]
    outcome['verified_cells']=len(picks)
    return outcome
def test():
    rng=np.random.default_rng(20261222);total=0;c=0
    for n,d in itertools.product([1,3,9,16],(1,2)):
        for rep in range(40):
            x=rng.uniform(.7,1.3,(d,n));y=rng.uniform(.8,1.2,d);v=.004
            if rep%4==0:x[:,0]=y
            A,B=rr.edges(x,rng.uniform(0,.02,(d,1)))
            t=rng.uniform(.9,1.1,n);z=rng.uniform(.9,1.1)
            h=rng.uniform(0,.2,d);e=rng.uniform(.001,.19)
            m=evaluate(A,B,t,v,y,h,e,z,True)
            inside=(t*(1.-v)<=z)&(t*(1.+v)>=z)
            assert bool(m['all_explained'])==rr.direct(A[:,inside],B[:,inside],y,h,e,True)
            assert not m['all_explained']or not m['any_error']
            c+=1;total+=m['verified_cells']
    x=np.array([[.75,.75,1.25,1.25],[.75,1.25,.75,1.25]])
    m=evaluate(x,x,np.array([1.,1.01,1.05,1.02]),0.,np.ones(2),np.zeros(2),.25,1.,True)
    assert m['any_error'] and m['too_wide'] and not m['any_empty']
    print('Direct corner comparisons',c,'cells',total,'ties checked')
