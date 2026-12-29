import numpy as np
from itertools import product
def covers(a,b,l,h):

    ok=(a<=h)&(b>=l)
    if not ok.any():return False
    L=a[ok];R=b[ok];s=np.argsort(L)
    L=L[s];R=R[s];ends=np.maximum.accumulate(R)
    return bool(L[0]<=l and ends[-1]>=h and np.all(L[1:]<=ends[:-1]))
def radius(l,h):return (h-l)/(h+l)
def band(x,e,f,u):
    return x*((1-e)*(1-u))-f,x*((1+e)*(1+u))+f
def worst(x,t,e,f,u,v,verify=False):

    a,b=band(x,e,f,u)
    assert 0<=v<1 and np.all(t>0) and np.all(x>0) and 0<=e<1 and f>=0 and 0<=u<1

    from collections import deque
    low,high=deque(),deque();q=0.
    win=(0,0)
    for j in np.argsort(a,kind='stable'):
        while low and b[low[0]]<a[j]:low.popleft()
        while high and b[high[0]]<a[j]:high.popleft()
        while low and t[low[-1]]>=t[j]:low.pop()
        while high and t[high[-1]]<=t[j]:high.pop()
        low.append(j);high.append(j)
        m,n=low[0],high[0];r=radius(t[m],t[n])
        if r>q:q=r;win=(m,n)
    w=(q+v)/(1+q*v)
    if verify:

        inside=(a[:,None]<=b)&(a<=b[:,None])
        s=t[:,None]*(1-v);d=t*(1+v)
        r=np.where(inside,(d-s)/(d+s),-1.)
        assert abs(w-r.max())<2e-13
    return w,win
def consequences(x,t,e,f,u,v,y,z,idx,direct=False):

    a,b=band(x,e,f,u);l,h=band(y,e,f,0.)
    L=t*(1-v);H=t*(1+v)
    hits=(a<=h)&(b>=l)
    lower=(L<=z);upper=(H>=z)
    valid=covers(a,b,l,h)
    retained=a[idx]<=l and b[idx]>=h
    contained=(covers(a[lower],b[lower],l,h)and covers(a[upper],b[upper],l,h))
    generating=bool(retained and L[idx]<=z<=H[idx])
    k=(a<=y)&(b>=y);point=bool(k.any() and L[k].min()<=z<=H[k].max())
    if direct:

        q=np.unique(np.r_[l,h,np.clip(a,l,h),np.clip(b,l,h)])
        readings=np.r_[q,(q[:-1]+q[1:])/2]
        flags=[]
        for d in readings:
            ok=(a<=d)&(d<=b)
            flags.append((ok.any(),ok[idx],(ok&lower).any()and(ok&upper).any()))
        assert (valid,retained,contained)==tuple(np.all(flags,axis=0))

    n=hits.sum();before_low,before_high=L.min(),H.max()
    if n:
        after_low,after_high=L[hits].min(),H[hits].max()
    else:after_low=after_high=np.nan
    frac=1-np.log(after_high/after_low)/np.log(before_high/before_low) if valid and before_high>before_low else np.nan
    assert not generating or contained
    assert not contained or (valid and point)
    return dict(valid=int(valid),covers_all=int(contained),includes_profile=int(retained),
       covers_profile=int(generating),covers_centre=int(point),hits=int(n),before_low=before_low,
       before_high=before_high,union_low=after_low,union_high=after_high,shrink_pct=frac*100,
       pre_radius_pct=100*radius(before_low,before_high),unresolved=int(not valid))

def critical(x,t,u,v,f,tau=.01):

    assert tau<1 and 0<=u<1 and 0<=v<1 and min(x)>0 and min(t)>0
    if v>tau:return -np.inf,0,0
    low=(tau-v)/(1-tau*v)

    p=t.argsort()
    k=t[p]
    stop=np.searchsorted(k,k*((1+low)/(1-low)),side='right')
    m=np.maximum(len(p)-stop,0)
    if not np.sum(m):return np.inf,-1,-1
    a=p[np.repeat(np.arange(len(p)),m)]
    b=p[np.arange(m.sum())+np.repeat(stop-np.r_[0,m.cumsum()[:-1]],m)]
    s=x[a]+x[b];d=abs(x[a]-x[b])
    score=((d-u*s)-2*f)/(s-u*d)
    best=score.argmin()
    return score[best],a[best],b[best]

def lower(x,y,u,f):

    assert 0<=u<1 and f>=0 and y>0 and (x>0).all()
    a=x*(1-u);b=x*(1+u)
    if ((a<=y)&(b>=y)).any():return 0.
    left=b[b<y];right=a[a>y]
    if not len(left) or not len(right):return np.inf
    B=left.max();A=right.min()
    return max(0.,(A-B-2*f)/(A+B))
def cover(x,y,e,u,f):
    a,b=band(x,e,f,u);l,h=band(y,e,f,0.)
    return covers(a,b,l,h)
def grid_cover(x,y,e,u,f):

    a,b=band(x,e,f,u);l,h=band(y,e,f,0.)
    pts=np.unique(np.r_[l,h,np.clip(a,l,h),np.clip(b,l,h)])
    readings=np.r_[pts,(pts[1:]+pts[:-1])/2]
    return ((a[:,None]<=readings)&(readings<=b[:,None])).any(0).all()
def fixed(x,y,u):

    return bool(((x*(1-u)<=y)&(y<=x*(1+u))).any())
def options(x,t,y,z,u,v,f):
    bot=t*(1-v)<=z;top=t*(1+v)>=z
    ii=[x,x[bot],x[top],x[bot&top]]
    lows=[lower(g,y,u,f)for g in ii]
    s,b,j=lows[0],max(lows[1:3]),lows[-1]
    assert s<=b<=j
    return ii,(s,b,j)
def inverse_check(ii,y,u,f,deep):
    n=0
    for x in ii:
        a=lower(x,y,u,f)
        if a==np.inf:ev=[(0.,False),(.01,False),(.92,False)]
        else:
            eps=min(1e-8,(1-a)/2)
            ev=[(a+eps,True),(max(0.,a-eps),a==0)]
        for e,truth in ev:
            actual=cover(x,y,e,u,f)
            assert truth==actual,(a,e,truth,actual)
            if deep:assert truth==grid_cover(x,y,e,u,f)
            n+=1
    return n
def classify(x,t,y,z,u,v,f,idx,limit=.01,e=.01,deep=False):
    ii,(empty,outer,same)=options(x,t,y,z,u,v,f)
    checks=inverse_check(ii,y,u,f,deep)
    high,i,j=critical(x,t,u,v,f,limit)
    flags=consequences(x,t,e,f,u,v,y,z,idx,direct=deep)
    exact=cover(ii[-1],y,e,u,f)
    radius,pair=worst(x,t,e,f,u,v,verify=deep)
    assert (radius<=limit)==(e<high)
    assert flags['valid']==int(e>=empty)
    assert flags['covers_all']==int(e>=outer)
    assert exact==(same<=e)
    unique=fixed(ii[-1],y,u)
    assert flags['covers_profile']<=int(unique)<=int(exact)<=flags['covers_all']
    if deep:
        for eval_error in (0.,e,.7):
            a,b=band(ii[-1],eval_error,f,u)
            l,h=band(y,eval_error,f,0.)
            assert unique==bool(((a<=l)&(b>=h)).any())
    if 0<high<1:
        h=min(1e-8,.5*high,(1-high)/2)
        assert worst(x,t,high-h,f,u,v)[0]<=limit<worst(x,t,high+h,f,u,v)[0]
    elif high<=0:assert worst(x,t,0.,f,u,v)[0]>limit
    feasible=bool(same<min(high,1.))
    if feasible:
        q=(same+min(1.,high))*.5
        assert cover(ii[-1],y,q,u,f) and worst(x,t,q,f,u,v)[0]<=limit

    reason=0 if feasible else 1 if not np.isfinite(same)else 2 if high<=0 else 3
    return dict(valid_lo_pct=100*empty,outer_lo_pct=100*outer,same_lo_pct=100*same,upper_pct=100*high,
             worst_pct=100*radius,met=int(radius<=limit),one_candidate=int(exact),fixed_candidate=int(unique),low_finite=int(np.isfinite(same)),
             interval=int(feasible),outer_interval=int(outer<min(high,1.)),reason=reason,
             combined=int(exact and radius<=limit),precision_possible=int(high>0),
             witness1_m=dense[i] if i>=0 else None,witness2_m=dense[j] if j>=0 else None,
             endpoint_checks=checks,**flags)

dense=5+np.arange(769)/256
