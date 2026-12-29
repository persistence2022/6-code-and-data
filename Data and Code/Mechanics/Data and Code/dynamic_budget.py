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
def trials():
    rng=np.random.default_rng(20261222);n=0
    for m in [2,3,13,29,71]:
        for j in range(100):
            x=np.exp(rng.normal(0,.08,m));t=np.exp(rng.normal(0,.06,m))
            if j%4==0:x[0]=x[1]
            if j%5==0:t[0]=t[1]
            e,f,u,v=rng.uniform(0,.03,4)
            y=x[0]*(1+rng.uniform(-.2,.2));z=t[0]*(1+rng.uniform(-.1,.1))
            w,_=worst(x,t,e,f,u,v,True)
            r=consequences(x,t,e,f,u,v,y,z,0,True)
            assert worst(x,t,e,f,0.,0.)[0]<=w+1e-14

            d,_=worst(7*x,7*t,e,7*f,u,v)
            assert abs(d-w)<1e-12
            n+=1
    assert covers(np.array([0.,1.]),np.array([1.,2.]),0,2)
    assert not covers(np.array([0.,1.01]),np.array([1.,2.]),0,2)
    a=np.array([1.,2.]);b=np.array([6.,7.])
    assert worst(a,b,0.,.5,0.,0.,True)[0]==1/13
    assert worst(a,b,0.,.49999,0.,0.,True)[0]==0
    assert worst(a,b,0.,0.,0.,.02,True)[0]==.02
    print('Matched',n,'random libraries, endpoint ties, gaps, scaling and target floor.')
if __name__=='__main__':trials()
