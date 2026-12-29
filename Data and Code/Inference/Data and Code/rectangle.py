import itertools
from functools import lru_cache
import numpy as np

def edges(x,u):
    return x*(1-u),x*(1+u)

def scalar(a,b,y,h):

    if np.any((a<=y)&(b>=y)):return 0.
    lower=b[b<y];upper=a[a>y]
    if not len(lower) or not len(upper):return np.inf
    B,A=max(lower),min(upper)
    return (A-B)/(A+B+2*h)

def quadrant(b,a,inside,h):

    val=np.zeros(np.broadcast_shapes(np.shape(b),np.shape(a),np.shape(inside)))
    cross=(b>0)&np.isfinite(a)
    np.divide(a-b,a+b+2*h,out=val,where=cross)
    return np.where(inside,0.,np.where(cross,val,np.inf))

def suffix(x1,x2,y,idx):

    a=x1[idx];b=x2[idx]
    l=np.maximum.accumulate(np.r_[0.,np.where(b<y,b,0.)[::-1]])[::-1]
    r=np.minimum.accumulate(np.r_[np.inf,np.where(a>y,a,np.inf)[::-1]])[::-1]
    m=np.logical_or.accumulate(np.r_[False,((a<=y)&(b>=y))[::-1]])[::-1]
    return l,r,m

def bivariate(A,B,y,h):

    a,c=A;b,d=B
    if np.any((a<=y[0])&(b>=y[0])&(c<=y[1])&(d>=y[1])):return 0.

    L=np.where(b<y[0])[0];L=L[np.argsort(b[L],kind='stable')]
    R=np.where(a>y[0])[0];R=R[np.argsort(-a[R],kind='stable')]
    C=np.where((a<=y[0])&(b>=y[0]))[0]
    assert len(C)+len(L)+len(R)==len(a)
    first=quadrant(np.r_[0.,b[L]][:,None],np.r_[np.inf,a[R]],False,h[0])
    ll,lr,lm=suffix(c,d,y[1],L)
    rl,rr,rm=suffix(c,d,y[1],R)
    cl,cr,cm=suffix(c,d,y[1],C)
    left=np.maximum(np.maximum(ll[:,None],rl),cl[0])
    right=np.minimum(np.minimum(lr[:,None],rr),cr[0])
    second=quadrant(left,right,(lm[:,None]|rm|cm[0]),h[1])
    return np.minimum(first,second).max()

def floor_threshold(A,B,y,h):
    assert A.shape==B.shape and len(A)==len(h)==len(y) and len(A)in (1,2)
    assert (A>0).all()and (A<=B).all()and (y>0).all()and(h>=0).all()
    if len(A)==1:return scalar(A[0],B[0],y[0],h[0])
    return bivariate(A,B,y,h)

def brute(A,B,y,h):
    assert len(A)==2 and A.shape[1]<=15
    ans=0.
    for bits in itertools.product([True,False],repeat=A.shape[1]):
        k=np.array(bits,bool)
        ans=max(ans,min(scalar(A[0,k],B[0,k],y[0],h[0]),scalar(A[1,~k],B[1,~k],y[1],h[1])))
    return ans

def coords(A,B,y,h,e):

    width=2*e*(h+y)
    L=(A-y[:,None])*(1-e)
    R=width[:,None]+(B-y[:,None])*(1+e)
    return width,L,R

def direct(A,B,y,h,e,exhaustive=False):

    width,L,R=coords(A,B,y,h,e)
    if not A.shape[1]:return False
    if e==0.:return bool(np.any(((L<=0)&(R>=0)).all(axis=0)))
    i=((R>=0)&(L<=width[:,None])).all(axis=0)
    if not i.any():return False
    L=np.maximum(L[:,i],0.);R=np.minimum(R[:,i],width[:,None])
    if exhaustive:
        cells=[]
        for w,l,r in zip(width,L,R):
            u=np.unique(np.r_[0.,l,r,w])
            cells.append(np.r_[u,(u[:-1]+u[1:])*.5])
        return all(np.any(((L<=np.asarray(x)[:,None])&(R>=np.asarray(x)[:,None])).all(axis=0))
                          for x in itertools.product(*cells))
    if np.any(((L<=0)&(R>=width[:,None])).all(axis=0)):return True
    a=[];b=[];shape=[]
    for w,l,r in zip(width,L,R):
        z=np.unique(np.r_[0.,l,r,w]);shape.append(len(z))
        a.append(z.searchsorted(l));b.append(z.searchsorted(r))
    counts=np.zeros(shape,dtype='int32')
    if len(A)==1:
        np.add.at(counts,a[0],1);np.add.at(counts,b[0],-1)
        return bool(np.min(np.cumsum(counts)[:-1])>0)
    np.add.at(counts,(a[0],a[1]),1);np.add.at(counts,(a[0],b[1]),-1)
    np.add.at(counts,(b[0],a[1]),-1);np.add.at(counts,(b[0],b[1]),1)
    return bool(np.min(counts.cumsum(axis=0).cumsum(axis=1)[:-1,:-1])>0)

@lru_cache(None)
def pairs(n):return np.triu_indices(n,1)
def offending(target,v,tau):
    i,j=pairs(len(target))
    gap=abs(target[i]-target[j]);tot=target[i]+target[j]
    bad=gap*(1.-tau*v)>(tau-v)*tot
    return i[bad],j[bad]
def axis_start(A,B,i,j,h):
    l=np.maximum(A[i],A[j]);r=np.minimum(B[i],B[j])
    return (l-r)/(l+r+2*h)
def limits(A,B,t,v,h,tau=.01):
    assert 0<=v<=tau<1 and np.min(t)>0 and len(t)==A.shape[1]
    i,j=offending(t,v,tau)
    onset=[axis_start(a,b,i,j,f)for a,b,f in zip(A,B,h)]
    keys=list(itertools.combinations(range(len(A)),1))+list(itertools.combinations(range(len(A)),2))
    data={}
    for key in keys:
        if not len(i):data[key]=(np.inf,-1,-1);continue
        f=onset[key[0]]
        if len(key)>1:f=np.maximum(f,onset[key[1]])
        r=f.argmin()
        data[key]=(f[r],i[r],j[r])
    return data
def precision_direct(A,B,t,v,h,e,tau=.01):

    i,j=pairs(len(t))
    lo=np.minimum(t[i],t[j])*(1.-v);hi=np.maximum(t[i],t[j])*(1.+v)
    bad=(hi-lo)>tau*(hi+lo)
    i=i[bad];j=j[bad]
    L=(1.-e)*A-e*h[:,None];U=(1.+e)*B+e*h[:,None]
    touch=[(l[i]<=u[j])&(l[j]<=u[i])for l,u in zip(L,U)]
    d={(k,):not x.any()for k,x in enumerate(touch)}
    for k,m in itertools.combinations(range(len(A)),2):d[(k,m)]=not (touch[k]&touch[m]).any()
    return d
def test():
    rng=np.random.default_rng(20261222);branches=tests=rect=upper=0
    for r in range(300):
        n=1+r%8
        x=rng.uniform(.6,1.4,(2,n))
        y=rng.uniform(.7,1.3,2);h=rng.uniform(0,.8,2)
        if r%6==0:h[:]=0
        if r%8==0:x[0,-1]=y[0]
        if r%5==0 and n>1:x[:,0]=x[:,1]
        u=rng.uniform(.0,.03,(2,1));A,B=edges(x,u)
        q=floor_threshold(A,B,y,h)
        v=brute(A,B,y,h);branches+=2**n
        assert v==q and q==floor_threshold(A[::-1],B[::-1],y[::-1],h[::-1])
        t=rng.uniform(.9,1.1,n);z=rng.uniform(0,.01)
        comp=limits(A,B,t,z,h)
        for e in [0.,.003,.99,rng.uniform(.01,.6)]+([max(0.,q-1e-7),min(.999999999,q+1e-7)]if np.isfinite(q)else[]):
            assert direct(A,B,y,h,e)==(q<=e)
            if r<80:
                assert direct(A,B,y,h,e,True)==(q<=e)
                rect+=1
            tests+=1
            d=precision_direct(A,B,t,z,h,e)
            for k in comp:assert (e<comp[k][0])==d[k]
            upper+=len(comp)

    x=np.array([[.75,.75,1.25,1.25],[.75,1.25,.75,1.25]])
    h=np.zeros(2);y=np.ones(2)
    assert floor_threshold(x,x,y,h)==.25
    assert direct(x,x,y,h,.25,True)
    assert not direct(x[:,:3],x[:,:3],y,h,.25,True)
    q=x[:,:3]
    assert floor_threshold(q,q,y,h)==np.inf
    assert all(scalar(v,v,1.,0.)==.25 for v in q)
    assert floor_threshold(x[:,:0],x[:,:0],y,h)==np.inf
    assert scalar(np.array([.75,1.25]),np.array([.75,1.25]),1.,.25)==.2

    v=np.array([[1.,1.],[.75,1.25]])
    b=limits(v,v,np.array([1.,2.]),0.,h)
    assert b[0,1][0]==.25 and b[0,][0]==0.
    assert not precision_direct(v,v,np.array([1.,2.]),0.,h,.25)[0,1]
    assert precision_direct(v,v,np.array([1.,2.]),0.,h,.24)[0,1]
    print('Bipartitions',branches,'compressed tests',tests,'all-cell tests',rect,'precision tests',upper)
if __name__=='__main__':test()
