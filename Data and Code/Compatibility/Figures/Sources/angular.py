import math
import numpy as np
twopi=2.*math.pi
def values(q,t):
    return q[...,0]+q[...,1]*np.cos(t)+q[...,2]*np.sin(t)
def zeros(q,l,r):
    a,b,c=q[:3];d=math.hypot(b,c)
    if d==0 or abs(a)>d:return []
    p=math.atan2(c,b);w=math.acos(max(-1.,min(1.,-a/d)))
    return sorted({z for z in ((p+w)%twopi,(p-w)%twopi)if l<z<r})
def clean(knots):
    k=np.unique(np.r_[0.,knots,twopi])
    keep=np.r_[True,np.diff(k)>8e-14]
    keep[-1]=True
    k=k[keep]
    if k[-1]-k[-2]<8e-14:k=np.r_[k[:-2],twopi]
    return k
def choose(p,t):
    return p[1][np.searchsorted(p[0][1:],t,side='right').clip(max=len(p[1])-1)]
def eval2(env,t):
    return values(choose(env,np.asarray(t)),t)
def ratio(A,B,t):
    return 100*(np.sqrt(eval2(A,t)/eval2(B,t))-1)
def arcs(A,B,limit):
    ab=clean(np.r_[A[0],B[0]])
    mid=(ab[:-1]+ab[1:])*.5
    x=choose(A,mid);y=choose(B,mid)
    points=[];th=[]
    for lo,hi,u,v in zip(ab[:-1],ab[1:],x,y):
        a,b,c=u[:3];d,e,f=v[:3]
        points.extend(zeros([c*e-b*f,c*d-a*f,a*e-b*d],lo,hi))
        for k in [1-limit,1+limit]:
            th.extend(zeros(u-k*k*v,lo,hi))
    t=clean(np.r_[ab,points]);z=ratio(A,B,t)
    assert np.isfinite(z).all()
    res=dict(min_pct=z.min(),max_pct=z.max(),min_deg=np.rad2deg(t[z.argmin()])/2,
             max_deg=np.rad2deg(t[z.argmax()])/2,min_abs_pct=0. if z.min()<=0<=z.max()else abs(z).min(),
             max_abs_pct=abs(z).max(),n_extrema=len(t),n_crossing=len(th))
    return res,clean(np.r_[ab,th])
def envelope(a):
    z=a.sort_values('from_deg')
    np.testing.assert_allclose(z.from_deg.to_numpy()[1:],z.to_deg.to_numpy()[:-1],rtol=0,atol=1e-11)
    assert abs(z.from_deg.iloc[0])<1e-12 and abs(z.to_deg.iloc[-1]-180.)<1e-12
    return np.deg2rad(2*np.r_[z.from_deg.to_numpy(),180]),z[['a','b','c']].to_numpy()
