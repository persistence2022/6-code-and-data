import math,sys,os,csv,time,hashlib,json
from fractions import Fraction as Rat
from pathlib import Path
import numpy as np
BITS=304
D=1<<BITS
class Box:
    __slots__=('l','u')
    def __init__(self,l,u):
        if type(l)!=int or type(u)!=int or l>u:raise ValueError((l,u))
        self.l=l;self.u=u
    def __add__(self,b):
        if type(b)==int:b=point(b)
        return Box(self.l+b.l,self.u+b.u)
    __radd__=__add__
    def __neg__(self):return Box(-self.u,-self.l)
    def __sub__(self,b):return self+(-b)
    def __rsub__(self,b):return -self+b
    def __mul__(self,b):
        if type(b)==int:
            return Box(self.l*b,self.u*b) if b>=0 else Box(self.u*b,self.l*b)
        if self.l>=0 and b.l>=0:return Box(self.l*b.l//D,-((-self.u*b.u)//D))
        span=(self.l*b.l,self.l*b.u,self.u*b.l,self.u*b.u)
        return Box(min(span)//D,-((-max(span))//D))
    __rmul__=__mul__
    def __truediv__(self,b):
        if type(b)==int:
            if b<0:return -self/(-b)
            return Box(self.l//b,-((-self.u)//b))
        if b.u<0:return (-self)/(-b)
        assert b.l>0
        return self*Box((D*D)//b.u,-((-D*D)//b.l))
    def __rtruediv__(self,b):return point(b)/self
    def upper(self):return max(abs(self.l),abs(self.u))
    def mid(self):
        a=(self.l+self.u)//2
        return Box(a,a)
    def __float__(self):return (self.l+self.u)/(2*D)
    def __repr__(self):return 'B(%.9g ± %.3g)'%(float(self),(self.u-self.l)/(2*D))
def point(a):
    if type(a)==int:return Box(a*D,a*D)
    if type(a)==Box:return a
    if type(a)==str:a=Rat(a)
    assert type(a)==Rat
    n=a.numerator*D;d=a.denominator
    return Box(n//d,-((-n)//d))
zero,one=point(0),point(1)
def boxes(A):return np.vectorize(point,otypes=[object])(A)
def eye(n):return boxes(np.eye(n,dtype=object))
def dyadic(n):return Box(n,n)
def bound(A):return max(sum(x.upper()for x in r) for r in A)
def exponential(A,T=None):
    n=len(A);du=T is not None
    v=bound(A)+(bound(T)if du else 0)
    s=max(0,(v*8).bit_length()-BITS)
    assert v*8<=D*(1<<s)
    A=A/(1<<s);E=eye(n)
    if du:T=T/(1<<s);d=E*0
    p=50
    assert 2*D<=8**(p+1)*math.factorial(p+1)
    X=E
    for j in range(p,0,-1):
        if du:d=(A@d+T@X)/j
        X=E+(A@X)/j
    tail=Box(-1,1)
    X=X+tail
    if du:d=d+tail
    for _ in range(s):
        if du:d=X@d+d@X
        X=X@X
    return (X,d) if du else X
def matinv(T):
    n=len(T)
    A=[[Rat(x.mid().l,D)for x in v]+[Rat(int(i==j))for j in range(n)]for i,v in enumerate(T)]
    for i in range(n):
        w=max(range(i,n),key=lambda j:abs(A[j][i]))
        A[i],A[w]=A[w],A[i]
        f=A[i][i];assert f
        A[i]=[a/f for a in A[i]]
        for j in range(n):
            if j!=i:A[j]=[a-A[j][i]*b for a,b in zip(A[j],A[i])]
    return np.array([[point(x).mid()for x in r[n:]] for r in A],dtype=object)
class Branch:
    def __init__(self,B,S,H):
        self.a=one/6
        self.c=point(500)/point(S)
        self.d=point(18000)/point(B)
        self.H=boxes(H)
        self.target=self.H/boxes([500,3000,18000])
    def direct(self,k):
        return boxes([[0,self.a,self.c,0],[0,0,0,self.d],[k/500,0,0,0],[0,0,-self.a,0]])
    def generator(self,k):
        a,c,d,e=self.a,self.c,self.d,k/500
        return boxes([[0,c,0,d,0],[e,0,0,0,d],[0,a,0,0,0],[0,0,2*a,0,c],[0,0,0,e,0]])
    def error(self,x,b):
        w=boxes([1,0,0,0,0])
        J=boxes([[0]*3 for _ in range(5)])
        E=self.generator(one)-self.generator(zero)
        for i,h in [(2,65-b),(1,b-2),(0,point(2))]:
            A=self.generator(x[i])
            P,U=exponential(A*h,E*h)
            J=P@J;J[:,i]+=U@w;w=P@w
        assert w[0].l>0
        y=w[1:4]/w[0]
        return y-self.target,(J[1:4]-y[:,None]*J[0])/w[0]
    def root(self,b,seed):
        b=point(b)
        x=boxes(seed)
        for j in range(4):
            f,J=self.error(x,b)
            R=matinv(J)
            dx=R@f
            x=np.array([v.mid() for v in x-dx],dtype=object)
            if max(v.upper()for v in dx)<D//2**158:break
        f,J=self.error(x,b);R=matinv(J)
        rad=D//2**143
        X=x+Box(-rad,rad)
        g,Jac=self.error(X,b)
        hj=eye(3)-R@Jac
        r=R@f;rho=bound(hj);eta=max(u.upper()for u in r)
        assert rho*rad+D*eta < rad*D,(rho/D,eta/rad,x)
        assert X[0].l>0 and X[0].u<X[1].l and X[1].u<X[2].l
        assert all(u.l<=0<=u.u for u in g)
        return X,dict(iterations=j+1,contraction=rho/D,step_over_radius=eta/rad,
            contraction_num=rho,step_num=eta,radius_num=rad,
            k1_lo=X[0].l,k1_hi=X[0].u,k2_lo=X[1].l,k2_hi=X[1].u,k3_lo=X[2].l,k3_hi=X[2].u,
            residual_infinity=max(u.upper()for u in f)/D,positive_order=True)
def check():
    import random
    rng=random.Random(20261222)
    for _ in range(2000):
        a,b=[Rat(rng.randint(-500,500),rng.randint(1,200))for u in range(2)]
        u,v=point(a),point(b)
        cases=[(a+b,u+v),(a-b,u-v),(a*b,u*v)]
        if b:cases.append((a/b,u/v))
        for q,z in cases:assert z.l<=q*D<=z.u
    N=boxes([[0,1,0],[0,0,1],[0,0,0]])
    P,T=exponential(N,N)
    for g,r in [(P,eye(3)+N+(N@N)/2),(T,N+N@N)]:
        assert all(k.l<=v.l<=v.u<=k.u for k,v in zip(g.flat,r.flat))
        assert max(k.u-k.l for k in g.flat)<2**45
    import decimal
    decimal.getcontext().prec=110
    q=point('0.2')
    P,T=exponential(boxes([[q,0],[0,-q]]),eye(2))
    for i,z in enumerate(['0.2','-0.2']):
        t=decimal.Decimal(z).exp()*D
        for H in [P,T]:assert H[i,i].l+2<=t<=H[i,i].u-2
    x=boxes([[1,2],[3,6],[-1,3],[5,8]])
    B=Branch('129','89',[100,110,210])
    def minors(w):
        m=lambda i,j:w[i,0]*w[j,1]-w[i,1]*w[j,0]
        return np.array([m(0,1),m(1,2),-m(0,2),-m(0,3),m(2,3)],dtype=object)
    x=boxes([[1,0],[0,1],[-2,-3],[-3,-7]])
    u=exponential(-B.direct(point(57))/3)@x
    w=exponential(B.generator(point(57))/3)@minors(x)
    assert all(y.l<=0<=y.u for y in minors(u)-w)
    print('Integer enclosure, nilpotent, diagonal, derivative and compound checks passed')
if __name__=='__main__':check()

