from precision_cover import *
from continuation import segment
DEG=6
TERMS=DEG+1
POWER=44
DEPTH=(5,12,39,40)
def um(a):
    return -((-a)//D)
class Poly:
    def __init__(self,a,rem):
        assert a.dtype==rem.dtype==object and a.shape[0]==TERMS and a.shape[1:]==rem.shape
        self.c=a;self.r=rem
    def magnitude(self):
        return abs(self.c).sum(axis=0)+self.r
    def __add__(self,o):
        return Poly(self.c+o.c,self.r+o.r)
    def mul(self,k):
        assert type(k)is int
        return Poly(self.c*k,self.r*abs(k))
    def div(self,n):
        assert type(n)is int and n>0

        return Poly(self.c//n,-((-self.r)//n)+TERMS)
    def __matmul__(self,o):
        a,b=self.c,o.c

        aa,bb=abs(a),abs(b)
        tail=(aa.sum(axis=0)+self.r)@o.r+self.r@bb.sum(axis=0)
        cumulative=np.zeros_like(bb[0])
        coeff=[]
        for i in range(TERMS):
            val=sum((a[j]@b[i-j]for j in range(i+1)))
            coeff.append(val//D)
            if i:
                cumulative+=bb[TERMS-i]
                tail+=aa[i]@cumulative
        return Poly(np.stack(coeff),um(tail)+TERMS)
    def at(self,t):

        value=np.vectorize(lambda x:Box(x,x),otypes=[object])(self.c[-1])
        for a in self.c[-2::-1]:
            value=value*t+np.vectorize(lambda x:Box(x,x),otypes=[object])(a)
        return value+np.vectorize(lambda x:Box(-x,x),otypes=[object])(self.r)
def fromboxes(M):
    v=np.asarray(M,dtype=object)
    a=np.zeros((TERMS,*v.shape),dtype=object);r=np.zeros_like(v)
    for x,m in np.ndenumerate(v):
        a[(0,*x)]=m.mid().l;r[x]=m.u-a[(0,*x)]
        assert m.u-m.mid().l>=m.mid().l-m.l
    return Poly(a,r)
def diag(coeffs,n,err=0):
    v=np.eye(n,dtype=object)
    a=np.stack([v*w for w in list(coeffs)+[0]*(TERMS-len(coeffs))])
    return Poly(a,v*err)
def ex(A):
    assert A.r.shape[0]==A.r.shape[1]
    I=diag([D],A.r.shape[0])
    v=max(A.magnitude().sum(axis=1))
    s=max(0,(2*v).bit_length()-BITS+1)
    scaled=A.div(1<<s)
    assert 2*max(scaled.magnitude().sum(axis=1))<=D
    X=I
    for j in range(POWER,0,-1):X=I+(scaled@X).div(j)

    X.r+=-((-2*D)//(2**(POWER+1)*math.factorial(POWER+1)))
    for i in range(s):X=X@X
    return X
def lagrange():
    nodes=[Rat(i,2)for i in range(-2,3)]
    a=[]
    for j,x in enumerate(nodes):
        q=[Rat(1)]
        for k,y in enumerate(nodes):
            if k==j:continue
            q=[(v-y*w)/(x-y)for v,w in zip([0]+q,q+[0])]
        a.append(q)
    return np.array(a,dtype=object).T
WEIGHT=lagrange()
def fit(C,p):


    y=[[z.mid().l for z in C.vals[j]]for j in range(4*p,4*p+5)]
    return [[q.__floor__()for q in row]for row in (WEIGHT@np.array(y,dtype=object)).T]
def generator(B,rev,k,err):
    fn=B.generator if rev else B.direct
    n=5 if rev else 4
    g0=fn(zero)
    return fromboxes(g0)+fromboxes(fn(one)-g0)@diag(k,n,err)
def length(p,v,sign,n):

    native=Rat(v)+sign*(5+Rat(2*p+1,128));s=native*D
    assert s.denominator==1 and native>=Rat(abs(sign),128)
    return diag([s.numerator,sign*(D//128)],n)
def implicit(C,p):
    x,r,M,q,e,_=segment(C.B,C.vals,4*p,4*p+4)
    assert q+e<D and int(C.S[p]['contraction_num'])==q
    assert int(C.S[p]['offset_num'])==e
    for i in range(3):
        assert int(C.S[p]['centre_num'+str(i+1)])==x[i].l
        assert int(C.S[p]['radius_num'+str(i+1)])==r[i].l
    k=fit(C,p)


    for step in range(3):
        assert all(abs(y[0]-a.l)+sum(map(abs,y[1:]))<=b.l for y,a,b in zip(k,x,r))
        w=fromboxes(boxes([[1],[0],[0],[0],[0]]))
        for i,v,d in [(2,65,-1),(1,-2,1),(0,2,0)]:
            g=generator(C.B,True,k[i],0)
            w=ex(g@length(p,v,d,5))@w
        corr=fromboxes(M)@w
        residual=max(corr.magnitude()[:,0])
        if step!=2:
            k=[[v-a.l*shift//D for v,shift in zip(row+[0]*(TERMS-len(row)),delta)]
               for row,a,delta in zip(k,r,corr.c[:,:,0].T)]

    err=[-((-a.l*residual)//(D-q))for a in r]
    return k,err,residual,q
def calculate(C,p):
    k,err,residual,q=implicit(C,p)
    g=[generator(C.B,False,w,t)for w,t in zip(k,err)]
    top=ex(g[0].mul(2))@fromboxes(C.W)
    split=ex(g[1]@length(p,-2,1,4))@top
    result=[]
    for i in DEPTH:
        if 32*(i-10)<=p:

            w=ex(g[1]@length(p,Rat(i-4,2),0,4))@top
        else:
            assert Rat(i,2)>=5+Rat(p+1,64)
            w=ex(g[2]@length(p,Rat(i,2),-1,4))@split
        for j in range(2):
            result.append(tuple(w.c[:,3,j]*3000)+(w.r[3,j]*3000,))
    detail=dict(segment=p,residual_num=residual,contraction_num=q,
            k1_error_num=err[0],k2_error_num=err[1],k3_error_num=err[2],
            max_error_k=max(err)/D,max_row_error=max(r[-1]for r in result)/D)
    return result,detail
def image(r,x,y):

    assert -STEP0<=x<=y<=STEP0
    lo=hi=r[DEG]
    for k in range(DEG-1,-1,-1):
        v=(x*lo,x*hi,y*lo,y*hi)
        lo=min(v)//STEP0+r[k];hi=-((-max(v))//STEP0)+r[k]
    return (lo-r[-1])//(D//RS),-((-(hi+r[-1]))//(D//RS))
def boxes_on(rows,l,r):
    p=min(l//STEP0,191)
    assert p*STEP0<=l<=r<=(p+1)*STEP0
    x=2*(l-p*STEP0)-STEP0
    y=x+2*(r-l)
    return tuple((*image(rows[p][2*j],x,y),*image(rows[p][2*j+1],x,y))for j in range(4))
def evaluate(C,ref,p):
    r,detail=calculate(C,p)
    assert all(type(x)is int for a in r for x in a)
    assert len(r)==8 and all(z[-1]>=0 and len(z)==TERMS+1 for z in r)
    for j in range(4*p,4*p+5):
        x=2*j*FINE-(2*p+1)*STEP0
        for m in range(8):
            i,d=divmod(m,2)
            a,b=ref[j][DEPTH[i]][2*d:2*d+2]
            lo,hi=image(r[m],x,x)
            assert lo<=b and hi>=a,(j,m,lo-b,hi-a)
    return r,detail
def read_series(path):
    z={}
    for t in read(path):
        i=int(t['segment'])
        j=len(z.setdefault(i,[]))
        assert j<8 and int(t['depth_index'])==DEPTH[j//2]and int(t['component'])==j%2
        v=tuple(int(t['c'+str(v)])for v in range(TERMS))+(int(t['error']),)
        assert v[-1]>=0
        z[i].append(v)
    assert all(len(r)==8 for r in z.values())
    return z
def test_poly():
    rng=np.random.default_rng(20261223)
    tested=0


    for j in range(10):
        n=(2,3,4,5)[j%4]
        samples=[]
        for k in range(2):
            x=rng.integers(-12,13,size=(TERMS,n,n))
            c=np.zeros_like(x,dtype=object)
            for i,s in enumerate(x):
                for ix,q in np.ndenumerate(s):c[(i,*ix)]=int(q)*D//(8*35**i)
            samples.append(Poly(c,np.zeros((n,n),dtype=object)))
        a,b=samples
        t=a@b;z=ex(a)
        def exact(A,x):

            return np.array([[point(sum((Rat(s,D)*x**m for m,s in enumerate(A.c[:,i,k])),Rat(0)))
                for k in range(n)]for i in range(n)])
        for h in [-1,-.75,-.125,0,.5,.875,1]:
            x=fromfloat(h);w=point(x);u,v=exact(a,x),exact(b,x)
            for m1,m2 in [(t.at(w),u@v),(z.at(w),exponential(u))]:
                assert all(q.l<=g.u and q.u>=g.l for q,g in zip(m1.flat,m2.flat))
                tested+=n*n
    print('Direct polynomial product and exponential comparisons',tested,flush=True)

    C=Continuous();ref=load_rows(obs/'spans','operators')
    for p in (0,63,64,191):
        r,d=evaluate(C,ref,p)
        whole=boxes_on({p:r},p*STEP0,(p+1)*STEP0)
        for j in range(4*p,4*p+5):
            for k,(a,b,c,f)in enumerate(whole):
                x,y,z,t=ref[j][DEPTH[k]]
                assert x<=b and y>=a and z<=f and t>=c
        print('Segment',p,d['max_error_k'],d['max_row_error'],flush=True)
def develop(pilot):
    cfg=configure()
    where=obs/('polynomial_pilot'if pilot else 'polynomial')
    where.mkdir(exist_ok=True)
    src=inputs_geometry()+[home/'parametric_rows.py',home/'precision_cover.py',obs/'spans/operators.csv.gz']
    setup=dict(core=cfg['key'],inputs={p.relative_to(home).as_posix():filehash(p)for p in src},
          bits=BITS,degree=DEG,exponential_order=POWER,updates=2)
    key=pipeline.checksum(setup)
    if not pilot:
        first=load_json(obs/'polynomial_pilot/status.json')
        assert first['complete']and first['key']==key
    dump_json(where/'status.json',dict(complete=False,setup=setup,key=key))
    C=Continuous();ref=load_rows(obs/'spans','operators')
    z={};stats=[];save=[]
    for p in ([0,1,31,63,64,127,164,191]if pilot else range(192)):
        z[p],d=evaluate(C,ref,p)
        stats.append(d)
        for m,v in enumerate(z[p]):
            save.append(dict(segment=p,depth_index=DEPTH[m//2],component=m%2,
                    **{'c'+str(j):n for j,n in enumerate(v[:TERMS])},error=v[-1]))
        if p%16==0 or pilot:print(p,d['max_error_k'],d['max_row_error'],stamp(),flush=True)
    output(where/'segments.csv',stats)
    target=where/'coefficients.csv'
    output(target,save)
    assert read_series(target)==z
    print('Polynomial intervals',len(z),'checks',len(z)*40,'max k and row errors',
          max(q['max_error_k']for q in stats),max(q['max_row_error']for q in stats))
    dump_json(where/'status.json',dict(complete=True,setup=setup,key=key,series=filehash(target),finished=stamp()))
class PolynomialRows:
    def __init__(self):
        p=obs/'polynomial'
        info=load_json(p/'status.json')
        assert info['complete']and info['series']==filehash(p/'coefficients.csv')
        assert info['setup']['bits']==BITS and info['setup']['degree']==DEG
        self.r=read_series(p/'coefficients.csv')
        assert sorted(self.r)==list(range(192))
    @lru_cache(32768)
    def get(self,l,r):return boxes_on(self.r,l,r)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    if '--test'in sys.argv:test_poly()
    else:develop('--pilot'in sys.argv)

