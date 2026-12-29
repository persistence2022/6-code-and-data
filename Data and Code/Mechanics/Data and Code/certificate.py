from enclosures import *
from datetime import datetime
from itertools import product
base=Path(__file__).resolve().parent
main=base/'production/results/main'
destination=base/'results/certificate'
shift=44
scale=1<<shift
def sqrtbox(u):
    assert u.l>=0
    return Box(math.isqrt(u.l*D),1+math.isqrt(u.u*D))
def normsq(x):return x[0]**2+x[1]**2
def cross(x,y):return x[0]*y[1]-x[1]*y[0]
def dot(x,y):return x[0]*y[0]+x[1]*y[1]
def minus(x,y):return (x[0]-y[0],x[1]-y[1])
def polygon(X):
    pts=sorted(set(X).union((-a,-b)for a,b in X))
    def part(seq):
        stack=[]
        for q in seq:
            while len(stack)>1 and cross(minus(stack[-1],stack[-2]),minus(q,stack[-1]))<=0:stack.pop()
            stack.append(q)
        return stack[:-1]
    p=part(pts)+part(reversed(pts))
    assert len(p)>2 and all(cross(p[k-1],p[k])>0 for k in range(len(p)))
    return p
def exposed(a,i,n):
    val=dot(a[i],n)
    return val>=dot(a[(i+1)%len(a)],n)and val>=dot(a[i-1],n)
def compute_exact(p,q):
    bestsq=Rat(0);ratio=Rat(1);rin2=None
    for a,b in [(p,q),(q,p)]:
        j=None
        for i,z in enumerate(a):
            e=minus(z,a[i-1]);n=(e[1],-e[0])
            if j is None:j=max(range(len(b)),key=lambda k:dot(b[k],n))
            while dot(b[(j+1)%len(b)],n)>=dot(b[j],n):j=(j+1)%len(b)
            assert exposed(a,i,n)and exposed(b,j,n)
            u,v=dot(z,n),dot(b[j],n)
            assert u>0 and v>0
            ratio=max(ratio,Rat(u,v),Rat(v,u))
            sq=Rat(u*u,normsq(n))
            rin2=sq if rin2 is None else min(sq,rin2)
            bestsq=max(bestsq,Rat((u-v)**2,normsq(n)))
            for d in (minus(z,b[j]),minus(b[j],z)):
                if exposed(a,i,d) and exposed(b,j,d):
                    bestsq=max(bestsq,Rat(normsq(d)))
    r=scale**2
    return bestsq/r,ratio,rin2/r
def recovery(bd,f,b,div):
    a,c,d=bd.H
    H=boxes([[a,c],[c,d]])
    root=sqrtbox(a);w=sqrtbox(d-c*c/a)
    C=boxes([[1/root,-c/(a*w)],[0,1/w]])
    for y in (C.T@H@C-eye(2)).flat:assert y.l<=0<=y.u
    top=np.vstack([C,(-H@C)])
    W=top*boxes([1,6,one/500,one/3000])[:,None]
    noise=0;curve=Rat(0)
    pt=[];fact=D//scale
    def sample(W):
        nonlocal noise
        v=W[3]*3000
        m=tuple(((x.l+x.u+fact)//(2*fact))for x in v)
        width=sum(max(abs(q.l-j*fact),abs(q.u-j*fact)) for q,j in zip(v,m))
        noise=max(noise,width)
        pt.append(m)
    sample(W)
    for k,length in zip(f,[2,b-2,65-b]):
        A=bd.direct(k)
        T=exponential(A/div)
        norm=bound(A);r0=bound(A[:1])
        assert D*div>norm
        wu=ww=0
        for _ in range(length*div):
            wu=max(wu,bound(W[:1]));ww=max(ww,bound(W))
            W=T@W
            sample(W)

        u_max=Rat(wu,D)+Rat(r0*ww,D*(D*div-norm))
        curve=max(curve,Rat(k.upper(),D)*u_max/(8*div*div))
    end=max(x.upper()for x in W[2:].flat)
    assert all(x.l<=0<=x.u for x in W[2:].flat)
    assert len(pt)==65*div+1
    return polygon(pt),Rat(noise,D),curve,Rat(end,D)
def cover(d2,C,r2,E,F):
    g=sqrtbox(point(d2));rin=sqrtbox(point(r2))
    assert rin.l>0 and max(E,F)*D<rin.l
    low=max(Rat(0),Rat(g.l,D)-E-F);high=Rat(g.u,D)+E+F
    k=max(E,F)*D/rin.l
    p=max(Rat(1),C*(1-k)/(1+k))
    q=C*(1+k)/(1-k)
    return low,high,(p-1)/(p+1),(q-1)/(q+1)
def outward(t,lower,precision=12):
    k=10**precision
    x=(t*k).__floor__() if lower else (t*k).__ceil__()
    assert x>=0
    return f'{x//k}.{x%k:0{precision}d}'
def read(f):
    with f.open(encoding='utf-8-sig',newline='')as stream:return list(csv.DictReader(stream))
def write(f,rows):
    with f.open('w',encoding='utf-8-sig',newline='')as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(p):
    with p.open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def known():
    check()
    d,c,h=compute_exact(polygon([(scale,0),(0,scale)]),polygon([(scale,scale),(scale,-scale)]))
    assert d==h==Rat(1,2) and c==2
    for k in [3,7,11]:
        X=[(k,2),(-3,k),(2,1),(0,1)]
        a,b=polygon(X),polygon([(k*x,k*y)for x,y in X])
        d,c,h=compute_exact(a,b)
        assert d==Rat(max(map(normsq,X))*(k-1)**2,scale**2)and c==k
    import random
    rng=random.Random(20261222)
    for _ in range(100):
        P,Q=(polygon([(rng.randint(-28,28),rng.randint(-40,40))for i in range(24)]) for _ in range(2))
        t,r,z=compute_exact(P,Q)
        m=s=Rat(0)
        for A,B in [(P,Q),(Q,P)]:
            for a in A:
                d2=[];outside=False
                for j,b in enumerate(B):
                    u=minus(a,b);v=minus(B[(j+1)%len(B)],b)
                    l=normsq(v);k=max(0,min(l,dot(u,v)))
                    d2.append(Rat(normsq(u)*l+k**2-2*k*dot(u,v),l))
                    outside|=cross(v,u)<0
                    s=max(s,Rat(cross(a,v),cross(b,v)))
                if outside:m=max(m,min(d2))
        assert m==t*scale**2 and s==r
    print('Exact rational distances match all-segment projection in 100 polygon tests',flush=True)
def execute(pilot=False):
    os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sys.path.insert(0,str(base/'src'))
    import pile
    start=time.perf_counter()
    dest=destination/('pilot'if pilot else 'all')
    dest.mkdir(exist_ok=True,parents=True)
    paths=[Path(__file__),base/'enclosures.py',base/'src/pile.py',base/'src/base.py',main/'profiles.csv',
           base/'input/stage1/layer_profiles.csv',base/'input/reference/properties.csv',
           base/'input/reference/pile_stiffness.csv',base/'results/geometry/all/bounds.csv']
    deps={p.relative_to(base).as_posix():digest(p)for p in paths}
    spec=dict(code_and_data=deps,precision=BITS,coordinate_denominator=scale,environment=[sys.version,np.__version__])
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    state=dest/'completed.json'
    state.write_text(json.dumps(dict(key=key,complete=False)),encoding='utf8')
    data=read(main/'profiles.csv')
    certs=[];intervals=[];info=[];audit=[]
    choices=[8,32]if pilot else [8,32,128,512]
    for family in ([80]if pilot else [75,80]):

        H=pile.head(family)
        params=[repr(float(p))for p in [pile.EI,pile.GA,H[0,0],H[0,1],H[1,1]]]
        B=Branch(*params[:2],params[2:])
        info.append(dict(zip('family EI_MNm2 shear_MN K11 K12 K22'.split(),[family,*params])))
        exact_roots={}
        for a in data:
            if int(a['family'])!=family:continue
            b=a['interface_m']
            if pilot and b not in ('5','8'):continue
            seed=[a['k'+str(i)]for i in range(1,4)]
            X,c=B.root(b,seed)
            x0=boxes(seed)
            err=max((xi/vi-1).upper()for xi,vi in zip(x0,X))/D
            certs.append(dict(family=family,b_m=b,**c,relative_shift=err))
            assert err<1e-7
            if b in ('5','8'):exact_roots[int(b)]=X
        print('Fixed point inclusions',family,len(certs),time.perf_counter()-start,flush=True)
        for div in choices:
            v=[]
            for b in [5,8]:
                p,w,h,e=recovery(B,exact_roots[b],b,div)
                v.append((p,w,h))
                audit.append(dict(family=family,b_m=b,step_m=1/div,vertices=len(p),
                      outer_grid_MNm=outward(w,False,20),interpolation_MNm=outward(h,False,15),
                      end_state_radius=outward(e,False,24),point_error_num=w.numerator,point_error_den=w.denominator,
                      interpolation_num=h.numerator,interpolation_den=h.denominator))
            d2,C,r2=compute_exact(v[0][0],v[1][0])
            for mode in ['grid','continuous']:
                E,F=(w+h if mode=='continuous'else w for p,w,h in v)
                a,b,c,d=cover(d2,C,r2,E,F)
                assert b>a>=0 and d>c>=0
                if mode=='grid':assert a>0 and c>0
                intervals.append(dict(family=family,step_m=1/div,scope=mode,resolved=(a>0 and c>0),
                      gap_lower_MNm=outward(a,True),gap_upper_MNm=outward(b,False),
                      radius_lower_pct=outward(100*c,True),radius_upper_pct=outward(100*d,False),
                      inradius_lower=outward(Rat(sqrtbox(point(r2)).l,D),True),
                      squared_distance_num=d2.numerator,squared_distance_den=d2.denominator,
                      max_ratio_num=C.numerator,max_ratio_den=C.denominator,
                      inradius_sq_num=r2.numerator,inradius_sq_den=r2.denominator))
                if mode=='grid' and div==8:
                    row=next(j for j in read(paths[-1])if int(j['family'])==family and j['b1']=='5' and j['b2']=='8')
                    assert abs(float(a)-float(row['peak_MNm']))<1.e-8
                    assert abs(float(c)-float(row['radius_pct'])/100)<1.e-9
            print(family,div,'gap',float(a),float(b),'radius %',float(100*c),float(100*d),
                  't',round(time.perf_counter()-start,2),flush=True)
    assert len(certs)==(2 if pilot else 26)
    for n,r in [('constants',info),('inclusion',certs),('enclosures',intervals),('errors',audit)]:
        write(dest/(n+'.csv'),r)
    state.write_text(json.dumps(dict(key=key,complete=True,config=spec,seconds=time.perf_counter()-start,
                date=datetime.now().astimezone().isoformat()),indent=2),encoding='utf8')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must remain enabled')
    known()
    if '--test' not in sys.argv:execute('--pilot'in sys.argv)

