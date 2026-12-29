from certificate import *
here=base/'results/continuation'
from itertools import product
def residual(bd):
    M=eye(5)[1:4].copy();M[:,0]=-bd.target
    return M
def series(A,P,k):
    n=len(A);v=bound(A)+bound(P)
    s=max(0,(v*8).bit_length()-BITS)
    assert v*8<=D*(1<<s)
    A=A/(1<<s);P=P/(1<<s)
    I=eye(n);X=[I]+[I*0]*k
    assert 2*D<8**51*math.factorial(51)
    for j in range(50,0,-1):
        X=[I+(A@X[0])/j]+[(A@X[i]+P@X[i-1])/j for i in range(1,k+1)]
    X=[z+Box(-1,1)for z in X]
    for _ in range(s):
        X=[sum((X[i]@X[j-i]for i in range(j+1)),I*0)for j in range(k+1)]
    return X
def terms(B,x,h,r,t,p):
    G=B.generator(x)
    E=boxes([[0]*5 for _ in range(5)])
    E[1,0]=E[4,3]=r/500
    X=series(G*h,E*h,p)
    y={(i,0):u for i,u in enumerate(X)}
    if t is not None:
        for l in range(1,p+1):
            X=[(G@X[0])*t/l]+[((G@X[i]+E@X[i-1])*t)/l for i in range(1,len(X)-1)]
            y.update({(i,l):u for i,u in enumerate(X)})
    hmax=h+t if t is not None else h
    M,J=exponential((G+E)*hmax,E*hmax)
    return y,M,J
def expansion(B,x,b,r,t,p):
    head,M0,J0=terms(B,x[0],point(2),r[0],None,p)
    mid,M1,J1=terms(B,x[1],b-2,r[1],t,p)
    tip,M2,J2=terms(B,x[2],65-b,r[2],t,p)
    w=M2[:,0];u=M1@w
    high=np.column_stack([J0@u,M0@(J1@w),M0@(M1@J2[:,0]),M0@u])
    t1=[(i,j,W[:,0])for (i,j),W in tip.items()]
    t2=[(a,c,i,j,M@v)for (a,c),M in mid.items() for i,j,v in t1 if a+c+i+j<=p]
    X={(m,a,i,c,j):N@w for (m,zero),N in head.items()for a,c,i,j,w in t2 if m+a+i+c+j<=p}
    low=np.zeros((5,4),dtype=object)
    signed={}
    for q,w in X.items():
        a=(*q[:3],q[3]+q[4])
        signed[a]=signed.get(a,0)+(w if q[4]%2==0 else -w)
        low[:,3]+=w
        for i in range(3):
            if q[i]:low[:,i]+=w*q[i]
    tail=high-low
    for i in range(5):
        for j in range(4):
            u=tail[i,j];assert u.u>=0
            tail[i,j]=Box(-u.u,u.u)
    return signed,tail
def toptip(B,x,b):
    w=boxes([1,0,0,0,0])
    for k,h in [(x[2],65-b),(x[1],b-2),(x[0],point(2))]:
        w=exponential(B.generator(k)*h)@w
    return w
def assess(B,x,b,r,t,p):
    C=residual(B)
    coeff,tail=expansion(B,x,b,r,t,p)
    keys=[tuple(int(i==j)for i in range(4))for j in range(3)]
    H=np.column_stack([coeff[q]for q in keys])
    R=matinv(C@H)
    M=R@C
    rem=M@tail
    left=eye(3)-M@H
    entry=np.array([[v.upper()for v in row]for row in rem],dtype=object)
    for i in range(3):
        for j in range(3):entry[i,j]+=left[i,j].upper()
    for ex,X in coeff.items():
        if ex in keys:continue
        weight=[w.upper()for w in M@X]
        if sum(ex[:3])==0:
            for i in range(3):entry[i,3]+=weight[i]
        else:
            for j in range(3):
                if ex[j]:
                    for i in range(3):entry[i,j]+=weight[i]*ex[j]
    rho=max(entry[:,:3].sum(axis=1));eta=max(entry[:,3])
    return M,rho,eta,entry
def cdata():
    row=next(q for q in read(base/'results/certificate/all/constants.csv')if q['family']=='80')
    B=Branch(row['EI_MNm2'],row['shear_MN'],[row['K11'],row['K12'],row['K22']])
    tab=read(base/'results/density/all/profiles.csv')
    assert all(Rat(r['interface_m'])==5+Rat(i,256)for i,r in enumerate(tab))
    vals=[boxes([r['k1'],r['k2'],r['k3']])for r in tab]
    return B,vals
def seed(vals,index):
    if index.denominator==1:return vals[int(index)]
    j=index.__floor__();w=point(index-j)
    return vals[j]*(one-w)+vals[j+1]*w
def segment(B,vals,l,u,p=4,factor=Rat(5,2)):
    mid=Rat(l+u,2)
    b=point(5+mid/256);h=point(Rat(u-l,512))
    x=np.array([k.mid()for k in seed(vals,mid)])
    delta=seed(vals,Rat(u))-seed(vals,Rat(l))
    r=np.array([dyadic((point(factor)*dyadic(k.upper())/2).u)for k in delta])
    assert all(v.l>0 for v in r)
    M,q,e,A=assess(B,x,b,r,h,p)
    return x,r,M,q,e,A
def test_series():
    B,v=cdata()
    x=v[192];b=point('5.75');r=boxes(['0.3','1.1','3.2']);h=point('0.007')
    coeff,tail=expansion(B,x,b,r,h,4)
    C=residual(B)
    z=boxes([0]*5)
    import random
    rng=random.Random(20261222)
    for t in [[1,1,1,1],[-1,-1,-1,-1],[0,0,0,0]]+[[Rat(rng.randint(-10,10),10) for i in range(4)]for k in range(8)]:
        y=x+r*boxes(t[:3]);a=b+h*point(t[-1])
        w=toptip(B,y,a)
        H=sum((u*point(math.prod(Rat(s)**j for s,j in zip(t,p)))for p,u in coeff.items()),z)
        err=w-H
        assert all(k.upper()<=m.u for k,m in zip(err,tail[:,3]))

        y0,_=B.error(y,a)
        assert all(j.l<=0<=j.u for j in y0-(C@w)/w[0])
    print('Compound series checked at both ends, at centre and at eight interior points',flush=True)
def verify(pilot=False):
    B,values=cdata()

    start=time.perf_counter();step=4;p=4;factor=Rat(5,2)
    dest=here/('pilot'if pilot else 'all');dest.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),base/'certificate.py',base/'enclosures.py',
           base/'results/certificate/all/constants.csv',base/'results/density/all/profiles.csv']
    inputs={p0.relative_to(base).as_posix():digest(p0)for p0 in files}
    spec=dict(deps=inputs,step=step,degree=p,factor=str(factor),bits=BITS,versions=[np.__version__,sys.version])
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    checkfile=dest/'completed.json';checkfile.write_text(json.dumps(dict(key=key,complete=False)),encoding='utf8')
    spans=[0,step,760,764]if pilot else range(0,768,step)
    rows=[];points=[];meet=[];last=None
    for l in spans:
        u=l+step
        x,r,M,q,e,A=segment(B,values,l,u,p,factor)
        low=x-r;high=x+r
        assert low[0].l>0 and low[1].l>high[0].u and low[2].l>high[1].u
        assert q+e<D and all(xx.l==xx.u for xx in [*x,*r])
        info=dict(start=l,end=u,start_m=5+l/256,end_m=5+u/256,
                  contraction_upper=outward(Rat(q,D),False),offset_upper=outward(Rat(e,D),False),
                  strict_margin=outward(Rat(D-q-e,D),True),contraction_num=q,offset_num=e)
        for a in range(3):
            info['centre'+str(a+1)]=float(x[a]);info['radius'+str(a+1)]=float(r[a])
            info['centre_num'+str(a+1)]=x[a].l;info['radius_num'+str(a+1)]=r[a].l
        rows.append(info)
        for j in range(l,u+1):
            b=point(5+Rat(j,256));v=values[j]
            d=[z.upper()for z in v-x]
            assert all(dx<rx.l for dx,rx in zip(d,r))
            w=toptip(B,v,b)
            step0=max(y.upper()for y in M@w)
            eps=Rat(step0,D-q)
            per=[eps*Rat(y.l,D)for y in r]
            assert all(Rat(delta,D)+err<Rat(ri.l,D)for delta,err,ri in zip(d,per,r))
            shift=max(err*D/(z.l-err*D)for z,err in zip(v,per))
            assert 0<=shift<Rat(1,10**7)
            points.append(dict(index=j,b_m=float(b),left=l,step_num=step0,
                      relative_error_bound=outward(shift,False,18),
                      **{'absolute_'+str(k+1):outward(t,False,17)for k,t in enumerate(per)}))
            if j==l and last is not None and j==last[0]:
                n0=last[1]
                a=min(Rat(ri.l-dx,D)-err for dx,err,ri in zip(d,n0,r))
                assert a>0
                meet.append(dict(index=j,b_m=float(b),inside_right_box_MN_m2=outward(a,True)))
            if j==u:last=(j,per)
        if len(rows)%16==0 or pilot:
            print(len(rows),'segments, worst q+e',max((w['contraction_num']+w['offset_num'])/D for w in rows),
                  'elapsed',round(time.perf_counter()-start,1),flush=True)
    if not pilot:
        assert rows[0]['start']==0 and rows[-1]['end']==768 and len(rows)==192
        assert all(a['end']==b['start']for a,b in zip(rows,rows[1:]))
        assert len(meet)==len(rows)-1 and len(set(r['index']for r in points))==769
    else:assert len(meet)==2
    for n,r in [('intervals',rows),('nodes',points),('junctions',meet)]:write(dest/(n+'.csv'),r)
    checkfile.write_text(json.dumps(dict(key=key,complete=True,cfg=spec,n=len(rows),n_junction=len(meet),
             n_nodes=len(set(r['index']for r in points)),date=datetime.now().astimezone().isoformat(),
             seconds=time.perf_counter()-start),indent=2),encoding='utf8')
    print('Largest relative node displacement bound',max(float(r['relative_error_bound'])for r in points))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    test_series()
    if '--test'not in sys.argv:verify('--pilot'in sys.argv)

