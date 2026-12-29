from study import *
from enclosures import Box, point, boxes, one, zero, D, Rat, exponential, eye, BITS
from continuation import cdata, read, seed
from certificate import outward
import cohorts, density, itertools, math, sys
from functools import lru_cache
out=home/'results'
branch=out/'continuation/all'
obs=out/'paired_sensors'
signs=['LL','LH','HL','HH']
def hull(lo,hi):
    return Box(point(lo).l,point(hi).u)
def either(a,b):
    return Box(min(a.l,b.l),max(a.u,b.u))
def meet(a,b):
    return Box(max(a.l,b.l),min(a.u,b.u))
def fromfloat(t):
    return Rat(*float(t).as_integer_ratio())
def direct_rows(B,w,b,x):
    p=exponential(B.direct(x[0])*2)@w
    q=exponential(B.direct(x[1])*point('0.5'))@p
    if b>=6:t=exponential(B.direct(x[1])*4)@p
    else:
        t=exponential(B.direct(x[1])*point(b-2))@p
        t=exponential(B.direct(x[2])*point(6-b))@t
    return np.array([q[3],t[3]])*3000
def derivative(B,w,l,r,x,dx):
    E=B.direct(one)-B.direct(zero)
    def unit(k,t):
        p,g=exponential(B.direct(x[k])*t,E*t)
        return p,g*dx[k]
    f,df=unit(0,2);top=f@w;dt=df@w
    def upper(t):
        f,df=unit(1,t)
        return f@top,f@dt+df@top
    _,a=upper(point('0.5'))
    if l>=6:
        _,b=upper(4)
    else:
        assert r<=6
        e=hull(l,r)
        T,dT=upper(e-2)
        p,g=unit(2,6-e)
        b=p@(dT+(B.direct(x[1])-B.direct(x[2]))@T)+g@T
    return np.array([a[3],b[3]])*3000
class Continuous:
    def __init__(self):
        self.B,self.vals=cdata()
        a,c,d=self.B.H
        self.W=np.vstack([eye(2),-boxes([[a,c],[c,d]])])*boxes([1,6,one/500,one/3000])[:,None]
        self.S=read(branch/'intervals.csv')
        self.L=read(out/'compensation/all/derivative.csv')
        self.N={int(q['index']):q for q in read(branch/'nodes.csv')}
        assert (len(self.S),len(self.L),len(self.N))==(192,192,769)
        self.points={};self.derivs={};self.solve=[]
    def span(self,p):
        row=self.S[p]
        assert int(row['start'])==4*p and int(row['end'])==4*p+4
        assert int(row['contraction_num'])+int(row['offset_num'])<D
        def lim(j):
            u=int(row['centre_num'+j]);v=int(row['radius_num'+j])
            return Box(u-v,u+v)
        return np.array([lim(j)for j in '123'],dtype=object)
    def slopes(self,p):
        if p in self.derivs:return self.derivs[p]
        q=self.L[p];l=5+Rat(p,64);r=5+Rat(p+1,64)
        assert Rat(q['lower_b_m'])==l and Rat(q['upper_b_m'])==r
        vals=[hull(q['k'+j+'_lower'],q['k'+j+'_upper'])for j in '123']
        assert vals[0].u<0<min(v.l for v in vals[1:])

        lo=self.node(4*p);hi=self.node(4*p+4)
        x=np.array([either(v,y)for v,y in zip(lo,hi)])
        Y=self.span(p)
        assert all(v.l>=y.l and v.u<=y.u for v,y in zip(x,Y))
        self.derivs[p]=derivative(self.B,self.W,l,r,x,vals)
        return self.derivs[p]
    def node(self,j):
        q=self.N[j]
        assert Rat(q['b_m'])==5+Rat(int(j),256)
        return np.array([v+hull(-Rat(q['absolute_'+str(i+1)]),Rat(q['absolute_'+str(i+1)])) for i,v in enumerate(self.vals[j])])
    def rows(self,b):
        if b in self.points:return self.points[b]
        j=(b-5)*256
        if j.denominator==1:
            x=self.node(int(j))
        else:
            x,stats=self.B.root(b,seed(self.vals,j))
            p=int(j//4);box=self.span(p)
            assert all(v.l>h.l and v.u<h.u for v,h in zip(x,box))
            self.solve.append(dict(b_m=float(b),segment=p,**stats))
        self.points[b]=direct_rows(self.B,self.W,b,x)
        return self.points[b]
    def enclose(self,l,r,p):
        assert 5+Rat(p,64)<=l<r<=5+Rat(p+1,64)
        h=hull(0,r-l);dr=self.slopes(p)
        left=self.rows(l)+dr*h
        right=self.rows(r)-dr*h
        res=np.vectorize(meet,otypes=[object])(left,right)
        for w,v in zip(res.flat,self.rows(l).flat):
            assert w.l<=v.u and v.l<=w.u
        return res
def test_operators():
    C=Continuous()
    idx=np.array([0,1,4,127,253,255,256,257,390,502,704,768])
    bs=5+idx/256.
    ref,H=density.transfer(bs,np.array([C.vals[i].astype(float)for i in idx]),.5)
    err=[]
    for j,i in enumerate(idx):
        b=fromfloat(bs[j])
        v=C.rows(b).astype(float)
        err.append(float(abs(v-ref[j,[5,12]]).max()))
    print('Row differences',max(err))
    assert max(err)<1e-5
    for p in [0,18,63,64,121,191]:
        l=5+Rat(p,64);u=l+Rat(1,64);e=C.enclose(l,u,p)
        for step in [1,2,3,4,7]:
            b=l+Rat(step,512)
            test=C.rows(b)
            assert all(m.l<=w.l<=w.u<=m.u for m,w in zip(e.flat,test.flat))
        print(p,'row span',[(a.u-a.l)/D for a in e.flat],'slope',[(round(a.l/D,2),round(a.u/D,2))for a in C.slopes(p).flat])
    print(len(C.solve),'new strict inclusions')



SHIFT=62;RS=1<<SHIFT;STEP=D//RS
RATIO=[(5,6),(-7,-3)]
def reduce_coeff(rows):
    result=[]
    for j,(v,w)in enumerate(rows):
        a,b=v.l//STEP,-((-v.u)//STEP)
        c,d=w.l//STEP,-((-w.u)//STEP)
        p,q=RATIO[j]
        assert a<=b and c<=d<0
        assert all(q*t<=64*u<=p*t for u,t in itertools.product((a,b),(c,d)))
        result.append((a,b,c,d))
    return result
@lru_cache(None)
def node(C,x):
    return reduce_coeff(C.rows(x))
@lru_cache(None)
def cell(C,p,l,r):
    return reduce_coeff(C.enclose(l,r,p))
def gram(h):
    ratios=[float(x).as_integer_ratio()for x in h.ravel()]
    den=max(b for a,b in ratios)
    vals=[a*(den//b)for a,b in ratios]
    n=h.shape[1];assert len(vals)==4*n
    return [(u*u+v*v,2*(u*r+v*s),r*r+s*s) for u,r,v,s in
        zip(vals[:n],vals[n:2*n],vals[2*n:3*n],vals[3*n:],strict=True)],den
def prune(data,lo,hi):
    def select(group,l,r,w,depth):
        m=l+r
        a,b,c=max(group,key=lambda z:z[0]*m*m+z[1]*m*2*w+z[2]*4*w*w)

        def tangent(h):return a*m*(4*h-m)+4*b*h*w+4*c*w*w
        s=tangent(l);t=tangent(r)
        left=l*l;right=r*r;v=l*w;u=r*w;ww=w*w
        keep=[(A,B,C)for A,B,C in group if 4*(A*left+B*v+C*ww)>=s or 4*(A*right+B*u+C*ww)>=t]
        assert keep
        if len(keep)<14 or depth==0:return set(keep)
        return select(keep,2*l,m,2*w,depth-1)|select(keep,m,2*r,2*w,depth-1)
    return sorted(select(data,lo,hi,64,5))
def peak2(data,rc):
    a,b,c,d=rc
    x=(a+b)//2;y=(c+d)//2
    xx=x*x;xy=x*y;yy=y*y
    A,B,C=max(data,key=lambda z:z[0]*xx+z[1]*xy+z[2]*yy)
    s=2*A*x+B*y;t=B*x+2*C*y
    lower=max(0,A*xx+B*xy+C*yy+min(s*(a-x),s*(b-x))+min(t*(c-y),t*(d-y)))
    limit=0
    for p,q in itertools.product((a,b),(c,d)):
        pp=p*p;pq=p*q;qq=q*q
        limit=max(limit,max(m*pp+n*pq+k*qq for m,n,k in data))
    assert 0<=lower<=limit
    return lower,limit
class Peak:
    def __init__(self,head,actual,u):
        allq,T=gram(head)
        self.N=len(allq)
        assert self.N==head.shape[1]
        self.scale=T*RS
        self.data=[prune(allq,*i)for i in RATIO]
        self.bounds=[]
        for q,v in zip(actual,u):
            assert q>0 and 0<=v<1
            low=(fromfloat(q)*self.scale/(1-fromfloat(v)))**2
            high=(fromfloat(q)*self.scale/(1+fromfloat(v)))**2
            self.bounds.append((low.__floor__(),high.__ceil__()))
        self.store={}
    def state(self,band):
        key=tuple(band)
        if key not in self.store:
            v=[]
            for b,a,(L,H)in zip(band,self.data,self.bounds):
                lo,hi=peak2(a,b)
                v.append((1 if hi<=L else -1 if lo>L else 0,1 if lo>=H else -1 if hi<H else 0))
            self.store[key]=v
        return self.store[key]
    def flags(self,box,side):
        return [v[int(s=='H')]for v,s in zip(self.state(box),side)]
def test_peak():
    rng=np.random.default_rng(20261223)
    counts=0
    for k in [1,100,2500]:
        h=rng.normal(size=(4,k));h[1::2]*=.12
        allq,T=gram(h)
        for j,(a,b)in enumerate(RATIO):
            kept=prune(allq,a,b)
            for el in range(41):
                m=-512;w=-8*a-el*(b-a)*8//40
                x=(w,w,m,m)
                y=peak2(kept,x)
                truth=max(u*w*w+v*w*m+l*m*m for u,v,l in allq)
                assert y==(truth,truth)
                if 10<=el<30:
                    lo,hi=peak2(kept,(w-1,w+3,m-1,m+3))
                    for s in range(w-1,w+4):
                        for t in range(m-1,m+4):
                            best=max(u*s*s+v*s*t+l*t*t for u,v,l in allq)
                            assert lo<=best<=hi
                            counts+=1
    print('Exact interior peak checks',counts)
def classify(C,P,side,guess):
    for b in guess:
        if min(P.flags(node(C,b),side))==1:return 'witness',b,[]
    leaves=[]
    def walk(p,l,r,n):
        state=P.flags(cell(C,p,l,r),side)
        if -1 in state:
            leaves.append((p,l,r,n,1+state.index(-1)))
            return None
        m=(l+r)/2
        if min(P.flags(node(C,m),side))==1:return m
        if n==16:
            leaves.append((p,l,r,n,0))
            return None
        b=walk(p,l,m,n+1)
        return b if b is not None else walk(p,m,r,n+1)
    for p in range(192):
        value=walk(p,5+Rat(p,64),5+Rat(p+1,64),0)
        if value is not None:return 'witness',value,[]
    assert leaves[0][1]==5 and leaves[-1][2]==8 and all(a[2]==b[1]for a,b in zip(leaves,leaves[1:]))
    return ('excluded' if all(x[4]for x in leaves)else 'unresolved'),None,leaves
def pick(key,grp):
    m,e,b=key
    if b in (6,7):d=out/'interior'/('all' if m==.5 else 'fine')
    elif m==.25:d=out/'fine'
    elif grp in ('dates','new'):d=out/grp
    else:d=home/'production/results/main'
    return cohorts.history(d,'P80d'+str(int(b)),e)
def inputs():
    S=table(obs/'signs/signs.csv')
    R=S[(S.group!='development')&(S.layout=='2.5+6')]
    dec=pd.concat([table(out/t/'all/decisions.csv')for t in ('joint','interior_test')])
    lib=pd.concat([table(out/t/'all/library.csv')for t in ('joint','interior_test')])
    keys=['mesh_m','event','b_m']
    a=R.groupby(keys);d=dec.groupby(keys);g=lib.groupby(keys)
    units=[]
    for key,r in a:
        x=d.get_group(key).sort_values('depth_m').iloc[:2]
        t=g.get_group(key).sort_values('interface_m')
        pp=pick(key,r.group.iat[0])
        assert len(t)==769 and tuple(x.depth_m)==(2.5,6.)and len(r)==4
        units.append((key,r,x,t,pp))
    assert len(units)==400
    return units
def solution(C,unit,seq,detail,trace):
    key,r,x,t,pp=unit
    m,e,b=key
    with np.load(pp,allow_pickle=False)as data:
        h=data['head'][:4];truth=data['pile_depth_MNm'][0,[int(2.5/m),int(6/m)]]
    y=x.signal.to_numpy();tol=x.signal_margin.to_numpy()
    assert np.array_equal(y,truth)
    P=Peak(h,y,tol)
    mat=t[['d2p5','d6']].to_numpy()
    base=dict(mesh_m=m,event=e,b_m=b,station=r.station.iat[0],group=r.group.iat[0])
    check=0.

    for k in (0,256,768):
        row=C.rows(5+Rat(k,256)).astype(float)
        value=np.hypot(row@h[:2],row@h[2:]).max(axis=1)
        check=max(check,float(abs(value/mat[k]-1).max()))
    assert check<1e-7
    for sign in signs:
        prior=r[r.side==sign].iloc[0]
        delta=np.array([1 if c=='H'else -1 for c in sign])
        merit=((mat/y-1)*delta+mat/y*tol).min(axis=1)

        ids=[int(np.argmax(merit)),0,768,256]
        guess=list(dict.fromkeys(5+Rat(i,256)for i in ids))
        state,point0,leaves=classify(C,P,sign,guess)
        seq.append(dict(**base,side=sign,supported_nodes=prior.all_targets,
            target_supported_nodes=prior.candidates,conclusion=state,
            witness_m=float(point0)if point0 is not None else None,
            leaves=len(leaves),max_split=max([v[3]for v in leaves],default=0),
            open_parts=sum(v[4]==0 for v in leaves)))
        for p,l,u,n,k in leaves:
            detail.append(dict(**base,side=sign,segment=p,from_m=float(l),to_m=float(u),splits=n,axis=k))
    trace.append(dict(**base,n_samples=P.N,kept_2p5=len(P.data[0]),kept_6=len(P.data[1]),trace_digest=filehash(pp),
        numerical_relative_check=check,interval_tests=len(P.store)))
def run(pilot):
    cfg=configure()
    place=obs/('path_pilot'if pilot else 'path')
    units=inputs()
    deps=[branch/p for p in ['intervals.csv','nodes.csv','junctions.csv']]
    deps+=[out/'compensation/all/derivative.csv',out/'density/all/profiles.csv',out/'certificate/all/constants.csv',obs/'signs/signs.csv']
    deps+=[out/k/'all'/n for k in ['joint','interior_test']for n in ['decisions.csv','library.csv']]
    deps+=[home/k for k in ['branch_signs.py','cohorts.py','continuation.py','certificate.py','enclosures.py']]
    deps+=[v[-1]for v in units]
    assert len(set(deps))==len(deps)
    for k in [branch/'completed.json',out/'compensation/all/completed.json',obs/'signs/status.json']:
        assert load_json(k)['complete']
    recorded=dict(core=cfg['key'],inputs={p.relative_to(home).as_posix():filehash(p)for p in deps},
                  max_subdivision=16,coefficient_bits=SHIFT,path_bits=BITS,sample='nondevelopment')
    key=pipeline.checksum(recorded)
    if not pilot:
        prior=load_json(obs/'path_pilot/status.json')
        assert prior['complete']and prior['key']==key
    dump_json(place/'status.json',dict(complete=False,key=key,settings=recorded))
    if pilot:
        selected=[('FXBS',6),('TUWZ',8),('WCDS',5)]
        units=[a for a in units if (a[1].station.iat[0],a[0][-1])in selected]
        assert len(units)>=6
    print('Continuous path checks',len(units),stamp(),flush=True)
    units.sort(key=lambda a:(int(a[1].all_targets.min())!=0,a[0]))
    C=Continuous();seq=[];detail=[];trace=[]
    for i,unit in enumerate(units):
        solution(C,unit,seq,detail,trace)
        if i%20==0 or pilot:print(i+1,len(C.points),len(C.solve),len(detail),stamp(),flush=True)
    for name,rows in [('signs',seq),('parts',detail),('motions',trace)]:
        assert rows
        output(place/(name+'.csv'),rows)
    if C.solve:output(place/'refined_roots.csv',C.solve)
    used=[]
    for b,rows in sorted(C.points.items()):
        rec=dict(b_m=float(b))
        for j,v in enumerate(rows.flat):
            rec['lo'+str(j)]=v.l;rec['hi'+str(j)]=v.u
        used.append(rec)
    output(place/'recovery_rows.csv',used)
    deriv=[]
    for p,w in sorted(C.derivs.items()):
        rec=dict(segment=p,lo_m=5+p/64,hi_m=5+(p+1)/64)
        for j,v in enumerate(w.flat):
            rec['lo'+str(j)]=v.l;rec['hi'+str(j)]=v.u
        deriv.append(rec)
    output(place/'derivatives.csv',deriv)
    print(pd.crosstab([pd.DataFrame(seq).mesh_m,pd.DataFrame(seq).supported_nodes.gt(0)],pd.DataFrame(seq).conclusion))
    assert len(seq)==4*len(units)
    dump_json(place/'status.json',dict(complete=True,key=key,settings=recorded,finished=stamp(),refined=len(C.solve)))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    if '--test'in sys.argv:test_peak();test_operators()
    else:run('--pilot'in sys.argv)

