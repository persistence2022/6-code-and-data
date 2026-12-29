from branch_signs import *
from functools import lru_cache
def ratio_box(lo,hi,T,ref):

    a=fromfloat(ref)
    assert a>0
    def loc(v):
        return math.isqrt(v*D**2*a.denominator**2//(T*a.numerator)**2)
    return Box(loc(lo),loc(hi)+1)
def moment(data,blocks,T,ref):
    bounds=[peak2(data,rc)for rc in blocks]
    return ratio_box(max(q[0]for q in bounds),max(q[1]for q in bounds),T,ref)
def reduced_history(q,rectangles):
    S=1<<38
    query=[set(),set()]
    for a,b,c,d in rectangles:
        points=list(itertools.product((a,b),(c,d)))+[((a+b)//2,(c+d)//2)]
        for x,y in points:
            if x==y==0:continue
            k=int(abs(x)>abs(y))
            if k:x,y=y,x
            query[k].add((x*S)//y)
    def visit(data,qs):
        if not qs:return set()
        if len(data)<12:return set(data)
        l=qs[0];r=qs[-1]+1;m=l+r
        A=m*m;B=2*m*S;C=4*S*S
        a,b,c=max(data,key=lambda g:g[0]*A+g[1]*B+g[2]*C)
        def tangent(h):return (a*m*(4*h-m)+4*b*h*S+4*c*S*S-1)//4
        v=tangent(l);w=tangent(r)
        ll=l*l;lr=l*S;rr=r*r;rs=r*S;ss=S*S
        left=[(x,y,z)for x,y,z in data if x*ll+y*lr+z*ss>v or x*rr+y*rs+z*ss>w]
        if len(qs)<2 or len(left)<12:return set(left)

        import bisect
        i=bisect.bisect_right(qs,(l+r-1)//2)
        assert 0<i<len(qs)
        return visit(left,qs[:i])|visit(left,qs[i:])
    v=visit(q,sorted(query[0]))
    if query[1]:
        k=visit([(z,y,x)for x,y,z in q],sorted(query[1]))
        v.update((z,y,x)for x,y,z in k)
    if not any(query):v.add(q[0])
    assert v
    return sorted(v)
def all_directions(h,rows):
    q,den=gram(h)
    return reduced_history(q,rows),den*RS
def rectrow(r):
    return (r[0].l//STEP,-((-r[0].u)//STEP),r[1].l//STEP,-((-r[1].u)//STEP))
def reliable(v,margin):
    u=point(fromfloat(margin))
    a=one-(one-u)*v;b=(one+u)*v-one
    return min(a.l,b.l)
def outward_string(a,low):
    x=Rat(a,D)
    return ('-'+outward(-x,not low,15)) if x<0 else outward(x,low,15)
def fields(z,v):
    return {z+'_lo':outward_string(v.l,True),z+'_hi':outward_string(v.u,False)}
def best_head(x,t):
    y=x.signal.to_numpy(float)
    v=x.target_margin.iat[0];u=x.signal_margin.to_numpy(float)
    ref=np.r_[y,x.target.iat[0]]
    a=t[['d2p5','d6','target']].to_numpy()/ref
    g=np.r_[u,v]
    gap=np.minimum(1-a*(1-g),a*(1+g)-1).min(1)
    return int(gap.argmax()),float(gap.max())
class Deep:
    def __init__(self,cont):
        self.C=cont;self.roots=[]
    @lru_cache(None)
    def fixed(self,b):
        C=self.C;j=(b-5)*256;p=min(int(j//4),191)
        X,stats=C.B.root(b,seed(C.vals,j))
        spans=[p]
        if p>0 and b==5+Rat(p,64):spans.append(p-1)
        for i in spans:
            assert all(w.l>q.l and w.u<q.u for w,q in zip(X,C.span(i)))
        self.roots.append(dict(b_m=float(b),segment=p,**stats))
        G=[C.B.direct(k)for k in X]
        maps=[exponential(g/2)for g in G]
        W=C.W;values=[W[3]*3000]
        for i in range(130):
            z=Rat(i,2)
            if z<2:F=maps[0]
            elif z>=b:F=maps[2]
            elif z+Rat(1,2)<=b:F=maps[1]
            else:F=exponential(G[2]*point(z+Rat(1,2)-b))@exponential(G[1]*point(b-z))
            W=F@W
            values.append(W[3]*3000)
        assert len(values)==131 and all(u.l<=0<=u.u for u in W[2:].flat)

        local=direct_rows(C.B,C.W,b,X)
        for one0,q in zip(local.flat,np.array(values)[[5,12]].flat):
            assert one0.l<=q.u and one0.u>=q.l
        return tuple(rectrow(t)for t in values)
def prove(C,x,b,pp,tag):
    blocks=C.fixed(b)
    with np.load(pp,allow_pickle=False)as d:h=d['head']
    y=x.signal.to_numpy(float);target=x.target.iat[0]
    g=np.r_[x.signal_margin.to_numpy(float),x.target_margin.iat[0]]
    inputs=[];ranges=[]
    for i in range(3):
        data,T=all_directions(h[4*i:4*i+4],[blocks[5],blocks[12]]if i==0 else blocks);inputs.append(len(data))
        if i==0:
            for idx,ref in zip([5,12],y):ranges.append(moment(data,[blocks[idx]],T,ref))
        else:ranges.append(moment(data,blocks,T,target))
    assert len(ranges)==4
    top=Box(max(z.l for z in ranges[2:]),max(z.u for z in ranges[2:]))
    minimum=min(reliable(v,u)for v,u in zip([*ranges[:2],top],g))
    extra={}
    for label,r in zip(['signal2p5','signal6','pile17','pile18','target'],ranges+[top]):
        extra.update(fields(label,r))
    if minimum<0:return None
    return dict(**tag,witness_m=float(b),min_slack=outward_string(minimum,True),
             kept16=inputs[0],kept17=inputs[1],kept18=inputs[2],**extra)


def at_depth(C,z,p):
    B=C.B;w=C.W
    l=5+Rat(p,64);u=l+Rat(1,64)
    assert l>=z or u<=z
    lo=C.node(4*p);hi=C.node(4*p+4)
    x=np.array([either(a,b) for a,b in zip(lo,hi)])
    L=C.L[p];dx=[hull(L['k'+i+'_lower'],L['k'+i+'_upper'])for i in '123']
    E=B.direct(one)-B.direct(zero)
    def block(i,t):
        a,g=exponential(B.direct(x[i])*t,E*t)
        return a,g*dx[i]
    m,r=block(0,2);m=m@w;r=r@w
    if l>=z:
        a,g=block(1,point(z-2))
        return (a@r+g@m)[3]*3000
    b=hull(l,u)
    a,g=block(1,b-2)
    m,r=a@m,a@r+g@m
    a,g=block(2,point(z)-b)
    return (a@(r+(B.direct(x[1])-B.direct(x[2]))@m)+g@m)[3]*3000
@lru_cache(None)
def section(C,z,b):
    j=(b-5)*256
    if j.denominator==1:X=C.node(int(j))
    else:
        X,_=C.B.root(b,seed(C.vals,j))
        assert all(v.l>w.l and v.u<w.u for v,w in zip(X,C.span(int(j//4))))
    W=exponential(C.B.direct(X[0])*2)@C.W
    M=exponential(C.B.direct(X[1])*point(min(z,b)-2))@W
    if b<z:M=exponential(C.B.direct(X[2])*point(z-b))@M
    return M[3]*3000
@lru_cache(None)
def at_cell(C,z,p,l,r):
    d=dz(C,z,p)
    h=hull(0,r-l)
    a=section(C,z,l);b=section(C,z,r)
    left=a+d*h;right=b-d*h
    return rectrow(np.vectorize(meet,otypes=[object])(left,right))
dz=lru_cache(None)(at_depth)
def exclude(C,x,pp,tag,parts):
    with np.load(pp,allow_pickle=False)as d:h=d['head']
    stacks=[gram(h[4*k:4*k+4])for k in [1,2]]
    bank={}
    ref=x.target.iat[0];margin=point(fromfloat(x.target_margin.iat[0]))
    sections=[Rat(11,2),Rat(5),Rat(6)]
    def walk(l,r,p,n):
        for z in sections:
            op=at_cell(C,z,p,l,r)
            for pid,(q,den)in enumerate(stacks,17):
                if (pid,z) not in bank:
                    coarse=[at_cell(C,z,s,5+Rat(s,64),5+Rat(s+1,64))for s in range(192)]
                    bank[pid,z]=reduced_history(q,coarse)
                data=bank[pid,z] if n==0 else reduced_history(q,[op])
                T=den*RS
                rel=moment(data,[op],T,ref)
                gap=(one-margin)*rel-one
                if gap.l>0:
                    parts.append(dict(**tag,from_m=float(l),to_m=float(r),depth_m=float(z),pile=pid,splits=n,
                        **fields('ratio',rel),gap_min=outward_string(gap.l,True)))
                    return
        if n>=16:raise ArithmeticError('No lower bound obtained in '+str((tag,l,r)))
        m=(l+r)/2;walk(l,m,p,n+1);walk(m,r,p,n+1)
    a=len(parts)
    for p in range(192):walk(5+Rat(p,64),5+Rat(p+1,64),p,0)
    rows=parts[a:]
    assert rows[0]['from_m']==5 and rows[-1]['to_m']==8
    assert all(v['to_m']==w['from_m']for v,w in zip(rows,rows[1:]))
    return min(float(r['gap_min'])for r in rows)
def tests():
    c=Continuous();j=Deep(c);b=Rat(6121,1024)
    r=j.fixed(b)
    assert b==fromfloat(5.9775390625)

    k=np.array([density.match(float(b))])
    q,_=density.transfer(np.array([float(b)]),k,.5)
    diff=max(abs(float(u+v)/(2*RS)-w)for rec,m in zip(r,q[0]) for u,v,w in zip(rec[::2],rec[1::2],m))
    assert diff<1.e-5
    a=np.random.default_rng(20261223).normal(size=(4,1423))
    data,T=all_directions(a,r);allq,den=gram(a)
    for rc in r:
        low,high=peak2(data,rc)
        assert (low,high)==peak2(allq,rc)
        direct=max(m*p*p+n*p*s+k*s*s for m,n,k in allq for p,s in [((rc[0]+rc[1])//2,(rc[2]+rc[3])//2)])
        assert low<=direct<=high
    for p in (0,31,32,128,191):
        l=5+Rat(p,64);u=l+Rat(1,64);z=Rat(11,2)
        a=at_cell(c,z,p,l,u);bc=rectrow(section(c,z,(l+u)/2))
        assert all(v<=x<=y<=w for v,w,x,y in zip(a[::2],a[1::2],bc[::2],bc[1::2]))
    print('Full depth comparison',diff,'reciprocal charts and interior rows checked')
def audit(pilot):
    cfg=configure();units=inputs()
    target=obs/('target_pilot'if pilot else 'target')
    assert load_json(obs/'path/status.json')['complete']
    src=[home/k for k in ['branch_targets.py','branch_signs.py','cohorts.py','continuation.py','certificate.py','enclosures.py']]
    src+=[out/'compensation/all/derivative.csv',out/'density/all/profiles.csv',out/'certificate/all/constants.csv']
    src+=[obs/'signs/signs.csv',obs/'path/signs.csv',obs/'signs/cases.csv',obs/'path/parts.csv']
    src+=[branch/p for p in ['intervals.csv','nodes.csv','junctions.csv']]
    src+=[out/k/'all'/n for k in ['joint','interior_test']for n in ['decisions.csv','library.csv']]
    src+=[v[-1]for v in units]
    recorded=dict(core=cfg['key'],inputs={p.relative_to(home).as_posix():filehash(p)for p in src},coefficient_bits=SHIFT,path_bits=BITS)
    key=pipeline.checksum(recorded)
    if not pilot:
        a=load_json(obs/'target_pilot/status.json')
        assert a['complete'] and a['key']==key
    dump_json(target/'status.json',dict(complete=False,key=key,settings=recorded))
    if pilot:
        units=[v for v in units if (v[1].station.iat[0],v[0][-1])in [('APPS',7),('FXBS',6),('WCDS',5)]]
    units.sort(key=lambda a:(a[1].station.iat[0]!='APPS',a[0]))
    path=table(obs/'path/signs.csv').groupby(['mesh_m','event','b_m'])
    scan=table(obs/'signs/cases.csv')
    scan=scan[scan.layout=='2.5+6'].set_index(['mesh_m','event','b_m'])
    C=Continuous();j=Deep(C)
    cases=[];witness=[];parts=[]
    print('Full target test',len(units),stamp(),flush=True)
    for i,(k,r,x,t,pp)in enumerate(units):
        m,e,b=k
        tag=dict(mesh_m=m,event=e,group=r.group.iat[0],station=r.station.iat[0],b_m=b)
        lines=path.get_group(k)
        assert len(lines)==4
        prior=scan.loc[k]
        gap=None;support=None
        if (lines.conclusion=='excluded').any():
            conclusion='signal'
        elif int(prior.candidates)==0:
            gap=exclude(C,x,pp,tag,parts);conclusion='target'
        else:
            idx,slack=best_head(x,t)
            trials=[5+Rat(idx,256)]
            for v in lines.itertuples():
                if v.conclusion=='witness' and int(v.supported_nodes)==0:
                    trials.append(fromfloat(v.witness_m))
            for trial in trials:
                res=prove(j,x,trial,pp,tag)
                if res is not None:break
            if res is None:raise ArithmeticError('No witness for '+str(k))
            conclusion='fixed';witness.append(res);support=res['witness_m']
        cases.append(dict(**tag,state=prior.state,grid_success=int(prior.configured_coverage),result=conclusion,
                     continuous_success=int(conclusion=='fixed'),profile_m=support,minimum_target_excess=gap))
        if i%25==0 or pilot:print(i+1,len(witness),len(parts),len(j.roots),stamp(),flush=True)
    for label,v in [('cases',cases),('witnesses',witness),('target_lower',parts),('roots',j.roots)]:
        assert v
        output(target/(label+'.csv'),v)
    d=pd.DataFrame(cases)
    print(pd.crosstab([d.mesh_m,d.grid_success],d.result))
    if not pilot:
        assert len(d)==400 and d.groupby(['mesh_m','event']).size().eq(4).all()
        y=d.groupby(['mesh_m','event','station','group'],as_index=False)[['grid_success','continuous_success']].min()
        output(target/'events.csv',y)
    dump_json(target/'status.json',dict(key=key,settings=recorded,complete=True,finished=stamp()))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    if '--test'in sys.argv:tests()
    else:audit('--pilot'in sys.argv)

