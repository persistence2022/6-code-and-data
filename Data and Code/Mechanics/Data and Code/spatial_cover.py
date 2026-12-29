from branch_targets import *
import gzip,csv,io
from functools import lru_cache
def mat2(A):
    a,b=A[0];c,d=A[1];t=a*d-b*c
    assert t.l>0 or t.u<0
    return np.array([[d,-b],[-c,a]])/t
def outward_row(values):
    return tuple(rectrow(r) for r in values)
def transfer(C,l,u,X,dx=None):
    B=C.B
    derivative=dx is not None
    G=[B.direct(k) for k in X]
    ds=point('0.5')
    if derivative:
        dr=B.direct(one)-B.direct(zero)
        def exp(i,h):
            A,H=exponential(G[i]*h,dr*h)
            return A,H*dx[i]
        def combine(Y,Z):
            A,g=Y;M,r=Z
            return A@M,A@r+g@M
        state=C.W,C.W*0
    else:
        def exp(i,h):return exponential(G[i]*h)
        def combine(Y,Z):return Y@Z
        state=C.W
    def row(w):
        val=w[1]if derivative else w
        return val[3]*3000
    one_step=[exp(j,ds)for j in range(3)]
    vals=[row(state)]
    for j in range(26):
        a=Rat(j,2);z=a+Rat(1,2)
        if z<=2:state=combine(one_step[0],state)
        elif z<=l:state=combine(one_step[1],state)
        elif a>=u:state=combine(one_step[2],state)
        else:
            assert a<=l<=u<=z
            b=hull(l,u)
            state=combine(exp(1,b-point(a)),state)
            if derivative:

                W,dW=state
                state=W,dW+(G[1]-G[2])@W
            state=combine(exp(2,point(z)-b),state)
        vals.append(row(state))


    E=exp(2,-ds)
    @lru_cache(None)
    def step(j):
        if j==0:return (eye(4),eye(4)*0)if derivative else eye(4)
        if j==1:return E
        a=j//2
        return combine(step(a),step(j-a))
    if derivative:
        A,g=step(104);T=mat2(A[:2,:2])
        M,r=state
        Y=T@M[:2]
        fixed=Y,T@(r[:2]-g[:2,:2]@Y)
    else:
        A=step(104)
        fixed=mat2(A[:2,:2])@state[:2]
    for j in range(104,-1,-1):
        if derivative:
            m,r=step(j);Z=m[:,:2],r[:,:2]
        else:Z=step(j)[:,:2]
        v=row(combine(Z,fixed))
        if j==104:
            assert all(r.l<=q.u and q.l<=r.u for r,q in zip(v,vals[26]))
        else:vals.append(v)
    assert len(vals)==131 and all(v.l==v.u==0 for v in vals[-1])
    step.cache_clear()
    return vals
def drow(C,p):
    x=C.node(p*4);y=C.node(p*4+4)
    X=np.array([either(q,r)for q,r in zip(x,y)])
    proof=C.span(p)
    assert all(q.l>=r.l and q.u<=r.u for q,r in zip(X,proof))
    a=C.L[p];l=5+Rat(p,64);u=l+Rat(1,64)
    assert Rat(a['lower_b_m'])==l and Rat(a['upper_b_m'])==u
    dx=[hull(a['k'+j+'_lower'],a['k'+j+'_upper'])for j in '123']
    assert dx[0].u<0<min(t.l for t in dx[1:])
    return transfer(C,l,u,X,dx)
def row_node(C,j):
    b=5+Rat(j,256)
    return transfer(C,b,b,C.node(j))
def test():
    C=Continuous()
    for p in [0,31,32,64,103,127,191]:
        l=5+Rat(p,64);s=drow(C,p)
        a=row_node(C,p*4);b=row_node(C,p*4+4)
        assert all(v.l<=y.u and v.u>=y.l for y,v in zip(C.slopes(p).flat,np.array(s)[[5,12]].flat))
        for j in [1,2,3]:
            v=row_node(C,p*4+j)
            for m,w,x,g in zip(a,b,v,s):
                for i in range(2):
                    c=m[i]+g[i]*j/256;d=w[i]-g[i]*(4-j)/256
                    assert x[i].l<=min(c.u,d.u) and x[i].u>=max(c.l,d.l)
        x,y=density.transfer(np.array([float(l)]),np.array([density.match(float(l))]),.25)
        error=abs(np.array(a,dtype=float)-x[0,::2]).max()
        assert error<1.e-5
        print('Derivative',p,'error',error,'max width',max((v.u-v.l)/D for q in a for v in q),
              'max slope',max(v.upper()/D for q in s for v in q),flush=True)
        if p in (0,191):print('row ranges',[(j,[round(t.upper()/D/128,3)for t in s[j]],[round(float(t),3)for t in a[j]]) for j in (0,5,10,12,16,17,21,26,27,30,38,55,85,110,125)])
def pbox(X,Y,S,h):
    assert h>0
    p=h.numerator;q=h.denominator
    r=[]
    for d in (0,2):
        l=min(0,S[d]*p//q);u=max(0,-((-S[d+1]*p)//q))
        a=max(X[d]+l,Y[d]-u);b=min(X[d+1]+u,Y[d+1]-l)
        assert a<=b
        r.extend((a,b))
    return tuple(r)
def vertices(row):
    return tuple(itertools.product(row[:2],row[2:]))
def det(x,y):return x[0]*y[1]-y[0]*x[1]
def basis(rows):
    for i,j in [(0,19),(0,13),(12,20),(0,22)]:
        A=vertices(rows[i]);B=vertices(rows[j])
        v=[det(a,b)for a in A for b in B]
        m=max(min(v),-max(v))
        if m>0:yield A,B,m,i,j
def inside(v,a,b,d):


    return all(max(abs(det(r,w))for w in a)+max(abs(det(r,w))for w in b)<=d for r in vertices(v))
def keep(r):
    bs=list(basis(r))
    active={0,19,13,12,20,22}
    for i,x in enumerate(r):
        if i not in active and not any(inside(x,a,b,t)for a,b,t,_,_ in bs):active.add(i)
    assert 5 in active or any(inside(r[5],a,b,t)for a,b,t,_,_ in bs)
    return sorted(active)
def writer(where,name,d):
    x=io.StringIO()
    w=csv.writer(x,lineterminator='\n')
    w.writerow(['index','depth_index','u_lo','u_hi','beta_lo','beta_hi'])
    for k in sorted(d):
        for z,row in enumerate(d[k]):w.writerow((k,z,*row))
    t=where/(name+'.csv.gz')
    with t.with_suffix('.part').open('wb')as f:
        with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=5)as fp:
            fp.write(x.getvalue().encode('ascii'))
    t.with_suffix('.part').replace(t)
    return filehash(t)
def load_rows(place,name):
    d={}
    with gzip.open(place/(name+'.csv.gz'),'rt',encoding='ascii')as f:
        t=csv.reader(f);next(t)
        for r in t:
            i,j,a,b,c,e=map(int,r)
            v=d.setdefault(i,[])
            assert len(v)==j and a<=b and c<=e
            v.append((a,b,c,e))
    assert all(len(v)==131 for v in d.values())
    return d
def inputs_geometry():
    return [home/t for t in ['spatial_cover.py','branch_targets.py','branch_signs.py','continuation.py','certificate.py','enclosures.py']]+[out/'compensation/all/derivative.csv',out/'density/all/profiles.csv',out/'certificate/all/constants.csv']+[branch/p for p in ['intervals.csv','nodes.csv','junctions.csv']]
def main(pilot=False):
    cfg=configure()
    base=obs/('spans_pilot'if pilot else 'spans')
    base.mkdir(exist_ok=True)
    src=inputs_geometry()
    setup=dict(core=cfg['key'],inputs={p.relative_to(home).as_posix():filehash(p)for p in src},depths=131,match_m=13,
                 scale=RS,parameter_bits=BITS)
    key=pipeline.checksum(setup)
    if not pilot:
        status=load_json(obs/'spans_pilot/status.json')
        assert status['complete']and status['key']==key
    dump_json(base/'status.json',dict(complete=False,setup=setup,key=key))
    C=Continuous()
    rows={};slopes={};active=[];detail=[]
    for p in ([0,31,32,63,104,127,190,191]if pilot else range(192)):
        if p%16==0 or pilot:print('Spatial enclosures',p,stamp(),flush=True)
        for j in range(4*p,4*p+5):
            if j not in rows:rows[j]=outward_row(row_node(C,j))
        slopes[p]=outward_row(drow(C,p))
        band=[pbox(x,y,s,Rat(1,64))for x,y,s in zip(rows[p*4],rows[p*4+4],slopes[p])]
        z=keep(band)
        worst=0.;act=0
        for j in range(4*p,4*p+5):
            for v,(a,b,c,d) in zip(rows[j],band):
                assert a<=v[1] and v[0]<=b and c<=v[3] and v[2]<=d
            for i,r in enumerate(rows[j]):
                act=max(act,r[1]-r[0],r[3]-r[2])


        ids=np.arange(p*4,p*4+5)
        ks=np.array([C.vals[i].astype(float)for i in ids])
        alt,H=density.transfer(5+ids/256,ks,.25)
        gaps=[]
        for j,r in zip(ids,alt[:,::2]):
            sampled=np.array(rows[j],float)/RS
            gaps.append(np.maximum(np.maximum(sampled[:,::2]-r,r-sampled[:,1::2]),0.).max())
        worst=max(gaps)
        assert worst<1.e-5
        active.append(dict(index=p,from_m=5+p/64,to_m=5+(p+1)/64,n_retained=len(z),
                           depth_indices=' '.join(map(str,z))))
        detail.append(dict(index=p,kept=len(z),max_double_gap=worst,max_node_width=act/RS,
                     max_width_u=max(r[1]-r[0]for r in band)/RS,max_width_beta=max(r[3]-r[2]for r in band)/RS))
    a=writer(base,'operators',rows);b=writer(base,'derivatives',slopes)
    assert all(tuple(v)==rows[j]for j,v in load_rows(base,'operators').items())
    assert all(tuple(v)==slopes[j]for j,v in load_rows(base,'derivatives').items())
    output(base/'active.csv',active)
    r=output(base/'quality.csv',detail)
    print('Retained depth range',r.kept.min(),r.kept.max(),'numerical check',r.max_double_gap.max(),
          'node width',r.max_node_width.max(),flush=True)
    assert len(slopes)==len(active) and all(6<=len(z['depth_indices'].split())<=131 for z in active)
    if not pilot:assert len(rows)==769 and len(slopes)==192
    dump_json(base/'status.json',dict(complete=True,setup=setup,key=key,operators=a,derivatives=b,finished=stamp()))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    if '--test' in sys.argv:test()
    else:main('--pilot'in sys.argv)

