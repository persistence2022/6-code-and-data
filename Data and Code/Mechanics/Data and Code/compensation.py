from continuation import *
import functools
from scipy.linalg import expm
where=base/'results/compensation'
def db_series(B,x,b,r,t,p):
    head,M0,_=terms(B,x[0],point(2),r[0],None,p)
    mid,M1,_=terms(B,x[1],b-2,r[1],t,p)
    tip,M2,_=terms(B,x[2],65-b,r[2],t,p)
    w=M2[:,0];u=M1@w
    high=(M0@(B.generator(x[1]+r[1])@u + M1@(B.generator(x[2]+r[2])@w)))*t
    accum={}
    low=boxes([0]*5)
    for (c,d),P2 in tip.items():
        for (a,e),P1 in mid.items():
            if c+d+a+e>p or d+e==0:continue
            v=P1@P2[:,0]
            for (m,_),P0 in head.items():
                if c+d+a+e+m>p:continue
                term=(P0@v)*(d+e)
                low+=term
                key=(m,a,c,d+e-1)
                accum[key]=accum.get(key,0)+(term if d%2==0 else -term)
    tail=high-low
    assert all(x.u>=0 for x in tail)
    return accum,np.array([Box(-v.u,v.u)for v in tail])
def signed(x,lower):
    if x<0:return '-'+outward(-x,not lower,10)
    return outward(x,lower,10)
def derivative(B,v,l,u):
    x,r,M,q,e,A=segment(B,v,l,u)
    b=point(5+Rat(l+u,512));t=point(Rat(u-l,512))
    assert q+e<D
    terms0,tail=db_series(B,x,b,r,t,4)
    g=M@terms0.pop((0,0,0,0))
    rr=np.array([w.upper() for w in M@tail],dtype=object)
    for h in terms0.values():rr+=np.array([w.upper()for w in M@h],dtype=object)

    m0=max(y.upper()for y in g)
    eta=Rat(max(rr)*D+q*m0,D*(D-q))
    data=dict(left_index=l,right_index=u,lower_b_m=float(b-t),upper_b_m=float(b+t),
              rho_num=q,offset_num=e,derivative_error=outward(eta,False))
    for i in range(3):
        k='k'+str(i+1)
        a=Rat(r[i].l,t.l)
        lo=a*(-Rat(g[i].u,D)-eta);hi=a*(-Rat(g[i].l,D)+eta)
        data[k+'_lower']=signed(lo,True)
        data[k+'_upper']=signed(hi,False)
        data[k+'_centre_estimate']=float(a)*(-float(g[i]))
        data[k+'_sign']=1 if lo>0 else (-1 if hi<0 else 0)
    return data
def identity():


    B,_=cdata()
    src=[q for q in read(main/'profiles.csv') if q['family']=='80']
    values=[]
    import sys
    sys.path.insert(0,str(base/'src'))
    import pile
    for q in src:
        k=boxes([q['k1'],q['k2'],q['k3']]);b=point(q['interface_m'])
        H=boxes([1,0,0,0,0])
        M=[];G=[]
        for i,h in enumerate([point(2),b-2,65-b]):
            G.append(B.generator(k[i]))
            M.append(exponential(G[-1]*h))
        w=M[1]@(M[2]@H);y=M[0]@w
        db=M[0]@(M[1]@((G[1]-G[2])@(M[2]@H)))
        tb=(db[1:4]-(y[1:4]/y[0])*db[0])/y[0]
        _,J=B.error(k,b)
        val=-np.linalg.solve(J.astype(float),tb.astype(float))
        r=pile.recovery(k.astype(float),float(b),.125)
        s,v=np.polynomial.legendre.leggauss(6)
        j=[0,16,round(float(b)*8),520]
        L=[]
        for ip,(l,u) in enumerate(zip(j,j[1:])):
            a=0.
            for x,wt in zip((s+1)/16,v/16):
                y0=np.einsum('k,ikp->ip',pile.propag(float(k[ip]),float(x))[0],r[l:u])
                a=a+wt*(y0.T@y0)
            L.append(a[[0,0,1],[0,1,1]])
        ub=r[j[2],0,:]
        target=(float(k[2])-float(k[1]))*np.outer(ub,ub)[[0,0,1],[0,1,1]]
        ident=np.column_stack(L)
        z0=np.linalg.solve(ident,target)
        err=max(abs(z0/val-1));rel=np.linalg.norm(ident@val-target)/np.linalg.norm(target)
        assert err<1.e-7 and rel<1.e-7
        values.append(dict(interface_m=float(b),d1=val[0],d2=val[1],d3=val[2],g1=z0[0],g2=z0[1],g3=z0[2],
              virtual_relative=err,force_residual=rel,
              term1=L[0][0]*z0[0],term2=L[1][0]*z0[1],term3=L[2][0]*z0[2],interface_term=-target[0]))
    return values
def test():
    B,v=cdata();s=derivative(B,v,380,384)
    w=identity()
    print('Independent virtual work',max(x['virtual_relative']for x in w))
    print('Centre interval',[(s['k%d_lower'%i],s['k%d_upper'%i])for i in [1,2,3]])
def run(pilot=False):
    B,v=cdata()
    dest=where/('pilot'if pilot else 'all')
    dest.mkdir(parents=True,exist_ok=True)
    other=base/'results/continuation/all'
    src=[Path(__file__),base/'certificate.py',base/'enclosures.py',base/'continuation.py',base/'src/pile.py',
         base/'results/certificate/all/constants.csv',base/'results/density/all/profiles.csv',main/'profiles.csv',other/'intervals.csv']
    meta=json.loads((other/'completed.json').read_text(encoding='utf8'))
    assert meta['complete'] and meta['n']==192
    spec=dict(files={p.relative_to(base).as_posix():digest(p)for p in src},parent=meta['key'],versions=[sys.version,np.__version__])
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    flag=dest/'completed.json'
    flag.write_text(json.dumps(dict(key=key,complete=False)),encoding='utf8')
    data=read(src[-1])
    if pilot:data=data[:2]+data[-2:]
    t=time.perf_counter();log=[]
    for q in data:
        d=derivative(B,v,int(q['start']),int(q['end']))
        assert d['rho_num']==int(q['contraction_num']) and d['offset_num']==int(q['offset_num'])
        log.append(d)
        if len(log)%16==0:print('Segments',len(log),round(time.perf_counter()-t,1),flush=True)
    write(dest/'derivative.csv',log)
    g=identity()
    for row in g:
        for q in log:
            if q['lower_b_m']<=row['interface_m']<=q['upper_b_m']:
                for i in range(1,4):
                    assert float(q['k%d_lower'%i])<row['d%d'%i]<float(q['k%d_upper'%i])
    write(dest/'balance.csv',g)
    for i in range(1,4):print('k',i,min(float(q['k%d_lower'%i])for q in log),max(float(q['k%d_upper'%i])for q in log),
                            set(q['k%d_sign'%i]for q in log))
    flag.write_text(json.dumps(dict(key=key,complete=True,config=spec,segments=len(log),date=datetime.now().astimezone().isoformat(),
          seconds=time.perf_counter()-t),indent=2),encoding='utf8')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must remain enabled')
    test()
    if '--test'not in sys.argv:run('--pilot'in sys.argv)

