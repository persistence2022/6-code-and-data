from study import *
from scipy.spatial import ConvexHull
from itertools import combinations
import pile,math
dest=home/'results/geometry'
main=home/'production/results/main'
def hull(A):
    pts=np.vstack([A,-A])
    polygon=ConvexHull(pts)
    p=pts[polygon.vertices]
    e=np.roll(p,-1,axis=0)-p
    normals=np.column_stack([e[:,1],-e[:,0]])/np.linalg.norm(e,axis=1)[:,None]
    heights=(p*normals).sum(axis=1)
    assert heights.min()>0
    return p,e,normals,heights
def directed(a,b):
    A=a[0]
    B,E,U,h=b
    ratios=(A@U.T)/h[None,:]
    i,j=np.unravel_index(np.argmax(ratios),ratios.shape)
    keep=ratios.max(axis=1)>1.
    if not keep.any():return 0.,np.array([1.,0.]),ratios[i,j],U[j]
    W=A[keep,None,:]-B
    s=np.clip((W*E).sum(axis=2)/(E**2).sum(axis=1),0,1)
    residual=W-s[:,:,None]*E
    nrm=np.linalg.norm(residual,axis=2)
    k=nrm.min(axis=1).argmax();m=nrm[k].argmin()
    r=nrm[k,m]
    return r,(residual[k,m]/r if r>0 else np.array([1.,0.])),ratios[i,j],U[j]
def exact(a,b):
    z=directed(a,b);w=directed(b,a)
    u=z if z[0]>w[0] else w;v=z if z[2]>w[2] else w
    return u[0],u[1],(v[2]-1)/(v[2]+1),v[3]
def circle(t):return np.stack((np.cos(t),np.sin(t)),axis=-1)
def sectors(a,b):
    normals=np.vstack([a[2],b[2]])
    theta=np.sort(np.mod(np.arctan2(normals[:,1],normals[:,0]),2*np.pi))
    theta=np.r_[theta,theta[0]+2*np.pi]
    t0,t1=theta[:-1],theta[1:]
    mid=circle((t0+t1)/2)
    A=a[0];B=b[0]
    diff=A[(A@mid.T).argmax(axis=0)]-B[(B@mid.T).argmax(axis=0)]
    arg=np.arctan2(diff[:,1],diff[:,0])
    arg=t0+np.mod(arg-t0,np.pi)
    u=circle(np.r_[t0,arg[arg<=t1]])
    r=(u@A.T).max(axis=1);s=(u@B.T).max(axis=1)
    return abs(r-s).max(),(abs(r-s)/(r+s)).max()
def check():
    rng=np.random.default_rng(CFG['seed'])
    for A,t in [(np.eye(2),1.),(np.array([[1,2],[2,-.2],[2,0]]),2.5)]:
        a=hull(A);b=hull(t*A)
        v,_,r,_=exact(a,b)
        assert abs(v-abs(t-1)*np.linalg.norm(A,axis=1).max())<1.e-12
        assert abs(r-abs(t-1)/(t+1))<1.e-12
    square=hull(np.array([[1.,1],[1,-1.]]))
    diamond=hull(np.eye(2))
    v,_,r,_=exact(square,diamond)
    assert abs(v-1/math.sqrt(2))<1.e-12 and abs(r-1/3)<1.e-12
    for _ in range(60):
        A=rng.normal(size=(37,2));B=rng.normal(size=(18,2))
        a=hull(A);b=hull(B);v,_,r,_=exact(a,b)
        w,s=sectors(a,b)
        assert max(abs(v-w),abs(r-s))<1.e-11
        Q=rng.normal(size=(41,2,2));z=np.linalg.norm(Q,ord=2,axis=(1,2)).max()
        u,g=[np.linalg.norm(M@Q,axis=2).max()for M in (A,B)]
        assert abs(u-g)<=z*v+1e-11 and abs(u-g)/(u+g)<=r+1.e-11
    print('Analytic polygons and 60 random two-plane histories passed')
def run(pilot=False):
    ctx=configure()
    folder=dest/('pilot'if pilot else 'all');folder.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),main/'recovery.csv',main/'directional.csv',main/'profiles.csv',
           home/'results/extension/expanded_pile_peaks.csv',home/'results/density/all/envelopes.csv']
    deps={p.relative_to(home).as_posix():filehash(p)for p in paths}
    key=hashlib.sha256(json.dumps([ctx['key'],deps],sort_keys=True).encode()).hexdigest()
    dump_json(folder/'completed.json',dict(key=key,complete=False))
    t=time.perf_counter()
    tab=pd.read_csv(paths[1],dtype=str).astype(float)
    scan=circle(np.deg2rad(np.arange(181)))
    summary=[];corners=[];front=[];lines=[];attain=[]
    histories=pd.read_csv(paths[4],dtype={'event':str})
    dyn=[]
    for fam in ([80]if pilot else [75,80]):
        rows=tab[tab.family==fam]
        H=pile.head(fam)
        L=np.linalg.cholesky(H)
        factors={};bodies={};z=None
        for b,g in rows.groupby('b_m'):
            if pilot and b not in (5,8):continue
            z=g.z_m.to_numpy()
            X=np.linalg.solve(L,g[['M1','M2']].values.T).T
            factors[b]=X;bodies[b]=hull(X)
            for p,h in enumerate(bodies[b][0]):
                corners.append(dict(family=fam,b_m=b,idx=p,trans=h[0],rotation=h[1]))
        for b1,b2 in combinations(factors,2):
            A=factors[b1];B=factors[b2]
            a=bodies[b1];b=bodies[b2]
            d,x,r,y=exact(a,b)
            ds,rs=sectors(a,b)
            ua,ub=[abs(M@scan.T).max(axis=0)for M in (A,B)]
            da=abs(ua-ub).max();ra=(abs(ua-ub)/(ua+ub)).max()
            sm=np.linalg.norm(A-B,axis=1).max()
            assert d+1e-9>=da and r+1e-10>=ra and d<=sm+1.e-9
            assert abs(ds-d)<1.e-8 and abs(r-rs)<1.e-9 and r>=0.
            info=dict(family=fam,b1=b1,b2=b2)
            for mode,u in [('absolute',x),('relative',y)]:
                if u[1]<0:u=-u
                v=np.linalg.solve(L.T,u)
                p=abs(A@u);q=abs(B@u)
                delta=abs(p.max()-q.max());radius=delta/(p.max()+q.max())
                if mode=='absolute':assert abs(delta-d)<1.e-8
                if mode=='relative':assert abs(radius-r)<1.e-9
                attain.append(dict(**info,metric=mode,angle_deg=np.degrees(np.arctan2(u[1],u[0])),
                       x1=u[0],x2=u[1],u_m=v[0],beta_rad=v[1],z1_m=z[p.argmax()],z2_m=z[q.argmax()],
                       peak1=p.max(),peak2=q.max(),gap_MNm=delta,radius_pct=100*radius))
                if b1==5 and b2==8:
                    for z0,m1,m2 in zip(z,p,q):
                        lines.append(dict(family=fam,metric=mode,depth_m=z0,m5=m1,m8=m2))
            summary.append(dict(**info,section_MNm=sm,peak_MNm=d,peak_181_MNm=da,
                 radius_pct=100*r,radius_181_pct=100*ra,dual_gap_MNm=abs(ds-d),dual_radius=abs(r-rs),
                 max_ratio=(1+r)/(1-r),peak_fraction=d/sm))
            if b1==5 and b2==8:
                for v1 in np.arange(1801)/10:
                    v=circle(np.deg2rad(v1))
                    m5=abs(A@v).max();m8=abs(B@v).max()
                    front.append(dict(family=fam,angle_deg=v1,m5=m5,m8=m8,peak_MNm=abs(m5-m8),
                                 radius_pct=100*abs(m5-m8)/(m5+m8)))
            if not pilot:
                for key0,name in [('each','each'),('all','assembly')]:
                    w=histories[(histories.family==fam)&histories.b_m.isin([b1,b2])]
                    ids=['axis','event']+(['head']if key0=='each'else [])
                    peaks=w.groupby(ids+['b_m']).peak_MNm.max().unstack()
                    diff=abs(peaks[b1]-peaks[b2])/(peaks[b1]+peaks[b2])
                    assert len(diff)==(150 if key0=='each' else 50)
                    assert diff.max()<=r+1.e-9
                    dyn.append(dict(**info,scope=name,cases=len(diff),max_radius_pct=100*diff.max(),
                        median_radius_pct=100*diff.median(),upper_radius_pct=100*r))
    results=output(folder/'bounds.csv',summary);output(folder/'vertices.csv',corners)
    output(folder/'witness.csv',attain);output(folder/'directions.csv',front);output(folder/'traces.csv',lines)
    if not pilot:
        output(folder/'histories.csv',dyn)
        g=pd.read_csv(paths[-1],dtype={'event':str})
        m=g[g.interface_m.isin([5.,8.])].pivot(index='event',columns='interface_m',values='target_MNm')
        z=results[(results.family==80)&(results.b1==5)&(results.b2==8)].iloc[0]
        q=100*abs(m[5]-m[8])/(m[5]+m[8])
        assert len(q)==40 and q.max()<=z.radius_pct+1.e-8
        output(folder/'targets.csv',pd.DataFrame(dict(event=q.index,radius_pct=q.values,bound_pct=z.radius_pct)))
    dump_json(folder/'completed.json',dict(key=key,complete=True,deps=deps,n=len(results),s=time.perf_counter()-t,date=stamp()))
    print(results[(results.b1==5)&(results.b2==8)].to_string(index=False))
    print('All pairs',len(results),'residuals',results.dual_gap_MNm.max(),results.dual_radius.max())
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    check()
    if '--test' not in sys.argv:run('--pilot'in sys.argv)

