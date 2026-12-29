import functools,itertools
from scipy.linalg import expm
from scipy.optimize import root
from base import *
@functools.lru_cache(None)
def materials():
    _,E,Gs,rho,D,t=np.loadtxt(REF/'properties.csv',delimiter=',',skiprows=1)[4]
    r=(1-2*t/D)**2; nu=E/(2*Gs)-1
    A=np.pi*t*(D-t); I=np.pi*(D**4-(D-2*t)**4)/64
    kappa=6*(1+nu)**2/(7+14*nu+8*nu**2+4*r*(5+10*nu+4*nu**2)/(1+r)**2)
    return E*I/1e6,kappa*Gs*A/1e6,A*rho
EI,GA,MU=materials()
P=table(SEEDS/'layer_profiles.csv')
S=np.loadtxt(REF/'pile_stiffness.csv',delimiter=',',skiprows=1)
def spec(family,bound):
    r=P.loc[(np.isclose(P.eta,family/100))&(P.boundary_m==bound)].iloc[0]
    return np.array([r.k1_MN_m2,r.k2_MN_m2,r.k3_MN_m2])
def target(family):
    r=P.loc[np.isclose(P.eta,family/100)].iloc[0]
    K=S.copy(); K[0,0]*=r.scaleH;K[1,1]*=r.scaleH
    K[2,2]*=r.scaleV; K[3,3]*=r.scaleR;K[4,4]*=r.scaleR
    for i,j in [(0,4),(1,3)]:K[i,j]=K[j,i]=S[i,j]*family/100
    return K
def head(family):return target(family)[np.ix_([1,3],[1,3])]/1e6
@functools.lru_cache(8000)
def propag(k,h):
    return expm(np.array([[0.,1,1/GA,0],[0,0,0.,1/EI],[k,0.,0.,0],[0.,0.,-1.,0.]])*h)
def element(k,h):
    p=propag(k,h);a=p[:2,:2];b=p[:2,2:];c=p[2:,:2];d=p[2:,2:]
    ib=np.linalg.inv(b)
    stiff=np.block([[ib@a,-ib],[c-d@ib@a,d@ib]])
    return (stiff+stiff.T)/2
def impedance(ks,b,ds=.25):
    counts=np.rint(np.diff([0.,2.,b,65.])/ds).astype(int)
    assert np.max(abs(counts*ds-np.diff([0.,2.,b,65.])))<1.e-9
    seq=np.repeat(ks,counts); T=np.zeros((len(seq)+1,2,2))
    for j in range(len(seq)-1,-1,-1):
        A=propag(float(seq[j]),ds)
        F=A[2:]+T[j+1]@A[:2]
        T[j]=np.linalg.solve(F[:,2:],F[:,:2])
    return seq,T
def recovery(ks,b,ds=.125):
    seq,T=impedance(ks,b,ds);R=np.zeros((len(seq)+1,4,2));R[0,:2]=np.eye(2)
    for i,k in enumerate(seq):
        R[i,2:]=-T[i]@R[i,:2]
        R[i+1]=propag(float(k),ds)@R[i]
    assert abs(R[-1,2:]).max()<1.e-7
    return R
@functools.lru_cache(None)
def operators(fam,b,ds=.125):
    return recovery(spec(fam,b),b,ds)
def match(fam,b):
    H=head(fam)
    if b in (5,6,7,8): return spec(fam,int(b))
    first=np.floor(b);f=b-first
    start=np.log((1-f)*spec(fam,int(first))+f*spec(fam,int(first+1)))
    def err(x):
        k=np.exp(x);T=impedance(k,b)[1][0]
        return (T/H-1)[[0,0,1],[0,1,1]]
    sol=root(err,start,tol=2e-11)
    if abs(err(sol.x)).max()>1e-8:raise ValueError((fam,b,sol.message))
    return np.exp(sol.x)
def energy_kernel(a,b,H):
    L=np.linalg.cholesky(H)
    rows=np.linalg.solve(L,(a-b).T).T
    return np.linalg.norm(rows,axis=1),rows
def reciprocal(ka,kb,ra,rb,h=.125):


    x,w=np.polynomial.legendre.leggauss(5)
    z=np.arange(len(ra)-1)*h
    out=np.zeros((len(z),2,2))
    da=np.zeros((len(z),2));db=np.zeros_like(da)
    for v,weight in zip(h*(x+1)/2,w*h/2):
        def sample(k,r):
            U=np.empty_like(da)
            for kk in np.unique(k):
                m=(k==kk);U[m]=np.einsum('k,ikp->ip',propag(float(kk),float(v))[0],r[:-1][m])
            return U
        a,c=sample(ka,ra),sample(kb,rb)
        out+=weight*np.einsum('i,ij,ik->ijk',ka-kb,a,c)
        diff=ka[:,None]*a-kb[:,None]*c
        da+=weight*diff;db+=weight*(z+v)[:,None]*diff
    ze=z+h
    rec=ra[0,3]-rb[0,3]-ze[:,None]*(ra[0,2]-rb[0,2]+np.cumsum(da,axis=0))+np.cumsum(db,axis=0)
    balance=np.max(abs(rec-(ra[1:,3]-rb[1:,3])))
    virtual=out.sum(axis=0)+ra[0,2:]-rb[0,2:]
    return out,balance,np.max(abs(virtual))
def static(dest):
    rows=[];pairs=[];modes=[];kernel=[];depth=[];identity=[]
    ds=CFG['output_step_m']; dz=CFG['profile_grid_m']
    for fam in [75,80]:
        profiles={};H=head(fam);L=np.linalg.cholesky(H)
        for b in np.arange(5,8+dz/2,dz):
            ks=match(fam,b)
            R=recovery(ks,b,ds)
            ok=(ks[0]>0)and (np.diff(ks)>0).all()
            err=np.max(abs(R[0,2:]/H+1))
            assert err<1.e-7
            rows.append(dict(family=fam,interface_m=b,k1=ks[0],k2=ks[1],k3=ks[2],positive_monotone=bool(ok),Krel=err))
            if not ok:continue
            profiles[b]=R
            for j,m in enumerate(R):
                depth.append((fam,b,j*ds,*m.ravel()))
        for (b1,a),(b2,c) in itertools.combinations(profiles.items(),2):
            dev,vec=energy_kernel(a[:,3],c[:,3],H); im=dev.argmax()
            u=np.linalg.solve(L.T,vec[im]/dev[im])
            err=abs(abs((a[im,3]-c[im,3])@u)-dev[im])
            assert err<1e-9 and abs(u@H@u-1)<1e-10
            pairs.append(dict(family=fam,low_m=b1,high_m=b2,peak_gap_MNm=dev[im],depth_m=im*ds,
                unit_u_m=u[0],unit_beta_rad=u[1],attainment=err))
        a,c=profiles[5],profiles[8]
        dev,vec=energy_kernel(a[:,3],c[:,3],H)
        for deg in range(181):
            v=np.array([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))])
            u=np.linalg.solve(L.T,v)
            p=abs(a[:,3]@u);q=abs(c[:,3]@u)
            modes.append(dict(family=fam,angle_deg=deg,u_m=u[0],beta_rad=u[1],
                  peak5=p.max(),peak8=q.max(),minimax_pct=100*abs(p.max()-q.max())/(p.max()+q.max()),
                  signed_gap_MNm=abs((a[:,3]-c[:,3])@u).max()))
        seqA=impedance(spec(fam,5),5,ds)[0]; seqB=impedance(spec(fam,8),8,ds)[0]
        ints,bal,virt=reciprocal(seqA,seqB,a,c,ds)
        assert bal<1.e-6 and virt<1.e-6,(bal,virt)
        u=np.linalg.solve(L.T,vec[dev.argmax()]/dev.max())
        cp=np.r_[0,np.cumsum(ints[:,0,0])]
        for j,d in enumerate(dev):
            kernel.append(dict(family=fam,depth_m=j*ds,bound_MNm=d,Ma_MNm=a[j,3]@u,Mb_MNm=c[j,3]@u,
                cumulative_cross_MN_m=cp[j],ka_MN_m2=seqA[min(j,len(seqA)-1)],kb_MN_m2=seqB[min(j,len(seqB)-1)]))
        identity.append(dict(family=fam,virtual_work_residual=virt,bending_balance=bal,
            max_partial_MN_m=abs(cp).max(),total_MN_m=cp[-1],peak_bound_MNm=dev.max(),depth_m=dev.argmax()*ds))
    for name,data in [('profiles',rows),('energy_pairs',pairs),('directional',modes),('kernels',kernel),('identity',identity)]:
        output(dest/(name+'.csv'),data)
    output(dest/'recovery.csv',pd.DataFrame(depth,columns='family b_m z_m u1 u2 beta1 beta2 V1 V2 M1 M2'.split()))
    print('Exact transfer, virtual work and sharp unit-energy bounds:',len(rows),'profiles',len(pairs),'pairs')
    return identity
