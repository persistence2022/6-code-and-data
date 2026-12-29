from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
import verify_frame as fr

ROOT=Path(__file__).resolve().parent

def pile(ks,boundary,nd):
    n=65*nd; h=1./nd
    D,t=fr.sections[4,4:6]; d=D-2*t
    E,G=fr.sections[4,1:3]/1e6
    nu=E/(2*G)-1
    a=np.pi*t*(D-t); I=np.pi*(D**4-d**4)/64
    k=6*(1+nu)**2/(7+14*nu+8*nu**2+4*(d/D)**2*(5+10*nu+4*nu**2)/(1+(d/D)**2)**2)
    B=np.array([[h**3/3,h*h/2],[h*h/2,h]])/(E*I)
    B[0,0]+=h/(k*G*a)
    R=np.array([[-1.,-h,1.,0.],[0.,-1.,0.,1.]])
    T=R.T@np.linalg.solve(B,R)
    idx=np.arange(n)[:,None]*2+np.arange(4)[None,:]
    rows=idx.repeat(4,axis=1).ravel();cols=np.tile(idx,(1,4)).ravel()
    S=sparse.coo_matrix((np.tile(T.ravel(),n),(rows,cols)),shape=(2*n+2,2*n+2)).tocsc()
    dx=np.repeat(np.asarray(ks)*h/2,np.diff([0,2,boundary,65])*nd)
    tributary=np.r_[0,dx]+np.r_[dx,0]
    vec=np.zeros(2*n+2);vec[0::2]=tributary
    S+=sparse.diags(vec,format='csc')
    RHS=np.zeros((2*n+2,2));RHS[:2,:]=np.eye(2)
    W=splu(S,permc_spec="NATURAL").solve(RHS)
    H=np.linalg.inv(W[:2]);H=(H+H.T)/2
    assert np.min(np.linalg.eigvalsh(H))>0

    M=-np.einsum("j,ijk->ik",T[1],W[idx])
    bot=T[3]@W[-4:];M=np.vstack((M,bot))
    Q=tributary[:,None]*W[::2,:]
    bal=np.max(np.abs(np.array([Q.sum(axis=0),np.arange(n+1)*h@Q])-np.eye(2)))
    assert bal<1.5e-6 and np.max(abs(bot))<1e-6
    return H,M,bal

def check():
    p=fr.table('layer_profiles.csv');q=fr.table('layer_response.csv')
    x=np.genfromtxt(ROOT/'layer_depth.csv',delimiter=',',skip_header=1)
    ck=fr.table('layer_checks.csv')
    assert len(p)==8 and len(q)==144 and len(ck)==24 and x.shape==(16648,10)
    K=fr.assemble(fr.geom(True))
    rows=[];verified=[]
    for m,r in enumerate(p,1):
        assert m==int(r['profile'])
        eta=float(r['eta']);b=int(r['boundary_m'])
        assert b==5+(m-1)%4 and eta==(.75 if m<=4 else .8)
        ks=[float(r['k%d_MN_m2'%i])for i in (1,2,3)]
        assert np.all(np.diff([0]+ks)>0)
        ref=[z for z in q if int(z['profile'])==m and int(z['per_m'])==32]
        assert len(ref)==6
        f=x[x[:,0]==m];assert np.allclose(f[:,1],np.arange(2081)/32)
        pf=(fr.match_all(K,eta))[0]
        assert np.max(np.abs(pf/np.array([float(r['scale'+k]) for k in 'HVR'])-1))<1e-8
        H0=fr.bndry(eta,*pf)
        target=H0[np.ix_([1,3],[1,3])]/1e6
        last=None
        for nd in (4,8,16,32):
            H,M,bal=pile(ks,b,nd)
            Hdiff=np.max(abs(H/target-1))

            P=H0.copy()
            P[np.ix_([1,3],[1,3])]=H*1e6
            P[np.ix_([0,4],[0,4])]=H*1e6*np.array([[1,-1],[-1,1]])
            U,Y,_,head,_=fr.solve(K,P,fr.H)
            V=np.column_stack([H@np.array([U[j,axis],-U[j+4,axis]]) if i==0 else
                               H@U[[j+1,j+3],axis] for axis in [0,1] for j in [6,12,18] for i in [0,1]])
            moments=np.linalg.norm((M@V).reshape(-1,6,2),axis=2)
            compares=f[::32//nd,2:]
            grid=np.column_stack((M,moments))
            er=np.max(abs(grid-compares).max(axis=0)/np.max(abs(compares),axis=0))
            peaks=moments.max(axis=0)
            refpeaks=np.array([float(u['max_MNm']) for u in ref])
            assert np.max(abs(compares[:,2:].max(axis=0)/refpeaks-1))<.001
            dl=np.max(abs(peaks/refpeaks-1))
            dr=0. if last is None else np.max(abs(peaks/last-1))
            headerr=np.max(abs(np.linalg.norm(head,axis=1).max(axis=0)/
                        [float(r['maxTiltX_rad']),float(r['maxTiltY_rad'])]-1))
            tiperr=np.max(abs(np.diag(Y)/[float(r['tipX_m']),float(r['tipY_m'])]-1))
            rows.append([m,eta,b,nd,Hdiff,bal,tiperr,headerr,dl,er,dr,peaks[:3].max(),peaks[3:].max()])
            if last is not None:assert dl<1e-2
            last=peaks
        assert max([Hdiff,dl,dr,er,headerr,tiperr])<.001
        z=next(row for row in ck if int(row['profile'])==m and int(row['per_m'])==32)
        assert np.allclose([float(z[k])for k in ['Xmax_MNm','Ymax_MNm']],[f[:,4:7].max(),f[:,7:10].max()],atol=1e-12,rtol=1e-12)
        for j,u in enumerate(ref):
            assert int(u['axisID'])==1+j//3 and int(u['pile'])==16+j%3
            c=f[:,4+j]
            assert abs(c.max()-float(u['max_MNm']))<1e-11
            assert abs(c.argmax()/32-float(u['depth_m']))<1e-10
            assert abs(c[6*32]-float(u['at6_MNm']))<1e-11
        verified.append([f[:,4:7].max(),f[:,7:10].max(),f[192,7],float(r['maxTiltY_rad'])])
    data=np.array(verified)
    assert np.all(abs(data[4:,3]/data[4,3]-1)<1e-9)
    assert abs(data[4,1]/data[7,1]-1)>.04 and abs(data[0,1]/data[3,1]-1)<.001
    keys=['profile','eta','boundary_m','per_m','headRelErr','equilibriumAbs','tipRelErr','maxTiltRelErr','peakRelErr','fieldRelErr','meshChange','Xmax_MNm','Ymax_MNm']
    fr.out('layer_verification.csv',keys,rows)
    print('Layer checks. Eight profiles, four mesh densities, all maximum errors by density')
    for nd in (4,8,16,32):
        print(nd,np.max(np.array([z[4:11]for z in rows if z[3]==nd]),axis=0))
    print('Y response peak ratios b5/b8 and relative difference, fixed depth ratio, tilt of b5')
    for lo,hi in ((0,3),(4,7)):
        r=data[lo,1]/data[hi,1]
        print(r,r-1,data[lo,2]/data[hi,2],data[lo,3])
if __name__=='__main__':check()
