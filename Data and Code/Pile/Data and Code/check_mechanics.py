from pathlib import Path
from itertools import combinations
import csv, sys, json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull

root=Path(__file__).resolve().parent
main=root/'production/results/main'
cert=root/'results/certificate/all'
geo=root/'results/geometry/all'
section=root/'results/section_check/all'
z=np.arange(521)/8
step=z[1]-z[0]
scale=np.array([1.,6.,1./500,1./3000])
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def transfer(s,H):

    R=np.eye(4)
    for j in range(19,0,-1):R=np.eye(4)+(s/j)*H@R
    return R
def recover(p,B,S):
    b=float(p['interface_m'])
    k=np.asarray([float(p[key])for key in ('k1','k2','k3')])
    assert 0<k[0]<k[1]<k[2] and 2<b<z[-1]
    A=np.array([[[0,1,1/S,0],[0,0,0,1/B],[v,0,0,0],[0,0,-1,0]]for v in k])
    G=scale[None,:,None]*A/scale[None,None,:]
    assert step*np.linalg.norm(G,ord=np.inf,axis=(1,2)).max()<0.3
    idx=np.searchsorted([2,b],z[:-1]+step*.5)
    P=transfer(step,G)[idx]


    n=4*len(z)
    rr,cc=np.indices((4,4))
    off=4*np.arange(len(z)-1)[:,None,None]
    ir=np.r_[np.arange(n),(off+rr+2).ravel()]
    ic=np.r_[0,1,np.arange(4,n),n-2,n-1,(off+cc).ravel()]
    mat=coo_matrix((np.r_[np.ones(n),-P.ravel()],(ir,ic)),shape=(n,n))
    rhs=np.zeros((n,2));rhs[0,0]=scale[0];rhs[1,1]=scale[1]
    X=splu(mat.tocsc()).solve(rhs).reshape((-1,4,2))
    state=X/scale[None,:,None]

    a,w=np.polynomial.legendre.leggauss(9)
    a=(a+1)*step/2;w=w*step/2
    Y=np.array([transfer(t,G)[idx]@X[:-1] for t in a])/scale[None,None,:,None]
    weights=np.column_stack((k[idx],np.zeros(len(idx)),np.full(len(idx),1/S),np.full(len(idx),1/B)))
    work=np.einsum('f,ftij,ti,ftil->jl',w,Y,weights,Y)
    return state,k[idx],Y[:,:,0],work,a,w
def relerr(A,B):return float(np.max(abs(A-B)/np.maximum(1,abs(B))))
def norm(A):return float(abs(A).max())

def verify():
    refs=rows(cert/'constants.csv')
    profiles=rows(main/'profiles.csv')
    rec=np.genfromtxt(main/'recovery.csv',delimiter=',',skip_header=1)
    assert rec.shape==(26*521,11)
    cases=rows(geo/'bounds.csv')
    report=[];families=[];pairs=[];t2=[];models={}
    for a0 in rows(geo/'witness.csv'):
        models.setdefault((int(a0['family']),float(a0['b1']),float(a0['b2'])),[]).append(a0)
    EI,S=(float(refs[0][q])for q in ('EI_MNm2','shear_MN'))
    for r in refs:
        f=int(r['family'])
        K=np.array([[float(r['K11']),float(r['K12'])],[float(r['K12']),float(r['K22'])]])
        assert np.all(np.linalg.eigvalsh(K)>0)
        L=np.linalg.cholesky(K)
        fields={};vectors={}
        for p in profiles:
            if int(p['family'])!=f:continue
            b=float(p['interface_m'])
            state,k,U,W,a,w=recover(p,EI,S)
            saved=rec[(rec[:,0]==f)&(rec[:,1]==b)]
            assert np.array_equal(saved[:,2],z)
            original=saved[:,3:].reshape(state.shape)
            err=norm((state-original)*scale[None,:,None])
            Kt=-state[0,2:]
            errK=relerr(Kt,K)
            errW=relerr(W,Kt)
            end=norm(state[-1,2:]);sym=norm(Kt-Kt.T)
            assert err<1e-9 and errK<5e-10 and errW<1e-10 and end<1e-10 and sym<1e-7
            fields[b]=(state,k,U)
            vectors[b]=np.linalg.solve(L,state[:,3].T).T
            report.append([f,b,err,errK,errW,end,sym])
        assert list(fields)==list(np.arange(5,8.01,.25))
        A,k,U=fields[5];D,j,V=fields[8]


        cross=np.einsum('f,t,fti,ftj->tij',w,k-j,U,V).cumsum(axis=0)
        F=A[:,2:].transpose(0,2,1)@D[:,:2]-A[:,:2].transpose(0,2,1)@D[:,2:]
        diff6=norm(cross-(F[1:]-F[0]))
        X=np.array([float(u['cumulative_cross_MN_m'])for u in rows(main/'kernels.csv')if int(u['family'])==f])
        assert diff6<1e-7 and norm(cross[:,0,0]-X[1:])<5e-7 and z[X.argmin()]==5


        load=U*k[None,:,None]-V*j[None,:,None]
        q=np.einsum('f,fti->ti',w,load).cumsum(axis=0)
        m=np.einsum('f,ft,fti->ti',w,z[None,:-1]+a[:,None],load).cumsum(axis=0)
        integral=m-z[1:,None]*q
        dif=A[:,3]-D[:,3]
        offset=dif[0]-z[1:,None]*(A[0,2]-D[0,2])
        diff7=norm(dif[1:]-offset-integral)
        diff7raw=norm(dif[1:]-integral)
        assert diff7<5e-7 and diff7raw<1e-5
        families.append([f,float(X.min()),float(X[-1]),diff6,diff7,diff7raw])
        for s,t in combinations(vectors,2):
            d=vectors[s]-vectors[t]
            g=np.linalg.norm(d,axis=1);ix=g.argmax()
            c=next(v for v in cases if int(v['family'])==f and float(v['b1'])==s and float(v['b2'])==t)
            ci=next(v for v in rows(section/'minima.csv') if int(v['family'])==f and float(v['b1_m'])==s and float(v['b2_m'])==t)
            x=d[ix]/g[ix];q0=np.linalg.solve(L.T,x)
            work=abs(q0@K@q0-1)
            section_err=abs(g[ix]-float(c['section_MNm']))
            at=abs(abs((fields[s][0][ix,3]-fields[t][0][ix,3])@q0)-g[ix])

            gap=rad=0.
            for a0 in models[f,s,t]:
                vx=np.array([float(a0['x1']),float(a0['x2'])]);assert abs(vx@vx-1)<1e-12
                left=np.abs(vectors[s]@vx).max();right=np.abs(vectors[t]@vx).max()
                gap=max(gap,abs(left-right));rad=max(rad,100*abs(left-right)/(left+right))
            distance=abs(gap-float(c['peak_MNm']));radius=abs(rad-float(c['radius_pct']))
            hull=ConvexHull(np.vstack((d,-d)))
            floor=-hull.equations[:,-1].max()
            floorerr=max(0.,float(ci['signed_lower_MNm'])-floor,floor-float(ci['signed_upper_MNm']))
            assert max(work,at)<1e-11 and max(distance,radius,section_err,floorerr)<2e-8
            pairs.append([f,s,t,section_err,work,at,distance,radius,floorerr])
            if s==5 and t==8:
                t2.append([f/100,z[ix],g[ix],q0[0],1000*q0[1],gap,rad])
    assert len(pairs)==156 and len(report)==26
    table=np.loadtxt(root.parent/'Tables/Table2.csv',skiprows=1,delimiter=',')
    delta=np.asarray(t2)-table
    assert norm(delta)<1e-8
    for fmt,col in zip(('.2f','.3f','.4f','.4f','.4f','.4f','.4f'),range(7)):
        assert [format(r[col],fmt)for r in t2]==[format(r[col],fmt)for r in table]
    return dict(profiles=report,integrals=families,pairs=pairs,table=t2,table_error=norm(delta))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    d=verify()
    print('Static profiles',len(d['profiles']),'comparisons',len(d['pairs']))
    print('Maximum absolute Table 2 discrepancy in column units',d['table_error'])
    print('Cross-work and moment integrals',d['integrals'])
    print('Maximum discrepancies by column',np.max(np.asarray(d['pairs'])[:,3:],axis=0))
