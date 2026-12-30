from scipy.optimize import brentq
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.spatial import ConvexHull
from itertools import combinations
import sys
here=Path(__file__).resolve().parent
src=here.parent/'Pile'/'Data and Code'

def beam(k,b,constants,dx):
    K=np.array([[constants.K11,constants.K12],[constants.K12,constants.K22]])
    n=int(65/dx)
    A=np.array([[0.,1,1/constants.shear_MN,0],[0.,0.,0.,1/constants.EI_MNm2],[0.,0.,0.,0.],[0.,0.,-1.,0.]])
    T=[]
    for z in k:
        A[2,0]=z;T.append(expm(-A*dx))
    P=np.zeros((n+1,2,2))
    down=np.zeros((n,2,2))
    for j in range(n-1,-1,-1):
        z=(j+.5)*dx
        t=T[0 if z<2 else 1 if z<b else 2]
        a=t[:2,:2]+t[:2,2:]@P[j+1]
        down[j]=np.linalg.inv(a)
        P[j]=(t[2:,:2]+t[2:,2:]@P[j+1])@down[j]
    error=np.linalg.norm(P[0]+K)/np.linalg.norm(K)
    assert error<2e-9
    Q=np.zeros_like(P)
    Q[0]=np.linalg.inv(np.linalg.cholesky(K).T)
    for j in range(n):Q[j+1]=down[j]@Q[j]
    force=P@Q
    assert abs(force[0,0,1])<2e-7
    R=force[:,1,:]
    return R,error
def hull(A):
    p=np.r_[A,-A]
    c=ConvexHull(p)
    return p[c.vertices],c.equations
def directed(a,b):
    x=a[0];v,w=b
    exterior=x[np.max(x@w[:,:2].T+w[:,2],axis=1)>0]
    if not len(exterior):return 0.
    r=np.roll(v,-1,axis=0)-v
    z=exterior[:,None,:]-v[None,:,:]
    t=np.sum(z*r,axis=-1)/np.sum(r*r,axis=-1)
    return np.sqrt(np.sum((z-np.clip(t,0,1)[:,:,None]*r)**2,axis=-1).min(axis=1).max())
def compare(A,B,dx):
    G=A-B
    section=np.linalg.norm(G,axis=1)
    couple_diff=abs(G[:,1])
    a=hull(A);b=hull(B)
    assert np.argmax(np.abs(A[:,1]))==0 and np.argmax(np.abs(B[:,1]))==0
    def dilation(H1,H2):
        eq=H2[1]
        return np.max((H1[0]@eq[:,:2].T)/(-eq[:,2]))
    gamma=max(dilation(a,b),dilation(b,a))
    return dict(section=section.max(),section_depth=np.argmax(section)*dx,peak=max(directed(a,b),directed(b,a)),radius_pct=(gamma-1)/(gamma+1)*100,head_couple_peak_gap=abs(abs(A[0,1])-abs(B[0,1])),head_couple_section=couple_diff.max(),head_couple_depth=couple_diff.argmax()*dx)
def polygons(dest):
    C=pd.read_csv(src/'results/certificate/all/constants.csv').set_index('family')
    P=pd.read_csv(src/'production/results/main/profiles.csv')
    auth=pd.read_csv(src/'results/geometry/all/bounds.csv').set_index(['family','b1','b2'])
    rows=[];fine=[]
    dx=.125
    for name,g in P.groupby('family'):
        c=C.loc[name]
        z={}
        for r in g.itertuples():z[r.interface_m]=beam([r.k1,r.k2,r.k3],r.interface_m,c,dx)
        for x,y in combinations(sorted(z),2):
            a,b=auth.loc[(name,x,y)],compare(z[x][0],z[y][0],dx)
            b.update(max_K_error=max(z[x][1],z[y][1]),section_error=abs(b['section']-a.section_MNm),peak_error=abs(b['peak']-a.peak_MNm),radius_pct_error=abs(b['radius_pct']-a.radius_pct))
            rows.append(dict(family=name,b1=x,b2=y,**b))
        for h in [1/16,1/64,1/128,1/256,1/512]:
            sets=[]
            for r in g[g.interface_m.isin([5.,8.])].sort_values('interface_m').itertuples():
                sets.append(beam([r.k1,r.k2,r.k3],r.interface_m,c,h)[0])


            if h>=1/64:out=compare(*sets,h)
            else:
                def distance(a,b):
                    x=a[0];v,w=b
                    r=np.roll(v,-1,axis=0)-v
                    best=0.
                    for k in range(0,len(x),64):
                        p=x[k:k+64]
                        p=p[np.max(p@w[:,:2].T+w[:,2],axis=1)>0]
                        if not len(p):continue
                        z=p[:,None,:]-v[None,:,:]
                        t=np.sum(z*r,axis=-1)/np.sum(r*r,axis=-1)
                        best=max(best,np.sqrt(np.sum((z-np.clip(t,0,1)[:,:,None]*r)**2,axis=-1).min(axis=1).max()))
                    return best
                a,b=map(hull,sets)
                out=dict(peak=max(distance(a,b),distance(b,a)))
            fine.append(dict(family=name,dx=h,peak=out['peak']))

    tab=pd.DataFrame(rows);tab.to_csv(dest/'polygon_distances.csv',index=False,float_format='%.17g')
    ref=pd.DataFrame(fine);ref.to_csv(dest/'sampling.csv',index=False,float_format='%.17g')


    assert len(tab)==156 and tab[['max_K_error','section_error','peak_error','radius_pct_error','head_couple_peak_gap']].max().max()<1e-7

def perturbation(dest):
    C=pd.read_csv(src/'results/certificate/all/constants.csv').set_index('family')
    P=pd.read_csv(src/'production/results/main/profiles.csv')
    rows=[]
    for family,g in P.groupby('family'):
        c=C.loc[family]
        K=np.array([[c.K11,c.K12],[c.K12,c.K22]])
        q0=np.linalg.solve(K,np.array([0.,1.]))
        assert q0[0]<0 and g.k1.nunique()==13
        for p in g.itertuples():
            k=p.k1
            d=-k*q0[0]
            A=np.array([[0.,1,1/c.shear_MN,0],[0.,0.,0.,1/c.EI_MNm2],[k,0.,0.,0.],[0.,0.,-1.,0.]])
            R,_=beam([p.k1,p.k2,p.k3],p.interface_m,c,1/32)
            for t in [1e-3,3e-4,1e-4,3e-5,1e-5]:
                q=np.linalg.solve(K,np.array([-t,1.]))
                y0=np.r_[q,t,-1.]
                def state(z):
                    return expm(z*A)@y0
                z=brentq(lambda x:state(x)[2],0.,1.,xtol=1.e-13)
                y=state(z)
                G=np.zeros((5,5))
                G[:4,:4]=A
                G[4,2]=1.
                inc=(expm(z*G)@np.r_[y0,0.])[4]
                assert abs(inc+y[3]+1)<2e-14
                h=t*t/(2*d)
                z0=t/d
                x=np.linalg.cholesky(K).T@q
                sampled=np.abs(R@x)
                assert np.max(sampled)<=-y[3]+2.e-11
                assert y[0]<0 and y[3]<0 and inc>0
                rows.append(dict(family=family,b_m=p.interface_m,shear_MN=t,M0_MNm=1,k1=k,u0=q0[0],c=d,leading_coeff=1/(2*d),predicted_depth=z0,local_peak_depth=z,predicted_gain=h,local_gain=inc,rel_depth_error=abs(z/z0-1),rel_gain_error=abs(inc/h-1),sampled_global_peak=sampled.max()))
    d=pd.DataFrame(rows)
    d.to_csv(dest/'couple.csv',index=False,float_format='%.17g')


    assert d.loc[d.shear_MN==1e-5,'rel_gain_error'].max()<.001

def main(path):
    path.mkdir(exist_ok=True,parents=True)
    perturbation(path)
    polygons(path)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
