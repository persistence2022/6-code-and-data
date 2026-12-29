from pathlib import Path
from datasets import table,output
import numpy as np
from scipy.linalg import solve
import sys

def element(n):
    j=np.arange(n+1)
    x=.5*(1-np.cos(np.pi*j/n))
    c=(-1.)**j
    c[[0,-1]]*=2
    dx=x[:,None]-x[None,:]
    D=c[:,None]/c[None,:]/(dx+np.eye(n+1))
    D-=np.diag(D.sum(axis=1))
    np.testing.assert_allclose(D@(x**3),3*x**2,rtol=1e-9,atol=1e-10)
    return x,D

def boundary(k,points,F,B,S,n=14):
    x,D=element(n)
    L=.09
    N=3*n+1
    A=np.zeros((4*N,4*N))
    rhs=np.zeros(4*N)
    mu=B/(S*L**2)
    for j,stiff in enumerate(k):
        for i in range(n):
            w=j*n+i
            for c in range(4):
                A[4*w+c,4*j*n+c:4*(j*n+n+1):4]=3*D[i]
            A[4*w,4*w+1]-=1
            A[4*w,4*w+2]-=mu
            A[4*w+1,4*w+3]-=1
            A[4*w+2,4*w]-=stiff
            A[4*w+3,4*w+2]+=1
    A[-4,2]=1;A[-3,3]=1;A[-2,-2]=1;A[-1,-1]=1
    rhs[-4]=-1;rhs[-3]=1
    sol=solve(A,rhs).reshape(N,4)
    old=2*x-1
    moment=[]
    for z in points:
        j=min(int(z/.03),2)
        local=(z/.03-j)*2-1
        val=np.polynomial.chebyshev.chebfit(old,sol[j*n:(j+1)*n+1,3],n)
        moment.append(np.polynomial.chebyshev.chebval(local,val)*F*L)
    return np.array([sol[0,0]*F*L**3/B,-sol[0,1]*F*L**2/B]),np.array(moment)

def main(base,dest):
    fits=table(base/'solve/section/fits.csv')
    traces=table(base/'solve/section/profiles.csv')
    constr=table(base/'interpretation/peak_constraints.csv')
    direct=table(base/'interpretation/constrained_profiles.csv')
    ends=table(base/'interpretation/order_equalities.csv')
    checks=[]
    for f in fits.itertuples(index=False):
        lev=f.level_pct
        chan=f.force
        sub=traces[(traces.form==f.form)&(traces.level_pct==lev)&(traces.force==chan)&(traces['mode']=='load')]
        states=[(f.form,f,sub.reference_Nm.to_numpy(dtype=float))]
        if f.form=='power' and lev==6:
            states.append(('peak',constr[constr.force==chan].iloc[0],direct[direct.force==chan].constrained_Nm.to_numpy()))
            for r in ends[ends.force==chan].itertuples(index=False):
                states.append((r.condition,r,None))
        for tag,r,ref in states:
            values=[]
            for n in (10,14,18):
                y,t=boundary([r.k1,r.k2,r.k3],np.arange(1,15)*.006,f.load_N,f.EI_Nm2,f.GA_N,n)
                values.append(t)
            error=np.max(abs(y/np.array([f.pred_u_mm/1000,np.deg2rad(f.pred_angle_deg)])-1))
            err=np.max(abs(t-ref)) if ref is not None else abs(max(abs(t))-r.model_peak_Nm)
            conv=max(abs(values[2]-values[1]))
            assert err<1.e-8 and conv<1.e-8 and error<1.e-8
            checks.append(dict(level=lev,force=chan,profile=tag,head_relative=error,
                change_10_14_Nm=max(abs(values[1]-values[0])),change_14_18_Nm=conv,difference_Nm=err,
                peak_Nm=np.max(abs(t)),depth_mm=6*(np.argmax(abs(t))+1)))
    assert len(checks)==34
    output(dest,checks)
    print('Boundary value solutions',len(checks),'maximum moment discrepancy in N m',max(v['difference_Nm'] for v in checks))
if __name__=='__main__':
    dest=Path(sys.argv[1]).resolve()
    root=Path(__file__).resolve().parent
    if dest.exists() or dest.is_relative_to(root.parent):
        raise FileExistsError('Supply a new CSV path outside the source tree')
    main(root/'results',dest)
