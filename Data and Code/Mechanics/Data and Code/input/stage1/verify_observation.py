import numpy as np
import verify_frame as vf

def observable(K,t):
    kx,kz,kr=np.exp(t[:3]); eta=t[3]
    b=vf.bndry(eta,kx,kz,kr)
    A=K.copy();A[6:,6:]+=np.kron(np.eye(3),b)
    H=np.linalg.solve(A,np.eye(24)[:,:6])
    a=vf.H
    x=1.e6*(H[:,0]+a*H[:,4])
    y=1.e6*(H[:,1]-a*H[:,3])
    block=H[[0,0,4],[0,4,4]]
    out=np.array([1.e6*H[0,0],1.e6*(H[0,0]+50*(H[4,0]+H[0,4])+2500*H[4,4]),
                  1.e6*H[2,2],1.e8*H[5,5],x[10],-y[9],x[6],y[7],-b[0,4]/np.sqrt(b[0,0]*b[4,4])])
    return np.r_[block,out]

def main():
    match=vf.table('matched_flexibility.csv')
    calc=vf.table('observation_value.csv')
    assert len(match)==14 and len(calc)==126
    rows=[]
    for sym in [0,1]:
        K=vf.assemble(vf.geom(bool(sym)))
        z0=observable(K,np.array([0.,0.,0.,1.]))
        for row in match:
            if int(row['symmetric'])!=sym:continue
            eta=float(row['couplingFraction'])
            t=np.r_[np.log([float(row[k]) for k in ['horizontalScale','verticalScale','rotationalScale']]),eta]
            z=observable(K,t)
            scl=np.where(abs(z)>1.e-16,z,z0)
            obs=[r for r in calc if int(r['symmetric'])==sym and float(r['couplingFraction'])==eta]
            assert [int(r['observableID']) for r in obs]==list(range(1,10))
            for h in [1.e-4,1.e-5,1.e-6]:
                jac=np.stack([(observable(K,t+v)-observable(K,t-v))/(2*h*scl) for v in np.eye(4)*h],axis=1)
                tan=np.r_[np.linalg.solve(jac[:3,:3],-jac[:3,3]),1.]
                err=[]
                for j,r in enumerate(obs):
                    y=z[j+3]; w=z0[j+3]; aug=jac[[0,1,2,j+3]]
                    sig=np.linalg.svd(aug,compute_uv=False)
                    err.append([abs((y-float(r['value']))/w),abs(abs(y-w)/(abs(y)+abs(w))-float(r['bandHalfBreak'])),
                              abs(jac[j+3]@tan-float(r['tangentScaled'])),abs(sig[-1]-float(r['sminFour'])),
                              max(abs(jac[j+3,:3]-np.array([float(r[k])for k in ['dlogX','dlogZ','dlogR']])))])
                rows.append([sym,eta,h,*np.max(err,axis=0)])
    e=np.array(rows)
    assert e.shape==(42,8)
    print('42 comparisons of nine observables on two geometries. Maximum errors by finite difference step')
    for h in [1e-4,1e-5,1e-6]:
        print(h,np.max(e[e[:,2]==h,3:],axis=0))
    assert np.max(e[:,3:5])<1.e-8
    assert np.max(e[e[:,2]==1e-5,5])<1.e-3
    assert np.max(e[:,6:])<2.e-5
    vf.out('observation_verification.csv',['symmetric','eta','step','normValueErr','bandErr','tangentErr','sigmaErr','rowErr'],rows)
if __name__=='__main__':main()
