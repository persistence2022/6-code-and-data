from pathlib import Path
import csv, math
import numpy as np
from scipy import sparse, optimize
from scipy.sparse.linalg import splu
from collections import Counter
ROOT=Path(__file__).resolve().parent
def table(name):
    with (ROOT/name).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def out(name,names,rows):
    with (ROOT/name).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(names);w.writerows(rows)
data=lambda n:np.loadtxt(ROOT/'reference'/n,delimiter=',',skiprows=1)
xyz=data('joints.csv')[:,1:]
bars=data('members.csv').astype(int)
sections=data('properties.csv')
S=data('pile_stiffness.csv')
H=114.386
def cross(v):return np.cross(np.tile(v,(3,1)),np.eye(3)).T
def member(x,row,shear=True):

    nr,E,G,rho,d,t=row;L=np.linalg.norm(x)
    I=np.eye(3); P=np.outer(x,x)/L**2
    area=math.pi*t*(d-t)
    J=math.pi*(d**4-(d-2*t)**4)/32
    nu=E/(2*G)-1; rat=(1-2*t/d)**2
    k=6*(1+nu)**2/(7+14*nu+8*nu**2+4*rat*(5+10*nu+4*nu**2)/(1+rat)**2)
    torsion=P/(G*J); bend=(I-P)/(E*J/2)
    h=(I-P)/(area*G*k) if shear else np.zeros((3,3))
    R=cross(x)
    C=L*np.block([[P/(E*area)+h+L**2*bend/3,R.T@bend/2],[bend@R/2,torsion+bend]])
    A=np.c_[-np.eye(6),np.eye(6)]
    A[:3,3:6]=R
    return A.T@np.linalg.solve(C,A)
def geom(ideal=False):
    if not ideal:return xyz.copy()
    pts=xyz.copy()

    for i in range(0,30,3):
        z=xyz[i:i+3,0]+1j*xyz[i:i+3,1]
        p=np.exp(-2j*math.pi/3*np.arange(3))
        a=np.mean(z/p)*p
        pts[i:i+3,:2]=np.c_[a.real,a.imag]
    return pts
def assemble(pts,divisions=1,shear=True):
    nd=30+len(bars)*(divisions-1)
    kg=sparse.lil_matrix((6*nd,6*nd));ctr=30
    for n,a,b,sec,s2,typ in bars:
        y=(pts[b-1]-pts[a-1])/divisions
        ids=[a-1]+list(range(ctr,ctr+divisions-1))+[b-1]
        ctr+=divisions-1
        k=member(y,sections[sec-1],shear)
        for u,v in zip(ids,ids[1:]):
            for h,l in enumerate([u,v]):
                for i,j in enumerate([u,v]):
                    kg[6*l:6*l+6,6*j:6*j+6]+=k[6*h:6*h+6,6*i:6*i+6]
    assert nd==ctr

    boundary=np.r_[0:18,90:108]; inside=np.setdiff1d(np.arange(6*nd),boundary)
    kg=kg.tocsc()
    M=kg[boundary,:][:,boundary].toarray()
    V=kg[inside,:][:,boundary].toarray()
    L=splu(kg[inside,:][:,inside])
    M-=V.T@L.solve(V)
    G=np.zeros((36,24));G[18:,6:]=np.eye(18)
    for i in range(3):
        G[i*6:i*6+6,:6]=np.eye(6)
        G[i*6:i*6+3,3:6]=-cross(pts[i]-[0,0,30])
    return G.T@M@G
def bndry(eta,sx,sz=1,sr=1):
    K=np.diag(np.diag(S)*[sx,sx,sz,sr,sr,1.])
    K+=eta*(S-np.diag(np.diag(S)))
    return K
def load(arm):
    F=np.zeros((24,2));F[:2]=np.eye(2)*1e6
    F[3:5,:]=np.array([[0,-arm],[arm,0]])*1e6
    return F
def solve(K,B,arm):
    F=load(arm); R=F.copy()
    if B is None:
        R[:6]=np.linalg.solve(K[:6,:6],F[:6]);soil=np.zeros(2)
    else:
        assert np.all(np.linalg.eigvalsh(B)>0)
        G=K.copy(); G[6:,6:]+=np.kron(np.eye(3),B)
        R=np.linalg.solve(G,F)
        soil=((G-K)@R*R).sum(0)/(F*R).sum(0)
    base=R[[4,3]]*np.array([[1],[-1]])
    head=np.array([R[[j+4,j+3]]*np.array([[1],[-1]])for j in [6,12,18]])
    return R,F.T@R/1e6,base,head,soil
def response(A,B):
    V=A.copy(); V[6:,6:]+=np.kron(np.eye(3),B)
    Y=np.linalg.solve(V,np.eye(24)[:,[0,4]])[[0,4],:]
    return Y[np.triu_indices(2)]*np.array([1e6,1e8,1e10])
def match_all(K,eta,x0=None):
    target=response(K,S)
    if x0 is None:x0=np.array([1.,1.,1.])
    coupling=(eta*S[0,4])**2/(S[0,0]*S[4,4])
    def dec(t):
        a,b,c=np.exp(t)
        return np.array([a+coupling/c,b,c])
    def cost(t):
        a,b,c=dec(t)
        return (response(K,bndry(eta,a,b,c))-target)/target
    v=x0[0]-coupling/x0[2]
    fit=optimize.least_squares(cost,np.log(np.r_[max(v,.03),x0[1:]]),bounds=(-7,4),max_nfev=3000,xtol=2e-14,ftol=2e-14,gtol=2e-14)
    return dec(fit.x),fit.fun,np.linalg.svd(fit.jac,compute_uv=False)

def verify():
    mtab=table('frame_static.csv')
    stat=[];geos={}
    for sh in [0,1]:
        for n in [1,2,4]:
            K=assemble(xyz,n,sh)
            if n==1 and sh==1:geos[0]=K
            for m,B in enumerate([None,S,np.diag(np.diag(S))],1):
                for h in [0,H]:
                    R,U,be,hd,soil=solve(K,B,h)
                    for i in range(2):
                        t=next(r for r in mtab if [float(r[k])for k in ('axisID','supportID','divisions','shear','arm_m')]==[i+1,m,n,sh,h])
                        vals=[float(t[z])for z in ['uBase_m','thetaBase_rad','meanHead_rad','maxAbsHead_rad','thetaPlane_rad','head16_rad','head17_rad','head18_rad','rigidTip_m','soilEnergyFraction']]
                        plane=-np.linalg.solve(np.c_[np.ones(3),xyz[15:18,:2]],R[[8,14,20],i])[i+1]
                        our=[R[i,i],be[i,i],np.mean(hd[:,i,i]),max(abs(hd[:,i,i])),plane,*hd[:,i,i],U[i,i],soil[i]]
                        err=abs(np.subtract(our,vals))
                        assert np.all(err<2e-8*np.maximum(abs(np.array(vals)),1e-4)+2e-11),(i,h,m,err)
                        stat.append([i+1,m,n,sh,h,max(err[0],err[8]),max(err[1:8]),err[-1]])
    out('frame_verification.csv',['axisID','supportID','divisions','shear','arm_m','maxAbsTrans_m','maxAbsRot_rad','absEnergyShare'],stat)
    print('static checks',len(stat),'worst absolute deviations [m, rad, fraction]',np.array(stat)[:,-3:].max(0))
    geos[1]=assemble(geom(True))

    data1=table('matched_support.csv');data3=table('matched_flexibility.csv')
    assert len(data1)==32 and len(data3)==14
    e1=[];e3=[];sens=[];svcheck=[]
    for sym,K in geos.items():
        ref=solve(K,S,H)[1][0,0]
        for eta in [1,.9,.5,0]:
            lo=(eta*S[0,4])**2/(S[0,0]*S[4,4])+1e-6
            sx=optimize.brentq(lambda x:solve(K,bndry(eta,x),H)[1][0,0]-ref,lo,4,xtol=1e-13)
            for h in [0,H]:
                _,tip,be,heads,_=solve(K,bndry(eta,sx),h)
                for d in [0,1]:
                    row=next(r for r in data1 if [float(r[k])for k in ('symmetric','couplingFraction','arm_m','axisID')]==[sym,eta,h,d+1])
                    expect=np.array([float(row[k])for k in ('horizontalScale','rigidTip_m','thetaBase_rad','maxProjected_rad','maxNorm_rad')])
                    seen=np.r_[sx,tip[d,d],be[d,d],abs(heads[:,d,d]).max(),np.linalg.norm(heads[:,:,d],axis=1).max()]
                    e1.append(max(abs(seen/expect-1)))
        for eta in [1,.99,.9,.75,.5,.25,0]:
            row=next(r for r in data3 if [float(r[k])for k in ('symmetric','couplingFraction')]==[sym,eta])
            pars,diff,sv=match_all(K,eta)
            assert max(abs(diff))<1e-8,(sym,eta,pars,diff)
            B=bndry(eta,*pars)
            _,tip,be,heads,_=solve(K,B,H)
            want=np.array([float(row[k])for k in ('horizontalScale','verticalScale','rotationalScale','rigidTip_m','thetaBase_rad','tangent16_rad','radial16_rad','maxNormX_rad')])
            seen=np.r_[pars,tip[0,0],be[0,0],heads[0,0,0],heads[0,1,1],np.linalg.norm(heads[:,:,0],axis=1).max()]
            e3.append(max(abs(seen/want-1)))
            point=np.r_[np.log(pars),eta]
            def func(x):
                Q=bndry(x[3],*np.exp(x[:3]))
                return np.r_[response(K,Q),solve(K,Q,H)[3][0,1,1]]
            for delta in [1e-4,1e-5,1e-6]:
                jac=np.array([(func(point+w*delta)-func(point-w*delta))/(2*delta*func(point))for w in np.eye(4)]).T
                s3=np.linalg.svd(jac[:3,:3],compute_uv=False)[-1];s4=np.linalg.svd(jac,compute_uv=False)[-1]
                slope=jac[3,:]@np.r_[-np.linalg.solve(jac[:3,:3],jac[:3,3]),1.]
                calc=np.r_[s3,s4,slope]
                ad=np.array([float(row[k])for k in ['sminThree','sminFour','tangentLogRadial']])
                err=max(abs(calc-ad));svcheck.append(err)
                sens.append([sym,eta,delta,*calc,*ad,err])
    assert max(e1)<1e-7 and max(e3)<1e-6 and max(svcheck)<1e-4,(max(e1),max(e3),max(svcheck))
    print('scalar match cases, largest relative difference',len(e1),max(e1))
    print('three-component match cases, largest relative difference',len(e3),max(e3))
    print('Jacobian comparisons, max absolute difference',len(sens),max(svcheck))
    out('jacobian_verification.csv',['symmetric','couplingFraction','step','fd_smin3','fd_smin4','fd_tangent','exact_smin3','exact_smin4','exact_tangent','maxAbsDiff'],sens)
if __name__=='__main__':
    verify()
