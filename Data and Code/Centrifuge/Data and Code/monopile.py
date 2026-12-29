import io,csv,math
import numpy as np
from scipy import linalg,optimize,integrate
import midas_source
from datasets import output,pd
levels=[.5,1.,2.,4.,6.,8.,10.]
forces=['LoadCell','SG']
grid=np.unique(np.r_[np.arange(40,91)/100,2/3])
class Pile:
    def __init__(self,meta):
        self.D=float(meta['Pile Diameter [m]']);self.L=float(meta['Pile Length [m]'])
        self.e=float(meta['Loading Eccentricity [m]'])
        self.upper=float(meta['Height of LVDT1 [m]']);self.lower=float(meta['Height of LVDT2 [m]'])
        t=float(meta['Wall Thickness [m]']);E=float(meta["Young's Modulus [kPa]"])*1.e3
        G=float(meta['Shear Modulus [kPa]'])*1.e3
        I=math.pi/64*(self.D**4-(self.D-2*t)**4)
        A=math.pi*t*(self.D-t)
        nu=E/(2*G)-1;r=(1-2*t/self.D)**2
        k=6*(1+nu)**2/(7+14*nu+8*nu**2+4*r*(5+10*nu+4*nu**2)/(1+r)**2)
        self.EI=E*I;self.GA=k*G*A
        self.mu=self.EI/(self.GA*self.L**2)
        self.force=np.array([1.,-self.e/self.L])
        self.scale=self.EI/self.L**4
        np.testing.assert_allclose(self.EI,float(meta['Flexural Stiffness EI [kNm2]'])*1.e3,rtol=1.e-12)
        assert abs(self.L/self.D-5)<1e-10 and abs(self.e/self.L-1)<1e-10
        assert float(meta['Centrifuge g-level [g]'])==100 and float(meta['Sand Relative Density [-]'])==.8
    def matrix(self,k):
        return np.array([[0.,1.,self.mu,0.],[0.,0.,0.,1.],[k,0.,0.,0.],[0.,0.,-1.,0.]])
    def layer(self,k,h):return linalg.expm(self.matrix(k)*h)
    def head(self,ks,b):
        T=np.zeros((2,2))
        for k,h in zip(ks[::-1],[1-b,b-1/3,1/3]):
            count=max(1,math.ceil(h*(k**.25+math.sqrt(self.mu*k))/2.))
            F=self.layer(k,h/count)
            for _ in range(count):
                q=F[2:]+T@F[:2]
                T=np.linalg.solve(q[:,2:],q[:,:2])
        return T
    def datum(self,load,disp,angle):
        return np.array([disp/self.L,-np.deg2rad(angle)])/(load*self.L**2/self.EI)
    def basis(self,ks,b,z):
        coeff=self.head(ks,b)
        p=np.vstack([np.eye(2),-coeff])
        ans=[];d=0.;tol=1.e-8
        for v in np.unique(np.r_[0.,1/3,b,1.,z]):
            k=ks[int(d>=1/3)+int(d>=b)]
            p=self.layer(k,v-d)@p
            if v in z:ans.append(p[3].copy())
            d=v
        assert len(ans)==len(z)and abs(p[2:]).max()<tol*np.linalg.norm(coeff)
        return np.array(ans),coeff
    def fit(self,q,form):
        assert q[0]>0 and q[1]<0
        p=np.array([1,3,5])/6
        def pars(v):return np.exp(v[0])*p**(v[1]if len(v)>1 else 0.)
        def err(v):
            h=self.head(pars(v),2/3)
            return np.linalg.solve(h,self.force)/q-1.
        bounds=(np.log(.001),np.log(1.e5))
        if form=='uniform':
            starts=[[a] for a in (0.,4.,8.)]
            limit=([bounds[0]],[bounds[1]])
        else:
            starts=[[a,b]for a in (0.,4.,8.)for b in (.2,1.,3.)]
            limit=([bounds[0],0.],[bounds[1],4.])
        solutions=[optimize.least_squares(err,ini,bounds=limit,ftol=1e-12,xtol=1e-12,gtol=1e-12)for ini in starts]
        sol=min(solutions,key=lambda p:p.cost)
        assert sol.success
        return pars(sol.x),np.exp(sol.x[0]),sol.x[-1]if len(sol.x)>1 else 0.,np.linalg.norm(sol.fun)
    def continuation(self,ks,goal):
        ref=2/3
        assert np.all(np.diff(ks)>=0) and np.all(ks>0)
        yield ref,ks,0.,True,True,'reference'
        scale=np.maximum(abs(goal),1.e-14)
        for branch in (grid[grid<ref][::-1],grid[grid>ref]):
            seed=ks
            for b in branch:
                def err(v):
                    l=self.head(np.exp(v),b)
                    return ((l-goal)/scale)[[0,0,1],[0,1,1]]
                solutions=[]
                for initial in (seed,ks):
                    sol=optimize.least_squares(err,np.log(initial),bounds=(-18.,18.),max_nfev=180,
                        ftol=1.e-12,xtol=1.e-12,gtol=1.e-12)
                    k=np.exp(sol.x)
                    delta=float(np.max(abs(self.head(k,b)-goal)/scale))
                    monotone=bool(np.all(np.diff(k)>=0))
                    solutions.append((k,delta,monotone))
                    if monotone and delta<=1.e-7:break
                    if np.array_equal(seed,ks):break
                k,e,ok=min(solutions,key=lambda h:(not(h[1]<=1.e-7 and h[2]),h[1]))
                good=bool(e<=1.e-7)
                if good:seed=k
                yield b,k,e,good,ok,'matched' if good and ok else 'order'if good else 'residual'
    def direct(self,ks,b,z):
        d=np.unique(np.round(np.r_[0.,1/3,b,1.,z],14))
        n=len(d);K=np.zeros((n*2,n*2));elements=[]
        for i in range(n-1):
            r=.5*(d[i]+d[i+1])
            k=ks[int(r>1/3)+int(r>b)]
            P=self.layer(k,d[i+1]-d[i])
            a=P[:2,:2];w=P[:2,2:];c=P[2:,:2];h=P[2:,2:]
            inv=np.linalg.inv(w);E=np.block([[inv@a,-inv],[c-h@inv@a,h@inv]])
            u=slice(2*i,2*i+4)
            K[u,u]+=E;elements.append(E)
        rhs=np.zeros(n*2);rhs[:2]=self.force
        y=np.linalg.solve(K,rhs)
        mm=np.array([-(e@y[2*i:2*i+4])[1]for i,e in enumerate(elements)]+[0.])
        return y[:2],mm[np.searchsorted(d,np.round(z,14))]
    def ode(self,ks,b,z,state):
        pts=np.array([0.,1/3,b,1.])
        u=state.copy();result=np.zeros(len(z));seen=np.zeros(len(z),bool)
        for lo,hi,k in zip(pts[:-1],pts[1:],ks):
            def fun(s,y):
                v,t,w,m=y
                return np.array([t+self.mu*w,m,k*v,-w])
            val=integrate.solve_ivp(fun,(lo,hi),u,method='DOP853',dense_output=True,rtol=1e-12,atol=1e-14)
            assert val.success
            flags=(z>=lo)&(z<=hi)
            if flags.any():result[flags]=val.sol(z[flags])[3]
            seen|=flags;u=val.y[:,-1]
        assert seen.all()
        return result,abs(u[2:]).max()
def read(p):
    lines=p.read_text(encoding='utf-8-sig').splitlines()
    s=[p.strip()for p in lines if p.strip()]
    j=next(i for i,l in enumerate(s)if l.startswith('# Loading Results'))
    k=next(i for i,l in enumerate(s)if l.startswith('# Bending Moment by Depth'))
    v=next(i for i,l in enumerate(s)if l=='Parameter,Value')
    meta=dict(csv.reader(s[v+1:j]))
    T=pd.read_csv(io.StringIO('\n'.join(s[j+1:k])),float_precision='round_trip')
    B=pd.read_csv(io.StringIO('\n'.join(s[k+1:])),float_precision='round_trip')
    assert list(B.columns[1:])==['Step %d [Nm]'%i for i in T.Step]
    assert (np.diff(T['Time [s]'])>0).all() and len(B)==16 and np.isfinite(T.to_numpy()).all() and np.isfinite(B.to_numpy()).all()
    assert np.array_equal(T.Step,np.arange(1,len(T)+1))
    t=T.to_numpy(copy=True)
    t[:,4:6]*=1000
    d=-B.iloc[::-1,0].to_numpy();mom=B.iloc[::-1,1:].to_numpy().T
    np.testing.assert_allclose(d,np.r_[-.01,0.,.006*np.arange(1,15)],atol=1e-14)
    return meta,t,d,mom
def surface(raw,p,mode,index):
    t=raw.copy()
    if mode=='slope':
        return t
    force=t[:,5] if mode=='common' else t[:,4+index]
    if mode=='sensors':
        y=np.array([p.upper,p.lower])
        g=t[:,2:4]-force[:,None]*y**2*(3*p.e-y)/(6*p.EI)
        theta=(g[:,0]-g[:,1])/(y[0]-y[1])
        t[:,6]=g[:,0]-y[0]*theta
    elif mode in ('section','common'):
        theta=np.deg2rad(t[:,7])
    else:
        raise ValueError(mode)
    t[:,7]=np.rad2deg(theta-force/p.GA)
    return t

def at(t,M,v,threshold):
    ids=np.flatnonzero((v[1:]>=threshold)&(v[:-1]<threshold))
    if len(ids)==0:return None
    i=int(ids[0])
    w=(threshold-v[i])/(v[i+1]-v[i])
    assert 0<=w<=1
    return (1-w)*t[i]+w*t[i+1],(1-w)*M[i]+w*M[i+1]
def controls(p,ks,b,z):
    m,h=p.basis(ks,b,z)
    y=np.linalg.solve(h,p.force);val=m@y
    v,t=p.direct(ks,b,z)
    g,tip=p.ode(ks,b,z,np.r_[y,-p.force])
    km=abs(val-t).max()/max(abs(val))
    kt=abs(v-y).max()/max(abs(y))
    ie=abs(g-val).max()/max(abs(val))
    assert max(km,kt,ie,tip)<1.e-7,(km,kt,ie,tip)
    return dict(element_rel=km,head_rel=kt,ode_rel=ie,tip_abs=tip)
def test():
    meta=read(midas_source.files()['M1'])[0]
    p=Pile(meta)
    k=75.*(np.array([1.,3.,5.])/6)**1.4;h=p.head(k,2/3)
    q=np.linalg.solve(h,p.force)
    ks,a,g,e=p.fit(q,'power')
    assert max(abs(ks/k-1))<1e-7
    z=np.arange(1,15)/15
    for b in [.4,.5,2/3,.8,.9]:controls(p,k,b,z)
    for m in (1e-3,2.,1e3,1e5,np.exp(18)):
        h1=p.head(np.full(3,m),.4);h2=p.head(np.full(3,m),.87)
        np.testing.assert_allclose(h1,h2,rtol=2e-9,atol=1e-13)
        assert np.all(np.linalg.eigvalsh(h1)>0)
    np.testing.assert_allclose(p.basis(k,2/3,np.r_[0.,z])[0][0]@q,1.,atol=1e-12)
    print('Synthetic amplitude, exponent, free-end equilibrium, direct assembly and ODE verified',a,g,e)
def metrics(obs,pred,z):
    k=abs(obs).argmax();j=abs(pred).argmax();peak=abs(obs[k]);diff=pred-obs
    return dict(measured_peak_Nm=peak,model_peak_Nm=abs(pred[j]),peak_error_pct=100*(abs(pred[j])/peak-1),
                measured_depth_mm=z[k]*1000,model_depth_mm=z[j]*1000,shift_mm=1000*(z[j]-z[k]),
                nrmse_pct=100*np.mean(diff**2)**.5/peak,max_abs_Nm=max(abs(diff)))
def run(dest,pilot=False,readout='slope',selected=('LoadCell','SG')):
    files=midas_source.files();a,b=[read(files[k])for k in ('M1','M2')]
    assert all(a[0][k]==b[0][k]for k in a[0]if k!='Test Date')
    pile=Pile(a[0]);L=pile.L
    t1=a[1];t2=b[1]
    assert np.array_equal(a[2],b[2])
    z=a[2][2:];w=z/L
    qa=[];traces=[];frag=[];fit=[];indices=[];summary=[];curves=[];cases=[];verified=[];bound=[]
    for code,(meta,t,d,v)in zip(['M1','M2'],[a,b]):
        assert len(t)==len(v)
        for i,kind in enumerate(forces):
            load=t[:,4+i]
            for j in (0,1):
                e=load*(pile.e+d[j]);obs=v[:,j]
                qa.append(dict(test=code,count=len(t),sensor_height_m=-d[j],force=kind,
                 max_force_N=load.max(),duration_s=t[-1,1],max_disp_D_pct=max(t[:,6])*100/pile.D,
                 relative_equilibrium_rms=np.sqrt(np.mean((obs-e)**2))/max(abs(obs)),
                 relative_equilibrium_peak=abs(obs-e).max()/max(abs(obs))))
        for r in t:
            traces.append(dict(test=code,step=int(r[0]),time_s=r[1],u_mm=r[6]*1000,theta_deg=r[7],
                     u_pct=r[6]*100/pile.D,load_N=r[4],strain_force_N=r[5]))
    output(dest/'balance.csv',qa);output(dest/'records.csv',traces)
    for lv in ([2.]if pilot else levels):
        for i,kind in enumerate(forces):
            if kind not in selected: continue
            t1=surface(a[1],pile,readout,i)
            t2=surface(b[1],pile,readout,i)
            point=at(t1,a[3],t1[:,6],lv*pile.D/100)
            tag=dict(level_pct=lv,force=kind)
            if point is None:
                indices.append(dict(**tag,status='M1 did not reach',load_N=None,s1=None,s2=None));continue
            m1,r1=point
            H=m1[4+i]
            pair=at(t2,b[3],t2[:,4+i],H)
            if pair is None:
                indices.append(dict(**tag,status='M2 did not reach',load_N=H,s1=m1[0],s2=None));continue
            m2,r2=pair
            indices.append(dict(**tag,status='ok',load_N=H,s1=m1[0],s2=m2[0]))
            q1=pile.datum(H,*m1[6:8]);q2=pile.datum(H,*m2[6:8])
            for v in ('uniform','power'):
                k,amp,gamma,objective=pile.fit(q1,v)
                op,h=pile.basis(k,2/3,w);u=np.linalg.solve(h,pile.force)
                observed=r2[2:]
                ver=controls(pile,k,2/3,w)
                verified.append(dict(**tag,form=v,**ver))
                fit.append(dict(**tag,form=v,k0=amp,gamma=gamma,k1=k[0],k2=k[1],k3=k[2],
                  m1_objective=objective,disp_cal_pct=100*(u[0]/q1[0]-1),angle_cal_pct=100*(u[1]/q1[1]-1),
                  disp_test_pct=100*(u[0]/q2[0]-1),angle_test_pct=100*(u[1]/q2[1]-1),load_N=H,
                  cal_u_mm=m1[6]*1e3,cal_angle_deg=m1[7],test_u_mm=m2[6]*1e3,test_angle_deg=m2[7],
                  pred_u_mm=u[0]*H*L**3/pile.EI*1e3,pred_angle_deg=-np.rad2deg(u[1]*H*L**2/pile.EI),
                  k11=h[0,0],k12=h[0,1],k22=h[1,1],EI_Nm2=pile.EI,GA_N=pile.GA,stiffness_scale_N_m2=pile.scale))
                for estimator,mot in [('load',u),('kinematic',q2)]:
                    pred=H*L*op@mot
                    summary.append(dict(**tag,form=v,mode=estimator,**metrics(observed,pred,z)))
                    for j,s in enumerate(z):
                        curves.append(dict(**tag,form=v,mode=estimator,depth_mm=s*1e3,observed_Nm=observed[j],
                              reference_Nm=pred[j],M1_Nm=r1[j+2]))
                if v=='power':ref=k;goal=h
            history={'load':[],'kinematic':[]}
            for loc,k,er,close,mon,reason in pile.continuation(ref,goal):
                row=dict(**tag,b_over_L=loc,k1=k[0],k2=k[1],k3=k[2],matched=int(close),monotone=int(mon),residual=er,
                         used=int(close and mon),state=reason)
                frag.append(row)
                if not close or not mon:continue
                op,h=pile.basis(k,loc,w)
                vel=np.linalg.solve(h,pile.force)
                row.update(q_rel=np.max(abs(vel/q1-1)),**controls(pile,k,loc,w))
                for estimator,mot in [('load',vel),('kinematic',q2)]:
                    M=H*L*op@mot
                    history[estimator].append(M)
                    cases.append(dict(**tag,b_over_L=loc,mode=estimator,**metrics(observed,M,z)))
            for estimator,values in history.items():
                stack=np.stack(values)
                peaks=np.abs(stack).max(1);top=max(abs(observed))
                left=stack.min(0);right=stack.max(0);gap=right-left
                bound.append(dict(**tag,mode=estimator,n=len(stack),low_Nm=peaks.min(),high_Nm=peaks.max(),
                    target_Nm=top,span_Nm=np.ptp(peaks),span_pct=100*np.ptp(peaks)/peaks.min(),
                    same_depth_gap_Nm=gap.max(),largest_gap_mm=z[gap.argmax()]*1000,
                    encloses=int(peaks.min()<=top<=peaks.max()),inside_depths=((left<=observed)&(observed<=right)).sum()))
                for j,s in enumerate(z):
                    curves.append(dict(**tag,form='bounds',mode=estimator,depth_mm=s*1e3,observed_Nm=observed[j],
                             M1_Nm=r1[j+2],low_Nm=left[j],high_Nm=right[j]))
            print('Level',lv,'load',kind,H,'matches',len(history['load']),flush=True)
    for name,data in [('match',frag),('fits',fit),('sampling',indices),('peak_summary',summary),('profiles',curves),
                  ('cases',cases),('verification',verified),('range',bound)]:output(dest/(name+'.csv'),data)
    assert len(indices)==len(selected)*(1 if pilot else len(levels)) and all(row["status"]=="ok" for row in indices)
