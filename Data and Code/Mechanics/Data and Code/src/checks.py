from base import *
import frame,pile,transient
from scipy.linalg import expm,solve,norm
from scipy.signal import lsim
def oscillator_reference(omega,zeta,dt,ag):

    B=np.array([[0.,1,0.,0.],[-omega**2,-2*zeta*omega,-1.,0.],[0,0,0.,1.],[0.,0.,0.,0.]])
    E=expm(dt*B)
    x=np.zeros((2,len(ag)))
    for i in range(len(ag)-1):
        x[:,i+1]=E[:2,:2]@x[:,i]+E[:2,2:]@[ag[i],(ag[i+1]-ag[i])/dt]
    return x
def tests(dest):
    rows=[]
    def test(name,value,limit,unit='relative'):
        ok=bool(np.isfinite(value) and value<=limit)
        rows.append(dict(test=name,measured=float(value),threshold=limit,unit=unit,passed=ok))
        if not ok:print('FAILED',rows[-1])
    v=np.array([1.8,-3.75,1.9]); p=frame.shell(frame.SECT[0])
    k,_=frame.beam(v,*p[2:6]);shift=np.eye(6);shift[:3,3:]=-frame.skew(v)
    test('Beam rigid motion',norm(k@np.vstack((np.eye(6),shift)))/norm(k),2.e-13)
    L=12.;a=np.array([L,0.,0.]);k,_=frame.beam(a,*p[2:6])
    test('Beam bending and shear',abs(np.linalg.inv(k[6:,6:])[1,1]/(L**3/(3*p[3])+L/p[5])-1),1.e-12)
    for fam in [75,80]:
        for b in [5,8]:
            H=pile.head(fam)
            u=pile.operators(fam,b)
            test('Closed head %s/%s'%(fam,b),abs(u[0,2:]/H+1).max(),1.e-7)
            d=transient.impedance_control(fam,b)
            test('Assembled pile versus continuous %s/%s'%(fam,b),d[0]['rel_norm'],1e-7)

    A,Z=p[:2]
    K,act=frame.beam(a,*p[2:6])
    testload=np.zeros((6,3))
    testload[0,0]=1.e6; testload[4,1]=1.e6; testload[5,2]=1.e6
    u=np.vstack((np.zeros_like(testload),solve(K[6:,6:],testload)))
    for end in (0,1):
        r=frame.cut_stress(act,end,A,Z)@u
        test('Axial positive and section axes at end %d'%end,norm(np.diag([A,Z,Z])@r-np.eye(3)),5.e-13)

    v=frame.POINT[18]-frame.POINT[0];x=v/np.linalg.norm(v)
    _,act=frame.beam(v,*p[2:6]);uu=np.zeros(12);uu[6:9]=x*np.linalg.norm(v)*1.e-6
    s=np.stack([frame.cut_stress(act,k,A,Z)@uu for k in (0,1)])
    test('Inclined axial tension both ends',np.max(abs(s/[p[2]/A*1.e-12,1.,1.]-[1.,0.,0.])),1.e-11)

    toy=np.array([np.arange(7.),np.arange(7.)*3,np.ones(7),np.zeros(7)])
    test('Singular hull fallback',len(toy.T)-len(transient.hull(toy)),0,'samples')
    q=table(OLD/'layer_response.csv')
    for model in ('K75','K80','P80d5','P75d8'):
        st=frame.structure(model,project=True)
        w=solve(st.K,st.meas[5].T*1.e6,assume_a='pos')

        r=st.head@w;fam=st.fam
        comp=[]
        for b in ([st.b] if st.b else [5,6,7,8]):
            for ip in range(3):
                for axis in range(2):
                    j=4*ip
                    if st.b:
                        v=st.mom@(st.R@w[:,axis]);x=v.reshape((3,2,-1))[ip];e=np.hypot(*x)
                        h=st.ns
                    else:
                        X=r[j:j+4,axis].reshape(2,2)
                        e=np.linalg.norm(pile.operators(fam,b)[:,3]@X.T,axis=1);h=8
                    bch=q[(q.pile==ip+16)&(q.axisID==axis+1)&(q.boundary_m==b)&np.isclose(q.eta,fam/100)&(q.per_m==8)].iloc[0]
                    comp.extend(np.array([e[0],e[5*h],e[6*h],e[8*h]])/
                                bch[['head_MNm','at5_MNm','at6_MNm','at8_MNm']].to_numpy(float)-1)
        test('Top static recovery vs MATLAB '+model,np.max(abs(np.array(comp))),1.e-6)

        topw=st.meas[5]@w
        test('Static reciprocity '+model,np.linalg.norm(topw-topw.T)/np.linalg.norm(topw),2e-8)
        if model=='K80':
            f=frame.modes(st,None)
            for hz in [.15,1.,4.,12.]:
                lam=(hz*2*np.pi)**2;v=solve(st.K-lam*st.M,-st.P[:,1],assume_a='sym')
                a=st.stress@(st.R@v)
                b=f['stress']@(-f['F'][:,1]/(f['om']**2-lam))
                test('Direct frequency solve %.2f Hz'%hz,norm(a-b)/norm(a),1.e-6)

    dt=.005;t=np.arange(2250)*dt
    acc=.3*np.cos(t*1.2)+.225*np.cos(t*7.5)+.45*np.sin(80*t)
    for z in [0.,.02,.05]:
        om=2*np.pi*np.array([.23,2.3,32.,109.])
        q=transient.modal(acc,dt,om,np.ones(len(om)),z)
        for w,u in zip(om,q):
            v=oscillator_reference(w,z,dt,acc)
            test('Augmented state z=%.3g w=%.5g'%(z,w),max(abs(u-v[0]))/max(abs(v[0])),5e-9)
    omega=2*np.pi*.77
    u=transient.modal(np.ones_like(t),dt,np.array([omega]),np.ones(1),0.)[0]
    test('Constant base acceleration',max(abs(u*omega**2+1-np.cos(omega*t))),1.e-9,'normalised')

    h=np.stack([np.sin(w*t)for w in [.5,.9,2.1,3.3]])*np.exp(-t/2.)*.0001
    h=np.vstack((h,h*.4,h*.6))
    _,a=transient.recover_hist(h,80);_,b=transient.recover_hist(h,80,full=True)
    test('Hull projection versus all samples',np.max(abs(a-b))/np.max(b),1e-11)

    ff=frame.solve_structure('K80',CFG);sig=np.tile(acc,4)
    meta=dict(event='harmonic',dt_s=dt,station='control',split='test',duration_s=(len(sig)-1)*dt)
    r,*_=transient.transient(ff,meta,sig,'Y',tail=0,light=True,skiprecover=True)
    sg,_=transient.ground(sig,dt,1,0)
    ref=transient.modal(sg,dt,ff['om'],ff['F'][:,1],.02)
    test('Block boundary and modal sign',abs(abs(ff['meas'][0,1]@ref).max()/r['D']-1),1.e-10)
    sr=(ff['stress']@ref).reshape(126,3,-1)
    test('Stress resultant direct trace',abs((abs(sr[:,0])+np.hypot(sr[:,1],sr[:,2])).max()/r['peak_MPa']-1),1e-11)

    sig=np.sin(t*4.1);om=2.*np.pi;zz=.02
    g=np.interp(np.arange(2*len(t)-1)*.5,np.arange(len(t)),sig)
    u,v=oscillator_reference(om,zz,dt/2,g)
    from scipy.integrate import simpson
    work=-simpson(g*v,dx=dt/2)
    dissip=2*om*zz*simpson(v**2,dx=dt/2)
    test('Oscillator energy',abs(work-dissip-.5*(v[-1]**2+om**2*u[-1]**2))/abs(work),2.e-6)
    df=output(dest/'module_checks.csv',rows)
    assert df.passed.all()
    print(len(df),'module checks passed.')
    return df