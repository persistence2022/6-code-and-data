from fractions import Fraction as Rat
import numpy as np,pandas as pd,math
from mechanics import dense,depths,cols,save
import allowance as a
def intervals(v,t,floor):

    import collections
    L=.99*v-floor;U=1.01*v+floor
    answer=[]
    for jj in range(len(v)):
        lo,hi=L[jj],U[jj]
        st=np.argsort(lo,kind='stable')
        a=collections.deque();b=collections.deque()
        best=0.;p=q=0
        for i in st:
            while a and hi[a[0]]<lo[i]:a.popleft()
            while b and hi[b[0]]<lo[i]:b.popleft()
            while a and t[a[-1]]>=t[i]:a.pop()
            while b and t[b[-1]]<=t[i]:b.pop()
            a.append(i);b.append(i)
            u,w=t[a[0]],t[b[0]]
            r=100*(w-u)/(w+u)
            if r>best:best,p,q=r,a[0],b[0]
        assert max(lo[p],lo[q])<=min(hi[p],hi[q])+1e-12
        answer.append((best,p,q))
    return answer
def brute(v,t,alpha):
    a,b=np.triu_indices(len(t),1)
    y=np.abs(t[b]-t[a])/(t[b]+t[a])*100
    return np.array([np.max(y*(abs(x[b]-x[a])<=.01*(x[b]+x[a])+2*alpha))for x in v])
def path(Y,V,T,U,f,e=Rat(1,100)):

    assert T>0 and U>0 and f>=0 and e>0 and e<1
    a,b=sorted((Y+f/e,V+f/e))
    assert a>0
    c=(1+e)/(1-e)
    m=max(1,math.ceil(math.log(float(b/a))/math.log(float(c))))
    while m>1 and a*c**(m-1)>=b:m-=1
    while a*c**m<b:m+=1
    assert a*c**m>=b and (m==1 or a*c**(m-1)<b)
    L,H=sorted((T,U))

    n=10**13
    k=math.floor(n*math.tanh(math.log(float(H/L))/(2*m)))
    def ok(i):return (n+i)**m*L<=(n-i)**m*H
    while k>0 and not ok(k):k-=1
    while ok(k+1):k+=1
    assert ok(k) and not ok(k+1)
    return m,Rat(k,n),Rat(k+1,n)
def frontier(Y,T,ref,tau,eps):
    assert (Y>0).all()and(T>0).all()and ref>0
    i,j=np.triu_indices(len(T),1)
    use=abs(T[i]-T[j])>tau*(T[i]+T[j])
    p=i[use];q=j[use]
    if not len(p):return np.full((len(Y),len(eps),3),[np.inf,-1,-1])
    sol=np.zeros((len(Y),len(eps),3))
    for n,y in enumerate(Y):
        a=y[p];b=y[q];x=abs(a-b);c=a+b
        for k,u in enumerate(eps):
            v=x-u*c;ii=v.argmin()
            sol[n,k]=v[ii]/(2*ref),p[ii],q[ii]
    return sol

def resolution(records,folder):
    rows=[];paths=[];thresholds=[];sens=[];arrays=[]
    for event,station,group,x,t,residual in records:
        ref=x[12,::64].max()
        base=dict(event=event,station=station,group=group)
        arrays.append(pd.DataFrame(dict(**base,interface_m=dense,target_MNm=t,**{f'signal_z{j:02d}':v for j,v in enumerate(x)})))
        for n in [4,13]:
            step=768//(n-1)
            z=x[12,::step];s=t[::step]
            for pct in [0,.1,.25,.5,.75,1,1.5,2,3,4,5]:
                r,_=a.worst(z,s,pct/100,0,0,0,verify=True)
                sens.append(dict(**base,profiles=n,error_pct=pct,before=100*a.radius(s.min(),s.max()),after=100*r))
        for alpha in [0.,.1]:
            floor=ref*(alpha/100)
            prev=np.zeros(41)
            for n in [13,25,49,97,193,385,769]:
                step=768//(n-1);y=x[:,::step];s=t[::step];b=dense[::step]
                answers=intervals(y,s,floor)
                rad=np.array([r[0]for r in answers])
                if n==13:
                    assert max(abs(rad-brute(y,s,floor)))<1.e-9
                assert np.all(rad+1e-10>=prev)
                for j,(v,p,q) in enumerate(answers):
                    rows.append(dict(**base,profiles=n,depth_m=j*.5,floor_pct=alpha,radius_pct=v,b_low=b[p],b_high=b[q],
                      target_low=s[p],target_high=s[q],overlap_min=.99*max(y[j,p],y[j,q])-floor,
                      overlap_max=1.01*min(y[j,p],y[j,q])+floor,min_signal=100*y[j].min()/ref,max_signal=100*y[j].max()/ref,
                      before_pct=100*a.radius(s.min(),s.max()),reference=ref))
                prev=rad
            for dep in depths:
                j=int(2*dep);u,v=x[j,[0,-1]]
                m,l,r=path(*[Rat(format(q,'.17g'))for q in (u,v,t[0],t[-1],floor)])
                paths.append(dict(**base,depth_m=dep,floor_pct=alpha,links=m,lower_pct=float(l*100),
                           upper_pct=float(r*100),finite_radius_pct=rad[j]))
        levels=np.arange(9)*.0025
        for j,crit in enumerate(frontier(x,t,ref,.01,levels)):
            for e,(alpha,l,r)in zip(levels,crit):
                thresholds.append(dict(**base,depth_m=.5*j,relative_pct=100*e,critical_floor_pct=100*alpha,
                                        low_b_m=dense[int(l)],high_b_m=dense[int(r)]))
    save(folder,'resolution',rows);save(folder,'calibration_path',paths);save(folder,'critical_floor',thresholds)
    save(folder,'at_six_metres',sens);save(folder,'condensed',pd.concat(arrays,ignore_index=True))

def margins(cases):
    c=cases[(cases.group=='development')&(cases.mesh_m==.5)&cases.b_m.isin([5,8])]
    assert len(c)==72 and c.event.nunique()==9
    g=c.groupby('depth_m',as_index=False).agg(signal_margin=('bias_x','max'),target_margin=('bias_t','max'),cases=('event','size'))
    assert g.cases.eq(18).all()
    g[['target_margin','signal_margin']]+=32*np.finfo(float).eps
    return g

def dynamics(dec,lib,folder):
    margin=margins(dec);save(folder,'allowances',margin)
    d=dec.merge(margin,on='depth_m',validate='m:1')
    mid=[];ablation=[];summary=[];lim=[]
    info=['event','station','group','b_m','mesh_m']
    k=lib.groupby(info)
    for ix,(key,s)in enumerate(d.groupby(info)):
        event,station,group,b,mesh=key
        g=k.get_group(key).sort_values('interface_m')
        t=g.target.values
        idx=int(256*(b-5))
        for col,r in zip(cols,s.sort_values('depth_m').itertuples(index=False)):
            x=g[col].to_numpy()
            u,v=r.signal_margin,r.target_margin
            y,z=r.signal,r.target;f=.001*r.reference
            p=a.classify(x,t,y,z,u,v,f,idx,deep=(ix%37==0))
            item=r._asdict();summary.append(dict(**item,**p))
            base=dict(zip(info,key),depth_m=r.depth_m)
            if b in [5,8]:
                for alpha in [0,.1]:
                    fl=alpha/100*r.reference
                    high,_,_=a.critical(x,t,u,v,fl)
                    lim.append(dict(**base,floor_pct=alpha,critical_pct=high*100))
                    if r.depth_m in [6,19.5] and alpha==0:
                        for du,dv,rule in [(0.,0.,'none'),(u,0.,'signal'),(0.,v,'target'),(u,v,'both')]:
                            L,H=a.band(x[::64],.01,0.,du)
                            ok=(L<=y)&(y<=H);s0=t[::64][ok]
                            lo=s0.min()*(1-dv)if len(s0)else np.nan;hi=s0.max()*(1+dv)if len(s0)else np.nan
                            mid.append(dict(**base,rule=rule,retained=len(s0),true_in=ok[idx//64],none=not len(s0),
                                 contains=lo<=z<=hi,outside=len(s0)>0 and not lo<=z<=hi,
                                 relative_halfwidth=100*a.radius(lo,hi),lo=lo,hi=hi,signal_error_pct=100*r.bias_x))
                    if mesh==.5 and group=='evaluation':
                        for du,dv,rule in [(0.,0.,'none'),(u,0.,'signal'),(0.,v,'target'),(u,v,'both')]:
                            rho,_=a.worst(x,t,.01,fl,du,dv)
                            ablation.append(dict(**base,rule=rule,floor_pct=alpha,worst_pct=100*rho,
                               **a.consequences(x,t,.01,fl,du,dv,y,z,idx)))
    save(folder,'central_reading',mid);save(folder,'single_bounds',lim);save(folder,'separate_errors',ablation)
    return save(folder,'fixed_floor',summary)
