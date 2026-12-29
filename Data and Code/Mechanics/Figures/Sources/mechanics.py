from artwork import *
def grouped(a,u,x,y,plus=True):
    for cohort,ax,idx,tag in [('Initial','X',4,'X'),('Initial','Y',2,'Y'),('Additional','Y',1,'Y dates'),('Sites','Y',3,'Y sites')]:
        v=u[(u.cohort==cohort)&(u.axis==ax)]
        if len(v):dot(a,v[x],v[y],idx,tag,ms=4.1)
def fS8():
    p=Plate('S8',h=347)
    series=paired();d=series[series.target=='All'].copy();d['abs_d']=abs(d.drift_pct)
    p.data('matched_responses',series)
    u=d[d.family==80];v=d[d.family==75]
    a=p.panel(0,0,left=44);grouped(a,u,'abs_d','pile_dynamic_pct')
    ref(a,5);logaxis(a,'x',[.0001,.001,.01,.1]);axes(a,'Absolute tower drift change (%)','Pile moment change (%)',
                       yt=[5,5.3,5.6,5.9,6.2],xl=(min(u.abs_d)*.63,.12),yl=(4.79,6.29))
    p.legend(a,4,columnspacing=.65,handlelength=1.5)
    a=p.panel(0,1,left=46)
    grouped(a,v,'pile_recovered_pct','pile_dynamic_pct')
    q=[-.002,.0205];ref(a);L(a,q,q,5,'Identity',ls=dots,lw=.85,zorder=1.9)
    axes(a,'Condensed moment change (%)','Inertial moment change (%)',
        [0,.005,.01,.015,.02],[0,.005,.01,.015,.02],q,q);p.legend(a,4,columnspacing=.65,handlelength=1.5)
    a=p.panel(1,0,left=44)
    w=series[(series.family==80)&(series.target!='All')].pivot(index=['event','cohort','axis'],columns='target',
                                values='pile_dynamic_pct').reset_index()
    grouped(a,w,'H16','Others');ref(a,5);ref(a,5,True)
    axes(a,'Pile 16 moment change (%)','Other piles change (%)',[0,1,2,3,4,5,6],xl=(min(0,w.H16.min()-.35),6.6))
    p.legend(a,4,columnspacing=.65,handlelength=1.5)
    a=p.panel(1,1,left=41)
    rows=[]
    for cohort,ax,idx,tag in [('Initial','X',4,'X'),('Initial','Y',2,'Y'),('Additional','Y',1,'Y dates'),('Sites','Y',3,'Y sites')]:
        s=u[(u.cohort==cohort)&(u.axis==ax)]
        ex=np.sort(abs(s.pile_dynamic_pct))
        th=np.r_[4.7,ex,6.4]
        bins=100*np.array([sum((s.abs_d<=1)&(s.pile_dynamic_pct.abs()>i))/len(s) for i in th])
        rows.extend(dict(cohort=cohort,axis=ax,threshold=i,fraction_pct=z)for i,z in zip(th,bins))
        L(a,th,bins,idx,tag,drawstyle='steps-post',ls={4:cross,2:solid,1:dashes,3:dots}[idx])
    ref(a,5,True)
    axes(a,'Pile moment tolerance (%)','Cases meeting both tests (%)',[4.8,5.2,5.6,6,6.4],[0,25,50,75,100],(4.7,6.42),(-5,106))
    p.legend(a,4,columnspacing=.65,handlelength=1.5)
    p.data('threshold_steps',rows);p.done()
