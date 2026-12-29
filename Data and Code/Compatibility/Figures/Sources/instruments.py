from artwork import *
from foundation import compact,groupmarks
import geometry as rect
path=out/'paired_sensors'
fixed=path/'all';policy=path/'policy'
lab=['2.5','6','2.5+6']
def chosen(d):
    return d.loc[(d.group!='development')&(d.mesh_m==.5)].copy()
def allcases():
    d=chosen(rd('cases',fixed))
    assert len(d)==2000
    d['lost']=(d.single_low_pct<=setting())&(d.fitted1_covers==0)
    d['gained']=(d.single_high_pct<=setting())&(d.fitted1_precise==1)
    return d
def setting():return rd('settings',fixed).set_index('rule').at['fitted1','e_pct']
def example(b):
    ev='2020p092995'
    src=out/('joint'if b==8 else 'interior_test')/'all'
    def select(d):return d.loc[(d.mesh_m==.5)&(d.event==ev)&(d.b_m==b)]
    z=select(rd('decisions',src)).sort_values('depth_m')
    tab=select(rd('library',src)).sort_values('interface_m')
    cfg=rd('settings',fixed).set_index('rule').loc['fitted1']
    assert len(tab)==769 and z.station.iat[0]=='TUWZ'
    A,B=rect.edges(tab[['d2p5','d6']].to_numpy().T,z.signal_margin.to_numpy()[:2,None])
    y=z.signal.to_numpy()[:2];h=np.repeat(cfg.scale_MNm*.1,2);e=cfg.e_pct*.01
    w,L,R=rect.coords(A,B,y,h,e)
    t=tab.target.to_numpy();target=z.target.iat[0];v=z.target_margin.iat[0]
    X=pd.DataFrame(dict(interface_m=tab.interface_m.to_numpy(),eligible=(t*(1-v)<=target)&(t*(1+v)>=target)))
    for k in range(2):
        X['lower'+str(k+1)]=2*L[k]/w[k]-1
        X['upper'+str(k+1)]=2*R[k]/w[k]-1
        X['covers'+str(k+1)]=(L[k]<=0)&(R[k]>=w[k])
    X['z']=target;X['target_low']=t*(1-v);X['target_high']=t*(1+v)
    return X
def fS30():
    p=Plate('S30',h=500,rows=3)
    d=allcases()
    g=chosen(rd('events',fixed))
    labels=['2.5+6','2.5+19.5','2.5+20','6+19.5','6+20','19.5+20']
    q=d[d.channels==2]
    p.data('paired_cases',q)
    vals=q.groupby('layout')[['strict_precision_gain','strict_coverage_cost','gained','lost']].sum().loc[labels]
    p.data('contacts',vals.reset_index())
    assert not vals.gained.any()
    for j,(n,lab1,lab2)in enumerate([('strict_precision_gain','Larger upper limit','Precision gained'),('strict_coverage_cost','Larger lower limit','Coverage lost')]):
        a=p.panel(0,j,left=62,right=16,top=22,ygrid=False)
        x=np.arange(len(vals))[::-1]
        y=vals[n].values
        z=vals['lost' if j else 'gained'].values
        a.barh(x,y,height=.58,color=shade(rust if j else teal,.29),label=lab1)
        color=rust if j else teal
        dot(a,z,x,[2,1][j],lab2,mfc=color,ms=4.)
        for t,v,cnt in zip(x,y,z):a.text(v+1.1,t,str(v)+' / '+str(cnt),ha='left',va='center',fontsize=8.5,color=navy)
        a.set_yticks(x,labels)
        axes(a,'Cases out of 200','Depths (m)',xt=[0,10,20,30,40],xl=(-1.65,49),yl=(-.57,5.57))
        handles,labels1=a.get_legend_handles_labels()
        compact(p,a,2,handles=handles[::-1])
    steps=[]
    for j,k in enumerate(['6','2.5+6']):
        a=p.panel(1,j,left=34,right=12)
        s=g[g.layout==k];assert len(s)==50
        points=np.unique(np.r_[0.,s.lo_pct.to_numpy(),s.hi_pct.to_numpy(),.55,setting()])
        x=points[points<=.55]
        good=x[:,None]>=s.lo_pct.to_numpy();tight=x[:,None]<s.hi_pct.to_numpy()
        ref(a,setting(),True)
        for i,(n0,mask)in enumerate([('Precision',tight),('Coverage',good),('Both',good&tight)]):
            y=mask.sum(axis=1)
            L(a,x,y,i,'Joint' if n0=='Both' else n0,drawstyle='steps-post',ls=[dashes,dots,solid][i],lw=[1.16,1.35,1.75][i],zorder=[3,4,2][i])
            steps.extend(dict(layout=k,e_pct=e,test=n0,count=u)for e,u in zip(x,y))
        axes(a,'Relative tolerance at '+k+' m (%)','Events out of 50',[0,.1,.2,.3,.4,.5],[0,10,20,30,40,50],(-.006,.553),(-2.2,53))
        compact(p,a,3)
    p.data('thresholds',steps)
    for j,b in enumerate([6,8]):
        a=p.panel(2,j,left=52,right=11,top=23,ygrid=False)
        t=example(b)
        p.data('support_'+str(b),t)
        sets=[t.eligible,t.covers1,t.covers2,t.covers1&t.covers2&t.eligible]
        cs=[navy,blue,teal,purple]
        for k,mask in enumerate(sets):
            v=t.loc[mask,'interface_m'].to_numpy()
            if len(v):
                idx=np.flatnonzero(np.diff(v)>.004)+1
                for sl in np.split(v,idx):
                    a.hlines(3-k,sl[0]-.5/256,sl[-1]+.5/256,color=cs[k],lw=8.5)
            a.text(8.41,3-k,str(len(v)),va='center',ha='right',color=cs[k],fontsize=8.65,fontweight='bold')
        a.set_yticks([3,2,1,0],['Target','2.5 m','6 m','All three'])
        ref(a,b,True)
        for tick,col in zip(a.get_yticklabels(),cs):tick.set_color(col)
        compact(p,a,1,handles=[keyline(a,'Generating interface',grey,dashes)])
        axes(a,'Candidate interface depth (m)','',[5,5.5,6,6.5,7,7.5,8],xl=(4.97,8.45),yl=(-.52,3.52))
    p.done()
