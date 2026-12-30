from artwork import *
from itertools import combinations
base=out/'paired_sensors'
area=base/'selection_bound'
meshes=(.50,.25)
leg=('0.50 m mesh','0.25 m mesh')
depths=('2.5','6','19.5','20')
labels=['pair'+str(j+1)for j in range(6)]
def bounds(p,s):
    a=p.panel(0,0,left=39,right=10,bot=41)
    b=p.panel(0,1,left=39,right=10,bot=41)
    levels=['best_fixed','by_event','by_case','by_corner']
    for i,mesh in enumerate(meshes):
        t=s.loc[mesh]
        assert t.best_fixed==t[labels].max()
        assert (np.diff(t[levels])>=0).all()
        x=np.arange(6)+(i-.5)*.36
        y=t[labels].to_numpy()
        a.vlines(x,18,y,color=cols[i],lw=1.08,zorder=2)
        dot(a,x,y,i,leg[i],mfc=cols[i]if i else'white',ms=4.2)
        for q,v in zip(x,y):
            a.text(q,v+.31,str(v),va='bottom',ha='center',color=cols[i],fontsize=8.6)
        x=np.arange(4)
        y=t[levels].to_numpy()
        L(b,x,y,i,leg[i],True,ms=4.3,mfc=cols[i]if i else'white')
        for q,v in zip(x,y):
            b.text(q+(.08 if i==0 else -.065),v+(.78 if i else -.78),str(v),va='bottom'if i else'top',
                   ha='center',color=cols[i],fontsize=8.6)
    a.set_xticks(range(6),[u+'\n'+v for u,v in combinations(depths,2)])
    axes(a,'Paired depths (m)','Events out of 50',yt=[18,20,22,24],xl=(-.57,5.57),yl=(18,25.25))
    b.set_xticks(range(4),['One\npair','Each\nevent','Each\ncase','Each\nreading'])
    axes(b,'When the pair may change','Events out of 50',yt=range(20,37,4),xl=(-.32,3.29),yl=(18.6,37.7))
    assert s.single_joint.eq(36).all()
    ref(b,36,label='Both at 6 m')
    p.legend(a);p.legend(b,nc=3,handlelength=1.32,columnspacing=.70)
    p.data('ceilings',s.reset_index())
def conflict(p):
    d=out/'joint/all'
    def values(name):
        r=rd(name,d)
        return r.loc[(r.mesh_m==.50)&(r.event=='1612426')&(r.b_m==5)].copy()
    r=values('decisions').sort_values('depth_m')
    b=values('library').sort_values('interface_m')
    assert set(b.station)=={'WCDS'} and np.array_equal(b.interface_m,5+np.arange(769)/256)
    w=rd('selection',base/'all')
    t=w.loc[(w.chosen==1)&(w.channels==1)].iloc[0]
    assert t.layout=='6'
    e=t.setting_pct/100
    h=t.per_unit_MNm
    x=b.interface_m.to_numpy()
    a=p.panel(1,0,left=42,right=11)
    f=p.panel(1,1,left=42,right=11)
    for o in (a,f):ref(o)
    mats=[]
    for j,(ch,col,k,ls,sign) in enumerate(zip(r.itertuples(),('d2p5','d6','d19p5','d20'),
            (0,2,3,4),(solid,dashes,cross,dots),(-1,-1,1,1),strict=True)):
        y,m=ch.signal,ch.signal_margin
        assert ch.depth_m==float(depths[j])
        g=(1+sign*e)*sign*(y-(1+sign*m)*b[col].to_numpy())/(e*(y+h))
        assert (g.min()>0)==(j>=2)
        mats.append(pd.DataFrame(dict(event=ch.event,station=ch.station,mesh_m=ch.mesh_m,b_m=ch.b_m,
            depth_m=ch.depth_m,interface_m=x,truth_MNm=y,prediction_MNm=b[col],relative_margin=m,
            tolerance=e,floor_MNm=e*h,side='L'if sign<0 else'H',gap_in_halfwidths=g,plotted=(x<=x[20])if j<2 else True)))
        sl=slice(None,21 if j<2 else None)
        L(a if j<2 else f,x[sl],g[sl],k,depths[j]+' m',True,
               ls=ls,markevery=(0,5)if j==0 else (3,5)if j==1 else (112,96)if j==2 else (152,96))
    r=pd.concat(mats,ignore_index=True)
    assert np.maximum(*(r.loc[r.depth_m==dep,'gap_in_halfwidths'].to_numpy()for dep in (2.5,6))).min()>0
    p.data('wcds',r)
    axes(a,'Candidate interface (m)','Low-side gap (half-widths)',xt=[5,5.02,5.04,5.06,5.08],
         yt=[-.3,0,.3,.6,.9],xl=(4.998,5.082),yl=(-.38,1.09))
    axes(f,'Candidate interface (m)','High-side gap (half-widths)',xt=[5,5.5,6,6.5,7,7.5,8],
         yt=[0,.5,1,1.5,2,2.5],xl=(4.92,8.08),yl=(-.08,2.57))
    p.legend(a);p.legend(f)
def implication(p):
    d=rd('corners',area)
    e=rd('events',area)
    z=d.loc[(d.side=='LLHH')&(d.excluded==1)].copy()
    assert set(z.b_m)=={5}
    assert (z.box_halfwidth_fraction>0).all()
    coarse=z.loc[z.mesh_m==.50].sort_values('box_halfwidth_fraction')
    assert coarse.event.nunique()==len(coarse)==20 and set(z.event)==set(coarse.event)
    z['order']=z.event.map(dict(zip(coarse.event,range(1,len(coarse)+1))))
    z['width_pct']=100*z.box_halfwidth_fraction
    z=z.sort_values(['order','mesh_m'])
    p.data('neighbourhood',z)
    a=p.panel(2,0,left=45,right=10)
    logaxis(a,'y',[.001,.01,.1,1,10,100])
    n=int(z.loc[z.event=='1612426','order'].iloc[0])
    a.axvspan(n-.51,n+.51,facecolor=shade(teal,.13),ec='none',zorder=.7)
    b=p.panel(2,1,left=39,right=10)
    rows=[]
    for j,mesh in enumerate(meshes):
        u=z.loc[z.mesh_m==mesh]
        dot(a,u.order+(j-.5)*.48,u.width_pct,j,leg[j],mfc=cols[j]if j else'white',ms=3.42)
        c=e.loc[(e.mesh_m==mesh)&(e.single_joint==1)]
        reject=[len(c.loc[(c.group==g)&(c.by_corner==0)]) for g in ('evaluation','dates','new')]
        denom=[len(c.loc[c.group==g])for g in ('evaluation','dates','new')]
        assert denom==[13,11,12] and sum(reject)==len(set(c.event)&set(u.event))
        x=np.arange(3)+(j-.5)*.348
        b.bar(x,reject,width=.325,color=cols[j],zorder=2,label=leg[j])
        for q,v,t,cat in zip(x,reject,denom,['Holdout','Dates','Sites']):
            b.text(q,v+.14,str(v),va='bottom',ha='center',color=cols[j],fontsize=8.95)
            rows.append(dict(mesh_m=mesh,group=cat,passed_6m=t,no_pair=v))
    p.data('lost_successes',rows)
    axes(a,'Event rank on the 0.50 m mesh','Excluded width (%)',
         xt=[1,5,10,15,20],xl=(.2,20.8),yl=(.0009,164))
    b.set_xticks(range(3),['Holdout (13)','Dates (11)','Sites (12)'])
    axes(b,'Events passing at 6 m','Events with all pairs excluded',yt=[0,2,4,6],xl=(-.55,2.55),yl=(0,7))
    p.legend(a);p.legend(b)
def f16():
    p=Plate('16',h=488,rows=3)
    s=rd('summary',area).set_index('mesh_m')
    assert s.events.eq(50).all()
    bounds(p,s);conflict(p);implication(p)
    p.done()
