from artwork import *
from itertools import combinations
d=out/'paired_sensors'
where=d/'attainment'
names0=('WCDS','TUWZ','EKTS')
meshes=(.50,.25)
leg=('0.50 m mesh','0.25 m mesh')
def fS35():
    p=Plate('S35',h=350,rows=2)
    a=p.panel(0,0,left=38,right=12,bot=41)
    c=rd('cases',where)
    dist=[]
    for j,m in enumerate(meshes):
        w=c.loc[c.mesh_m==m]
        assert len(w)==200 and w.fixed_choices.sum()==850
        y=np.bincount(w.fixed_choices,minlength=7)
        x=np.arange(7)+(j-.5)*.42
        for k,n in enumerate(y):
            dist.append(dict(mesh_m=m,eligible=k,count=int(n)))
        dot(a,x,y,j,leg[j],mfc='white'if not j else cols[j],ms=4.15)
        for q,v in zip(x,y):
            a.text(q,v*(1.18 if j==0 else 1/1.18),str(v),va='bottom'if not j else'top',
                   ha='center',color=cols[j],fontsize=8.55)
    p.data('distribution',dist)
    logaxis(a,'y',[5,10,20,50,100])
    axes(a,'Fixed pairs covering a case','Cases',xt=np.arange(7),xl=(-.65,6.65),yl=(4.1,212))
    p.legend(a)
    b=p.panel(0,1,left=42,right=10,bot=41)
    sides=['LL','LH','HL','HH']
    keys=list(combinations(['2.5','6','19.5','20'],2))
    allrows=rd('directions',d/'selection_bound')
    q=allrows.loc[(allrows.event=='2022p030948')&(allrows.b_m==8)&
                  (allrows.layout.str.contains(r'\+'))].copy()
    assert len(q)==48 and (q.groupby(['layout','side']).decision.nunique()==1).all()
    p.data('ekts',q)
    for status,label,col,sym in [('witness','Supported',blue,'o'),('excluded','Excluded',rust,'X')]:
        g=q.loc[(q.decision==status)&(q.mesh_m==.50)]
        dot(b,g.layout.map({'+'.join(t):k for k,t in enumerate(keys)}),g.side.map(dict(zip(sides,range(4)))),
            label=label,color=col,marker=sym,mfc='white'if sym=='o'else col,ms=5.7,mew=.96)
    b.set_xticks(range(6),[l+'\n'+r for l,r in keys])
    b.set_yticks(range(4),sides)
    axes(b,'Paired depths at EKTS (m)','Signal corner',xl=(-.55,5.55),yl=(-.52,3.52))
    p.legend(b)
    x=rd('switches',where)
    assert len(x)==6 and x.split_m.eq(19.5).all()and x.low_partner_m.eq(2.5).all()and x.high_partner_m.eq(20).all()
    assert ((x.low_right>=0)&(x.high_left<=0)&(x.low_left==-1)&(x.high_right==1)).all()
    assert (x.sufficient_floor_Nm>=x.centre_floor_lo_Nm).all()and(x.actual_floor_Nm>=x.sufficient_floor_Nm).all()
    p.data('switches',x)
    a=p.panel(1,0,left=58,right=11)
    ref(a,0,True)
    u=x.loc[x.mesh_m==.50].set_index('station').loc[list(names0)]
    for j,(kind,label,k,style)in enumerate([('low','2.5 + 19.5 m',0,solid),('high','19.5 + 20 m',3,cross)]):
        for i,(lo,hi)in enumerate(zip(u[kind+'_left'],u[kind+'_right'])):
            y=2-i-.32*(j-.5)
            L(a,[lo,hi],[y,y],k,label if i==0 else None,True,ls=style,ms=4.1)
    a.set_yticks(range(3),names0[::-1])
    axes(a,'19.5 m reading offset (half-widths)','Station',xt=[-1,-.5,0,.5,1],xl=(-1.08,1.08),yl=(-.52,2.52))
    p.legend(a,handlelength=2.3)
    a=p.panel(1,1,left=41,right=11)
    logaxis(a,'y',[.5,1,2,5,10,20,50,100,200])
    for j,m in enumerate(meshes):
        v=x.loc[x.mesh_m==m].set_index('station').loc[list(names0)]
        q=np.arange(3)+(j-.5)*.3
        lo=v.centre_floor_lo_Nm.to_numpy();hi=v.sufficient_floor_Nm.to_numpy()
        a.vlines(q,lo,hi,color=cols[j],lw=1.2,zorder=2)
        dot(a,q,lo,j,leg[j],mfc='white'if j==0 else cols[j],ms=4.3)
        dot(a,q,hi,j,mfc='white'if j==0 else cols[j],ms=4.3)
    assert x.actual_floor_Nm.nunique()==1
    ref(a,x.actual_floor_Nm.iat[0],label='Setting')
    a.set_xticks(range(3),names0)
    axes(a,'Station','Floor bounds (N m)',xl=(-.53,2.53),yl=(.37,243))
    p.legend(a,nc=3,handlelength=1.36,columnspacing=.88)
    p.done()
