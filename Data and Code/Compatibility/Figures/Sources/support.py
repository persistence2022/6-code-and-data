from artwork import *
from foundation import compact
obs=out/'paired_sensors'
layouts=[('2.5','2.5 m',0),('6','6 m',2),('2.5+6','Pair',3)]
def fS32():
    p=Plate('S32',h=486,rows=3)
    y=rd('cases',obs/'signs')
    x=y[(y.mesh_m==.5)&(y.group!='development')&y.layout.isin([u[0] for u in layouts])].copy()
    assert len(x)==600
    kinds=['No target','Single','Joint']
    summary=[]
    a=p.panel(0,0,left=36)
    for k,(name,label,i) in enumerate(layouts):
        d=x[x.layout==name]
        t=np.array([sum(d.state==s)for s in kinds])
        assert len(d)==200 and t.sum()==sum(d.finite==0)
        for typ,cnt in zip(kinds,t):
            summary.append(dict(layout=name,state=typ,count=cnt,cases=len(d)))
        xs=np.arange(3)+(k-1)*.245
        a.bar(xs,t,width=.216,label=label,facecolor=cols[i],edgecolor='white',lw=.38,
              hatch=['','///','...'][k])
        for xx,yy in zip(xs,t):
            if yy:a.text(xx,yy+1,str(yy),fontsize=8.5,va='bottom',ha='center',color=cols[i])
    axes(a,'Reason for loss of coverage','Cases',yt=[0,10,20,30],xl=(-.54,2.54),yl=(0,40))
    a.set_xticks(range(3),['No target','One side','Joint only'])
    compact(p,a,3)
    p.data('counts',summary)
    a=p.panel(0,1,left=40,right=13)
    d=x[(x.layout=='2.5+6')&(x.finite==0)&x.repair_in_domain.eq(1)].copy()
    assert len(d)==44 and (d.repair_pct>0).all()
    d=d.sort_values(['repair_pct','event','b_m']).copy()
    d['rank']=np.arange(len(d))+1
    d['change_ppm']=d.repair_pct*1e4
    logaxis(a,'y',[1,10,100,1000,10000])
    for typ,col,label in [('Single',1,'One side'),('Joint',3,'Joint only')]:
        u=d[d.state==typ]
        dot(a,u['rank'],u.change_ppm,col,label,ms=3.16 if col==1 else 3.48,mew=.73,mfc=shade(cols[col],.14))
    axes(a,'Case rank','Required increase (ppm)',xt=[1,10,20,30,40,44],xl=(-.5,45.4),yl=(1,18000))
    compact(p,a,2)
    p.data('rank',d[['event','group','station','b_m','state','rank','repair_pct','change_ppm']])
    def signals(src,event,truth,sign,scale):
        def sample(file):
            tb=rd(file,out/src/'all')
            return tb[(tb.mesh_m==.5)&(tb.event==event)&(tb.b_m==truth)].copy()
        q=sample('decisions').sort_values('depth_m').iloc[:2]
        r=sample('library').sort_values('interface_m')
        assert q.depth_m.tolist()==[2.5,6.] and len(r)==769
        for k,key in enumerate(['d2p5','d6']):
            r[key+'_gap']=scale*(sign*(q.signal.iat[k]/r[key]-1)-q.signal_margin.iat[k])
        return r[['event','b_m','interface_m','d2p5_gap','d6_gap']].copy(),q
    z,_=signals('joint','2020p092995',8,1,100.)
    z['shown']=(z.interface_m>=7.25).astype(int)
    assert (z[['d2p5_gap','d6_gap']].max(axis=1)>0).all()
    assert (z.loc[z.shown==0,'d2p5_gap']>0).all()
    p.data('TUWZ_upper_pct',z)
    a=p.panel(1,0,left=41,right=12)
    ref(a,lw=.8)
    z=z[z.shown==1]
    for k,(_,label,i) in enumerate(layouts[:2]):
        L(a,z.interface_m,z[['d2p5_gap','d6_gap'][k]],i,label,True,
          ls=[solid,dashes][k],markevery=(k*10,25),ms=3.65)
    axes(a,'Trial interface (m)','Upper shortfall (%)',
         xt=[7.25,7.5,7.75,8],yt=[-.8,-.4,0,.4,.8,1.2],xl=(7.236,8.016),yl=(-.83,1.29))
    p.legend(a,2)
    z,q=signals('interior_test','2020p391429',6,-1,1.e6)
    w=rd('witnesses',obs/'target')
    u=w[(w.mesh_m==.5)&(w.b_m==6)&(w.event=='2020p391429')].iloc[0]
    centre=u.witness_m
    l=z[z.interface_m<centre].iloc[-1];h=z[z.interface_m>centre].iloc[0]
    assert l.interface_m<centre<h.interface_m and h.interface_m-l.interface_m==1/256
    g=[1.e6*(1-q.signal_margin.iat[k]-1/u[t+'_hi'])for k,t in enumerate(['signal2p5','signal6'])]
    assert max(g)<0
    s=pd.DataFrame(dict(interface_m=[l.interface_m,centre,h.interface_m],
                 d2p5_gap=[l.d2p5_gap,g[0],h.d2p5_gap],d6_gap=[l.d6_gap,g[1],h.d6_gap],
                 event=u.event,b_m=u.b_m,source=['Grid','Witness','Grid']))
    p.data('FXBS_lower_ppm',s)
    a=p.panel(1,1,left=42,right=11)
    ref(a,lw=.82)
    for k,(_,label,i)in enumerate(layouts[:2]):
        v=s[['d2p5_gap','d6_gap'][k]].to_numpy();at=np.arange(3)+(k-.5)*.35
        a.vlines(at,0,v,colors=cols[i],lw=1.)
        dot(a,at,v,i,label,ms=4.35,mfc=shade(cols[i],.14))
        for pos,val in zip(at,v):
            a.text(pos,val+np.sign(val)*(26 if k==1 and .65<pos<1.5 else 15),('%.4f'%val).replace('-','−'),fontsize=8.5,
                  color=cols[i],ha='center',va='bottom' if val>=0 else 'top')
    a.set_xticks(range(3),[f'{b:.6f}'for b in s.interface_m])
    axes(a,'Three trial interfaces (m)','Lower shortfall (ppm)',yt=[-150,-75,0,75,150],
         xl=(-.55,2.55),yl=(-208,170))
    compact(p,a,2)
    r=rd('target_lower',obs/'target')
    assert len(r)==384 and (r.pile==17).all() and (r.depth_m==5.5).all()
    p.data('APPS_lower',r)
    d=r[r.mesh_m.eq(.5)].sort_values('from_m')
    assert len(d)==192 and np.array_equal(d.from_m.values[1:],d.to_m.values[:-1])
    a=p.panel(2,0,left=37,right=10)
    edge=np.r_[d.from_m,d.to_m.iat[-1]]
    low=100*d.gap_min.to_numpy()
    L(a,edge,np.r_[low,low[-1]],0,'Pile 17 at 5.5 m',drawstyle='steps-post',color=navy,lw=1.1)
    i=int(low.argmin())
    a.annotate(f'{np.floor(low[i]*10000)/10000:.4f}%',xy=((edge[i]+edge[i+1])/2,low[i]),xytext=(7.02,1.52),
        color=navy,fontsize=8.9,ha='center',va='center',
        arrowprops=dict(arrowstyle='-',color=grey,lw=.66,shrinkB=2.4))
    axes(a,'Trial interface (m)','Lower bound on excess (%)',xt=[5,5.5,6,6.5,7,7.5,8],
         yt=[0,1,2,3,4],xl=(4.97,8.03),yl=(-.06,4.08))
    compact(p,a,1)
    t=rd('cases',obs/'target')
    t=t.sort_values(['mesh_m','event','b_m'])
    assert len(t)==400
    u=t[t.mesh_m==.5].copy()
    assert u[['event','b_m','result']].reset_index(drop=True).equals(
        t.loc[t.mesh_m==.25,['event','b_m','result']].reset_index(drop=True))
    names=['evaluation','dates','new']
    ords=[e for label in names for e in sorted(set(u.event[u.group==label]))]
    assert len(ords)==len(set(ords))==50
    t['position']=t.event.map(dict(zip(ords,range(1,51))))
    t['column']=t.position+(t.position>16).astype(int)+(t.position>31).astype(int)
    p.data('events',t[['event','group','station','b_m','mesh_m','position','column','result','profile_m','grid_success','continuous_success']])
    a=p.panel(2,1,left=34,right=9,ygrid=False)
    for bound in [17,33]:a.axvline(bound,lw=.66,color=grey,ls=(0,(3,2)))
    for typ,label,col,m,size in [('fixed','Covered',teal,'^',2.9),('signal','Signal gap',rust,'s',2.85),('target','Target gap',navy,'D',3.35)]:
        g=t[(t.result==typ)&(t.mesh_m==.5)]
        dot(a,g.column,g.b_m,0,label,marker=m,color=col,ms=size,mew=.48,
            mfc=shade(col,.16)if typ=='fixed'else col)
    a.set_xticks([8.5,25,43],['Holdout (16)','Dates (15)','Sites (19)'])
    axes(a,'Events by group','True interface (m)',yt=[5,6,7,8],xl=(.05,52.95),yl=(4.55,8.45))
    compact(p,a,3)
    p.done()
