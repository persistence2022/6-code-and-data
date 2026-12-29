from artwork import *
def f3():
    p=Plate('3',h=337)
    d=p.data('profiles',rd('profiles'));h=p.data('kernels',rd('kernels'))
    for i,fam in enumerate([75,80]):
        a=p.panel(0,i,left=41)
        z=d[d.family==fam].sort_values('interface_m')
        for j,c in enumerate(['k1','k2','k3']):
            y=100*(z[c]/z[c].iloc[0]-1)
            L(a,z.interface_m,y,j,r'$k_{'+str(j+1)+'}$',True)
        axes(a,'Second interface depth (m)','Modulus change (%)',[5,5.5,6,6.5,7,7.5,8],
             xl=(4.92,8.08),yl=(-1.27,.82)if not i else(-67,122))
        a.text(.03,.09 if i==0 else .89,r'$\eta=0.'+str(fam)+'$',transform=a.transAxes,color=navy)
        p.legend(a,3)
    for i,fam in enumerate([75,80]):
        a=p.panel(1,i,left=41)
        u=h[(h.family==fam)&(h.depth_m<=24)];x=u.depth_m.to_numpy();v=u.cumulative_cross_MN_m.to_numpy()
        for z in (2,5,8):a.axvline(z,color=light,lw=.65,ls=dots)
        ref(a);L(a,x,v,3 if not i else 2,r'$\eta=0.'+str(fam)+'$',ls=solid if i else dashes)
        a.fill_between(x,v,0,where=v>=0,interpolate=True,color='#D6E8F5',linewidth=0,zorder=1)
        a.fill_between(x,v,0,where=v<0,interpolate=True,color='#F6E2D9',linewidth=0,zorder=1)
        axes(a,'Depth below mudline (m)',r'Cumulative $C_{11}$ (MN/m)',[0,2,5,8,12,16,20,24],
            [-.8,-.4,0,.4,.8]if not i else [-100,-50,0,50],xl=(0,24),yl=(-.88,.84)if not i else (-106,85))
        k=abs(v).argmax()
        dot(a,x[k],v[k],2 if i else 3,ms=4.)
        a.text(.45,.18 if not i else .16,'Minimum  '+fmt(v.min(),3),transform=a.transAxes,color=navy)
        p.legend(a,3,handles=[keyline(a,r'$\eta=0.'+str(fam)+'$',teal if i else purple,solid if i else dashes),Patch(fc='#D6E8F5',label='Positive'),Patch(fc='#F6E2D9',label='Negative')])
    p.done()
def f4():
    p=Plate('4',h=486,rows=3);d=p.data('profiles_in_pairs',rd('energy_pairs'));k=p.data('depth_bounds',rd('kernels'))
    z=p.data('direction',rd('directional'))
    a=p.panel(0,0,left=44)
    for f,idx in [(75,3),(80,2)]:
        u=d[d.family==f]
        q=u.groupby(u.high_m-u.low_m).peak_gap_MNm.agg(['min','median','max'])
        a.vlines(q.index,q['min'],q['max'],color=cols[idx],lw=.92,zorder=4)
        dot(a,q.index,q['median'],idx,r'$\eta=0.'+str(f)+'$',ms=5.2,mfc='white',mew=.7)
        first=q.loc[.25]
        row_y=.38 if f==80 else .091
        digits=4 if f==80 else 6
        endpoints=' to '.join(fmt(t,digits) for t in (first['min'],first['max']))
        a.plot([.25,.38,.46],[first['median']*(.75 if f==80 else 1.35),row_y,row_y],
               color=cols[idx],lw=.58)
        a.text(.51,row_y,endpoints,va='center',ha='left',fontsize=8.45,color=cols[idx])
    logaxis(a,'y',[.005,.01,.03,.1,.3,1,3,10])
    axes(a,'Interface separation (m)','Sharp section bound (MN m)',[.5,1.,1.5,2.,2.5,3],xl=(.1,3.15),yl=(.0038,11))
    p.legend(a)
    a=p.panel(0,1,left=39)
    for fam,idx in [(75,3),(80,2)]:
        u=k[k.family==fam]
        L(a,u.depth_m,u.bound_MNm/u.bound_MNm.max(),idx,r'$\eta=0.'+str(fam)+'$',ls=dashes if idx==3 else solid)
        dot(a,u.depth_m.iloc[u.bound_MNm.argmax()],1.,idx)
    axes(a,'Depth below mudline (m)','Fraction of maximum',[0,10,20,30,40,50,60],[0,.25,.5,.75,1],xl=(0,65),yl=(-.03,1.08))
    p.legend(a)
    for i,fam in enumerate([75,80]):
        a=p.panel(1,i,left=44 if not i else 39)
        u=z[z.family==fam]
        L(a,u.angle_deg,u.signed_gap_MNm,0,'Section gap')
        L(a,u.angle_deg,abs(u.peak5-u.peak8),1,'Peak gap')
        ref(a,k[k.family==fam].bound_MNm.max(),ls=dots,color=grey)
        axes(a,'Energy coordinate angle (°)','Moment difference (MN m)',np.arange(0,181,30),
             [0,.01,.02,.03,.04,.05] if not i else [0,1.5,3,4.5,6],xl=(0,180),yl=(-.0015,.053) if not i else(-.2,6.5))
        a.text(.05,.30 if not i else .21,r'$\eta=0.'+str(fam)+'$',transform=a.transAxes,color=navy)
        p.legend(a)
    a=p.panel(2,0,left=44)
    u=rd('bounds',out/'geometry/all');p.data('angular_check',u)
    for metric,k,nm in [('peak',1,'Peak gap'),('radius',2,'Relative radius')]:
        mode='MNm'if metric=='peak'else 'pct'
        v=np.sort(100*(1-u[metric+'_181_'+mode]/u[metric+'_'+mode]))
        x=np.r_[v[0],v];y=100*np.arange(len(v)+1)/len(v)
        L(a,x,y,k,nm,True,drawstyle='steps-post',markevery=(3*k,21),ms=3.25,ls=dashes if k==1 else solid)
    logaxis(a,ticks=[.001,.01,.1,1,10])
    axes(a,'Shortfall of angular sampling (%)','Cumulative share of pairs (%)',yt=[0,25,50,75,100],xl=(.0005,23),yl=(-4,105))
    p.legend(a)
    a=p.panel(2,1,left=42)
    v=p.data('enclosures',rd('enclosures',out/'certificate/all'))
    for fam,idx in [(75,3),(80,2)]:
        y=v[(v.family==fam)&(v.scope=='continuous')].sort_values('step_m',ascending=False)
        den=v[(v.family==fam)&(v.scope=='grid')].sort_values('step_m',ascending=False)
        rat=y.radius_upper_pct-y.radius_lower_pct
        L(a,1/y.step_m,100*rat.values/den.radius_upper_pct.values,idx,r'$\eta=0.'+str(fam)+'$',True,ls=dashes if idx==3 else solid)
    logaxis(a,'x',[8,32,128,512]);logaxis(a,'y',[.001,.01,.1,1,10,100])
    axes(a,'Depth intervals per metre','Enclosure width / grid radius (%)',xl=(5.5,725),yl=(.00033,480))
    p.legend(a)
    p.done()
