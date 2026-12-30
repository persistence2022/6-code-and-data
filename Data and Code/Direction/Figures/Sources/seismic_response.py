from artwork import *
cohorts=[('development',0,'Dev.'),('evaluation',2,'Holdout'),('dates',1,'Dates'),('new',3,'Sites')]
def groupmarks(ax,d,x,y):
    for tag,i,label in cohorts:
        q=d[d.group==tag]
        if len(q):dot(ax,q[x],q[y],i,label,ms=3.7)
def compact(p,ax,n=4,**kw):
    p.legend(ax,n,handlelength=1.16,columnspacing=.62,handletextpad=.36,**kw)
def f6():
    p=Plate(6,h=477,rows=3)
    traces={};deep={}
    for b in (5,8):
        w=rd('WTMC_history_'+str(b),out)
        u=rd('WTMC_depth_'+str(b),out)
        traces['time_s']=w.time_s
        traces['D'+str(b)]=w.tower
        traces['J'+str(b)]=w.distortion
        traces['pile'+str(b)]=w.moment_MNm
        deep['depth_m']=u.depth_m
        deep['p16_b'+str(b)]=u.p16
    d=pd.DataFrame(traces);d=d[(d.time_s>=67)&(d.time_s<=76)]
    a=p.panel(0,0,left=39)
    for k,j,s in [('D5',0,'Tower drift'),('J5',2,'Jacket distortion')]:
        L(a,d.time_s,100*d[k],j,s,ls=solid if j==0 else dashes)
    axes(a,'Time (s)','Signed ratio (%)',[67,69,71,73,75],[-.4,-.2,0,.2,.4],(67,76),(-.54,.54));ref(a)
    p.legend(a)
    a=p.panel(0,1,left=39)
    diff=(d.D5-d.D8)*1e6;dt=(d.J5-d.J8)*1e6
    mask=(d.time_s>=69.85)&(d.time_s<=72.20)
    L(a,d.time_s[mask],diff[mask],0,'Tower drift')
    L(a,d.time_s[mask],dt[mask],2,'Jacket distortion',ls=dashes)
    axes(a,'Time (s)',r'Signed difference ($10^{-6}$)',[70,70.5,71,71.5,72],xl=(69.85,72.2));ref(a)
    p.legend(a)
    a=p.panel(1,0,left=39)
    L(a,d.time_s[mask],d.pile5[mask],0,r'$b=5$ m')
    L(a,d.time_s[mask],d.pile8[mask],1,r'$b=8$ m')
    axes(a,'Time (s)','Pile moment (MN m)',[70,70.5,71,71.5,72],[0,10,20,30],(69.85,72.2),(-.6,32.3));p.legend(a)
    a=p.panel(1,1,left=39)
    data=pd.DataFrame(deep)
    u=data[data.depth_m<=30]
    L(a,u.depth_m,u.p16_b5,0,r'$b=5$ m',True,markevery=4,ms=3.6)
    L(a,u.depth_m,u.p16_b8,1,r'$b=8$ m',True,markevery=(2,4),ms=3.5)
    axes(a,'Depth below mudline (m)','Pile 16 peak moment (MN m)',[0,5,10,15,20,25,30],[0,10,20,30],
         (-.3,30.5),(-.8,32.3));p.legend(a)
    p.data('time_window',d.assign(deltaD_millionths=diff,deltaJ_millionths=dt))
    p.data('peak_over_time',data)
    r=rd('depth_comparison',derived)
    a=p.panel(2,0,left=39)
    x=np.arange(3)
    a.set_xticks(x,['0','0.25','0.50'])
    for step,name,shift,clr0 in [('half','0.50 m',-.18,navy),('quarter','0.25 m',.18,gold)]:
        counts=[int((r['spacing_'+step]==gap).sum())for gap in (0,.25,.5)]
        assert sum(counts)==59
        a.bar(x+shift,counts,width=.32,color=clr0,label=name,zorder=3)
        for k,count in enumerate(counts):
            a.text(k+shift,count+2.4,str(count),fontsize=8.7,color=dark,ha='center',va='bottom')
    axes(a,'Difference in peak depth (m)','Earthquakes',yt=[0,15,30,45,60],xl=(-.53,2.53),yl=(0,65))
    p.legend(a,2)
    a=p.panel(2,1,left=39)
    ax=(4.70,6.40)
    L(a,ax,ax,5,ls=dots,lw=.85)
    ref(a,5.,color=rust)
    ref(a,5.,True,color=rust)
    groupmarks(a,r,'fixed6','change_quarter')
    ticks=[4.8,5.2,5.6,6,6.4]
    axes(a,'Contrast at 6 m (%)','Peak contrast over depth (%)',ticks,ticks,ax,ax)
    compact(p,a)
    p.data('depth_contrasts',r)
    p.done()
def f7():
    p=Plate(7,h=575,rows=4)
    z=rd('terms',derived)
    z=z[(z.axis=='Y')&(z.mesh_m==.5)].copy()
    assert len(z)==84 and z.duplicated(['event','family']).sum()==0
    assert max(abs(z.total-(z.profile+z.trajectory+z.dynamic)))<5e-13
    for k in ['profile','trajectory','dynamic','total']:z[k+'_1000']=z[k]*1000
    p.data('crossed_paths',z)
    g=z[z.family==80].copy()
    a=p.panel(0,0,left=38)
    ax=(47.,60.5);L(a,ax,ax,5,ls=dots,lw=.85)
    groupmarks(a,g,'profile_1000','total_1000')
    for code,dx,al in [('GRZ',-.40,'right'),('APPS',.40,'left')]:
        row=g[g.station==code].iloc[0]
        a.text(row.profile_1000+dx,row.total_1000,code,fontsize=8.4,ha=al,va='center',color=dark)
    ticks=np.arange(48,61,3)
    axes(a,'Profile term (×10⁻³)','Log contrast (×10⁻³)',ticks,ticks,ax,ax);compact(p,a)
    a=p.panel(0,1,left=38)
    ref(a,0);ref(a,0,True)
    groupmarks(a,g,'trajectory_1000','dynamic_1000')
    axes(a,'Motion term (×10⁻³)','Dynamic residual (×10⁻³)',[-2,-1,0,1],[-3,-2,-1,0,1,2],(-2.32,1.62),(-3.7,2.66));compact(p,a)
    c=rd('layer_cases',out)
    c=c[(c.trajectory=='P8')&(c.mesh_m==.5)&(c.peak_profile_m==8)].copy()
    c=c.sort_values('same_time_pct')
    assert len(c)==59 and c.event.is_unique
    median=c.iloc[29]
    layers=rd('layer_integrals',out)
    layers=layers[layers.trajectory=='P8'].copy()
    m=layers.pivot(index='integration_limit_m',columns='event',values='cumulative_pct')
    profile=pd.DataFrame(dict(depth_m=m.index,minimum=m.min(axis=1),
                              maximum=m.max(axis=1),centre=m[median.event])).reset_index(drop=True)
    p.data('interval_contributions',c)
    p.data('integral_to_limit',profile)
    assert len(profile)==193 and set(m.columns)==set(c.event)
    a=p.panel(1,0,left=38)
    ref(a,0,lw=.67)
    for x0 in (2,5):
        a.vlines(x0,m.loc[x0,median.event],16 if x0==2 else -32,color=grey,lw=.65,ls=dots)
    a.plot([6.,6.,5.81],[m.loc[6,median.event],-2.15,-3.3],lw=.58,c=grey,ls=solid)
    L(a,profile.depth_m,profile.centre,0,lw=1.25)
    for dd,ha,dx,dy in [(2,'right',-.12,-3.0),(5,'right',-.14,3.12),(6,'right',.06,-11.8)]:
        y0=m.loc[dd,median.event]
        dot(a,[dd],[y0],0,ms=3.65)
        a.text(dd+dx,y0+dy,('%.4f'%y0).replace('-','−'),ha=ha,va='center',fontsize=8.25,color=dark)
    axes(a,'Integration limit below mudline (m)','Cumulative change (%)',list(range(7)),[-30,-20,-10,0,10],(-.06,6.19),(-32,16))
    p.legend(a,1,handles=[keyline(a,median.station+', pile 16 at 6 m',blue)])
    a=p.panel(1,1,left=42)
    m=c[c.peak8_m!=6].sort_values('all_sections_pct')
    assert len(m)==5 and (m.peak8_m==5.5).all() and (m.peak5_m==6).all()
    pos=np.arange(len(m))
    for j,(_,v) in enumerate(m.iterrows()):
        a.plot([j-.12,j+.12],[v.same_time_pct,v.all_sections_pct],lw=1.1,color='#7992A5',zorder=2)
    dot(a,pos-.12,m.same_time_pct,0,'At 6 m',ms=4.3)
    dot(a,pos+.12,m.all_sections_pct,1,'All sections',ms=4.25)
    a.set_xticks(pos,m.station.tolist())
    axes(a,'Station','Recovered increase (%)',None,[5.3,5.4,5.5,5.6,5.7],(-.55,4.55),(5.212,5.77))
    compact(p,a,2)
    a=p.panel(2,0,left=40)
    x=z[z.family==75].copy()
    ax=(-.021,.161);L(a,[-.008,.161],[-.008,.161],5,ls=dots,lw=.85)
    ref(a);groupmarks(a,x,'profile_1000','total_1000')
    axes(a,'Profile term (×10⁻³)','Log contrast (×10⁻³)',[0,.04,.08,.12,.16],[0,.04,.08,.12,.16],(-.008,.166),ax)
    r=x[~x.both_orders.astype(bool)]
    assert len(r)==1 and r.station.iloc[0]=='RPZ'
    a.text(.112,.009,'RPZ',fontsize=8.9,color=teal,ha='right')
    compact(p,a,2)
    a=p.panel(2,1,left=42)
    terms=['profile_1000','trajectory_1000','dynamic_1000','total_1000']
    v=r.iloc[0][terms].to_numpy(float)
    base=np.r_[0,v[0],v[0]+v[1],0.]
    for j,(dx,b) in enumerate(zip(v,base)):
        a.bar(j,dx,width=.62,bottom=b,color=[navy,blue,rust,teal][j],edgecolor='none',zorder=3)
        if j<2:a.plot([j+.31,j+.69],[dx+b]*2,c=grey,lw=.7,ls=dots)
    ref(a)
    a.set_xticks(range(4),['Profile','Motion','Residual','Total'])
    axes(a,r'RPZ, $\eta=0.75$','Log contribution (×10⁻³)',yt=[0,.04,.08,.12],xl=(-.61,3.61),yl=(-.021,.156))
    for j,m in enumerate(v):
        a.text(j,[.128,.094,.127,.009][j],f'{m:.4f}'.replace('-','−'),fontsize=8.35,ha='center',color=dark)
    a=p.panel(3,0,left=40)
    u=rd('member_comparison',derived)
    u=u[u.family==75].sort_values('total_8').reset_index(drop=True)
    u['rank']=np.arange(1,26)
    assert len(u)==25 and u.iloc[0].station=='RPZ'
    a.vlines(u['rank'],0.,u['shift'],lw=.78,color='#9AB2C3')
    ref(a,0)
    groupmarks(a,u,'rank','shift')
    a.text(2.05,7.62,'RPZ',va='center',color=teal,fontsize=8.75)
    axes(a,'Rank by log contrast with 8 elements',r'Shift in log contrast ($\times 10^{-6}$)',[1,5,10,15,20,25],[0,2,4,6,8],(0,26),(-1.35,9))
    compact(p,a,2)
    p.data('member_resolution',u)
    a=p.panel(3,1,left=41)
    v=rd('RPZ_terms',derived)
    v=v[(v.nf==16)&(v.mesh_m==.125)&(v.depth_grid_m==.125)].sort_values('cut').copy()
    v['balance']=1e6*(v.profile+v.dynamic)
    v['motion']=1e6*v.trajectory
    v['net']=1e6*v.total
    p.data('RPZ_cutoffs',v)
    ref(a,0)
    for offset,col,label,colr,mark0 in [(-3,'balance',r'$C+E$',navy,'D'),(0,'motion',r'$H$',blue,'s'),(3,'net',r'$\Delta$',teal,'o')]:
        for x0,y0 in zip(np.arange(4)+offset/18,v[col]):
            a.vlines(x0,0.,y0,color=colr,lw=1.)
        a.plot(np.arange(4)+offset/18,v[col],color=colr,marker=mark0,ls='none',ms=4.3,mfc='white',mew=1.,label=label,zorder=3)
    a.set_xticks(np.arange(4),[str(int(vv))for vv in v.cut])
    axes(a,'Structural cutoff at RPZ (Hz)',r'Log contribution ($\times 10^{-6}$)',None,[-1,0,1,2,3],(-.59,3.59),(-2.,3.8))
    p.legend(a,3,handlelength=1.18)
    p.done()
def f8():
    p=Plate(8,h=480,rows=3)
    from angular_envelope import arcs,ratio
    from time_enclosure import TOL
    def envelope(a):
        z=a.sort_values('from_deg')
        np.testing.assert_allclose(z.from_deg.to_numpy()[1:],z.to_deg.to_numpy()[:-1],rtol=0,atol=1e-11)
        assert abs(z.from_deg.iloc[0])<1e-12 and abs(z.to_deg.iloc[-1]-180.)<1e-12
        return np.deg2rad(2*np.r_[z.from_deg.to_numpy(),180]),z[['a','b','c']].to_numpy()
    d=rd('member_angles',out)
    contrast=rd('directional_peaks',out).query('cut==110')
    d=d.merge(contrast[['event','M_max_pct','separate_pct']],on='event',validate='one_to_one')
    d['min_pct']=d.M_min_pct_16
    d['max_pct']=d.M_max_pct
    d=d.sort_values('min_pct').reset_index(drop=True)
    assert len(d)==59 and (d.min_pct<=5.).sum()==3 and min(d.separate_pct)>5. and max(d.D_abs_upper_16)<1.
    close=[]
    grz='2026p336037'
    h0=rd('moment_arcs',out)
    for nf in (8,12,16):
        h=h0[h0.nf==nf]
        for ev in (['2023p707798','1612426',grz] if nf==16 else [grz]):
            v=h[h.event==ev]
            h5,h8=[envelope(v[v.b_m==j])for j in [5,8]]
            z,r=arcs(h5,h8,.05)
            if nf==16:
                assert abs(z['min_pct']-d.loc[d.event==ev,'min_pct'].item())<1.e-8
            x=np.unique(np.r_[r*90/np.pi,np.linspace(0.,180.,3601),z['min_deg'],z['max_deg']])
            if ev==grz:x=np.unique(np.r_[x[(x>=102.)&(x<=105.)],np.linspace(102.,105.,1201)])
            y=ratio(h5,h8,np.deg2rad(2*x))
            close.append(pd.DataFrame(dict(event=ev,nf=nf,angle_deg=x,ratio_pct=y,lo_pct=100*((1+y/100)/(1+TOL)-1),hi_pct=100*((1+y/100)*(1+TOL)-1))))
    q=pd.concat(close,ignore_index=True)
    p.data('critical_angles',q)
    d['order']=np.arange(len(d))+1
    names={'2023p707798':'RPZ','1612426':'WCDS'}
    p.data('peak_ratios',d)
    a=p.panel(0,0,left=39)
    x=d.order
    a.vlines(x,d.min_pct,d.max_pct,lw=.8,color='#8FACC1')
    dot(a,x,d.min_pct,0,'Minimum',ms=2.9)
    dot(a,x,d.max_pct,1,'Maximum',ms=2.9)
    ref(a,5.,color=rust);axes(a,'Event rank by minimum','Moment contrast (%)',[1,10,20,30,40,50,59],[4.8,5.2,5.6,6,6.4],(-1,61),(4.55,6.53))
    compact(p,a,2)
    a=p.panel(0,1,left=38)
    ax=(4.55,6.53)
    L(a,ax,ax,5,ls=dots,lw=.85)
    ref(a,5,True,color=rust);ref(a,5,color=rust)
    groupmarks(a,d,'min_pct','separate_pct')
    ticks=[4.8,5.2,5.6,6,6.4]
    axes(a,'Minimum at a common angle (%)','Separate peak contrast (%)',ticks,ticks,ax,ax)
    compact(p,a)

    for j,(event,label)in enumerate(names.items()):
        a=p.panel(1,j,left=39)
        u=q[q.event==event];assert len(u)>1500
        x=u.angle_deg.to_numpy();y=u.ratio_pct.to_numpy()
        L(a,x,y,0,label,lw=1.28,color=navy)
        a.fill_between(x,y,5.,where=y<5.,interpolate=True,color='#F3D6C9',lw=0.,zorder=1)
        ref(a,5,color=rust,label='5% criterion')
        dot(a,[x[y.argmin()]],[min(y)],0,'Minimum',ms=4.35,mew=1.1)
        axes(a,'Incidence angle (°)','Moment contrast (%)',[0,30,60,90,120,150,180],[4.8,5.,5.2,5.4,5.6],(-2,182),(4.58,5.7))
        p.legend(a,3,handlelength=1.48,columnspacing=.77)
    a=p.panel(2,0,left=43)
    ref(a);ref(a,5,True,color=rust)
    groupmarks(a,d,'min_pct','delta_M_min_pct')
    a.text(5.07,-.07272,'GRZ',ha='left',va='center',fontsize=8.9,color=dark)
    axes(a,'Minimum with 16 elements (%)','Change from 8 elements (pp)',ticks,[-.08,-.06,-.04,-.02,0],(4.55,6.53),(-.084,.013))
    compact(p,a)
    a=p.panel(2,1,left=39)
    for nf,i,style in [(8,0,dots),(12,4,dashes),(16,2,solid)]:
        w=q[(q.event==grz)&(q.nf==nf)]
        L(a,w.angle_deg,w.ratio_pct,i,str(nf)+' elements',lw=1.25,ls=style)
    ref(a,5,color=rust)
    axes(a,'Incidence angle at GRZ (°)','Moment contrast (%)',[102,102.5,103,103.5,104,104.5,105],[5,5.05,5.1,5.15,5.2,5.25],(101.95,105.05),(4.967,5.28))
    compact(p,a,3)
    p.done()

if __name__=='__main__':
    f6()
    f7()
    f8()
