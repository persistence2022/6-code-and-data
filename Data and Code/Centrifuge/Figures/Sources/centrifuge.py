from artwork import *
mp=out/'solve/section'
rp=out/'refine/section'
den=out/'dense/section'
inp=out/'interpretation'
mint='#ABE0CF'
def compact(p,ax,n=3,**kw):
    p.legend(ax,n,handlelength=1.4,columnspacing=.86,handletextpad=.32,**kw)
def f9():
    p=Plate(9,h=550,rows=4)
    r=p.data('loading',rd('records',mp))
    q=rd('peak_summary',mp)
    q=p.data('predictions',q[(q.force=='LoadCell')&(q['mode']=='load')])
    rep=p.data('repeat',rd('repeat',mp/'path').query("force=='LoadCell'"))
    c=rd('profiles',rp/'path').query("force=='LoadCell' and level_pct in [2,10]")
    m=rd('profiles',den/'path').query("force=='LoadCell'")
    curves=p.data('buried_stations',pd.concat([c,m],ignore_index=True).sort_values(['level_pct','depth_mm']))
    a=p.panel(0,0,left=39,bot=29,top=21)
    for tag,i in [('M1',2),('M2',1)]:
        s=r[r.test==tag]
        L(a,s.u_pct,s.load_N,i,tag,ls=solid if tag=='M1' else dashes)
    dot(a,rep.level_pct,rep.load_N,0,'M1 levels',ms=3.65,color=navy)
    axes(a,'Surface displacement / diameter (%)','Lateral force (N)',[0,5,10,15,20],[0,40,80,120,160],(-.85,24.5),(-9,177))
    compact(p,a)
    for j,lv in enumerate([2,6,10]):
        a=p.panel((j+1)//2,(j+1)%2,left=39,bot=29,top=21)
        u=curves[curves.level_pct==lv]
        assert len(u)==14
        y=u.depth_mm.to_numpy()
        a.fill_betweenx(y,u.full_low_Nm,u.full_high_Nm,color=mint,linewidth=0,label='Fixed matrix')
        L(a,u.ref_Nm,y,0,'Fit',lw=1.24)
        dot(a,u.measured_Nm,y,1,'M2',ms=3.7)
        max0={2:5.3,6:9.7,10:14.5}[lv]
        axes(a,'Moment (N m)','Depth (mm)',xt={2:[0,1,2,3,4,5],6:[0,2,4,6,8],10:[0,3,6,9,12]}[lv],yt=[6,24,42,60,78],xl=(-max0*.026,max0),yl=(89,0))
        a.text(.055,.89,str(lv)+'%',transform=a.transAxes,ha='left',va='top',fontsize=9.7,fontweight='bold',color=navy)
        compact(p,a)
    x='M1 displacement / diameter (%)'
    a=p.panel(2,0,left=39,bot=29,top=21)
    ref(a)
    for i,y,tag in [(0,'model_M2_pct','Fit vs M2'),(2,'M1_M2_pct','M1 vs M2')]:
        L(a,rep.level_pct,rep[y],i,tag,True,ls=solid if not i else cross)
    axes(a,x,'Peak error (%)',[1,2,4,6,8,10],[-10,-5,0,5,10,15],(0,10.6),(-11.4,16))
    compact(p,a,2)
    a=p.panel(2,1,left=39,bot=29,top=21)
    for form,i,tag in [('power',0,'Layered'),('uniform',4,'Uniform')]:
        t=q[q.form==form]
        L(a,t.level_pct,t.nrmse_pct,i,tag,True,ls=solid if i==0 else dashes)
    L(a,rep.level_pct,rep.M1_M2_nrmse_pct,2,'M1 vs M2',True,ls=cross)
    axes(a,x,'Profile error (%)',[1,2,4,6,8,10],[0,10,20,30],(0,10.6),(-1,35))
    compact(p,a)
    intervals=p.data('station_intervals',rd('station_intervals',inp))
    constrained=p.data('constrained_profiles',rd('constrained_profiles',inp))
    for j,(df,field,ylimits,yticks,lab) in enumerate([(intervals,'signed_gap_Nm',(-1.32,.53),[-1.2,-.8,-.4,0,.4],'Interval gap (N m)'),
                        (constrained,'difference_Nm',(-1.56,.62),[-1.5,-1,-.5,0,.5],'Residual (N m)')]):
        a=p.panel(3,j,left=39,bot=29,top=21)
        ref(a)
        for i,tag,txt in [(0,'LoadCell','Load cell'),(3,'SG','Strain')]:
            s=df[df.force==tag]
            L(a,s.depth_mm,s[field],i,txt,True,ls=solid if not i else dashes,color=navy if not i else purple,ms=2.9 if i else 4.55)
        axes(a,'Depth (mm)',lab,[6,18,30,42,54,66,78],yticks,(2,88),ylimits)
        compact(p,a,2)
    p.done()
def fS11():
    p=Plate('S11',h=356)
    q=rd('fits',mp);q=p.data('head',q[q.force=='LoadCell'])
    m=rd('peak_summary',mp);m=p.data('buried',m[m.force=='LoadCell'])
    x='M1 displacement / diameter (%)'
    xt=[1,2,4,6,8,10];xl=(0,10.6)
    g=q[q.form=='power']
    a=p.panel(0,0,left=39)
    for j,n in enumerate(['Upper','Middle','Lower']):
        L(a,g.level_pct,g['k'+str(j+1)],[0,2,1][j],n,True)
    axes(a,x,'Scaled stiffness',xt,[0,10,20,30,40],xl,(-1.35,45.5))
    compact(p,a,3)
    for j,(tag,title)in enumerate([('cal','M1'),('test','M2')]):
        a=p.panel((j+1)//2,(j+1)%2,left=42,top=28)
        ref(a)
        for form,v,sub in [('power','Layered',0),('uniform','Uniform',1)]:
            u=q[q.form==form]
            for i,(name,item) in enumerate([('disp','disp.'),('angle','rot.')]):
                L(a,u.level_pct,u[f'{name}_{tag}_pct'],[[0,2],[4,3]][sub][i],v+' '+item,True,
                   ls=solid if i==0 else dashes,ms=2.9 if i else 4.5)
        axes(a,x,title+' surface error (%)',xt,xl=xl)
        a.set_ylim((-19,17) if not j else (-31,11))
        a.set_yticks([-15,-5,5,15] if not j else [-25,-15,-5,5])
        p.legend(a,2,handlelength=1.45,columnspacing=.85,handletextpad=.34,fontsize=8.6,lower=4.)
    a=p.panel(1,1,left=39,top=28)
    for v,name,ids in [('power','Layered',[0,2]),('uniform','Uniform',[4,3])]:
        for i,(tag,lab)in enumerate([('load','force'),('kinematic','motion')]):
            u=m[(m.form==v)&(m['mode']==tag)]
            L(a,u.level_pct,u.nrmse_pct,ids[i],name+' '+lab,True,ls=solid if i==0 else dashes,ms=3.25)
    axes(a,x,'M2 profile error (%)',xt,[0,20,40,60,80],xl,(0,84))
    p.legend(a,2,handlelength=1.45,columnspacing=.85,handletextpad=.34,fontsize=8.6,lower=4.)
    p.done()
def fS12():
    p=Plate('S12',h=352)
    q=rd('ranges',rp/'path').query('level_pct!=6').copy()
    v=rd('ranges',den/'path')
    endpoints=rd('resolved_ranges',inp)
    for i,row in v.iterrows():
        t=endpoints[endpoints.force==row.force].iloc[0]
        for dst,field in [('low_Nm','low_Nm'),('high_Nm','high_Nm'),('aug_points','stations'),('extra_count','added_count'),('aug_width_pct','width_pct'),('aug_inside','enclosed')]:
            v.loc[i,dst]=t[field]
    q=pd.concat([q,v],ignore_index=True).sort_values(['force','level_pct'])
    for col in ['full_low','full_high','low','high']:
        q[col+'_pct']=100*(q[col+'_Nm']/q.measured_Nm-1.)
    p.data('peak_and_gauges',q[['force','level_pct','measured_Nm','low_Nm','high_Nm','low_pct','high_pct','full_low_pct','full_high_pct','full_points','aug_points']])
    x='M1 displacement / diameter (%)'
    xt=[1,2,4,6,8,10]
    xl=(0,10.6)
    for j,(force,lab) in enumerate([('LoadCell','Load cell'),('SG','Strain')]):
        a=p.panel(0,j,left=41)
        u=q[q.force==force]
        for name,c,desc,width in [('', '#A8BDD3','One load',5.8),('full_',teal,'Fixed matrix',2.05)]:
            a.vlines(u.level_pct,u[name+'low_pct'],u[name+'high_pct'],lw=width,color=c,label=desc,zorder=2)
            for side in ['low_pct','high_pct']:
                a.scatter(u.level_pct,u[name+side],marker='_',s=width**2,color=c,lw=1.05,zorder=3)
        ref(a,0,color=rust,ls=dashes,lw=1.0,label='M2')
        axes(a,x,lab+' peak error (%)',xt,[-15,-10,-5,0,5,10,15,20,25],xl,(-18,26))
        assert u.low_pct.min()>-18 and u.high_pct.max()<26
        compact(p,a)
    a=p.panel(1,0,left=38)
    r=rd('station_intervals',inp)
    r=p.data('six_percent',r[r.force=='LoadCell'])
    a.fill_betweenx(r.depth_mm,r.lower_Nm,r.upper_Nm,color='#A8BDD3',linewidth=0,label='One load')
    a.fill_betweenx(r.depth_mm,r.fixed_low_Nm,r.fixed_high_Nm,color=teal,linewidth=0,label='Fixed matrix')
    dot(a,r.M2_Nm,r.depth_mm,1,'M2',ms=3.75)
    axes(a,'Moment (N m)','Depth (mm)',[0,2,4,6,8,10],[6,24,42,60,78],(-.2,10.6),(89,0))
    compact(p,a)
    a=p.panel(1,1,left=39,top=28)
    for force,idx,n in [('LoadCell',0,'Cell'),('SG',1,'Strain')]:
        v=q[q.force==force]
        for tag,l,kind in [('full','matrix',0),('aug','one load',1)]:
            L(a,v.level_pct,v[tag+'_points'],[2,0,4,3][2*idx+kind],n+' '+l,True,
                ls=solid if not idx else dashes,ms=2.85 if idx else 4.65)
    axes(a,x,'Stations covered',xt,[0,2,4,6,8,10,12,14],xl,(-.7,14.4))
    p.legend(a,2,handlelength=1.45,columnspacing=1.,handletextpad=.34,fontsize=8.6,lower=4.)
    p.done()
if __name__=='__main__':
    f9()
    fS11()
    fS12()
