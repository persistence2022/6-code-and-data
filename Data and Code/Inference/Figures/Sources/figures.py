from evidence import *
cohorts=[('development',0,'Calib.'),('evaluation',2,'Holdout'),('dates',1,'Dates'),('new',3,'Sites')]
depths=[2.5,6,19.5,20]
def groupmarks(ax,d,x,y):
    for tag,i,label in cohorts:
        q=d[d.group==tag]
        if len(q):dot(ax,q[x],q[y],i,label,ms=3.7)
def compact(p,ax,n=4,**kw):
    p.legend(ax,n,handlelength=1.16,columnspacing=.62,handletextpad=.36,**kw)
def nz(d):
    return d[(d.group!='development')&(d.mesh_m==.5)].copy()
def f10():
    p=Plate('10',h=353)
    q=p.data('measurement_tolerance',compare_tol())
    a=p.panel(0,0,left=39)
    for lab,idx in [('four',1),('thirteen',0)]:
        d=q[q.domain==lab]
        L(a,d.error_pct,d.after,idx,lab.capitalize()+' profiles',True)
    ref(a,d.before.iloc[0])
    axes(a,'Relative reading tolerance (%)','Median worst radius (%)',[0,1,2,3,4,5],
        [0,.5,1,1.5,2],(-.08,5.12),(-.09,2.4))
    p.legend(a)
    a=p.panel(0,1,left=39)
    z=p.data('resolution_by_depth',depth_signal())
    for v,idx in [(0.,0),(.1,1)]:
        d=z[(z.split=='evaluation')&(z.floor_pct==v)]
        L(a,d.depth_m,d['median'],idx,'Floor '+fmt(v)+'%' if v else 'No floor',True,markevery=3)
    for x in (6.,19.5):ref(a,x,True)
    axes(a,'Observation depth (m)','Median worst radius (%)',[0,3,6,9,12,15,18,20],
         [0,.5,1,1.5,2],(-.3,20.4),(-.09,2.4));p.legend(a)
    a=p.panel(1,0,left=39)
    r=df('fixed_floor')
    r=p.data('signals',r[(r.mesh_m==.5)&(r.group=='evaluation')&r.b_m.isin([5,8])&r.depth_m.isin([6,19.5])].assign(model_obs_pct=lambda u:100*u.bias_x)[['event','station','b_m','depth_m','model_obs_pct']])

    for dep,idx in [(6.,2),(19.5,3)]:
        d=r[r.depth_m==dep].sort_values('model_obs_pct')
        L(a,np.r_[d.model_obs_pct.min(),d.model_obs_pct.values],np.arange(len(d)+1)*100/len(d),
           idx,fmt(dep,1)+' m',ls=dashes if idx==2 else cross,drawstyle='steps-post')
    ref(a,1,True)
    axes(a,'Reading discrepancy (%)','Cumulative share (%)',[0,.5,1,1.5,2,2.5,3],[0,25,50,75,100],
        (-.05,3.),(-3,106));p.legend(a)
    a=p.panel(1,1,left=35)
    d=central();d=p.data('inertial_target',d[(d.group=='base')&(d.split=='evaluation')])
    q=d.set_index(['depth_m','rule'])
    ids=[(6.,'none'),(6.,'both'),(19.5,'none'),(19.5,'both')]
    l=q.loc[ids].reset_index()
    xx=np.array([0,1,2.35,3.35]);floor=np.zeros(4)
    for c,ha,k,tag in [(teal,'','contained','Inside'),(amber,'////','outside','Outside'),(empty_fill,'...','empty','Empty')]:
        a.bar(xx,l[k],bottom=floor,width=.71,facecolor=c,hatch=ha,edgecolor=grey if k=='empty' else 'white',lw=.45,label=tag)
        for pos,y,vv in zip(xx,floor,l[k]):
            if vv==2:a.text(pos,y+vv+1.6,'2',ha='center',va='center',fontsize=8.45,color=dark)
            if vv>=3:a.text(pos,y+vv/2,str(int(vv)),ha='center',va='center',fontsize=8.3,
                             color='white' if k=='contained' else dark,weight='bold',bbox=dict(facecolor=c,edgecolor='none',boxstyle='round,pad=.22,rounding_size=.25'))
        floor+=l[k].values
    a.set_xticks(xx,['6 m','6 m +','19.5 m','19.5 m +'])
    axes(a,'Depth and discrepancy allowance','Profile cases',yt=[0,8,16,24,32],xl=(-.65,4.),yl=(0,35.5))
    p.legend(a,3,handlelength=1.45)
    p.done()
def f11():
    p=Plate('11',h=357)
    r=codename(df('resolution'))
    w=r[(r.event=='2013p124917')&(r.depth_m==19.5)&(r.floor_pct==0)&(r.profiles==25)]
    u=df('condensed')
    x=u[u.event=='2013p124917'].set_index('interface_m').signal_z39
    w=w.assign(reading_low=w.b_low.map(x),reading_high=w.b_high.map(x))
    q=p.data('overlapping_readings',w).iloc[0]
    assert q.overlap_min<=q.overlap_max and q.b_low!=q.b_high
    a=p.panel(0,0,left=42)
    a.axvspan(1000*q.overlap_min,1000*q.overlap_max,color='#DBE8EC',lw=0)
    for what,idx in [('high',4),('low',5)]:
        x=1000*q['reading_'+what];y=1000*q['target_'+what]
        a.errorbar([x],[y],xerr=.01*x,color=cols[idx],ls='none',marker=symbols[idx],ms=5.,
                   mfc='white',mew=.98,capsize=4,lw=1.45,label=r'$b=$'+format(q['b_'+what],'.3f')+' m')
    axes(a,'Pile 16 reading (kN m)','Peak on piles 17 and 18 (kN m)',[13.1,13.2,13.3,13.4,13.5,13.6],
         [560,561,562,563],(13.08,13.67),(559.16,563.25))
    p.legend(a,2)
    a=p.panel(0,1,left=40)
    h=r[(r.split=='evaluation')&(r.floor_pct==0)&r.depth_m.isin([6.,19.5])]
    stats=h.groupby(['profiles','depth_m'],as_index=False).radius_pct.agg(['min','median','max']).reset_index()
    p.data('density_effect',stats)
    for dep,idx in [(6.,2),(19.5,3)]:
        t=stats[stats.depth_m==dep].sort_values('profiles');xx=np.arange(len(t))
        a.errorbar(xx,t['median'],yerr=np.array([t['median']-t['min'],t['max']-t['median']]),fmt='none',
                   color=cols[idx],lw=.88,capsize=2.6)
        L(a,xx,t['median'],idx,fmt(dep,1)+' m',True,ls=dashes if idx==2 else cross)
    a.set_xticks(xx,[str(n)for n in t.profiles])
    axes(a,'Candidate profiles','Worst radius (%)',yt=[0,.3,.6,.9,1.2],xl=(-.3,6.3),yl=(-.08,1.42));p.legend(a)
    a=p.panel(1,0,left=42)
    d=r.groupby(['split','floor_pct','profiles','depth_m'],as_index=False).agg(worst=('radius_pct','max'),median=('radius_pct','median'));z=p.data('depth_selection',d[(d.profiles==769)&(d.split=='development')])
    for alpha,idx,tag in [(0.,0,'No floor'),(.1,1,'Floor 0.1%')]:
        s=z[z.floor_pct==alpha].sort_values('depth_m')
        L(a,s.depth_m,s.worst,idx,tag,True,markevery=(idx*2,4))
        best=s.sort_values(['worst','median','depth_m']).iloc[0]
        dot(a,best.depth_m,best.worst,idx,ms=4.9,mfc=cols[idx])
    axes(a,'Observation depth (m)','Maximum radius (%)',[0,3,6,9,12,15,18,20],
         [0,.5,1,1.5,2,2.5],(-.4,20.5),(-.09,2.74));p.legend(a)
    a=p.panel(1,1,left=40)
    h=r[(r.profiles==769)&(r.floor_pct==.1)&r.depth_m.isin([2.5,6.,19.5,20.])&(r.split!='development')].copy()
    h['cohort']=np.where(h.split=='evaluation','initial','added')
    t=h.groupby(['cohort','depth_m'],as_index=False).radius_pct.agg(['min','median','max']).reset_index()
    p.data('finite_resolution',t)
    xx=np.arange(4)
    for key,idx,tag in [('initial',2,'16 events'),('added',1,'15 added')]:
        d=t[t.cohort==key].sort_values('depth_m');y=d['median'].values
        a.errorbar(xx+(-.112 if idx==2 else .112),y,yerr=np.array([y-d['min'].values,d['max'].values-y]),
             color=cols[idx],ls='none',marker=symbols[idx],mfc='white',ms=4.6,lw=1.,capsize=3.,label=tag)
    a.set_xticks(xx,['2.5','6','19.5','20'])
    axes(a,'Observation depth (m)','Worst radius (%)',yt=[.9,1.2,1.5,1.8,2.1,2.4],xl=(-.5,3.5),yl=(.75,2.68));p.legend(a)
    p.done()
def f12():
    p=Plate(12,h=501,rows=3)
    g=nz(df('fixed_floor'))
    keys=['event','group','station','b_m']
    w=g[g.depth_m==2.5].merge(g[g.depth_m==6],on=keys,validate='one_to_one',suffixes=('_s','_l'))
    w['sample']=np.where(w.b_m.isin([5,8]),'end','inner')
    w['joint']=w.valid_s*w.valid_l
    p.data('pairs',w[keys+['sample','joint','valid_s','valid_l','shrink_pct_s','shrink_pct_l']])
    r=intersections()[0]
    r=p.data('decomposition',r[(r.mesh_m==.5)&(r.group=='nondev')&(r.set!='all')])
    assert len(w)==200 and w.joint.sum()==169
    for j,k in enumerate(['end','inner']):
        a=p.panel(0,j,left=36)
        a.set_aspect('auto')
        t=w[(w['sample']==k)&(w.joint==1)]
        ax=(0,84)
        L(a,ax,ax,5,ls=dots,lw=.85)
        groupmarks(a,t,'shrink_pct_l','shrink_pct_s')
        ticks=[0,20,40,60,80]
        lab='End' if not j else 'Interior'
        axes(a,lab+' cases, reduction at 6 m (%)','Reduction at 2.5 m (%)',ticks,ticks,ax,ax)
        compact(p,a,3)
    for j,k in enumerate(['end','inner']):
        a=p.panel(1,j,left=38)
        g=r[r.set==k].sort_values('depth_m')
        assert g.n.eq(100).all()and not g.outer_only.any()
        x=np.arange(4);base=np.zeros(4)
        for v,c,tag,h in [('covers_profile',teal,'Generating',''),('compensated',blue,'Other','//'),('bias_only',rust,'Miss',''),('empty_one',empty_fill,'Empty','..')]:
            y=g[v].to_numpy()
            a.bar(x,y,bottom=base,color=c,width=.72,edgecolor=grey if v=='empty_one' else 'white',lw=.3,hatch=h,label=tag,zorder=3)
            for xx,b,s in zip(x,base,y):
                if s>=10:a.text(xx,b+s/2,str(s),ha='center',va='center',color=dark if v=='empty_one' else 'white',weight='bold',fontsize=8.5,
                     bbox=dict(facecolor=c,edgecolor='none',boxstyle='square,pad=.22' if h else 'square,pad=0'),zorder=4)
            base+=y
        assert np.all(base==100)
        a.set_xticks(x,[fmt(t) for t in depths])
        axes(a,'Observation depth (m)',('Endpoint' if not j else 'Interior')+' cases',yt=[0,25,50,75,100],xl=(-.58,3.58),yl=(0,103))
        compact(p,a,4)
    h=df('fixed_floor')
    lib=df('library')
    pts=[];witness=[]
    ev='2020p092995'
    sub=h[(h.event==ev)&(h.b_m==8)&(h.mesh_m==.5)].set_index('depth_m')
    for j,dep in enumerate([6,20]):
        t=sub.loc[dep]
        q=lib.loc[(lib.event==ev)&(lib.b_m==8)&(lib.mesh_m==.5)].copy()
        mask=(q.target*(1-t.target_margin)<=t.target)&(q.target*(1+t.target_margin)>=t.target)
        q=q.loc[mask].copy()
        assert len(q)==90 and t.fixed_candidate==0 and t.one_candidate==1
        q['A']=q['d%d'%dep]*(1-t.signal_margin);q['B']=q['d%d'%dep]*(1+t.signal_margin)
        y=t.signal;f=.001*t.reference
        left=q.loc[q[q.B<y].B.idxmax()];right=q.loc[q[q.A>y].A.idxmin()]
        assert left.B<y<right.A and ((q.B<y)|(q.A>y)).all()
        assert abs(max(0,(right.A-left.B-2*f)/(right.A+left.B))*100-t.same_lo_pct)<5e-12
        w=np.unique(np.r_[0.,t.same_lo_pct,1.])
        low=((1.+w/100)*left.B+f-y)/f;hi=((1.-w/100)*right.A-f-y)/f
        extent=1+w*y/(100*f)
        witness.extend([dict(**k.to_dict(),role=nm,depth_m=dep,signal=y,floor=f,minimum_pct=t.same_lo_pct,precision_limit_pct=t.upper_pct) for k,nm in [(left,'below'),(right,'above')]])
        pts.extend(dict(event=ev,depth_m=dep,relative_pct=r,edge_below=m,edge_above=n,half_span=q0)for r,m,n,q0 in zip(w,low,hi,extent))
        a=p.panel(2,j,left=40)
        band(a,w,-extent,extent,c='#E7EEF3',label='Readings')
        L(a,w,low,0,'From below')
        L(a,w,hi,1,'From above')
        if not j:
            dot(a,w[1:2],low[1:2],2,ms=4.7,mfc=teal)
            ref(a,w[1],True,color=teal,ls=dots)
            a.text(.81,-8.,f'{w[1]:.4f}%',color=teal,ha='right',va='top',fontsize=8.4)
            ref(a,t.upper_pct,True,color=purple,ls=cross)
            a.text(t.upper_pct+.03,-5.2,f'{t.upper_pct:.4f}%',color=purple,ha='left',va='top',fontsize=8.4)
        limits=(-12.4,18.6) if not j else (-1.23,1.23)
        ticks=[-10,-5,0,5,10,15] if not j else [-1,-.5,0,.5,1]
        axes(a,'Relative reading error (%)',str(dep)+' m offset / floor',[0,.2,.4,.6,.8,1],ticks,(-.023,1.023),limits)
        compact(p,a,3)
    p.data('witnesses',witness);p.data('interval_edges',pts)
    p.done()
def f13():
    p=Plate(13,h=354)
    r=intersections()[1]
    q=p.data('event_intersections',nz(r)[lambda x:x.set=='all'].copy())
    assert len(q)==200 and q.n.eq(4).all()
    t=nz(df('fixed_floor'))
    t=p.data('radii',t[['event','station','b_m','depth_m','worst_pct']])
    a=p.panel(0,0,left=39)
    for d,i in zip(depths,[0,2,3,4]):
        v=np.sort(t.loc[t.depth_m==d,'worst_pct'].to_numpy())
        assert len(v)==200 and min(v)>1.
        L(a,np.r_[v[0],v],np.arange(len(v)+1)/2,i,fmt(d)+' m',drawstyle='steps-post',ls=[solid,dashes,cross,dots][[0,2,3,4].index(i)])
    ref(a,1.,True,color=rust)
    axes(a,'Worst relative radius (%)','Cumulative share (%)',[1,1.5,2,2.5,3],[0,25,50,75,100],(.91,3.25),(-2,104))
    compact(p,a)
    a=p.panel(0,1,left=36,top=27)
    w=q.copy()
    w['missing']=(~np.isfinite(w.common_low_pct)).astype(int)
    w['floor']=((w.common_high_pct<=0)&(w.missing==0)).astype(int)
    w['split']=1-w.missing-w.floor-w.shared
    z=p.data('partition',w.groupby('depth_m',as_index=False)[['missing','floor','split','shared']].sum())
    x=np.arange(4)
    base=np.zeros(4)
    for key0,c,k,h in [('shared',teal,'Feasible',''),('floor',purple,'Precision fails','//'),('split',rust,'Disjoint',''),('missing',grey,'No coverage','..')]:
        y=z[key0].to_numpy()
        a.bar(x,y,bottom=base,color=c,width=.7,lw=.35,edgecolor='white',hatch=h,label=k)
        for xx,b,s0 in zip(x,base,y):
            if s0>=5:a.text(xx,b+s0/2,str(s0),ha='center',va='center',fontsize=8.55,color='white',weight='bold',
                         bbox=dict(facecolor=c,edgecolor='none',boxstyle='square,pad=.20'))
        base+=y
    assert np.all(base==50)
    a.set_xticks(x,[fmt(k)for k in depths])
    axes(a,'Observation depth (m)','Events out of 50',yt=[0,10,20,30,40,50],xl=(-.58,3.58),yl=(0,52))
    compact(p,a,2,lower=4)
    a=p.panel(1,0,left=36)
    curves=[]
    for d,i in zip(depths[:2],[0,2]):
        g=q[(q.depth_m==d)&(q.shared==1)]
        values=np.unique(np.r_[0,g.common_low_pct.to_numpy(),g.common_high_pct.to_numpy(),.42])
        counts=np.sum((values[:,None]>=g.common_low_pct.to_numpy())&(values[:,None]<g.common_high_pct.to_numpy()),axis=1)
        L(a,values,counts,i,fmt(d)+' m',drawstyle='steps-post',ls=solid if d==2.5 else dashes)
        curves.extend(dict(depth_m=d,error_pct=v,events=m) for v,m in zip(values,counts))
    p.data('steps',curves)
    axes(a,'Relative reading error (%)','Events meeting both criteria',[0,.1,.2,.3,.4],[0,10,20,30,40],(-.005,.425),(-1.3,44))
    compact(p,a,2)
    a=p.panel(1,1,left=50,ygrid=False)
    r=q[(q.depth_m==6)&(q.event.isin(['1515717','2019p882948','2020p092995']))].set_index('station').loc[['TUWZ','HBHS','KIKS']]
    y=np.arange(3)
    ref(a,0,True)
    for j,(low,high) in enumerate(zip(r.common_low_pct,r.common_high_pct)):
        a.hlines(j,min(low,high),max(low,high),color=teal if low<high else rust,ls=solid if low<high else dashes,lw=1.75)
    dot(a,r.common_low_pct,y,0,'Lower, closed',ms=4.8,mfc=blue)
    dot(a,r.common_high_pct,y,1,'Upper, open',ms=5.1)
    a.set_yticks(y,r.index)
    axes(a,'Relative reading error (%)','Station at 6 m',[0,.2,.4,.6,.8],xl=(-.09,.9),yl=(-.45,2.42))
    compact(p,a,2);p.done()

def fS17():
    p=Plate('S17',h=497,rows=3)
    q=order()
    keys=['P%d_MNm'%i for i in range(5,9)]
    for i,k in enumerate(keys):q[f'change{i+5}']=100*(q[k]/q.P5_MNm-1)
    p.data('profiles',q)
    rows=[]
    for j,name in enumerate(['any','other']):
        a=p.panel(0,j,left=40)
        v=q[(q.target==name)&(q.mesh_m==.25)]
        t=np.arange(5,9)
        u=v[['change%d'%k for k in t]].to_numpy().T
        assert len(v)==59
        low,med,hi=np.quantile(u,[0,.5,1],axis=1)
        rows.extend(dict(target=name,interface_m=d,minimum=l0,median=md,maximum=u0)for d,l0,md,u0 in zip(t,low,med,hi))
        a.fill_between(t,low,hi,color=light,lw=.0,label='Range')
        L(a,t,med,0,'Median',True)
        ix=np.argmax(v.max_increase_pct.to_numpy())
        L(a,t,u[:,ix],1,'Largest rise',True)
        axes(a,'Layer boundary (m)',('Three' if not j else 'Two')+' piles, change (%)',t,[-6,-5,-4,-3,-2,-1,0],(4.88,8.12),(-6.3,.37))
        compact(p,a,3)
    p.data('pointwise_range',rows)
    for j,name in enumerate(['any','other']):
        a=p.panel(1,j,left=41)
        t=q[q.target==name].pivot(index=['event','group'],columns='mesh_m',values='max_increase_pct').reset_index()
        ax=(-.91,.135) if not j else (-.51,1.18)
        L(a,ax,ax,5,ls=dots,lw=.85)
        ref(a,0);ref(a,0,True)
        groupmarks(a,t,.5,.25)
        ticks=[-.8,-.6,-.4,-.2,0] if not j else [-.4,0,.4,.8]
        axes(a,('Three' if not j else 'Two')+' piles, largest step at 0.5 m (%)','Largest step at 0.25 m (%)',ticks,ticks,ax,ax)
        compact(p,a)
    labels=q[['event','group']].drop_duplicates()
    t=df('depth_change')
    t=t[(t.target=='other')&(t.mesh_m==.25)&(t.spacing_m==.25)].merge(labels,on='event',validate='one_to_one')
    t=t.assign(fixed=t.locked7*1000,peak=t.total*1000)
    w=motion()
    w=w[w.mesh_m==.25].merge(labels,on='event',validate='one_to_one')
    w=w.assign(inertial=w.total*1000,static=w.min_rise*1000)
    assert len(t)==len(w)==59
    p.data('depth_selection',t)
    p.data('fixed_motion',w)
    for j,z in enumerate([t,w]):
        a=p.panel(2,j,left=41)
        ax=(-9.45,10.8) if j==0 else (-5.35,11.5)
        ticks=[-8,-4,0,4,8] if j==0 else [-4,0,4,8]
        L(a,ax,ax,5,ls=dots,lw=.85)
        ref(a);ref(a,0,True)
        if not j:
            groupmarks(a,z,'fixed','peak')
            for station,x,y,al in [('SYZ',2.48,-1.6,'left'),('KUZ',-3.36,5.52,'right')]:
                pt=z[(z.station==station)&(z.enabled==1)]
                assert len(pt)==1 and pt.enabled.iat[0]==1
                a.annotate('SYZ 2015' if station=='SYZ'else station,(pt.fixed.iat[0],pt.peak.iat[0]),(x,y),ha=al,va='center',fontsize=8.8,
                    arrowprops=dict(arrowstyle='-',lw=.62,color=grey,shrinkB=3.5,shrinkA=1.8))
            axes(a,'Original depth, log change (×10⁻³)','Peak log change (×10⁻³)',ticks,ticks,ax,ax)
        else:
            groupmarks(a,z,'inertial','static')
            a.text(-2.90,-4.18,'HBHS',ha='left',va='center',fontsize=8.8)
            axes(a,'Dynamic log change (×10⁻³)','Min. static log change (×10⁻³)',ticks,ticks,ax,ax)
        compact(p,a)
    p.done()
sys.path.insert(0,str(home))
import readings as rr, rectangle as rect
from functools import lru_cache
lab=['2.5','6','2.5+6']
def chosen(d):
    return d.loc[(d.group!='development')&(d.mesh_m==.5)].copy()
@lru_cache(None)
def example(b):
    ev='2020p092995'
    def select(d):return d.loc[(d.mesh_m==.5)&(d.event==ev)&(d.b_m==b)]
    z=select(df('fixed_floor')).sort_values('depth_m')
    tab=select(df('library')).sort_values('interface_m')
    cfg=df('common_tolerance').iloc[0]
    assert len(tab)==769 and z.station.iat[0]=='TUWZ'
    A,B=rect.edges(tab[['d2p5','d6']].to_numpy().T,z.signal_margin.to_numpy()[:2,None])
    y=z.signal.to_numpy()[:2];h=np.repeat(cfg.scale_MNm*.1,2);e=cfg.e
    w,L,R=rect.coords(A,B,y,h,e)
    t=tab.target.to_numpy();target=z.target.iat[0];v=z.target_margin.iat[0]
    ax,lb,ub,side,use=rr.indexer(A,B,y,h,e)
    lo,hi=rr.extrema(ax,lb,ub,side,t[use],v)
    valid,rad,send,est=rr.issue(lo,hi)
    hit=(lo<=target)&(target<=hi)
    state=np.where(~valid,0,np.where(~send,1,np.where(hit,2,np.where(abs(est/target-1)>.01,4,3))))
    test=select(df('issued'));s=test[test.layout==lab[2]].iloc[0]
    assert state.size==s.cells and (4 in state)==(s.any_error==1)
    assert np.isclose(np.nanmax(abs(est/target-1))*100,s.max_error_pct)
    xy=[2*u[::2]/u[-1]-1 for u in ax]
    X=pd.DataFrame(dict(interface_m=tab.interface_m.to_numpy(),eligible=(t*(1-v)<=target)&(t*(1+v)>=target)))
    for k in range(2):
        X['lower'+str(k+1)]=2*L[k]/w[k]-1
        X['upper'+str(k+1)]=2*R[k]/w[k]-1
        X['covers'+str(k+1)]=(L[k]<=0)&(R[k]>=w[k])
    X['z']=target;X['target_low']=t*(1-v);X['target_high']=t*(1+v)
    return xy,state[1::2,1::2],X
def tiles(x,y,w):

    rows=[];active={};area=0.
    for i,col in enumerate(w):
        seg=np.r_[0,np.flatnonzero(np.diff(col))+1,len(col)]
        old=active;active={}
        for j,k in zip(seg[:-1],seg[1:]):
            z=int(col[j]);key=j,k,z
            if key in old:
                row=old[key];row['xmax']=x[i+1]
            else:
                row=dict(xmin=x[i],xmax=x[i+1],ymin=y[j],ymax=y[k],code=z);rows.append(row)
            active[key]=row
    assert abs(sum((r['xmax']-r['xmin'])*(r['ymax']-r['ymin']) for r in rows)-4)<1.e-10
    return pd.DataFrame(rows)
def f14():
    p=Plate(14,h=503,rows=3)
    a=p.panel(0,0,left=63,right=11,top=20,ygrid=False)
    g=p.data('training',df('selection'));a.set_xscale('log')
    logaxis(a,ticks=[.001,.002,.005,.01,.02,.05])
    for i,r in enumerate(g.itertuples()):
        j=0 if r.channels==1 else 3
        a.hlines(9-i,.0008,r.min_high_pct,color=shade(cols[j],.42),lw=1.35)
        dot(a,r.min_high_pct,9-i,j,ms=4.8,mfc=cols[j]if r.chosen else 'white')
    a.set_yticks(np.arange(10),list(g.layout)[::-1])
    axes(a,'Precision threshold (%)','Depths (m)',xl=(.0008,.066),yl=(-.63,9.63))
    compact(p,a,3,handles=[key(blue,'o',label='One'),key(purple,'D',label='Two'),key(navy,'o',label='Selected',mfc=navy)])
    a=p.panel(0,1,left=34,right=11)
    r=contrasts()
    r=r[(r.mesh_m==.5)&(r.rule=='common')&(r.group=='nondev')].set_index('layout').loc[lab].reset_index()
    p.data('same_tolerance',r);x=np.arange(3)
    for i,(n,c,l)in enumerate([('precise',blue,'Precision'),('covers',rust,'Coverage'),('both',teal,'Joint')]):
        pos=x+(i-1)*.25
        a.bar(pos,r[n],color=c,label=l,width=.223,zorder=2,edgecolor='white',lw=.32,hatch=['','///','..'][i])
        for xx,z in zip(pos,r[n]):a.text(xx,z+1.25,str(z),ha='center',va='bottom',color=c,fontsize=8.5,weight='bold')
    a.set_xticks(x,lab)
    axes(a,'Depths (m)','Events out of 50',yt=range(0,51,10),yl=(0,53),xl=(-.49,2.49));compact(p,a,3)
    pal=[empty_fill,purple,teal,amber,wrong]
    txt=['Empty','Wide','Inside','Outside','Error > 1%']
    for j,b in enumerate([6,8]):
        a=p.panel(1,j,left=40,right=13,ygrid=False)
        (x,y),st,t=example(b);r=p.data('TUWZ_'+str(b),tiles(x,y,st))
        types=sorted(r.code.unique())

        for idx in types:
            parts=[]
            for s in r[r.code==idx].itertuples():
                parts.append(mpl.path.Path([(s.xmin,s.ymin),(s.xmax,s.ymin),(s.xmax,s.ymax),(s.xmin,s.ymax),(s.xmin,s.ymin)],closed=True))
            a.add_patch(mpl.patches.PathPatch(mpl.path.Path.make_compound_path(*parts),facecolor=pal[idx],edgecolor='none',lw=0))
        u=[-1,-.5,0,.5,1]
        axes(a,'Scaled offset at 2.5 m','Scaled offset at 6 m',u,u,(-1,1),(-1,1))
        compact(p,a,len(types),handles=[Patch(color=pal[i],label=txt[i])for i in types],handleheight=.68)
    q=chosen(df('issued'))
    for j,k in enumerate(['6','2.5+6']):
        a=p.panel(2,j,left=38,right=12)
        t=q[(q.layout==k)&(q.some==1)]
        p.data('issued'+str(j+1),t)
        groupmarks(a,t,'predicted_pct','max_error_pct')
        assert len(t)==[192,184][j] and t.any_error.sum()==1
        s=t[t.any_error==1].iloc[0]
        a.annotate('TUWZ',(s.predicted_pct,s.max_error_pct),xytext=(.49,1.10),fontsize=8.5,ha='center',va='center',
                   arrowprops=dict(arrowstyle='-',color=grey,lw=.65,shrinkB=3.7))
        ref(a,1);L(a,[.4,1],[.4,1],5,ls=dots,lw=.85)
        u=[0,.2,.4,.6,.8,1]
        axes(a,'Local radius at '+k+' m (%)','Largest issued error (%)',[.4,.5,.6,.7,.8,.9,1],u,(.4,1.02),(-.05,1.21))
        compact(p,a,3)
    p.done()

def fS13():
    p=Plate('S13',h=350)
    r=depth_signal()
    a=p.panel(0,0,left=42)
    u=r[(r.floor_pct==0)&(r.split=='evaluation')]
    L(a,u.depth_m,u.max_signal,1,'Maximum',True,markevery=4)
    L(a,u.depth_m,u.min_signal,0,'Minimum',True,markevery=(2,4))
    for z in (6,19.5):ref(a,z,True)
    logaxis(a,'y',[.5,1,2,5,10,20,50,100])
    axes(a,'Observation depth (m)','Relative reading (%)',[0,3,6,9,12,15,18,20],xl=(-.4,20.5))
    p.legend(a)
    a=p.panel(0,1,left=38)
    for dep,idx in [(6,2),(19.5,3)]:
        d=r[(r.depth_m==dep)&(r.split=='evaluation')]
        L(a,d.floor_pct,d['median'],idx,fmt(dep,1)+' m',True,ls=dashes if idx==2 else cross)
    axes(a,'Absolute reading floor (%)','Median worst radius (%)',[0,.1,.25,.5,.75,1.],[0,.5,1,1.5,2],
         (-.025,1.025),(-.089,2.32))
    p.legend(a)
    p.data('signal_floor',r)
    a=p.panel(1,0,left=39)
    r=p.data('transfer_controls',central())
    for dep,idx in [(6.,2),(19.5,3)]:
        z=r[(r.group=='base')&(r.depth_m==dep)&(r.split=='evaluation')].set_index('rule')
        z=z.loc[['none','signal','target','both']]
        x=np.arange(4)+(-.165 if dep==6 else .165)
        a.bar(x,z.contained,width=.325,fc=cols[idx],ec='white',hatch=''if idx==2 else '///',lw=.4,label=fmt(dep,1)+' m')
        for a1,v in zip(x,z.contained):a.text(a1,v+.65,str(int(v)),ha='center',fontsize=8.45)
    a.set_xticks(range(4),['None','Reading','Target','Both'])
    axes(a,'Model discrepancies allowed','Covered cases out of 32',yt=[0,8,16,24,32],xl=(-.57,3.57),yl=(0,36.3))
    p.legend(a)
    a=p.panel(1,1,left=42)
    data=p.data('mesh_check',refined())
    for dep,idx in [(6.,2),(19.5,3)]:
        d=data[data.depth_m==dep]
        dot(a,abs(d.signal_diff_pct),abs(d.target_diff_pct),idx,fmt(dep,1)+' m',ms=3.65)
    logaxis(a,'x')
    axes(a,'Reading change under refinement (%)','Target change (%)')
    p.legend(a);p.done()
def fS14():
    p=Plate('S14',h=353)
    env=p.data('depth_frontiers',levels()[0])
    d=env[env.split=='development']
    a=p.panel(0,0,left=42)
    for rel,idx in [(.5,0),(1,1),(1.5,3)]:
        c=d[d.relative_pct==rel]
        L(a,c.depth_m,c.critical_min,idx,fmt(rel)+'%',True,markevery=(idx,4),ms=3.15)
    ref(a,0);axes(a,'Observation depth (m)','Minimum critical floor (%)',[0,3,6,9,12,15,18,20],
                    [-1.5,-1,-.5,0,.5],(-.4,20.5),(-1.56,.65))
    p.legend(a,3)
    a=p.panel(0,1,left=42)
    for dep,idx in [(2.5,0),(6,2),(19.5,3)]:
        c=d[d.depth_m==dep]
        L(a,c.relative_pct,c.critical_min,idx,fmt(dep,1)+' m',True,ls={0:solid,2:dashes,3:cross}[idx])
    ref(a,0);axes(a,'Relative reading error (%)','Minimum critical floor (%)',[0,.5,1,1.5,2],
                    [-1,-.5,0,.5,1],(-.04,2.04),(-1.08,1.12))
    p.legend(a,3)
    a=p.panel(1,0,left=39)
    sel=levels()[1]
    s=sel[(sel.selected==1)&sel.split.isin(['evaluation','development','added'])]
    p.data('depth_choices',s)
    v=s[s.split=='development'].sort_values('relative_pct')
    w=v[v.feasible_at_floor!=9]
    dot(a,w.relative_pct,w.depth_m,0,'Fail at 0.1%',ms=4.8)
    c=v[v.feasible_at_floor==9]
    dot(a,c.relative_pct,c.depth_m,0,'Pass at 0.1%',ms=4.8,mfc=blue)
    axes(a,'Relative reading error (%)','Selected depth (m)',[0,.5,1,1.5,2],
         [0,2.5,6,10,15,20],(-.08,2.08),(-.2,21))
    p.legend(a)
    a=p.panel(1,1,left=42)
    cases=codename(df('critical_floor'))
    v=cases[(cases.depth_m==2.5)&(cases.relative_pct==1)].copy()
    v.loc[v.split.isin(['earlier','later']),'split']='added'
    pos=0;vals=[]
    for group,idx,label in [('development',0,'Calib.'),('evaluation',2,'Holdout'),('added',1,'Added')]:
        q=v[v.split==group].sort_values('critical_floor_pct').copy()
        q['index']=np.arange(pos+1,pos+1+len(q));pos+=len(q)
        dot(a,q['index'],q.critical_floor_pct,idx,label,ms=3.65)
        vals.append(q)
    p.data('case_frontiers',pd.concat(vals,ignore_index=True))
    ref(a,.1)
    axes(a,'Event index within ordered sets','Critical floor at 2.5 m (%)',[1,9,17,25,33,40],
         [.08,.1,.12,.14,.16,.18,.2],(-.1,41),(.072,.207))
    p.legend(a,3);p.done()
def fS15():
    p=Plate('S15',h=345)
    d=df('condensed')
    z=d[d.event=='2013p124917'].copy().sort_values('interface_m')
    depths=[2.5,6.,19.5,20.]
    a=p.panel(0,0,left=39)
    cols0=['event','interface_m','target_MNm']
    for k,(dep,idx) in enumerate(zip(depths,[0,2,3,4])):
        name='signal_z%02d'%int(2*dep);cols0.append(name)
        L(a,z.interface_m,z[name]/z[name].iloc[0],idx,fmt(dep,1)+' m',True,ls=[solid,dashes,cross,dots][k],
              ms=3.1,markevery=(k*23,130))
    p.data('signal',z[cols0])
    axes(a,'Second interface depth (m)','Reading / initial reading',[5,5.5,6,6.5,7,7.5,8],[.6,.7,.8,.9,1,1.1],
         (4.95,8.05),(.58,1.16))
    p.legend(a,4,handlelength=1.45,columnspacing=.7)
    a=p.panel(0,1,left=37)
    q=p.data('path_endpoints',codename(df('calibration_path')))
    pos=np.arange(4)
    for f,idx,name in [(0.,0,'Zero floor'),(.1,1,'0.1% floor')]:
        r=q[q.floor_pct==f].groupby('depth_m').links.agg(['min','median','max']).loc[depths]
        x=pos+(-.13 if idx==0 else .13)
        a.errorbar(x,r['median'],yerr=[r['median']-r['min'],r['max']-r['median']],ls='none',color=cols[idx],
                   marker=symbols[idx],ms=4.5,mfc='white',capsize=3,lw=1.05,label=name)
    a.set_xticks(pos,[fmt(x,1)for x in depths])
    axes(a,'Observation depth (m)','Links between end readings',yt=[0,5,10,15,20,25],xl=(-.49,3.49),yl=(-.8,26.7))
    p.legend(a)
    r=codename(df('resolution'))
    p.data('finite_sets',r[r.depth_m.isin(depths)&r.profiles.isin([13,769])])
    for j,fl in enumerate([0.,.1]):
        a=p.panel(1,j,left=40)
        for i,(idx,n,tag) in enumerate([(0,13,'13 profiles'),(2,769,'769 profiles'),(1,0,'Path bound')]):
            if n:
                g=r[(r.profiles==n)&(r.floor_pct==fl)&(r.split=='evaluation')].groupby('depth_m').radius_pct
            else:g=q[(q.floor_pct==fl)&(q.split=='evaluation')].groupby('depth_m').lower_pct
            z=g.agg(['median','min','max']).loc[depths]
            x=pos+(i-1)*.215
            a.errorbar(x,z['median'],yerr=[z['median']-z['min'],z['max']-z['median']],ls='none',color=cols[idx],
                    marker=symbols[idx],ms=4,mfc='white',capsize=2.65,lw=1.03,label=tag)
        a.set_xticks(pos,[fmt(x,1)for x in depths])
        axes(a,'Observation depth (m)','Relative radius (%)',xl=(-.48,3.48))
        m=a.get_ylim()[1];a.set_ylim(-.055*m,m)
        p.legend(a,3,handlelength=1.45,columnspacing=.75)
    p.done()
def fS16():
    p=Plate('S16',h=366)
    raw=state(df('separate_errors'))
    raw=p.data('conditional_radius',raw[(raw.group=='base')&(raw.split=='evaluation')&(raw.floor_pct>0)])
    a=p.panel(0,0,left=39)
    ticks=np.arange(4)
    name=['2.5','6','19.5','20']
    for j,(rule,lab,k) in enumerate([('none','None',0),('signal','Signal',1),('target','Target',2),('both','Both',3)]):
        part=raw[raw.rule==rule].groupby('depth_m').worst_pct.agg(['min','median','max'])
        x=ticks+(j-1.5)*.18
        a.errorbar(x,part['median'],np.vstack([part['median']-part['min'],part['max']-part['median']]),
                   capsize=2,elinewidth=.9,capthick=.7,fmt='none',color=cols[k],zorder=2.2)
        dot(a,x,part['median'],k,lab,ms=3.8)
    ref(a,1.)
    axes(a,'Observation depth (m)','Worst relative radius (%)',ticks,[1,1.5,2,2.5,3],(-.55,3.55),(.70,3.22))
    a.set_xticklabels(name);p.legend(a,nc=4,handlelength=1.,columnspacing=.70)
    a=p.panel(0,1,left=38)
    u=full_coverage()
    sub=p.data('coverage',u[(u.group!='refined')&(u.split!='development')&(u.rule=='both')&(u.floor_pct>.05)])
    for name2,k,dx,label,h in [('evaluation',2,-.18,'16 events',''),('added',1,.18,'15 added','////')]:
        r=sub[sub.split==name2].sort_values('depth_m')
        x=ticks+dx;y=100*r.contained/r.n
        a.bar(x,y,.325,color=cols[k],edgecolor='white',hatch=h,linewidth=.45,label=label,zorder=2)
        for xx,v,c in zip(x,y,r.contained):
            a.text(xx,v+1.85,str(c),color=dark,ha='center',va='bottom',fontsize=8.7)
    axes(a,'Observation depth (m)','All readings covered (%)',ticks,[0,25,50,75,100],(-.54,3.54),(0,110))
    a.set_xticklabels(name);p.legend(a)
    a=p.panel(1,0,left=40)
    z=narrowing()
    use=(z['common'].astype(str)=='True')&(z.group!='refined')&(z.split!='development')&(z.floor_pct>.05)
    z=p.data('paired_width',z[use])
    ref(a,0)
    for ix,(cohort,k,tag) in enumerate([('evaluation',2,'21 pairs'),('added',1,'23 pairs')]):
        y=z.loc[z.split==cohort,'shrink_difference'].sort_values().values
        x=np.arange(len(y))+1+ix*22
        a.vlines(x,0,y,colors=shade(cols[k],.72),linewidth=.85,zorder=2)
        dot(a,x,y,k,tag,ms=3.25)
        a.hlines(np.median(y),x[0]-.68,x[-1]+.68,colors=cols[k],lw=1.,linestyles=dashes,zorder=2.2)
    axes(a,'Rank within each set','Extra narrowing (pp)',[1,10,21,23,33,45],[0,10,20,30,40],(-.4,46.6),(-1.2,43.5))
    a.set_xticks([1,10,19,23,33,45],['1','10','19','1','11','23']);p.legend(a)
    a=p.panel(1,1,left=40)
    z=state(df('single_bounds'))
    z=p.data('precision',z[(z.group=='base')&(z.split=='evaluation')&(z.floor_pct>.05)&(z.depth_m<10)])
    for dep,k in [(2.5,0),(6.,2)]:
        d=z[z.depth_m==dep].critical_pct.sort_values().values
        L(a,np.r_[d[0],d],np.arange(len(d)+1),k,fmt(dep,1)+' m',True,ls=solid if k==0 else dashes,drawstyle='steps-post',markevery=(1,3),ms=3.6)
    ref(a,0,True)
    axes(a,'Critical relative error (%)','Cumulative cases',[0,.1,.2,.3,.4],[0,8,16,24,32],(-.05,.412),(-.65,33.8));p.legend(a)
    p.done()

if __name__=='__main__':
    for plot in [f10,f11,f12,f13,f14,fS13,fS14,fS15,fS16,fS17]:plot()
