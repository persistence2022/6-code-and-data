from artwork import *

def compare_ends(data,columns,reference):
    points=pd.read_csv(reference/'joints.csv')
    members=pd.read_csv(reference/'members.csv')
    ids={(p.X_m,p.Y_m,p.Z_m):int(p.ID) for p in points.itertuples()}
    mirror={i:ids[-x,y,z] for (x,y,z),i in ids.items()}
    labels={}
    for r in members.itertuples():
        assert r.sectionA==r.sectionB
        for end,(a,b) in enumerate(((r.a,r.b),(r.b,r.a))):
            labels[a,b,r.sectionA,r.type]=(int(r.ID),end)
    assert len(mirror)==30 and len(labels)==126
    mate={key:labels[mirror[a],mirror[b],s,t] for (a,b,s,t),key in labels.items()}
    assert all(mate[mate[i]]==i for i in mate)
    a,b,c,d=columns
    one=[(int(m),int(e)) for m,e in zip(data[a],data[b],strict=True)]
    two=[(int(m),int(e)) for m,e in zip(data[c],data[d],strict=True)]
    paired=data.copy()
    paired['mirror_only']=[v!=w and mate[v]==w for v,w in zip(one,two,strict=True)]
    paired['group_change']=[w not in (v,mate[v]) for v,w in zip(one,two,strict=True)]
    return paired

def fS1():
    p=Plate('S1',h=347)
    d=p.data('compatibility',rd('legacy'))
    a=p.panel(0,0,left=38)
    for j,ax in enumerate('XY'):
        u=d[d.axis==ax].groupby('state').K.agg(lambda x:(x>0).sum())
        pos=np.arange(3)+(.18 if j else -.18)
        a.bar(pos,u,width=.35,color=[gold,teal][j],ec='white',lw=.5,hatch=['///',''][j],label=ax)
        for pt,q in zip(pos,u):a.text(pt,q+1,str(q),fontsize=8.7,ha='center',va='bottom')
    a.set_xticks([0,1,2],['DS1','DS2','DS3'])
    axes(a,'Model-specific state','Conflicts in 45 groups',yt=[0,10,20,30,40],xl=(-.59,2.59),yl=(0,40))
    p.legend(a)
    a=p.panel(0,1,left=38)
    u=d[d.state=='DS2']
    v=rd('threshold_sensitivity',out/'replay')
    p.data('radius_sweep',v)
    for j,ax in enumerate('XY'):
        df=v[v.axis==ax].groupby('radius_pp').K.agg(lambda x:(x>0).sum())
        L(a,df.index,df.values,4 if j==0 else 2,ax,True,ls=cross if not j else solid)
    ref(a,.005,True);axes(a,'Threshold half-width (percentage points)','DS2 conflicts in 45 groups',
                      [0,.02,.04,.06,.08,.1],yt=[28,29,30,31,32],xl=(-.002,.103),yl=(27.7,32))
    p.legend(a)
    a=p.panel(1,0,left=38)
    pts=p.data('complete_group',rd('legacy_witness'))
    c=rd('thresholds',home/'input/stage1')
    p.data('thresholds',c)
    grid=np.unique(np.r_[.95,pts.drift_pct.values[(pts.drift_pct>=.95)&(pts.drift_pct<=2.1)],2.1])
    table=[]
    for idx,k in enumerate(['FB','LSSI','NPS']):
        x=pts[pts.model==k].drift_pct.values;t=c[(c.model==k)&(c.state=='DS2')].Y_pct.iloc[0]
        n=sum(x>=t)
        y=np.array([sum(x>=z) for z in grid])
        L(a,grid,y,idx,k,drawstyle='steps-pre')
        dot(a,t,n,idx,ms=4.3)
        for val,num in zip(grid,y):table.append(dict(model=k,threshold=val,count=num,own=t,changes=abs(num-n)))
    p.data('cutoff_counts',table)
    axes(a,'Common drift threshold (%)','Exceedances among 50 values',[1,1.25,1.5,1.75,2],xl=(.95,2.1),yl=(-1.25,max(z['count']for z in table)+1))
    p.legend(a,3)
    a=p.panel(1,1,left=38)
    d=pd.DataFrame(table)
    for i,k in enumerate(['FB','LSSI','NPS']):
        w=d[d.model==k]
        L(a,w.threshold,w.changes,i,k,drawstyle='steps-pre')
    group=d.groupby('threshold').changes.max()
    closest=group[group==group.min()].index[0]
    dot(a,closest,group.min(),3,'Minimum max.',ms=5,lw=1.3)
    ref(a,5)
    axes(a,'Common drift threshold (%)','Changed labels per model',[1,1.25,1.5,1.75,2],yt=[0,5,10,15,20],xl=(.95,2.1),yl=(-1.25,20.4))
    p.legend(a,4,handlelength=1.1,columnspacing=.59)
    p.done()
def fS3():
    p=Plate('S3',h=353)
    m=p.data('records',pd.concat([rd('motions'),rd('motions',date),rd('motions',out/'new')],ignore_index=True))
    sa=p.data('pseudo_acceleration',rd('all_spectra',out/'graphic'))
    groups=[('development',0,'Dev.'),('evaluation',2,'Holdout'),('extra',1,'Dates'),('new',3,'Sites')]
    xx=['development','evaluation','new']
    a=p.panel(0,0,left=45)
    for k,idx,label in groups:
        u=m[m.split==k]if k!='extra'else m[~m.split.isin(xx)]
        dot(a,u.distance_km,u.mag,idx,label)
    logaxis(a,'x',[1,3,10,30,100,300,1000])
    axes(a,'Epicentral distance (km)','Catalogue magnitude',
            xl=(m.distance_km.min()*.8,m.distance_km.max()*1.2))
    p.legend(a,4,columnspacing=.55,handlelength=1.3)
    a=p.panel(0,1,left=43)
    for k,idx,label in groups:
        u=m[m.split==k]if k!='extra'else m[~m.split.isin(xx)]
        dot(a,u.duration_s,u.pga_g,idx,label)
    logaxis(a,'y',[.00001,.0001,.001,.01,.1,1.])
    a.yaxis.set_major_formatter(ticker.LogFormatterMathtext())
    axes(a,'Record length (s)','Recorded PGA (g)',yl=(.000008,3.8))
    p.legend(a,4,columnspacing=.55,handlelength=1.3)
    stats=[]
    for j,damping in enumerate([.02,.05]):
        a=p.panel(1,j,left=45)
        for k,idx,label in groups:
            d=sa[sa.damping==damping]
            u=d[d.split==k]if k!='extra'else d[~d.split.isin(xx)]
            vals=u.groupby('period_s').amplification.agg(['median','min','max']).reset_index()
            stats.append(vals.assign(group=k,damping=damping))
            L(a,vals.period_s,vals['median'],idx,label,True,markevery=(idx*3,16),ms=3.1)
        logaxis(a,'x',[.05,.1,.2,.5,1.,2.,5.,10.])
        ref(a,1/.234174,True)
        axes(a,'Oscillator period (s)',r'Median $S_{\mathrm{a}}$/PGA at '+str(int(damping*100))+'% damping',xl=(.05,10.))
        p.legend(a,4,columnspacing=.55,handlelength=1.72)
    p.data('spectrum_summary',pd.concat(stats));p.done()
def fS4():
    p=Plate('S4',h=349)
    u=rd('matched_flexibility',home/'input/stage1')
    p.data('flexibility_matching',u)
    d=u[u.symmetric==1].sort_values('couplingFraction')
    a=p.panel(0,0,left=42)
    for j,(col,name) in enumerate([('horizontalScale','Horizontal'),('verticalScale','Vertical'),('rotationalScale','Rotation')]):
        L(a,d.couplingFraction,d[col],j,name,True)
    axes(a,r'Coupling multiplier $\eta$','Diagonal scale factor',xt=np.arange(0,1.01,.2),xl=(-.025,1.025))
    p.legend(a,3,handlelength=1.52,columnspacing=.8)
    a=p.panel(0,1,left=41)
    for j,(col,name) in enumerate([('tangent16_rad','Tangential'),('radial16_rad','Radial')]):
        L(a,d.couplingFraction,100*(d[col]/d[col].iloc[-1]-1),j,name,True)
    ref(a)
    axes(a,r'Coupling multiplier $\eta$','Pile 16 rotation change (%)',xt=np.arange(0,1.01,.2),xl=(-.025,1.025))
    p.legend(a)
    a=p.panel(1,0,left=42)
    f=p.data('support_modes',rd('modes'))
    for j,model in enumerate(['Fix','Head','P80d5']):
        t=f[f.model==model]
        x=t.frequency_Hz;y=(t.gamma_y**2).cumsum()/(t.gamma_y**2).sum()*100
        L(a,np.r_[.15,x],np.r_[0,y],[5,1,0][j],model,drawstyle='steps-post',ls=[cross,dashes,solid][j])
    logaxis(a,'x',[.2,.5,1,2,5,10,20,50,100])
    axes(a,'Modal frequency (Hz)','Retained participation (%)',yt=[0,25,50,75,100],xl=(.15,115),yl=(-3,106))
    p.legend(a,3)
    a=p.panel(1,1,left=39)
    v=p.data('frequency_comparison',rd('frequencies',out/'rotor'))
    y=v[v.model=='Head']
    for ax,j in [('X',4),('Y',2)]:
        z=y[y.axis==ax].set_index('scenario').loc[['point','wet','rotor','rotor_wet']]
        pos=np.arange(4)+(.17 if j==2 else -.17)
        a.bar(pos,z.rel_pct,width=.33,facecolor=cols[j],label=ax,ec='white',lw=.4,hatch='///' if j==4 else '')
    a.set_xticks(range(4),['Point','Wet','Rotor','Both'])
    axes(a,'Mass representation','Frequency excess (%)',yt=[0,3,6,9,12],xl=(-.6,3.6),yl=(0,12))
    p.legend(a);p.done()
def fS5():
    p=Plate('S5',h=355)
    u=rd('convergence',out/'validation')
    t=rd('comparison',out/'finer_mesh')
    d=p.data('one_factor_checks',u)
    p.data('detailed_refinement',t)
    a=p.panel(0,0,left=45)
    vals=[]
    for low,high in [('nf1','base'),('base','nf4'),('nf4','nf8')]:
        q=d[(d.coarse==low)&(d.fine==high)].iloc[0]
        vals.append([q[k+'_max_pct'] for k in ['D','J','peak_MPa','bending_pile_MNm']])
    for low,high in [(8,12),(12,16)]:
        q=t[(t.low==low)&(t.high==high)]
        vals.append([q[k+'_pct'].abs().max()for k in ['D','J','peak_MPa','bending_pile_MNm']])
    for j,k in enumerate(['D','J','Stress','Pile']):
        i=[0,2,3,1][j]
        L(a,np.arange(5),np.array(vals)[:,j],i,k,True,ms=3.2,ls=[solid,dashes,dots,cross][j])
    a.set_xticks(range(5),['1/2','2/4','4/8','8/12','12/16'])
    ref(a,1.);logaxis(a,'y',[.001,.01,.1,1,10])
    axes(a,'Elements per member, coarser / finer','Largest peak change (%)',xl=(-.15,4.15),yl=(.00065,12))
    p.legend(a,4,handlelength=1.44,columnspacing=.77)
    a=p.panel(0,1,left=49)
    for j,k in enumerate(['peak_MPa','bending_pile_MNm']):
        q=d[(d['last']==True)&d.study.isin(['mesh_tower','mesh_pile','mode_cut','time_step'])].set_index('study')
        q=q.loc[['mesh_tower','mesh_pile','mode_cut','time_step']]
        pos=np.arange(4)+(.1 if j else -.1)
        dot(a,pos,q[k+'_max_pct'],3 if j==0 else 1,['Stress','Pile'][j],ms=4.3)
        a.vlines(pos,.0001,q[k+'_max_pct'],lw=.8,color=[purple,rust][j])
    a.set_xticks(range(4),['Tower','Pile','Modes','Time'])
    logaxis(a,'y',[.0001,.001,.01,.1,1.]);ref(a,1.)
    axes(a,'Refined quantity','Largest peak change (%)',xl=(-.45,3.45),yl=(.00009,1.65));p.legend(a)
    a=p.panel(1,0,left=45)
    d=p.data('positive_checks',rd('assessment',out/'positive_checks'))
    r=d[d.fine_cross==1].copy()
    for i,(k,name) in enumerate([('mesh','Mesh'),('half','Half step'),('quarter','Quarter step')]):
        w=r[r.test==k].copy()
        x=(1000*abs(w.delta_s)).round(5)
        n=[(x==t).sum() for t in (0.,1.25,2.5)]
        pos=np.arange(3)+(i-1)*.254
        a.bar(pos,n,width=.25,fc=cols[[0,1,4][i]],ec='white',lw=.4,label=name,hatch=['','///','..'][i])
        for u,v in zip(pos,n):
            if v:a.text(u,v+.55,str(v),fontsize=8.5,ha='center')
    a.set_xticks([0,1,2],['0','1.25','2.50'])
    axes(a,'First crossing time shift (ms)','Crossings out of 25',yt=[0,5,10,15,20,25],xl=(-.55,2.55),yl=(0,28.5))
    p.legend(a,3,handlelength=1.4,columnspacing=.65)
    a=p.panel(1,1,left=44)
    src=out/'matlab'
    if not (src/'crosscheck.csv').exists():
        src=home/'reference_checks'
        print('Figure S5 uses the supplied MATLAB comparison.')
    d=p.data('solver_comparison',rd('crosscheck',src))
    for j,model in enumerate(['K80','P80d5']):
        q=d[d.model==model];pos=np.arange(len(q))+(.11 if j else -.11)
        dot(a,pos,q.traceRel*1e6,2 if not j else 0,model,ms=4.2)
        a.vlines(pos,0,q.traceRel*1e6,color=teal if not j else blue,lw=.88)
    a.set_xticks(range(5),['D','R','J','Stress','Pile'])
    axes(a,'Response channel',r'Trace discrepancy ($10^{-6}$)',yt=[0,.2,.4,.6],xl=(-.56,4.55),yl=(0,.71))
    p.legend(a);p.done()
def fS7():
    p=Plate('S7',h=342)
    d=p.data('dynamic_stiffness',rd('impedance'))
    stat=[]
    a=p.panel(0,0,left=45)
    for fam,idx in [(75,3),(80,2)]:
        q=d[d.family==fam].copy()
        def block(g):return np.array([[[r.k11,r.k12],[r.k12,r.k22]]for r in g.itertuples()])
        a1=block(q[q.b_m==5]);a2=block(q[q.b_m==8]);freq=q[q.b_m==5].f_Hz.values
        C=np.linalg.inv(np.linalg.cholesky(a1[0]))
        v=np.linalg.norm(C@(a1-a2)@C.T,ord=2,axis=(1,2))
        stat.extend(dict(family=fam,frequency_Hz=f,pair_norm=z) for f,z in zip(freq,v))
        L(a,freq[1:],v[1:],idx,r'$\eta=0.'+str(fam)+'$',True,markevery=(idx*3,17),ls=solid if idx==2 else dashes)
    logaxis(a,'x',[.1,.3,1,3,10,30]);logaxis(a,'y')
    axes(a,'Excitation frequency (Hz)','Normalized pair distance',xl=(.05,30))
    p.legend(a);p.data('pair_distance',stat)
    a=p.panel(0,1,left=42)
    for fam,idx in [(75,3),(80,2)]:
        u=d[(d.family==fam)&(d.b_m==8)&(d.f_Hz>0)]
        w=pd.DataFrame(stat)
        v=w[(w.family==fam)&(w.frequency_Hz>0)]
        r=100*v.pair_norm.values/u.rel_norm.values
        L(a,u.f_Hz,r,idx,r'$\eta=0.'+str(fam)+'$',True,markevery=(idx*3,17),ls=solid if idx==2 else dashes)
    logaxis(a,'y',[.01,.03,.1,.3,1])
    axes(a,'Excitation frequency (Hz)','Pair gap / inertial shift (%)',xt=[0,5,10,15,20,25,30],xl=(0,30.7),yl=(.009,1.2))
    p.legend(a)
    a=p.panel(1,0,left=43)
    v=rd('peak_decomposition',ext);z=v[v.family==80].copy()
    z['massless_pct']=100*z.delta_massless/z.scale;z['dynamic_pct']=100*z.delta_dynamic/z.scale
    p.data('signed_increments',z)
    for ax,idx in [('X',4),('Y',2)]:
        w=z[z.axis==ax];dot(a,w.massless_pct,w.dynamic_pct,idx,ax)
    lo=min(z.massless_pct.min(),z.dynamic_pct.min())-.15;hi=max(z.dynamic_pct.max(),z.massless_pct.max())+.15
    L(a,[lo,hi],[lo,hi],5,'Identity',ls=dots,lw=.85,zorder=1.7)
    axes(a,'Massless contribution (%)','Inertial model difference (%)',xl=(lo,hi),yl=(lo,hi));p.legend(a,3)
    a=p.panel(1,1,left=42)
    u=compare_ends(rd('ties',ext),('first5','end5','first8','end8'),home/'input/reference')
    assert (u['switch']==(u.mirror_only|u.group_change)).all()
    p.data('critical_sets',u)
    for i,ax in enumerate(['X','Y']):
        d=u[u.axis==ax]
        pt=np.arange(4)+(.19 if i else -.19)
        vals=[sum((d.family==fam)&d[test]) for fam in (75,80) for test in ('switch','group_change')]
        a.bar(pt,vals,width=.37,fc=teal if i else gold,hatch='' if i else '///',ec='white',lw=.38,label=ax)
        for x,num in zip(pt,vals):a.text(x,num+.7,str(num),fontsize=8.6,ha='center')
    a.set_xticks(range(4),['0.75','0.75*','0.80','0.80*'])
    axes(a,r'Coupling multiplier $\eta$','End changes in 25 events',yt=[0,5,10,15,20,25],xl=(-.64,3.64),yl=(0,26.8))
    p.legend(a);p.done()
