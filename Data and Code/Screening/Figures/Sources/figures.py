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


primary=json.loads((home/'config.json').read_text())['primary']
cohorts=[('development',0,'Calibration'),('evaluation',2,'Holdout'),('dates',1,'Dates'),('new',3,'Sites')]
rp=out/'resampling'
op=out/'operating'
ext=out/'sensitivity'
main=out/'response'

def rd(name,path=main):
    return pd.read_csv(path/(name+'.csv'),dtype={'event':str,'station':str})

def groupmarks(ax,d,x,y):
    for tag,i,label in cohorts:
        q=d[d.group==tag]
        if len(q):dot(ax,q[x],q[y],i,label,ms=3.6)

def compact(p,ax,n=4,**kw):
    p.legend(ax,n,handlelength=1.16,columnspacing=.62,handletextpad=.36,**kw)

def extract_held():
    data=[]
    raw=rd('forecasts',rp)
    dates=rd('motions').sort_values('event_date')
    for group,cohort in [('evaluation','Initial'),('dates','Additional'),('new','Sites')]:
        z=raw[(raw.group==group)&raw.method.isin(['D','R','J'])].copy()
        m=dates[dates.event.isin(z.event)].copy()
        m['order']=np.arange(1,len(m)+1)
        s=z.merge(m[['event','event_date','order','split']],on='event',validate='many_to_one')
        data.append(s.assign(cohort=cohort))
    return pd.concat(data,ignore_index=True)


groups=cohorts[1:]
names=[g[0]for g in groups]
titles=[k[2]for k in groups]
contrasts=[('D',r'$J-D$'),('R',r'$J-R$'),('PGA',r'$J-\mathrm{PGA}$'),('RSSfit',r'$J-\mathrm{RSS}_{\mathrm{fit}}$')]
def f17():
    p=Plate(17,h=361)
    q=rd('contrasts',rp)
    q=p.data('losses',q[(q.method=='J')&q.group.isin(names)&q.reference.isin([v for v,_ in contrasts])])
    assert len(q)==36
    for j,(t,lab)in enumerate(contrasts):
        a=p.panel(j//2,j%2,left=49 if j==1 else 41)
        ref(a)
        for mode,idx,x,desc in [('fixed',5,-.22,'Fixed fit'),('events',0,0,'Refit by event'),('stations',4,.22,'Refit by site')]:
            d=q[(q.reference==t)&(q.bootstrap==mode)].set_index('group').loc[names]
            assert np.all((d.lower<=d.delta)&(d.upper>=d.delta))
            a.errorbar(np.arange(3)+x,d.delta,yerr=[d.delta-d.lower,d.upper-d.delta],ls='none',
              capsize=3.,color=cols[idx],lw=1.1,marker=symbols[idx],mfc='white',mew=.88,ms=4.25,label=desc,zorder=3)
        a.set_xticks(range(3),titles)
        lim=[(-1.45,.09),(-.012,.024),(-1.13,.41),(-.04,.9)][j]
        yt=[[-1.2,-.9,-.6,-.3,0],[-.01,0,.01,.02],[-1,-.6,-.2,.2],[0,.2,.4,.6,.8]][j]
        axes(a,'Evaluation set','Difference in loss  '+lab,yt=yt,xl=(-.54,2.54),yl=lim)
        compact(p,a,3)
    p.done()
def f18():
    p=Plate(18,h=502,rows=3)
    t=rd('flagged',rp)
    t=t[(t.method=='J')&(t.true)&(t.original==0)].copy()
    t['estimated_ratio']=t.level_g/t.pred_g
    assert len(t)==91 and t.event.nunique()==10
    p.data('positive_calls',t)
    a=p.panel(0,0,left=36)
    w=rd('event_decisions',rp)
    w=w[(w.method=='J')&(w.scope=='grid')&(w.band==10)&w.group.isin(names)&(w.true_n>0)].sort_values('positives_min_scale')
    w=w.copy();w['rank']=np.arange(1,len(w)+1)
    p.data('positive_events',w)
    for g,i,lab in groups:
        v=w[w.group==g]
        a.vlines(v['rank'],0,v.true_n,lw=1.45,color=cols[i],zorder=3)
        dot(a,v['rank'],v.true_n,i,lab,ms=4.4)
    a.set_xticks(w['rank'],[str(t)for t in range(1,len(w)+1)])
    axes(a,'Event rank by minimum scale factor','Cases reaching 355 MPa',yt=[0,5,10,15,20],xl=(.5,10.55),yl=(-.9,22))
    compact(p,a,3)
    a=p.panel(0,1,left=39)
    for g,i,lab in groups:
        v=w[w.group==g]
        a.vlines(v['rank'],v.positives_min_scale,v.positives_max_scale,lw=1.25,color=cols[i])
        dot(a,v['rank'],v.positives_min_scale,i,lab,ms=3.7)
        dot(a,v['rank'],v.positives_max_scale,i,ms=3.7,mfc=cols[i])
    ref(a,5);logaxis(a,'y')
    a.set_xticks(w['rank'],[str(t)for t in range(1,len(w)+1)])
    axes(a,'Event rank by minimum scale factor','Applied scale factor',xl=(.5,10.55),yl=(1,2.e5))
    compact(p,a,3)
    a=p.panel(1,0,left=38)
    a.axhspan(.9,1.1,color=light,lw=0)
    ref(a,1)
    groupmarks(a,t,'scale','estimated_ratio')
    logaxis(a,'x');ref(a,5,True)
    miss=t[t.estimated_ratio<.90]
    assert len(miss)==1 and miss.station.iloc[0]=='FXBS'
    a.annotate('FXBS',xy=(miss.scale.iloc[0],miss.estimated_ratio.iloc[0]),xytext=(140,.69),
               fontsize=8.9,color=rust,va='center',arrowprops=dict(arrowstyle='-',color=rust,shrinkB=3,lw=.73))
    axes(a,'Ground motion scale factor','Estimated stress / 355 MPa',yt=[1,1.5,2,2.5,3,3.5],xl=(1,2.e5),yl=(.57,3.98))
    compact(p,a,3)
    a=p.panel(1,1,left=37)
    q=rd('forecasts',rp)
    q=p.data('recorded',q[(q.method=='J')&q.group.isin(names)])
    assert len(q)==250
    a.axhspan(.9*355,1.1*355,color=light,lw=0)
    ref(a,355,True);ref(a,355)
    L(a,[0,400],[0,400],5,ls=dots,lw=.85)
    groupmarks(a,q,'peak_MPa','pred_MPa')
    assert len(q[q.peak_MPa>=355])==4
    a.annotate('GODS (4)',xy=(370,338),xytext=(311,234),ha='center',color=rust,fontsize=8.9,
               arrowprops=dict(arrowstyle='-',color=rust,shrinkB=4,lw=.75))
    ticks=[0,100,200,300,400]
    axes(a,'Direct stress at recorded PGA (MPa)','Estimated stress (MPa)',ticks,ticks,(-11,413),(-11,413))
    compact(p,a,3)
    bounds=rd('modal_bound_cases',op)
    bounds['check']=bounds.upper_MPa.ge(355.)
    assert (bounds.upper_MPa+1e-10>=bounds.peak_MPa).all()
    assert (bounds.peak_MPa.ge(355.).astype(int)==bounds.hit).all()
    g=bounds[bounds.scope=='grid'].copy()
    levels=g.groupby('level_g').agg(cases=('hit','size'),crossed=('hit','sum'),sent=('check','sum')).reset_index()
    assert levels.cases.eq(250).all() and len(levels)==6
    levels['additional']=levels.sent-levels.crossed
    p.data('scaled_peaks',levels)
    a=p.panel(2,0,left=38)
    pos=np.arange(6)
    a.bar(pos,levels.crossed,width=.6,color=navy,label='Crossing')
    a.bar(pos,levels.additional,width=.6,color='#A6CADE',bottom=levels.crossed,label='Below threshold')
    for k,w0 in enumerate(levels.itertuples()):
        a.text(k,w0.sent+4,str(w0.sent),fontsize=8.7,ha='center',color=dark)
    a.set_xticks(pos,[f'{v:.2f}' for v in levels.level_g])
    axes(a,'Applied PGA (g)','Cases for direct analysis',yt=[0,30,60,90,120,150],xl=(-.58,5.58),yl=(0,172))
    p.legend(a,2,handlelength=1.18)
    counts=[]
    for label,frame in [('Six levels',g),('Scale ≤ 5',g[g.scale<=5.]),('Recorded',bounds[bounds.scope=='recorded'])]:
        cases=frame.groupby(['event','model']).agg(check=('check','max'),crossed=('hit','max')).reset_index()
        assert not (cases.crossed.gt(0)&~cases.check).any()
        counts.append(dict(scenario=label,total=len(frame),sent=frame.check.sum(),
                           pairs=len(cases),retained=cases.check.sum(),crossings=frame.hit.sum(),
                           pairs_reaching=cases.crossed.sum(),events=frame.event.nunique()))
    x=p.data('distinct_responses',pd.DataFrame(counts))
    a=p.panel(2,1,left=37)
    pos=np.arange(3)
    for shift,den,num,name,c in [(-.23,'total','sent','Cases',blue),(.23,'pairs','retained','Event and support',purple)]:
        heights=100*x[num]/x[den]
        a.bar(pos+shift,heights,width=.36,color=c,label=name)
        for k,h in enumerate(heights):
            a.text(k+shift,h+1.9,f'{x[num][k]}/{x[den][k]}',fontsize=8.25,ha='center',color=dark)
    a.set_xticks(pos,x.scenario)
    axes(a,'Amplitude selection','Share for direct analysis (%)',yt=[0,15,30,45,60],xl=(-.59,2.59),yl=(0,69))
    p.legend(a,2,handlelength=1.18)
    p.done()


def fS19():
    p=Plate('S19',h=350)
    u=p.data('estimates',extract_held())
    ticks=[.2,.5,1,2,5,10,20,50];bound=(.14,61.)
    for i,method in enumerate(['D','J']):
        a=p.panel(0,i,left=39)
        L(a,bound,bound,5,'Equality',ls=dots,lw=.85,zorder=2)
        for label,idx in [('Initial',2),('Additional',1),('Sites',3)]:
            d=u[(u.cohort==label)&(u.method==method)]
            dot(a,d.true_g,d.pred_g,idx,{2:'Holdout',1:'Dates',3:'Sites'}[idx],ms=3.65)
        logaxis(a,'x',ticks);logaxis(a,'y',ticks)
        axes(a,'Direct critical PGA (g)',r'Critical PGA from $'+method+'$ (g)',xl=bound,yl=bound)
        p.legend(a,4,handlelength=1.35,columnspacing=.55)
    v=u.groupby(['cohort','order','event','method']).abs_log.mean().unstack().reset_index()
    v['plot_order']=v.order+19*(v.cohort=='Additional')+37*(v.cohort=='Sites')
    v['J_D']=v.J-v.D;v['J_R']=v.J-v.R
    p.data('event_contrasts',v)
    for i,y in enumerate(['J_D','J_R']):
        a=p.panel(1,i,left=40 if i==0 else 44)
        for lab,idx in [('Initial',2),('Additional',1),('Sites',3)]:
            d=v[v.cohort==lab]
            a.vlines(d.plot_order,0,d[y],color=cols[idx],lw=1.05)
            dot(a,d.plot_order,d[y],idx,{2:'Holdout',1:'Dates',3:'Sites'}[idx],ms=3.5)
        ref(a);ref(a,18,True,ls=dots,lw=.65);ref(a,36,True,ls=dots,lw=.65)
        a.set_xticks([1,8,16,20,27,34,38,46,56],['1','8','16','1','8','15','1','9','19'])
        axes(a,'Event order within each set',r'Difference in loss  $J-'+y[-1]+'$',xl=(0,57))
        p.legend(a,3)
    p.done()
def fS20():
    p=Plate('S20',h=513,rows=3)
    m=rd('contributions',main)
    d=m.pivot(index=['event','model','split'],columns='band',values=['D','J','peak_MPa'])
    dat=pd.DataFrame({k:d[k]['pair']/d[k]['total'] for k in ('D','J','peak_MPa')}).reset_index()
    p.data('modal_ratios',dat)
    for j,k in enumerate(['D','J']):
        a=p.panel(0,j,left=38)
        l=[-.02,1.1]
        L(a,l,l,5,'Equality',ls=dots,lw=.85,zorder=1.5)
        for t,idx,tag in [('development',0,'Cal.'),('evaluation',2,'Holdout'),('later',1,'Dates'),('new',3,'Sites')]:
            v=dat[dat.split==t]if t!='later'else dat[dat.split.isin(['later','earlier'])]
            dot(a,v[k],v.peak_MPa,idx,tag,ms=3.5)
        ticks=np.arange(0,1.1,.25)
        axes(a,'First pair / full '+('tower drift' if j==0 else 'jacket indicator'),'First pair / full stress peak',ticks,ticks,l,l)
        p.legend(a,5,handlelength=1.0,columnspacing=.38,handletextpad=.22)
    v=rd('modal',rp).rename(columns=dict(target_band='stress_band',loss='mean_abs_log',ref_loss='baseline',lo='low',hi='high'))
    p.data('band_errors',v)
    a=p.panel(1,0,left=37)
    g=v[(v.method=='J')&(v.reference=='D')&(v.stress_band=='total')]
    for idx,k,tag in [(2,'evaluation','Holdout'),(1,'dates','Dates'),(3,'new','Sites')]:
        t=g[g.group==k].set_index('proxy_band').loc[['total','pair','rest']]
        x=np.arange(3)+{2:-.22,1:0,3:.22}[idx]
        a.errorbar(x,t.delta,yerr=np.vstack([t.delta-t.low,t.high-t.delta]).clip(min=0),ls='none',capsize=3,
             color=cols[idx],lw=1.05,marker=symbols[idx],mfc='white',ms=4.4,label=tag)
    ref(a);a.set_xticks(range(3),['All modes','First pair','Remaining'])
    axes(a,'Displacement modes retained',r'Difference in loss  $J-D$',yt=[-.8,-.6,-.4,-.2,0],xl=(-.53,2.53),yl=(min(-.85,g.low.min()-.035),max(.07,g.high.max()+.03)))
    p.legend(a,3)
    a=p.panel(1,1,left=39)
    z=g[g.group=='evaluation'].set_index('proxy_band').loc[['total','pair','rest']]
    for idx,key1,tag in [(0,'baseline',r'Tower drift $D$'),(2,'mean_abs_log',r'Jacket distortion $J$')]:
        x=np.arange(3)+(.21 if idx==2 else -.21)
        a.bar(x,z[key1],width=.38,fc=cols[idx],hatch='///' if idx==2 else '',ec='white',lw=.43,label=tag)
        for pos,w in zip(x,z[key1]):a.text(pos,w+.026,f'{w:.4f}',ha='center',fontsize=8.15)
    a.set_xticks(range(3),['All modes','First pair','Remaining'])
    axes(a,'Displacement modes retained','Mean absolute log error',yt=[0,.3,.6,.9,1.2],xl=(-.52,2.52),yl=(0,1.34))
    p.legend(a)
    a=p.panel(2,0,left=40)
    w=m[['event','model','band','J','D']].copy()
    w['ratio']=w.J/w.D
    p.data('span_ratios',w)
    for i,(band,name,idx) in enumerate([('total','All modes',0),('pair','First pair',3),('rest','Remaining',4)]):
        z=w[w.band==band].groupby('model').ratio.agg(['median','min','max']).loc[primary]
        y=z['median']
        x=np.arange(len(z))+.21*(i-1)
        a.errorbar(x,y,yerr=[y-z['min'],z['max']-y],ls='none',color=cols[idx],lw=1.08,capsize=2.6,
                   marker=symbols[idx],mfc='white',ms=4.0,mew=.87,label=name)
    a.set_xticks(range(5),primary)
    axes(a,'Support model',r'Ratio of peak indicators  $J/D$',yt=[0,.4,.8,1.2,1.6],xl=(-.52,4.52),yl=(0,1.68))
    compact(p,a,3)
    a=p.panel(2,1,left=39)
    w=rd('forecasts',rp)
    w=w[w.group.isin(names)&w.method.isin(['RSS','RSSfit','Sum'])].copy()
    w['ratio']=w.pred_MPa/w.peak_MPa
    p.data('stress_ratios',w[['event','model','method','group','ratio','peak_MPa','pred_MPa']])
    ref(a,1,True)
    for k,tag,idx,st in [('RSS','RSS',3,dashes),('RSSfit',r'$\mathrm{RSS}_{\mathrm{fit}}$',4,solid),('Sum','Sum',5,cross)]:
        v=np.sort(w[w.method==k].ratio)
        assert len(v)==250
        L(a,np.r_[.67,v,4.05],np.r_[0,np.arange(1,251)*.4,100],idx,tag,ls=st,drawstyle='steps-post')
    logaxis(a,'x',[.75,1,1.5,2,3,4])
    axes(a,'Estimated / direct peak stress','Cumulative share (%)',yt=[0,25,50,75,100],xl=(.67,4.05),yl=(-3,104))
    compact(p,a,3)
    p.done()

def empirical(a,v,idx,tag,ls):
    x=np.sort(np.asarray(v));s=np.unique(x)
    L(a,s,np.searchsorted(x,s,side='right')/len(x)*100,idx,tag,ls=ls,drawstyle='steps-post')
def fS21():
    p=Plate('S21',h=352)
    d=p.data('peak_timing',rd('diagnostics',op))
    for i,group in enumerate(['holdout','added']):
        a=p.panel(0,i,left=40)
        z=d[d.group==group]
        for idx,k,tag in [(0,'D',r'Tower drift $D$'),(2,'J',r'Jacket distortion $J$')]:
            empirical(a,z['lag_'+k],idx,tag,solid if not idx else dashes)
        a.set_xscale('symlog',linthresh=.02,linscale=.53)
        a.xaxis.set_major_formatter(FuncFormatter(lambda x,i:fmt(x,3)))
        axes(a,'Absolute peak time lag (s)','Share of '+str(len(z))+' cases (%)',[0,.02,.1,1,10,100],
              [0,25,50,75,100],(-.003,110),(-2,105));p.legend(a)
    a=p.panel(1,0,left=41)
    geo=Path(os.environ['JACKET_REFERENCE']) if 'JACKET_REFERENCE'in os.environ else home/'input/reference'
    g=compare_ends(rd('mechanism',ext),('member_main','end_main','gravity_member','gravity_end'),geo)
    assert g.axis.eq('Y').all()
    p.data('preload',g)
    for group,idx,label in [('development',0,'Calibration'),('evaluation',2,'Holdout')]:
        z=g[g.split_main==group]
        dot(a,z.bending_share*100,z.gravity_factor,idx,label,ms=3.7)
    ref(a,1.)
    axes(a,'Bending contribution at peak (%)','Critical PGA ratio with gravity',[0,25,50,75,100],
          [.8,.9,1.,1.1,1.2],(-3,103),(.78,1.22))
    p.legend(a)
    a=p.panel(1,1,left=38)
    z=g.groupby('model').agg(n=('event','size'),same=('event','size')).loc[primary]
    switch=(g.member_main!=g.gravity_member)|(g.end_main!=g.gravity_end)
    z['switches']=g[switch].groupby('model').size().reindex(primary,fill_value=0)
    assert (switch==(g.mirror_only|g.group_change)).all()
    z['group_changes']=g[g.group_change].groupby('model').size().reindex(primary,fill_value=0)
    z['increase']=g[g.gravity_factor>1].groupby('model').size().reindex(primary,fill_value=0)
    for idx,key,tag in [(3,'group_changes','End group changes'),(1,'increase','Higher PGA')]:
        pos=np.arange(5)+(-.17 if idx==3 else .17)
        a.bar(pos,z[key],width=.33,fc=cols[idx],hatch='///'if idx==3 else '',ec='white',lw=.45,label=tag)
        for x,q in zip(pos,z[key]):a.text(x,q+.39,str(int(q)),ha='center',fontsize=8.3)
    a.set_xticks(range(5),['Fix','Head','K80','P80d5','P80d8'])
    axes(a,'Support model','Cases in 25 events',xl=(-.55,4.55),yl=(0,max(z.group_changes.max(),z.increase.max())+2.1))
    a.yaxis.set_major_locator(MaxNLocator(5,integer=True));p.legend(a)
    p.data('preload_counts',z.reset_index());p.done()
def forest(p,a,d,ylabels,xlabel,ticks=None,leg=True):
    n=len(ylabels)
    for x,idx,tag in [('holdout',2,'Holdout'),('added',1,'Dates')]:
        f=d[d.group==x].set_index('method').loc[list(ylabels.keys())]
        pos=np.arange(n)[::-1]+(.13 if idx==2 else -.13)
        a.errorbar(f['mean'],pos,xerr=np.vstack([f['mean']-f.low,f.high-f['mean']]),ls='none',lw=1.0,
              capsize=2.,marker=symbols[idx],color=cols[idx],ms=3.7,mfc='white',label=tag)
    a.set_yticks(np.arange(n)[::-1],list(ylabels.values()))
    axes(a,xlabel,'',xt=ticks,yl=(-.56,n-.43));p.legend(a)
def fS22():
    p=Plate('S22',h=395)
    a=p.panel(0,0,left=50)
    z=p.data('rule_errors',rd('method_estimates',op))
    forest(p,a,z,{'PushD':r'Static $D$','PoolD':'Pool 8','Pool5':'Pool 5','D':r'$D$','R':r'$R$','J':r'$J$','DJ':'Joint fit','PushJ':r'Static $J$'},'Mean absolute log error',[0,.4,.8,1.2,1.6,2])
    a=p.panel(0,1,left=50)
    v=rd('common_contrasts',op)
    d=v[v.method=='J'].copy()
    d['method']=d.reference;d['group']=d.scope;d['mean']=d.mean_difference;d['low']=d.lo;d['high']=d.hi
    p.data('rule_comparisons',v)
    forest(p,a,d,{'R':r'$R$','PushJ':r'Static $J$'},r'Loss for $J$ minus reference loss')
    ref(a,0,True)
    a=p.panel(1,0,left=62)
    c=rd('contrasts',ext)
    reports=[]
    for nm,summary,direction in [('Main','primary','Y'),('Other sites','new_station','Y'),('8 supports','all_models','Y'),
                             ('X input','primary','X')]:
        h=c[(c.scope==summary)&(c.axis==direction)&(c.method=='J')&(c.reference=='D')].iloc[0]
        reports.append((nm,h.mean_difference,h.lo,h.hi,h.n))
    for key,tag in [('damping_0.01','1% damping'),('damping_0.05','5% damping'),('gravity','Preload')]:
        h=c[c.scope=={'damping_0.01':'damping1','damping_0.05':'damping5','gravity':'gravity'}[key]].iloc[0]
        reports.append((tag,h.mean_difference,h.lo,h.hi,h.n))
    h=c[c.scope=='rotor_wet'].iloc[0]
    reports.append(('Rotor + wet',h.mean_difference,h.lo,h.hi,h.n))
    z=pd.DataFrame(reports,columns=['case','mean','lo','hi','events']);p.data('sensitivity',z)
    pos=np.arange(len(z))[::-1]
    a.errorbar(z['mean'],pos,xerr=np.vstack([z['mean']-z.lo,z.hi-z['mean']]),ls='none',color=teal,lw=1.15,
        marker='^',mfc='white',ms=4.3,capsize=2.25,label='Event bootstrap, 95% interval')
    ref(a,0,True)
    a.set_yticks(pos,z['case'])
    axes(a,r'Difference in loss  $J-D$','',xt=[-.6,-.4,-.2,0],xl=(-.72,.035),yl=(-.57,len(z)-.43))
    p.legend(a)
    a=p.panel(1,1,left=50)
    f=p.data('support_contrasts',c[(c.method=='J')&(c.reference=='D')&c.scope.isin(primary)])
    for ax,idx in [('Y',2),('X',4)]:
        v=f[f.axis==ax].set_index('scope').loc[primary]
        pos=np.arange(5)[::-1]+(.13 if ax=='Y'else -.13)
        a.errorbar(v.mean_difference,pos,xerr=np.vstack([v.mean_difference-v.lo,v.hi-v.mean_difference]),ls='none',
                   color=cols[idx],lw=1.,capsize=2,marker=symbols[idx],mfc='white',ms=4,label='$'+ax+'$')
    a.set_yticks(np.arange(5)[::-1],primary);ref(a,0,True)
    axes(a,r'Difference in loss  $J-D$','',xt=[-.6,-.4,-.2,0],xl=(-.79,.04),yl=(-.57,4.57))
    p.legend(a);p.done()

def fS23():
    p=Plate('S23',h=363)
    q=rd('contrasts',rp)
    q=p.data('losses',q[(q.bootstrap=='stations')&(q.method=='J')&q.reference.isin([k for k,_ in contrasts])])
    v=names+['without_KUZ'];x=np.arange(4)
    for j,(t,lab)in enumerate(contrasts):
        a=p.panel(j//2,j%2,left=47 if j==1 else 41,top=28)
        ref(a)
        d=q[q.reference==t].set_index('group').loc[v]
        a.vlines(x-.205,d.omit_low,d.omit_high,color=blue,lw=1.4,zorder=3,label='Drop one site')
        a.scatter(np.tile(x-.205,2),np.r_[d.omit_low,d.omit_high],s=31,c=blue,lw=1.06,marker='_',zorder=3)
        dot(a,x-.205,d.delta,0,'All events',ms=4.)
        dot(a,x+.02,d.site_equal,4,'Equal sites',ms=4.)
        dot(a,x+.215,d.unseen_delta,5,'Unseen stations',ms=4.)
        a.set_xticks(x,['Holdout','Dates','Sites','Excl. KUZ'])
        lim=[(-.91,.058),(-.0055,.0162),(-.4,.22),(-.055,.723)][j]
        yt=[[-.8,-.6,-.4,-.2,0],[-.005,0,.005,.01,.015],[-.35,-.2,-.05,.1],[0,.2,.4,.6]][j]
        axes(a,'Evaluation set','Difference in loss  '+lab,yt=yt,xl=(-.53,3.57),yl=lim)
        compact(p,a,2,lower=4)
    p.done()



def fS24():
    p=Plate('S24',h=515,rows=3)
    comb=[]
    for j,name in enumerate(['holdout','added']):
        z=rd('grid_decisions',op)
        d=z[(z.axis=='Y')&(z.group==name)&z.method.isin(['D','J','R'])].copy()
        comb.append(d)
        a=p.panel(0,j,left=37)
        keys=[('D',0),('D',10),('J',0),('J',10),('R',0),('R',10)]
        d=d[d.rule=='band'].set_index(['method','band']).loc[keys].reset_index()
        x=np.array([0,1.15,2.45,3.6,4.9,6.05])
        for z in (x[1:]+x[:-1])*.5:a.axvline(z,color=grid,lw=.52,zorder=0)
        for i,(c,h,k,lab) in enumerate([(rust,'','misses','Miss'),(blue,'///','false_alarms','False alarm'),
                    (teal,'..','review','Review')]):
            a.bar(x+.309*(i-1),d[k],width=.290,fc=c,hatch=h,ec='white',lw=.33,label=lab)
            for pt,vv in zip(x+.309*(i-1),d[k]):
                if vv:a.text(pt,vv+.41,str(vv),va='bottom',ha='center',fontsize=8.1,color=c)
        a.set_xticks(x,['D 0','D 10','J 0','J 10','R 0','R 10'])
        axes(a,'Indicator and review band (%)','Cases in '+('480 tests'if not j else '450 tests'),
             yt=[0,5,10,15,20],xl=(-.64,6.69),yl=(0,21.8))
        p.legend(a,3,handlelength=1.35,columnspacing=1.)
    p.data('review_tests',pd.concat(comb,ignore_index=True))
    a=p.panel(1,0,left=37)
    d=comb[0]
    for idx,k,tag in [(0,'D',r'Tower drift $D$'),(2,'J',r'Jacket distortion $J$')]:
        q=d[(d.method==k)&(d.rule=='budget')]
        L(a,q.review_pct,q.misses+q.false_alarms,idx,tag,True,ls=solid if not idx else dashes,markevery=3)
    axes(a,'Cases sent for review (%)','Errors outside review',[0,20,40,60,80,100],[0,5,10,15,20,25,30],
          (-1.8,102),(-1.5,31));p.legend(a)
    a=p.panel(1,1,left=37)
    q=rd('forecasts',rp);q=q[(q.event=='2012p498491')&(q.method=='J')].set_index('model').loc[primary].reset_index()
    p.data('missed_case',q)
    pos=np.arange(5)
    a.vlines(pos,q.true_g,q.pred_g,color=light,lw=2)
    dot(a,pos,q.true_g,0,'Direct',mfc=blue,ms=4.8)
    dot(a,pos,q.pred_g,2,r'From $J$',ms=5.2)
    ref(a,1.5,label='1.50 g',color=rust)
    a.set_xticks(pos,['Fix','Head','K80','P80d5','P80d8'])
    axes(a,'Support model','Critical PGA (g)',yt=[1.4,1.6,1.8,2.,2.2],xl=(-.48,4.48),yl=(1.35,2.23))
    p.legend(a,3)
    fore=rd('forecasts',rp)
    d=fore[(fore.group=='dates')&(fore.model=='Head')&fore.event.isin(['2012p498491','3528839'])].copy()
    d['applied_g']=np.where(d.event=='2012p498491',1.50,d.pga_g)
    d['estimate']=d.applied_g/d.pred_g
    d['direct']=d.applied_g/d.true_g
    assert len(d)==14 and (d.direct>1).all()
    p.data('near_threshold',d)
    for j,ev in enumerate(['2012p498491','3528839']):
        a=p.panel(2,j,left=39)
        order=['D','R','J','PGA','RSS','RSSfit','Sum']
        labels=[r'$D$', r'$R$', r'$J$','PGA','RSS',r'$\mathrm{RSS}_{\mathrm{fit}}$','Sum']
        z=d[d.event==ev].set_index('method').loc[order]
        a.axhspan(.9,1.1,color=light,lw=0,label='Review')
        ref(a,z.direct.iloc[0],label='Direct',color=navy,ls=dashes,lw=1.05)
        for k,value in enumerate(z.estimate):
            dot(a,k,value,0,ms=4.8,mfc='white',marker='o',color=navy)
        a.set_xticks(range(7),labels)
        tag=['FXBS at 1.50 g','GODS at recorded PGA'][j]
        axes(a,'Predictor for Head at '+tag,'Peak stress / 355 MPa',
              yt=[.6,.8,1.,1.2,1.4,1.6],xl=(-.57,6.57),yl=(.44,1.69))
        handles=[key(navy,marker='o',label='Estimate'),key(navy,marker='None',label=f'Direct {z.direct.iloc[0]:.4f}',ls=dashes),Patch(facecolor=light,label='Review')]
        p.legend(a,3,handles,handlelength=1.65,columnspacing=.95,handletextpad=.42)
    p.done()

def fS25():
    p=Plate('S25',h=350)
    w=rd('budget',op);p.data('ranked_review',w)
    for q,g in enumerate(['holdout','added']):
        a=p.panel(0,q,left=39)
        for k,idx,tag in [('D',0,r'Tower drift $D$'),('J',2,r'Jacket distortion $J$')]:
            d=w[(w.group==g)&(w.method==k)&(w.review_pct<=15.1)]
            L(a,d.review_pct,d.misses,idx,tag,True,markevery=12,ls=dashes if idx==2 else solid,
                  drawstyle='steps-post',ms=3.25)
        axes(a,'Cases sent for review (%)','Misses among '+['53','23'][q]+' exceedances',[0,3,6,9,12,15],
             [0,3,6,9,12,15],(-.25,15.25),(-.67,15.5));p.legend(a)
    a=p.panel(1,0,left=40)
    z=rd('thresholds',op)
    p.data('interval_support',z)
    for g,idx,tag in [('holdout',2,'Holdout'),('added',1,'Dates')]:
        q=z[(z.group==g)&(z.feature=='J')]
        ratio=(q.level-q.train_lo)/(q.train_hi-q.train_lo)
        empirical(a,ratio,idx,tag,cross if idx==2 else dashes)
    for f in [0,1]:ref(a,f,True)
    axes(a,'Position in calibration range','Cumulative share (%)',yt=[0,25,50,75,100],yl=(-2,105))
    p.legend(a)
    a=p.panel(1,1,left=41)
    z=p.data('envelope_calls',rd('interval_summary',op))
    xx=np.array([0,1,2.4,3.4])
    for lab,idx,tag in [('D',0,r'Tower drift $D$'),('J',2,r'Jacket distortion $J$')]:
        y=z[(z.original==0)&(z.method==lab)].set_index(['group','basis'])
        yy=y.loc[[(g,b) for g in ['holdout','added'] for b in ['development','retrospective']]]
        pos=xx+(-.17 if idx==0 else .17)
        a.bar(pos,100*yy.review/yy.n,width=.334,color=cols[idx],hatch='' if idx==0 else '///',lw=.37,ec='white',label=tag)
    a.set_xticks(xx,['16, cal.','16, all','15, cal.','15, all'])
    axes(a,'Events and range source','Cases sent for review (%)',yt=[0,15,30,45,60],xl=(-.53,3.93),yl=(0,61))
    p.legend(a);p.done()

def fS26():
    p=Plate('S26',h=353);op=out/'operating'
    a=p.panel(0,0,left=37)
    dat=p.data('scaling_groups',rd('cartesian_cases',op))
    for j,(g,idx,label) in enumerate([('holdout',2,'Holdout'),('added',1,'Dates')]):
        z=dat[dat.group==g].set_index('stratum').loc[['raw','le5','gt5']]
        x=np.arange(3)+(j-.5)*.415
        a.bar(x,z.pos,width=.397,color=cols[idx],ec='white',hatch='///'if j else '',lw=.4,label=label)
        for q,v,n in zip(x,z.pos,z.n):a.text(q,v+1.35,f'{int(v)}/{int(n)}',ha='center',va='bottom',fontsize=8.05)
    a.set_xticks(range(3),['Original',r'$\leq 5$',r'$> 5$'])
    axes(a,'Ground motion scale factor','Exceedance cases',yt=[0,15,30,45,60],xl=(-.55,2.55),yl=(0,63))
    p.legend(a)
    a=p.panel(0,1,left=39)
    u=p.data('recorded_stress',rd('stress_recorded',op))
    for j,(k,idx,tag) in enumerate([('D',0,r'Tower drift $D$'),('J',2,r'Jacket distortion $J$')]):
        t=u[u.method==k].groupby(['group','event']).absolute_MPa.mean().reset_index()
        for n,g in enumerate(['holdout','added']):
            z=t[t.group==g].absolute_MPa.sort_values().to_numpy()
            pos=n+(j-.5)*.34
            xx=pos+np.linspace(-.112,.112,len(z))
            dot(a,xx,z,idx,tag if not n else None,ms=3.35)
            L(a,[pos-.14,pos+.14],np.repeat(z.mean(),2),idx,ls=solid,lw=1.48)
    a.set_xticks([0,1],['Holdout','Dates'])
    logaxis(a,'y',[.01,.1,1,10,100,300])
    axes(a,'Evaluation set','Mean absolute error (MPa)',xl=(-.5,1.5))
    p.legend(a)
    a=p.panel(1,0,left=37)
    d=p.data('recorded_intervals',rd('stress_intervals',op))
    m=d[(d.event=='3528839')&(d.method=='J')].set_index('model').loc[primary]
    v=u[(u.event=='3528839')&(u.method=='J')].set_index('model').loc[primary]
    pos=np.arange(5)
    a.vlines(pos,m.estimate_low,m.estimate_high,color=grey,lw=1.15,label='Estimate span')
    for q in (m.estimate_low,m.estimate_high):a.hlines(q,pos-.1,pos+.1,color=grey,lw=1)
    ref(a,355)
    dot(a,pos-.085,m.peak_MPa,0,'Direct',mfc=blue,ms=4.7)
    dot(a,pos+.085,v.pred_MPa,2,r'From $J$',ms=5)
    a.set_xticks(pos,['Fix','Head','K80','P80d5','P80d8'])
    axes(a,'Support model','Peak normal stress (MPa)',yt=[200,300,400,500,600],xl=(-.51,4.51),yl=(195,635))
    p.legend(a,3)
    a=p.panel(1,1,left=36)
    z=p.data('threshold_coverage',rd('thresholds',op))
    for g,idx,tag in [('holdout',2,'Holdout'),('added',1,'Dates')]:
        q=z[(z.group==g)&(z.feature=='J')]
        v=q.groupby('model').covered.mean().loc[primary]*100
        pos=np.arange(5)+(.16 if g=='added'else -.16)
        a.bar(pos,v,fc=cols[idx],width=.32,label=tag,hatch='///'if g=='added' else '',ec='white',lw=.45)
    a.set_xticks(np.arange(5),['Fix','Head','K80','P80d5','P80d8'])
    axes(a,'Support model','Targets inside range (%)',yt=[0,25,50,75,100],xl=(-.52,4.52),yl=(0,105))
    p.legend(a)
    p.done()


def fS27():
    p=Plate('S27',h=353)
    h=rd('history')
    u=p.data('peak',rd('gods'));p.data('convergence',rd('convergence',ext))
    ix=h.H1.idxmax();c=round(h.t_s.iloc[ix])
    v=h[(h.t_s>=c-3)&(h.t_s<=c+4)]
    p.data('window',v)
    a=p.panel(0,0,left=39)
    for i,k in enumerate(['H1','H2']):
        L(a,v.t_s,v[k+'_ms2']/9.80665,i,['H1 along Y','H2 along X'][i])
    axes(a,'Time (s)','Ground acceleration (g)',xt=np.arange(c-3,c+5),xl=(c-3,c+4))
    p.legend(a)
    a=p.panel(0,1,left=39)
    for i,k in enumerate(['H1','both']):
        L(a,v.t_s,v[k],2*i,['H1','H1 + H2'][i])
    ref(a,355,color=grey,label='355 MPa')
    axes(a,'Time (s)','Stress envelope (MPa)',xt=np.arange(c-3,c+5),xl=(c-3,c+4))
    p.legend(a,3,handlelength=1.5,columnspacing=.75)
    for j,keys in enumerate([[('H1','H1'),('H2','H2'),('both','H1 + H2')],[('damping1','1% damp.'),('damping5','5% damp.'),('H1_preload','Preload'),('rotor_wet','Rotor + wet')]]):
        a=p.panel(1,j,left=40);pos=np.arange(len(primary))
        for k,(lab,tag) in enumerate(keys):
            r=u[u.case==lab].set_index('model').loc[primary]
            dot(a,pos+(k-(len(keys)-1)*.5)*.18,r.peak_MPa,(k if j==0 else [4,1,5,3][k]),tag,ms=4.6)
        ref(a,355);a.set_xticks(pos,primary)
        axes(a,'Support model','Peak normal stress (MPa)',xl=(-.55,4.55))
        p.legend(a,len(keys),handlelength=1.2,columnspacing=.6)
    p.done()

if __name__=='__main__':
    for fn in (f17,f18,fS19,fS20,fS21,fS22,fS23,fS24,fS25,fS26,fS27):
        fn()
