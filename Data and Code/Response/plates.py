from artwork import *
import warnings
warnings.filterwarnings("ignore", message=".*float_precision.*")
source=Path(sys.argv[1]).resolve()


def frame(area,name):
    return pd.read_csv(source/area/(name+'.csv'),dtype={'event':str,'layout':str},
                       keep_default_na=False,float_precision='round_trip')


def event_counts():
    p=Plate(15,h=176,rows=1)
    a=p.panel(0,0,left=36,top=22,right=7)
    b=p.panel(0,1,left=36,top=22,right=7)
    df=frame('roles','counts')
    df=df[(df.mesh_m==.5)&(df.gauge!=18)&df.layout.isin(['2.5','6','2.5+6'])]
    x=np.arange(3)
    y=df[(df.gauge==17)&(df.target=='other')&(df.allowances=='recalibrated')].set_index('layout').loc[['2.5','6','2.5+6']]
    p.data('pile17',y.reset_index())
    artists=[]
    for j,(field,c,pattern) in enumerate([('precision',blue,''),('coverage',rust,'///'),('joint',teal,'..')]):
        v=y[field].to_numpy()
        bars=a.bar(x+.236*(j-1),v,.225,color=c,edgecolor='white',linewidth=.38,hatch=pattern,label=field.capitalize())
        artists.append(bars)
        for r,n in zip(bars,v):
            a.text(r.get_x()+r.get_width()/2,n+1,str(n),ha='center',va='bottom',fontsize=8.5,color=c,fontweight='bold')
    a.set_xticks(x,['2.5','6','2.5 + 6'])
    axes(a,'Depth on pile 17 (m)','Events out of 50',yt=range(0,51,10),xl=(-.54,2.54),yl=(0,52))
    p.legend(a,3,handlelength=1.3,handletextpad=.3,columnspacing=.63)
    f=df[(df.target=='pile18') & (df.gauge.isin([16,17]))]
    p.data('target18',f)
    width=.23
    for j,(field,c,pattern) in enumerate([('2.5',blue,''),('6',teal,'///'),('2.5+6',purple,'..')]):
        v=[]
        for g,setting in [(16,'recalibrated'),(16,'pooled'),(17,'recalibrated')]:
            v.append(int(f.loc[(f.gauge==g)&(f.allowances==setting)&(f.layout==field),'joint'].iloc[0]))
        bars=b.bar(x+(j-1)*.236,v,.225,color=c,edgecolor='white',linewidth=.38,hatch=pattern,label=field.replace('+',' + ')+' m')
        for r,n in zip(bars,v):
            b.text(r.get_x()+r.get_width()/2,n+1,str(n),ha='center',va='bottom',fontsize=8.5,color=c,fontweight='bold')
    b.set_xticks(x,['16, own','16, pooled','17, either'])
    axes(b,'Measured pile and model allowances','Joint passes out of 50',yt=range(0,51,10),xl=(-.54,2.54),yl=(0,52))
    p.legend(b,3,handlelength=1.3,handletextpad=.3,columnspacing=.7)
    p.done()


def couple():
    p=Plate('S38',h=486,rows=3)
    a=p.panel(0,0,left=44,top=22)
    b=p.panel(0,1,left=46,top=22,right=12)
    z=frame('static','couple')
    p.data('force_and_gain',z)
    for j,(family,g) in enumerate(z[z.shear_MN==1.e-3].groupby('family')):
        g=g.sort_values('b_m')
        L(a,g.b_m,g.local_gain*1.e6,[3,2][j],str(family)+'% coupling',True,ls=[dashes,solid][j])
    axes(a,'Interface depth (m)','Peak increment (N m)',xt=[5,5.5,6,6.5,7,7.5,8],xl=(4.9,8.1))
    p.legend(a,2,handlelength=1.65,columnspacing=.9,handletextpad=.35)
    stats=z.groupby('shear_MN',as_index=False)[['rel_gain_error','rel_depth_error']].max()
    p.data('expansion',stats)
    t=stats.shear_MN*1.e6
    L(b,t,stats.rel_depth_error*100,0,'Peak depth',True)
    L(b,t,stats.rel_gain_error*100,1,'Peak increment',True)
    b.set_xscale('log')
    b.set_yscale('log')
    b.set_xticks(t,['10','30','100','300','1000'])
    v=[.003,.01,.03,.1,.3]
    b.set_yticks(v,[str(i) for i in v])
    b.minorticks_off()
    axes(b,'Opposing shear (N)','Largest relative error (%)',xl=(8,1320),yl=(.0026,.61))
    p.legend(b,2,handlelength=1.75,columnspacing=.86,handletextpad=.33)
    c=p.panel(1,0,left=44,top=22)
    d=p.panel(1,1,left=46,top=22,right=12)
    thresholds=frame('head','critical_arms')
    g=p.data('head_control',thresholds[thresholds.steps_m_inv==1024])
    for family,idx,style in [(75,3,dashes),(80,2,solid)]:
        q=g[g.family==family].sort_values('b_m')
        L(c,q.b_m,q.arm_low_m,idx,str(family)+'% coupling',True,ls=style)
    ref(c,2.,color=grey,ls=dots,lw=.95)
    axes(c,'Interface depth (m)','Critical load ratio (m)',
         xt=[5,5.5,6,6.5,7,7.5,8],yt=[1.8,1.85,1.9,1.95,2.,2.05],xl=(4.9,8.1),yl=(1.79,2.064))
    p.legend(c,2,handlelength=1.65,columnspacing=.9,handletextpad=.35)
    samples=frame('head','sections')
    q=p.data('interior_moments',samples[(samples.family==80)&samples.b_m.isin([5.,8.])&
            (samples.z_m.between(6.,9.))])
    for depth,idx,style in [(5,0,solid),(8,1,dashes)]:
        g=q[q.b_m==depth].sort_values('z_m')
        L(d,g.z_m,g.signed_MNm,idx,r'$b = '+str(depth)+'$ m',True,ls=style,markevery=(idx,3),ms=3.3)
    ref(d,2.,color=grey,ls=dots,lw=.95,label='Head magnitude')
    axes(d,'Depth below mudline (m)','Bending moment (MN m)',xt=[6,6.5,7,7.5,8,8.5,9],
         yt=[1.8,1.9,2.,2.1],xl=(5.945,9.055),yl=(1.745,2.105))
    p.legend(d,3,handlelength=1.65,columnspacing=.8,handletextpad=.3)
    e=p.panel(2,0,left=44,top=22)
    f=p.panel(2,1,left=46,top=22,right=12)
    s=frame('head','head_envelopes')
    largest=s.groupby(['event','pile']).ratio_m.max().unstack()
    by_event=pd.DataFrame(dict(event=largest.index.values,governing_m=largest[16].values,
                         other_m=largest[[17,18]].max(axis=1).values))
    p.data('load_envelopes',by_event)
    for i,(k,lab,sty) in enumerate([('governing_m','Pile 16',solid),('other_m','Piles 17 and 18',dashes)]):
        ranks=np.sort(by_event[k].values)
        L(e,np.arange(1,60),ranks,i,lab,True,ls=sty,markevery=[*range(0,55,5),54,58],ms=3.3)
    ref(e,thresholds[(thresholds.family==80)&(thresholds.steps_m_inv==1024)].arm_low_m.min(),color=grey,ls=dots,lw=.95)
    axes(e,'Event rank','Envelope ratio (m)',xt=[1,10,20,30,40,50,59],yt=[0,.5,1.,1.5,2.],
         xl=(-.5,60.5),yl=(-.04,2.11))
    p.legend(e,2,handlelength=1.85,columnspacing=1.2,handletextpad=.45)
    h=frame('head','head_example')
    q=p.data('time_comparison',h[h.z_m<=22.])
    L(f,q.z_m,q.at_head_max,3,'At head peak',True,ls=dashes,markevery=(0,17),ms=3.25)
    L(f,q.z_m,q.envelope,2,'All times',True,ls=solid,markevery=(6,17),ms=3.45)
    axes(f,'Depth below mudline (m)','Moment / head peak',xt=[0,5,10,15,20],
         yt=[0,5,10,15,20],xl=(-.45,22.4),yl=(-1.05,21))
    p.legend(f,2,handlelength=1.85,columnspacing=1.2,handletextpad=.45)
    p.done()


def inertia():
    p=Plate('S39',h=195,rows=1)
    a=p.panel(0,0,left=39,top=22,right=12)
    b=p.panel(0,1,left=42,top=22,right=11)
    q=frame('observations','matched_Y')
    p.data('matched_events',q)
    dot(a,q['75']*10000,q['80'],0,'Paired record',ms=3.85)
    ref(a,q['80'].median(),color=rust)
    ref(a,q['75'].median()*10000,True,color=rust)
    axes(a,'Peak change at 75% coupling (ppm)','Peak change at 80% coupling (%)',
         xt=[0,40,80,120,160],yt=[5.5,5.7,5.9,6.1],xl=(-18,161),yl=(5.43,6.2))
    p.legend(a,2,handles=[key(blue,'o',label='Paired record'),key(rust,'',dashes,'Medians')],handletextpad=.4)
    s=pd.concat([frame('mass','response_'+f) for f in ('point','rotor','wet')])
    p.data('contrasts',s)
    for i,(mass,z) in enumerate(s.groupby('mass',sort=False)):
        for j,(ratio,t) in enumerate(z.groupby('zeta')):
            x=i+(j-.5)*.34
            y=t.P_pct.to_numpy()
            q=np.argsort(np.argsort(y))
            shift=.10*(((q*37)%59)/29-1)
            b.vlines(x,y.min(),y.max(),color=light,linewidth=.72,zorder=1)
            dot(b,x+shift,y,j,ms=2.12,mew=.62)
            b.hlines(np.median(y),x-.114,x+.114,color=navy,linewidth=1.36,zorder=6)
    ref(b,5)
    b.set_xticks(range(3),['Point','Rotor','Both'])
    axes(b,'Inertia model','Peak change (%)',yt=[4.5,5,5.5,6],xl=(-.48,2.48),yl=(4.29,6.29))
    p.legend(b,3,handles=[key(blue,'o',label='2% damping'),key(rust,'s',label='5% damping'),key(navy,'','-','Median')],
             handlelength=1.2,columnspacing=.7,handletextpad=.23)
    p.done()


def transfer():
    p=Plate('S40',h=409,rows=2)
    a=p.panel(0,0,left=54,top=23,ygrid=False)
    b=p.panel(0,1,left=54,top=23,ygrid=False)
    groups=frame('roles','counts')
    groups=groups[(groups.gauge!=18)&(groups.mesh_m==.5)&(groups.target=='other')]
    p.data('event_counts',groups)
    labels=['2.5','6','19.5','20','2.5+6','2.5+19.5','2.5+20','6+19.5','6+20','19.5+20']
    for ax,i,choices in [(a,0,[(16,'frozen',0,'Pile 16'),(17,'recalibrated',1,'Pile 17')]),
                         (b,1,[(17,'frozen',5,'Transfer'),(17,'recalibrated',1,'Refit'),(17,'redesigned',2,'Rescale')])]:
        x=np.arange(10)[::-1]
        for y in x:
            ax.axhline(y,lw=.45,color=grid,zorder=1)
        vs=[]
        for j,(g,setting,kind,tag) in enumerate(choices):
            y=groups[(groups.gauge==g)&(groups.allowances==setting)].set_index('layout').loc[labels,'joint'].to_numpy()
            vs.append(y)
            dot(ax,y,x+(j-(len(choices)-1)/2)*.29,kind,tag,ms=3.35,mew=.8,mfc='white' if j==0 else cols[kind])
        for pos,vals in zip(x,np.array(vs).T):
            ax.plot(vals,pos+(np.arange(len(choices))-(len(choices)-1)/2)*.29,color=grey,lw=.61,zorder=2)
        ax.set_yticks(x,labels)
        ax.set_xticks(range(0,41,10))
        ax.set_xlim(-1.35,41)
        ax.set_ylim(-.62,9.62)
        ax.set_xlabel('Joint passes out of 50')
        ax.set_ylabel('Depths (m)')
        ax.axhline(5.5,color=light,ls=dashes,lw=.72)
        p.legend(ax,len(choices),handlelength=1.14,handletextpad=.25)
    data=frame('roles','model_only')
    p.data('radii',data)
    for k in [0,1]:
        c=p.panel(1,k,left=42,top=23)
        v=data[(data.gauge==17)&(data.target==['other','pile18'][k])]
        for j,(z,y) in enumerate(v.groupby('depth_m')):
            r=np.sort(y.max_radius_zero_pct.to_numpy())
            L(c,r,np.arange(1,201),[0,2][j],'%g m'%z,False,drawstyle='steps-post')
        ref(c,1,True,color=rust)
        c.set_xlabel('Worst radius with zero instrument error (%)')
        c.set_ylabel('Cumulative cases')
        c.set_xticks([.6,.8,1,1.2,1.4])
        c.set_xlim(.54,1.43)
        c.set_yticks([0,50,100,150,200])
        c.set_ylim(-4,210)
        p.legend(c,3,handles=[key(blue,'',solid,'2.5 m'),key(teal,'',cross,'6 m'),key(rust,'',dashes,'1% criterion')],handlelength=1.9,columnspacing=.73,handletextpad=.3)
    p.done()


def allowance():
    p=Plate('S41',h=188,rows=1)
    a=p.panel(0,0,left=36,top=22,right=9)
    b=p.panel(0,1,left=40,top=22,right=10,ygrid=False)
    z=frame('margin','critical_events')
    z=z[z.mesh_m==.5]
    a1=frame('margin','margin_curve')
    s=a1[(a1.layout=='2.5+6')&(a1.mesh_m==.5)&(a1.factor<=16)].sort_values('factor')
    p.data('multipliers',s)
    x=np.unique(np.r_[0.,z.coverage_upper.to_numpy(),16.])
    res=pd.DataFrame({'multiplier':x,'coverage':[sum(z.coverage_upper<=k)for k in x],
                       'joint':[sum((z.coverage_upper<=k)&(k<z.precision_exclusive))for k in x]})
    p.data('contacts',res)
    ref(a,36,color=grey,ls=dots)
    for col,j,tag in [('coverage',1,'Coverage'),('joint',2,'Joint')]:
        L(a,x,res[col],j,tag,drawstyle='steps-post',ls=solid if j==2 else dashes)
        dot(a,s.factor,s[col+'_events'],j,ms=3.8)
    axes(a,'Shallow allowance multiplier','Events out of 50',xt=range(0,17,2),yt=[0,10,20,30,40,50],xl=(-.6,16.5),yl=(-.5,51))
    p.legend(a,3,handles=[key(rust,'s',dashes,'Coverage'),key(teal,'^',solid,'Joint'),key(grey,'',dots,'6 m joint')],
             handlelength=1.8,handletextpad=.3,columnspacing=.7)
    d=z[z.deep_precision==0].sort_values('coverage_upper')
    p.data('conflicts',d)
    y=np.arange(len(d))[::-1]
    for k in y:b.axhline(k,color=grid,lw=.45)
    b.hlines(y,d.precision_exclusive,d.coverage_upper,color=light,lw=2)
    dot(b,d.precision_exclusive,y,3,'First conflict',ms=5.6)
    dot(b,d.coverage_upper,y,1,'Full coverage',ms=5.4,mfc=rust)
    b.set_yticks(y,d.station)
    b.set_xticks(range(0,15,2))
    b.set_ylim(-.6,4.6)
    b.set_xlim(-.62,14.6)
    b.set_xlabel('Shallow allowance multiplier')
    p.legend(b,2,handlelength=1.,columnspacing=.98,handletextpad=.28)
    p.done()



def interface_contrasts():
    p=Plate('S42',h=190,rows=1)
    a=p.panel(0,0,left=47,top=23,right=9,ygrid=False)
    b=p.panel(0,1,left=37,top=23,right=9)
    df=frame('contrast','positions')
    df=df[(df.mesh_m==.5)&(df.step_m==.5)].copy()
    df['change']=df.reference_m-df.b_m
    df=df.sort_values(['change','b_m'],ascending=[False,True])
    p.data('peaks',df)
    y=np.arange(len(df))[::-1]
    for j in y:a.axhline(j,color=grid,lw=.5,zorder=1)
    ref(a,0,True,color=grey,ls=solid,lw=.58)
    ref(a,5,True,color=grey,ls=dashes,lw=.76)
    for field,idx,shift,tag in [('overall',0,.145,'All piles'),('other',1,-.145,'Piles 17 and 18')]:
        lo,med,hi=[df[field+'_'+s+'_pct'].to_numpy() for s in ['min','median','max']]
        a.hlines(y+shift,lo,hi,color=cols[idx],lw=1.17)
        a.plot(np.r_[lo,hi],np.tile(y+shift,2),marker='|',ms=4.7,mew=.85,color=cols[idx],ls='none')
        dot(a,med,y+shift,idx,tag,ms=4.45,mfc=cols[idx] if idx==1 else 'white')
    a.set_yticks(y,[str(i)+' to '+str(j) for i,j in zip(df.reference_m,df.b_m)])
    axes(a,'Change in peak moment (%)','Interface depths (m)',xt=np.arange(-1,7),xl=(-1.48,6.5),yl=(-.58,5.58))
    p.legend(a,3,handles=[key(blue,'o',solid,'All piles'),key(rust,'s',solid,'Piles 17 and 18',mfc=rust),
                          key(grey,'',dashes,'5%')],handlelength=1.64,columnspacing=.8,handletextpad=.3)
    q=p.data('thresholds',frame('contrast','thresholds'))
    x=np.arange(len(q))
    for j,(field,c,pattern,title) in enumerate([('baseline',blue,'','Reference setting'),('all_six',teal,'///','All six settings')]):
        z=q[field].to_numpy()
        b.bar(x+.195*(2*j-1),z,.38,color=c,edgecolor='white',linewidth=.32,hatch=pattern,label=title)
        for i,v in enumerate(z):
            b.text(x[i]+.195*(2*j-1),v+.95,str(v),ha='center',va='bottom',fontsize=8.2,color=c,fontweight='bold')
    b.set_xticks(x,[fmt(z) for z in q.threshold_pct])
    axes(b,'Moment change threshold (%)','Events out of 59',yt=[0,10,20,30,40,50,59],xl=(-.63,6.63),yl=(0,66))
    p.legend(b,2,handlelength=1.5,columnspacing=1.,handletextpad=.35)
    p.done()


def gain_effects():
    p=Plate('S43',h=309,rows=2)
    fixed=frame('gain','specified_counts')
    fixed=fixed[fixed.mesh_m==.5]
    bands=frame('gain','uniform_counts')
    common=p.data('common',fixed[fixed.kind=='common'])
    bounded=p.data('independent',bands[bands.mesh_m==.5])
    floors=p.data('floors',fixed[(fixed.kind=='floor')|((fixed.kind=='common')&(fixed.bias16_pct==0))])
    for i,(d,col,metric,xt,xl,lab) in enumerate([
        (common,'bias16_pct','joint',[-1,-.5,0,.5,1],(-1.07,1.07),'Common gain error (%)'),
        (bounded,'band_pct','joint',[0,.05,.1,.2,.3,.4,.5],(-.018,.52),'Gain error bound (%)'),
        (floors,'floor_ue','precision',[.002,.005,.01,.02,.05,.1,.2,.5,1],(.00165,1.23),'Strain floor (microstrain)'),
        (floors,'floor_ue','joint',[.002,.005,.01,.02,.05,.1,.2,.5,1],(.00165,1.23),'Strain floor (microstrain)')]):
        a=p.panel(i//2,i%2,left=36,top=21,right=10)
        if i==0:ref(a,0,True,ls=dots,color=grey)
        if i>1:logaxis(a,'x',xt)
        for layout,j,tag in [('6',2,'6 m'),('2.5+6',3,'2.5 and 6 m')]:
            f=d[d.layout==layout].sort_values(col)
            L(a,f[col],f[metric],j,tag,True,ms=5.55 if j==2 else 3.35,ls=solid if j==2 else dashes,
              mfc='white' if j==2 else purple,mew=.9)
        if i<2:a.set_xticks(xt,[fmt(z) for z in xt])
        axes(a,lab,'Precision passes out of 50' if metric=='precision' else 'Joint passes out of 50',
             yt=range(0,51,10),xl=xl,yl=(-2.8,51))
        p.legend(a,2,handlelength=2.1,columnspacing=1.42)
    p.done()


if __name__=='__main__':
    event_counts()
    couple()
    inertia()
    transfer()
    allowance()
    interface_contrasts()
    gain_effects()
