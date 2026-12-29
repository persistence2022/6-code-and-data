from artwork import *
from foundation import compact
path=out/'paired_sensors/influence'
def fS31():
    p=Plate('S31',h=500,rows=3)
    y=rd('restoration_cases',path)
    x=y[(y.mesh_m==.5)&(y.arm=='Base')].copy()
    q=rd('restoration_summary',path)
    q=q[(q.mesh_m==.5)&(q.unit=='case')].copy()
    assert len(x)==600 and len(q)==12 and (q.n==200).all()
    cols_use=['event','station','b_m','layout','signal_ratio','target_ratio','any_error','all_explained']
    p.data('residuals',x[cols_use])
    p.data('outcomes',q)
    for j,name in enumerate(['2.5','6']):
        a=p.panel(0,j,left=45,bot=32,right=12)
        g=x[x.layout==name]
        logaxis(a,'x',[.001,.01,.1,1,10]);logaxis(a,'y',[.001,.01,.1,1])
        for w in [False,True]:ref(a,1,w,lw=.8)
        for flag,c,label,mark in [(1,teal,'Covered','^'),(0,rust,'Missed','s')]:
            u=g[g.all_explained==flag]
            dot(a,u.signal_ratio,u.target_ratio,0,label,marker=mark,ms=3.3,mew=.70,
                color=c,mfc=shade(c,.18),zorder=3 if flag else 4)
        u=g[g.any_error==1];assert len(u)==1
        dot(a,u.signal_ratio,u.target_ratio,0,'Error > 1%',color=wrong,ms=7.4,marker='D',mfc='none',mew=1.,zorder=6)
        axes(a,'Signal discrepancy / allowance at '+name+' m','Target discrepancy / allowance',
             xl=(.00064,20),yl=(.00072,6.8))
        highlight=u.iloc[0]
        a.annotate(highlight.station,(highlight.signal_ratio,highlight.target_ratio),
                   xytext=((8.8 if not j else .29),4.05),fontsize=8.5,ha='center',va='center',color=navy,
                   arrowprops=dict(arrowstyle='-',color=grey,lw=.64,shrinkB=4.6 if not j else 7.2))
        compact(p,a,3)
    types=['Base','Signal','Target','Both']
    yt=np.arange(4)
    for j,metric in enumerate(['all_explained','every_good']):
        a=p.panel(1,j,left=37)
        for idx,(name,lbl,col) in enumerate([('2.5','2.5 m',0),('6','6 m',2),('2.5+6','Pair',3)]):
            d=q[q.layout==name].set_index('arm').loc[types]
            h=d.n-d[metric]
            a.bar(yt+(idx-1)*.245,h,width=.216,label=lbl,facecolor=cols[col],
                  edgecolor='white',lw=.38,hatch=['','///','...'][idx])
        axes(a,'Expanded model allowance',['Cases without full coverage','Cases without full accuracy'][j],
             yt=[0,15,30,45,60],xl=(-.54,3.54),yl=(0,62))
        a.set_xticks(yt,types)
        compact(p,a,3)
    z=y[(y.mesh_m==.5)&(((y.station=='TUWZ')&(y.b_m==8)&(y.layout!='2.5'))|
           ((y.station=='APPS')&(y.b_m==6)&(y.layout=='2.5')))].copy()
    assert len(z)==12
    p.data('counterexamples',z)
    arms={'Base':'Base','Signal':'Signal','Target':'Target','Both':'Both'}
    for j,met in enumerate(['max_radius_pct','max_error_pct']):
        a=p.panel(2,j,left=39,bot=37,right=10)
        ref(a,1,lw=.78)
        for k,(arm,label) in enumerate(arms.items()):
            d=z[z.arm==arm].set_index('layout').loc[['2.5','6','2.5+6']]
            pos=np.arange(3)+(k-1.5)*.175
            x=d[met].to_numpy()
            dot(a,pos,x,k,label,mfc=shade(cols[k],.2),ms=4.)
            take=np.isfinite(x)
            a.vlines(pos[take],1,x[take],lw=.69,colors=shade(cols[k],.68))
        if j:
            a.text(.0,.76,'Signal and Both\nwithheld',ha='center',va='center',color=grey,fontsize=8.7)
        a.set_xticks(range(3),['APPS\n2.5 m','TUWZ\n6 m','TUWZ\nPair'])
        axes(a,'',['Maximum local radius (%)','Maximum issued error (%)'][j],
            yt=[.6,.8,1.,1.2,1.4],xl=(-.61,2.61),yl=(.53,1.48))
        compact(p,a,4)
    p.done()
