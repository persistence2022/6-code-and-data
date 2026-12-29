from artwork import *
cohorts=[('development',0,'Dev.'),('evaluation',2,'Holdout'),('dates',1,'Dates'),('new',3,'Sites')]
tp=out/'temporal/all/eighth'
mp=out/'monopile/all'
def groupmarks(ax,d,x,y):
    for tag,i,label in cohorts:
        q=d[d.group==tag]
        if len(q):dot(ax,q[x],q[y],i,label,ms=3.7)
def compact(p,ax,n=4,**kw):
    p.legend(ax,n,handlelength=1.16,columnspacing=.62,handletextpad=.36,**kw)

def fS9():
    p=Plate('S9',h=511,rows=3)
    qt=out/'angle_refine'
    q=rd('paired_differences',qt)
    a0=q[q.previous.isin(['primary','fine'])&q.later.isin(['collocate','eighth_common'])]
    b0=q[q.previous.isin(['collocate','eighth_common'])&q.later.isin(['fine','eighth'])]
    p.data('depth_changes',pd.concat([a0,b0]))
    for k,(t,x) in enumerate([(a0,'Fixed depths'),(b0,'Added depths')]):
        assert len(t)==118
        a=p.panel(0,k,left=39)
        for i,(test,label) in enumerate([(['primary','collocate'],'0.5 to 0.25 m'),(['fine','eighth_common'],'0.25 to 0.125 m')]):
            w=t[t.previous.isin(test)]
            v=np.sort(abs(w.M_min_pct_change.to_numpy()))
            y=np.arange(60)*100/59
            L(a,np.r_[v[0],v],y,i,label,drawstyle='steps-post')
        if k==0:logaxis(a,'x')
        axes(a,x+', absolute change (pp)','Cumulative share (%)',yt=[0,25,50,75,100],yl=(-3,104))
        compact(p,a,2)
    q=rd('critical',qt)
    d=q.pivot(index=['event','station'],columns='setting',values='M_min_pct').reset_index()
    s=rd('critical',out/'temporal/all')[['event','M_min_pct_8','M_min_pct_16']]
    t=rd('levels',out/'frame_time/all').pivot(index='event',columns='subdivisions',values='M_min_pct').reset_index()
    z=d.merge(s,on='event').merge(t,on='event').sort_values('M_min_pct_8')
    assert len(z)==9 and np.array_equal(z.M_min_pct_8,z[8])
    p.data('critical_records',z)
    for j,case in enumerate([[('eighth','Full step'),('quarter_time','Quarter'),(8,'Bounded')],
                             [(8,'8 elements'),(12,'12 elements'),(16,'16 elements')]]):
        a=p.panel(1,j,left=43,ygrid=False)
        y=np.arange(9)
        for v in y:a.axhline(v,lw=.42,c=grid)
        ref(a,5,True,color=rust)
        for i,(col,lbl) in enumerate(case):
            dot(a,z[col],y+(i-1)*.316,[0,4,2][i],lbl,ms=3.06)
        a.set_yticks(y,z.station)
        axes(a,('Time' if not j else 'Frame')+' refinement, minimum (%)','',xt=[4.7,4.8,4.9,5,5.1,5.2],xl=(4.631,5.227),yl=(-.63,8.61))
        compact(p,a,3)
    t=rd('extrema',out/'bands/probe')
    q=t[t.station.isin(['GRZ','FXBS'])].copy()
    assert len(q)==20
    p.data('cutoff',q.sort_values(['event','nf','ns','cut']))
    for k,lab in enumerate(('GRZ','FXBS')):
        a=p.panel(2,k,left=43)
        z=q[q.station==lab]
        for nf,ns,i,lbl in [(8,8,0,'8, 0.125 m'),(16,8,2,'16, 0.125 m'),(16,16,4,'16, 0.0625 m')]:
            s=z[(z.nf==nf)&(z.ns==ns)].sort_values('cut')

            x=np.searchsorted([80,110,150,200],s.cut)+{0:-.15,2:0.,4:.15}[i]
            dot(a,x,s.M_min_pct,i,lbl,ms=4.12)
        a.set_xticks(np.arange(4),['80','110','150','200'])
        for v in [.5,1.5,2.5]:a.axvline(v,lw=.42,c=grid)
        ref(a,5,color=rust)
        axes(a,'Modal cutoff at '+lab+' (Hz)','Minimum contrast (%)',None,
            [4.85,4.9,4.95,5,5.05,5.1]if not k else [4.9,4.93,4.96,4.99,5.02,5.05],(-.44,3.44),
            (4.806,5.109) if not k else (4.882,5.052))
        compact(p,a,3)
    p.done()
