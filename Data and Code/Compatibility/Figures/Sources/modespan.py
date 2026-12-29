from artwork import *
from foundation import compact,groupmarks
def fS29():
    p=Plate('S29',h=451,rows=3)
    src=out/'bands/span';src2=out/'bands/overlap'
    cuts=[80,110,150,200]
    partial="#E9B447"
    g=rd('records',src).merge(rd('summary',src2),on=['event','station','group'],validate='one_to_one')
    assert len(g)==59 and g.open_cuts.sum()==0
    g=g.sort_values('min_110').reset_index(drop=True)
    g['rank']=np.arange(1,len(g)+1)
    assert (g.approved==g.passed_cuts).all()
    p.data('cutoff_by_event',g)
    a=p.panel(0,0,left=37)
    a.vlines(g['rank'],g.minimum,g.maximum,lw=1.28,color=grey)
    dot(a,g['rank'],g.min_110,0,'110 Hz',ms=2.65,mfc='white')
    ref(a,5,color=rust)
    axes(a,'Earthquake rank at 110 Hz','Minimum contrast (%)',[1,10,20,30,40,50,59],
        xl=(-.45,60.7),yl=(min(g.minimum)-.11,max(g.maximum)+.095))
    compact(p,a,3,handles=[key(blue,'o',label='110 Hz'),keyline(a,'Four cutoffs',grey),key(rust,'None',ls=(0,(3,2)),lw=.75,label='5% criterion')])
    a=p.panel(0,1,left=34,right=14)
    q=[]
    rng=[]
    for j,(l,r) in enumerate(zip(cuts,cuts[1:])):
        y=g[f'min_{r}']-g[f'min_{l}'];rng.extend(y)
        x=np.sort(y)
        L(a,np.r_[x[0],x],np.arange(60),j,str(l)+' to '+str(r)+' Hz',drawstyle='steps-post')
        q.extend(dict(event=ev,first_hz=l,second_hz=r,change_pp=v)for ev,v in zip(g.event,y))
    ref(a,0,True)
    p.data('paired_changes',q)
    axes(a,'Change in minimum (percentage points)','Cumulative events',yt=[0,15,30,45,59],
         xl=(min(rng)-.013,max(rng)+.013),yl=(-2,61))
    a.xaxis.set_major_locator(MaxNLocator(5))
    compact(p,a,3)
    z=g[g.passed_cuts<4].sort_values('min_110',ascending=False)
    assert not z.station.duplicated().any()
    z=z.set_index('station')
    y=np.arange(len(z))
    a=p.panel(1,0,left=43,ygrid=False,top=24)
    for i,k in enumerate(cuts):
        v=z['miss_'+str(k)].to_numpy()
        idx=[1,0,2,3][i]
        a.hlines(y+(1.5-i)*.194,0,v,lw=.64,color=shade(cols[idx],.6))
        dot(a,v,y+(1.5-i)*.194,idx,str(k)+' Hz',ms=3.5)
    a.set_yticks(y,z.index)
    mx=max(max(z['miss_'+str(k)])for k in cuts)
    axes(a,'Directions failing the test (%)','',yt=None,xl=(-.04*mx,mx*1.05),yl=(-.55,len(z)-.45))
    compact(p,a,4)
    a=p.panel(1,1,left=43,ygrid=False)
    a.set_yticks(y,z.index)
    for k,c,t,l in [('fail_pct',rust,'All four',''),('change_pct',partial,'Some only','//')]:
        a.barh(y,z[k],left=z.fail_pct if k=='change_pct' else None,lw=.26,edgecolor='white',height=.61,color=c,label=t,hatch=l)
    a.set_xlim(0,max(z.fail_pct+z.change_pct)*1.16)
    a.set_ylim(-.55,len(z)-.45)
    a.set_xlabel('Directions failing at one or more cutoffs (%)')
    compact(p,a,2)
    r=rd('arcs',src2)
    p.data('physical_angles',r)
    for j,ev in enumerate(['2023p707798','1612426']):
        a=p.panel(2,j,left=43,right=13,ygrid=False)
        t=r[(r.event==ev)&(r.from_deg<60.)].sort_values('from_deg')
        start=[32,15][j]
        active=t[t.passed<4]
        assert active.from_deg.min()>start and active.to_deg.max()<start+12
        assert len(t) and t.passed.min()==0
        for k,lbl in enumerate(cuts):
            v=t[t['ok_'+str(lbl)]==0].copy()
            for name,c in [('all',rust),('some',partial)]:
                blocks=(v.passed.eq(0) if name=='all' else v.passed.gt(0))
                first=None;last=None
                for h in v[blocks].itertuples():
                    if first is not None and h.from_deg==last:last=h.to_deg
                    else:
                        if first is not None:a.hlines(3-k,first,last,lw=10.8 if name=='all' else 7.2,color=c)
                        first=h.from_deg;last=h.to_deg
                if first is not None:a.hlines(3-k,first,last,lw=10.8 if name=='all' else 7.2,color=c)
        a.set_yticks(range(4),cuts[::-1])
        axes(a,'Common angle at '+t.station.iat[0]+' (°)','Modal cutoff (Hz)',np.arange(start,start+13,2),xl=(start,start+12),yl=(-.5,3.5))
        compact(p,a,2,handles=[Patch(color=rust,label='All four fail'),Patch(color=partial,label='Some fail')])
    p.done()
