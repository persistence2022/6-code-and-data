from artwork import *
from foundation import compact
import csv,gzip
from fractions import Fraction as Q
obs=out/'paired_sensors'
place=obs/'envelope'
modes=[('6','6 m',teal,'^'),('2.5+6','Pair',purple,'D')]
def bands(c):
    case=c[(c.event=='2020p092995')&(c.b_m==8)&(c.layout=='2.5+6')].iloc[0]
    pars=rd('selection',obs/'all')
    p=pars[(pars.layout=='6')&(pars.chosen==1)].iloc[0]
    e=Q(.5*(float(p.min_high_pct)/100));floor=e*Q(float(p.per_unit_MNm))
    t=rd('decisions',out/'joint/all')
    t=t[(t.mesh_m==.5)&(t.event==case.event)&(t.b_m==case.b_m)].sort_values('depth_m').iloc[:2]
    assert t.depth_m.tolist()==[2.5,6.]
    u=[Q(float(k))for k in t.signal_margin]
    v=Q(float(t.target_margin.iat[0]))
    dest={}
    with gzip.open(place/'tiles.csv.gz','rt',encoding='ascii')as f:
        for w in csv.DictReader(f):
            if float(w['mesh_m'])!=.5 or w['event']!=case.event or int(w['b_m'])!=8:continue
            left=5+int(w['start'])/2**24;right=5+int(w['end'])/2**24
            for tag,lbl in [('low','P'),('high','Q')]:
                if left!=case[tag+'_from'] or right!=case[tag+'_to']:continue
                assert left<right and lbl not in dest
                x=[Q(int(w[k]),2**64) for k in 's_lo s_hi d_lo d_hi t_lo t_hi'.split()]
                a=[1000*((1-e)*(1-u[j])*x[2*j+1]-floor)for j in [0,1]]
                b=[1000*((1+e)*(1+u[j])*x[2*j]+floor)for j in [0,1]]
                lower=990*(1+v)*x[4];upper=1010*(1-v)*x[5]
                dest[lbl]=dict(event=case.event,b_m=case.b_m,band=lbl,left_m=left,right_m=right,
                   xlo=float(a[0]),xhi=float(b[0]),ylo=float(a[1]),yhi=float(b[1]),
                   allowed_min_kNm=float(lower),allowed_max_kNm=float(upper))
    df=pd.DataFrame([dest['P'],dest['Q']])
    assert df.xlo.max()<df.xhi.min() and df.ylo.max()<df.yhi.min()
    assert df.allowed_max_kNm.iat[0]<df.allowed_min_kNm.iat[1]
    return df
def fS33():
    p=Plate('S33',h=488,rows=3)
    d=rd('cases',place);c=d[d.mesh_m==.5].copy()
    assert len(c)==400 and c.event.nunique()==50
    tr=rd('progression',place)
    et=[]
    for j,(e,b)in enumerate([('1874833',7),('2020p092995',8)]):
        a=p.panel(0,j,left=42,right=10)
        changes=tr[(tr.mesh_m==.5)&(tr.event==e)&(tr.b_m==b)]
        ref(a,1,lw=.83)
        trial=changes.leaves.unique();trial.sort()
        for k,(name,label,col,m)in enumerate(modes):
            def response(n):
                w=changes[(changes.layout==name)&(changes.leaves==n)]
                if len(w)==0:
                    w=c[(c.layout==name)&(c.event==e)&(c.b_m==b)&(c.leaves==n)]
                assert len(w)==1
                s=w.iloc[0]
                et.append(dict(event=e,station=s.station,b_m=b,leaves=n,layout=name,low_pct=s.radius_lower_pct if 'radius_lower_pct'in s else s.radius_lo_pct,high_pct=s.radius_upper_pct if 'radius_upper_pct'in s else s.radius_hi_pct))
                return et[-1]['low_pct'],et[-1]['high_pct']
            lows,highs=np.asarray([response(n)for n in trial]).T
            at=np.arange(len(trial))+(k-.5)*.26
            a.vlines(at,lows,highs,color=col,lw=1.12)
            dot(a,at,lows,0,color=col,marker=m,mfc='white',ms=3.9,label=label+' lower')
            dot(a,at,highs,0,color=col,marker=m,mfc=col,ms=3.9,label=label+' upper')
            value=(math.floor(lows[-1]*1.e4) if j else math.ceil(highs[-1]*1.e4))/1.e4
            a.text(at[-1]+(-.04 if not k else .04),.972 if j else 1.03,f'{value:.4f}',ha='left' if k else 'right',
                   va='top'if j else'bottom',color=col,fontsize=8.4)
        axes(a,'Interface intervals','Worst radius (%)',yt=[.8,.9,1,1.1,1.2],xl=(-.48,len(trial)-.39),yl=(.785,1.213))
        a.set_xticks(np.arange(len(trial)),[str(t)for t in trial])
        compact(p,a,4)
    p.data('refinement',et)
    cases=bands(c)
    p.data('contacts',cases)
    styles2=[(blue,'o',solid),(rust,'s',dashes)]
    a=p.panel(1,0,left=56,right=11,top=23,ygrid=False)
    xl=(23.0339,23.0436);yl=(36.85335,36.85455)
    keys=[]
    for i,r in enumerate(cases.itertuples()):
        col,m,st=styles2[i]
        x0=max(r.xlo,xl[0]);x1=min(r.xhi,xl[1]);y0=max(r.ylo,yl[0]);y1=min(r.yhi,yl[1])
        a.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor=shade(col,.12),ec='none',zorder=1))
        xx=[x1,x0,x0] if not i else [x0,x1,x1]
        yy=[y1,y1,y0] if not i else [y0,y0,y1]
        L(a,xx,yy,i,ls=st,lw=1.28)
        keys.append(keyline(a,r.band,col,st))
    x0,x1=cases.xlo.max(),cases.xhi.min();y0,y1=cases.ylo.max(),cases.yhi.min()
    a.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor=shade(navy,.55),ec='none',zorder=2))
    keys.append(Patch(facecolor=shade(navy,.55),ec='none',label='Shared readings'))
    axes(a,'Reading at 2.5 m (kN m)','Reading at 6 m (kN m)',
       xt=[23.035,23.0375,23.0400,23.0425],yt=[36.8534,36.8536,36.8538,36.8540,36.8542,36.8544],xl=xl,yl=yl)
    for axis in [a.xaxis,a.yaxis]:axis.set_major_formatter(ticker.FormatStrFormatter('%.4f'))
    p.legend(a,3,handles=keys)
    a=p.panel(1,1,left=34,right=12,ygrid=False)
    for i,r in enumerate(cases.itertuples()):
        col,m,st=styles2[i]
        vals=[r.allowed_min_kNm,r.allowed_max_kNm]
        L(a,vals,[i,i],0,r.band,True,color=col,ls=st,marker=m,ms=4.1,lw=1.28)
        for k,x in enumerate(vals):a.text(x,i+.15,f'{(math.ceil(x*1.e7) if k else math.floor(x*1.e7))/1.e4:.4f}',ha='center',va='bottom',color=col,fontsize=8.5)
    l,r=cases.allowed_max_kNm.iat[0],cases.allowed_min_kNm.iat[1]
    assert l<r
    a.add_patch(Rectangle((l,.34),r-l,.45,facecolor=gold,ec='none',zorder=2.2))
    a.annotate(f'Gap ≥ {math.floor(1000*(r-l)*1.e4)/1.e4:.4f} N m',(.5*(l+r),.565),xytext=(26.568,.565),
        fontsize=8.7,color=gold,ha='center',va='center',arrowprops=dict(arrowstyle='-',color=gold,lw=.68,shrinkB=1.5))
    axes(a,'Estimate bounds (N m)','Interface interval',xt=[26.1,26.3,26.5,26.7],xl=(25.99,26.82),yl=(-.37,1.68))
    a.set_xticks([26.1,26.3,26.5,26.7],['26100','26300','26500','26700'])
    a.set_yticks([0,1],['P','Q']);p.legend(a,2)
    keys=['layout','group','event','station']
    summary=c.groupby(keys,as_index=False).agg(lo=('radius_lower_pct','max'),hi=('radius_upper_pct','max'),
         n=('b_m','size'),precision=('precision','min'),coverage=('coverage','min'),joint=('joint','min'))
    assert (summary.n==4).all() and ((summary.hi<=1.)==summary.precision).all()
    assert ((summary.lo>1.)==(summary.precision==0)).all()
    order=summary[summary.layout=='6'].sort_values(['hi','event']).event.tolist()
    summary['rank6']=summary.event.map(dict(zip(order,range(1,len(order)+1))))
    p.data('all_events',summary.sort_values(['layout','rank6']))
    for j,(layout,label,col,m)in enumerate(modes):
        y=summary[summary.layout==layout].sort_values('rank6')
        a=p.panel(2,j,left=40,right=10);ref(a,1,lw=.82)
        a.vlines(y.rank6,y.lo,y.hi,colors=col,lw=.83)
        for vals,txt,fill in [(y.lo,' lower','white'),(y.hi,' upper',col)]:
            dot(a,y.rank6,vals,0,label+txt,color=col,marker=m,mfc=fill,mew=.57,ms=2.20 if j else 2.89)
        logaxis(a,'y',[.5,.7,1.,1.5,2,3,4])
        axes(a,'Event rank at 6 m','Worst radius (%)',xt=[1,10,20,30,40,50],
             xl=(-.3,51.3),yl=(.42,max(summary.hi)*1.095))
        compact(p,a,2)
    p.done()
