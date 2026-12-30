from artwork import *
from collections import Counter
root=out/'paired_sensors'
states=['Both','P only','C only','Neither']
layouts=['6','2.5+6']
def state(precision,coverage):
    return states[3-2*int(precision)-int(coverage)]
def matched(d,unit):
    keys=['mesh_m','group','station','event']+(['b_m']if unit=='Cases'else [])
    x=[]
    for key,w in d.groupby(keys,sort=True):
        assert len(w)==2 and set(w.layout)==set(layouts)
        row=dict(zip(keys,key))
        for label,layout in zip(['single','pair'],layouts):
            r=w[w.layout==layout].iloc[0]
            assert r.precision in (0,1) and r.coverage in (0,1) and r.joint==r.precision*r.coverage
            row[label]=state(r.precision,r.coverage)
        x.append(dict(**row,gain=int(row['pair']=='Both' and row['single']!='Both'),
            loss=int(row['pair']!='Both' and row['single']=='Both')))
    y=pd.DataFrame(x)
    for fld in ['single','pair']:
        assert (y.groupby(keys[1:])[fld].nunique()==1).all()
    assert set(y.mesh_m)=={.25,.5}
    return y
def transitions(p,w,j,unit):
    a=p.panel(0,j,left=51,right=9,ygrid=False)
    weights=w.loc[w.mesh_m==.5]
    assert len(weights)==(200 if j==0 else 50)
    counts=Counter(zip(weights.single,weights.pair))
    for iy,s in enumerate(states):
        for ix,t in enumerate(states):
            k=counts[s,t]
            color=teal if ix==0 and iy else rust if iy==0 and ix else grey
            paint=shade(color,.19) if k and color!=grey else (shade(navy,.11)if k else '#FFFFFF')
            a.add_patch(Rectangle((ix-.5,iy-.5),1,1,facecolor=paint,ec=light,lw=.56))
            a.text(ix,iy,str(k),ha='center',va='center',color=(color if color!=grey else navy)if k else '#506779',
                      fontsize=10.4 if k else 8.2,fontweight='bold'if k else'normal')
    a.set_xticks(range(4),states);a.set_yticks(range(4),states)
    axes(a,'Pair status','6 m status',xl=(-.5,3.5),yl=(3.5,-.5))
    a.tick_params(length=0)
    p.legend(a,2,handles=[Patch(facecolor=shade(color,.19),ec=color,lw=.56,
        label=f'{unit} {term} ({int(weights[key].sum())})')
       for color,term,key in [(teal,'gained','gain'),(rust,'lost','loss')]],handlelength=1.28,columnspacing=1.0)
    return [dict(unit=unit,at_6_m=s,pair=t,count=counts[s,t])for s in states for t in states]
def fS34():
    p=Plate('S34',h=488,rows=3)
    d=rd('cases',root/'envelope')
    assert len(d)==800 and d.event.nunique()==50
    assert ((d.radius_lower_pct>1)==(d.precision==0)).all()
    assert ((d.radius_upper_pct<=1)==(d.precision==1)).all()
    assert (d.radius_upper_pct>=d.radius_lower_pct).all()
    assert not d.duplicated(['mesh_m','event','layout','b_m']).any()
    keys=['mesh_m','event','group','station','layout']
    cols=['precision','coverage','joint']
    counts=d.groupby(keys)
    assert set(d.b_m)=={5,6,7,8} and (counts.size()==4).all()
    evt=counts[cols].min().reset_index()
    case=matched(d,'Cases');ev=matched(evt,'Events')
    p.data('case_pairs',case);p.data('event_pairs',ev)
    p.data('transitions',transitions(p,case,0,'Cases')+transitions(p,ev,1,'Events'))
    grz=d[d.station=='GRZ'].copy()
    assert grz.event.unique().tolist()==['2026p336037']
    grz['bound_minus_1pct_ppm']=10000*(np.where(grz.layout=='6',grz.radius_lower_pct,grz.radius_upper_pct)-1)
    p.data('radius_bounds',grz.sort_values(['mesh_m','layout','b_m']))
    a=p.panel(1,0,left=38,right=10);ref(a)
    for layout,txt,col,symbol,sign in [('6','6 m lower',teal,'^',1),('2.5+6','Pair upper',purple,'D',-1)]:
        y=grz[(grz.mesh_m==.5)&(grz.layout==layout)].sort_values('b_m')
        x=y.b_m.to_numpy();v=y.bound_minus_1pct_ppm.to_numpy()
        assert (v*sign>0).all()
        a.vlines(x,0,v,color=col,lw=1.12)
        dot(a,x,v,0,txt,color=col,marker=symbol,mfc='white'if sign>0 else col,ms=4.6)
        for q,h in zip(x,v):
            val=sign*math.floor(abs(h)*10000)/10000
            a.text(q,h+sign*3.3,('%.4f'%val).replace('-','−'),ha='center',va='bottom'if sign>0 else'top',
                   fontsize=8.6,color=col)
    axes(a,'True interface (m)','Bound minus 1% (ppm)',xt=[5,6,7,8],yt=[-10,0,10,20,30,40,50],xl=(4.55,8.45),yl=(-18.2,60.8))
    p.legend(a)
    b=rd('signs',root/'path');b=b[b.station=='GRZ'].copy()
    assert len(b)==32 and set(b.side)=={'LL','LH','HL','HH'}
    assert (b.groupby(['b_m','side']).conclusion.nunique()==1).all()
    p.data('corner_tests',b.sort_values(['mesh_m','b_m','side']))
    a=p.panel(1,1,left=42,right=10)
    for name,desc,col,symbol in [('witness','Supported',blue,'o'),('excluded','Excluded',rust,'X')]:
        w=b[(b.mesh_m==.5)&(b.conclusion==name)]
        dot(a,w.b_m,w.side.map({'LL':0,'LH':1,'HL':2,'HH':3}),label=desc,color=col,marker=symbol,ms=5.8,
               mfc=col if symbol=='X'else 'white',mew=.96)
    axes(a,'True interface (m)','Signal corner',xt=[5,6,7,8],xl=(4.55,8.45),yl=(-.52,3.52))
    a.set_yticks(range(4),['LL','LH','HL','HH']);p.legend(a)
    totals=[]
    for j,w,group,order,tags,xlab,ylab,limit in [
            (0,case,'b_m',[5,6,7,8],['5','6','7','8'],'True interface (m)','Cases passing both',50),
            (1,ev,'group',['evaluation','dates','new'],['Holdout (16)','Dates (15)','Sites (19)'],'Evaluation group','Events passing both',16)]:
        a=p.panel(2,j,left=38,right=10)
        base=w.loc[w.mesh_m==.5]
        for k,(label,col,field)in enumerate([('6 m',teal,'single'),('Pair',purple,'pair')]):
            x=np.arange(len(order))+(k-.5)*.345
            data=[]
            for g in order:
                sub=base[base[group]==g]
                n=int((sub[field]=='Both').sum())
                data.append(n)
                totals.append(dict(unit='Cases'if not j else 'Events',group=g,layout=layouts[k],total=len(sub),passed=n,
                    gained=int(sub.gain.sum()),lost=int(sub.loss.sum())))
            a.bar(x,data,width=.319,color=col,zorder=2,label=label)
            for q,h in zip(x,data):
                a.text(q,h+limit*.017,str(h),color=col,fontsize=8.75,ha='center',va='bottom')
        axes(a,xlab,ylab,yl=(0,limit*1.055),yt=[0,10,20,30,40,50]if not j else [0,4,8,12,16],
             xl=(-.55,len(order)-.45))
        a.set_xticks(np.arange(len(order)),tags);p.legend(a)
    sheet=pd.DataFrame(totals)
    ids=['unit','group','total','gained','lost']
    strata=sheet.loc[sheet.layout=='6',ids+['passed']].rename(columns={'passed':'at_6_m'})
    other=sheet.loc[sheet.layout=='2.5+6',ids+['passed']].rename(columns={'passed':'pair'})
    strata=strata.merge(other,on=ids,how='inner',validate='1:1')
    assert len(strata)==7 and (strata.at_6_m+strata.gained-strata.lost==strata.pair).all()
    p.data('strata',strata)
    p.done()
