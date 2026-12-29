from artwork import *
from itertools import combinations
root=out/'paired_sensors'/'subsets'
meshes=(.5,.25)
labs=('0.50 m mesh','0.25 m mesh')
pairs=list(combinations(('2.5','6','19.5','20'),2))
def front(a,x,r,j):
    y=r.setting.to_numpy()
    lo=r.zero.to_numpy();hi=r.supremum.to_numpy()
    assert ((lo<=y)&(y<=hi)).all()
    shift=.27 if len(x)==3 else .38
    x=x+(j-.5)*shift
    for xx,u,v in zip(x,lo,hi):
        if v>u:
            a.vlines(xx,u,v,color=cols[j],lw=1.15,zorder=2)
            cap=.048 if len(x)==3 else .103
            a.hlines([u,v],xx-cap,xx+cap,color=cols[j],lw=1.15,zorder=2)
    dot(a,x,y,j,labs[j],mfc='white' if not j else cols[j],ms=4.55)
    for i,q,mx in zip(x,y,hi):
        a.text(i,mx+0.49,str(q),ha='center',va='bottom',fontsize=8.6,color=cols[j])
def fS36():
    p=Plate('S36',h=514,rows=3)
    best=rd('best',root);runs=rd('allowed',root);diag=rd('cases',root)
    assert (len(best),len(runs),len(diag))==(18,126,4)
    p.data('best',best);p.data('allowed',runs);p.data('witnesses',diag)
    for j0,(field,xlab)in enumerate([('depths','Available depths'),('pairs','Permitted pairs')]):
        a=p.panel(0,j0,left=36,right=12)
        for j,m in enumerate(meshes):
            r=best.loc[(best.mesh_m==m)&(best.resource==field)].sort_values('count')
            x=r['count'].to_numpy()
            front(a,x,r,j)
        axes(a,xlab,'Maximum event count',xt=x,xl=(x[0]-.46,x[-1]+.46),yt=[21,24,27,30,33],yl=(20.,35.7))
        p.legend(a)
    deletions=[]
    for q in range(2):
        a=p.panel(1,q,left=36,right=12,bot=41)
        labels=('2.5','6','19.5','20')if q==0 else tuple('\n'.join(row)for row in pairs)
        x=np.arange(len(labels))
        for j,m in enumerate(meshes):
            v=runs.loc[runs.mesh_m==m].set_index('mask')
            new=[]
            for v0,k in enumerate(labels):
                mask=sum(1<<i for i,t in enumerate(pairs)if (k not in t if not q else i!=v0))
                loss=int(v.at[63,'setting']-v.at[mask,'setting'])
                new.append(loss)
                deletions.append(dict(mesh_m=m,remove=('depth','pair')[q],index=v0,depth_m=k.replace('\n','+'),mask=mask,loss=loss))
            xx=x+(j-.5)*.37
            a.bar(xx,new,width=.33,color=cols[j],label=labs[j],zorder=2)
            for w,v0 in zip(xx,new):a.text(w,v0+(.21 if not q else .115),str(v0),ha='center',va='bottom',fontsize=8.6,color=cols[j])
        a.set_xticks(x,labels)
        axes(a,('Depth omitted (m)','Pair omitted (m)')[q],'Events lost',xl=(-.55,len(x)-.45),
            yl=(0,10.1 if not q else 4.6),yt=list(range(0,11,2)) if not q else list(range(5)))
        p.legend(a)
    p.data('omissions',deletions)
    a=p.panel(2,0,left=48,right=12)
    t=diag.loc[diag.accepted==1].iloc[0]
    assert t.station=='KFHS'and t.mesh_m==.5 and t.shared_m==2.5 and t.low_partner_m==19.5 and t.high_partner_m==6
    assert -1<t.high_start<t.low_end<1
    a.axvspan(t.high_start,t.low_end,color='#DDECEB',zorder=.8,lw=0)
    ref(a,0,True)
    for r0,c,s,k,l,r in [(1,3,cross,'19.5 m',-1,t.low_end),(0,2,dashes,'6 m',t.high_start,1)]:
        L(a,[l,r],[r0,r0],c,k,True,ls=s,ms=4.6)
    a.text(t.low_end,1.13,fmt(t.low_end,4),color=purple,ha='center',va='bottom',fontsize=8.6)
    a.text(t.high_start,-.13,'%.4f'%t.high_start,color=teal,ha='center',va='top',fontsize=8.6)
    a.set_yticks([0,1],[fmt(5+t.high_tick/(1<<24),4),fmt(5+t.low_tick/(1<<24),4)])
    axes(a,'2.5 m reading offset (half-widths)','Interface (m)',xl=(-1.08,1.08),yl=(-.54,1.54),xt=[-1,-.5,0,.5,1])
    p.legend(a,handlelength=2.48)
    a=p.panel(2,1,left=42,right=12)
    v=diag.loc[diag.accepted==0].sort_values(['station','mesh_m'],ascending=[True,False])
    assert (v.side=='HLHH').all()
    for j,m in enumerate(meshes):
        part=v.loc[v.mesh_m==m]
        y=part.gap_halfwidth_lower.to_numpy()*100
        x=np.array([.0 if t=='NCHS'else 1 for t in part.station])+(j-.5)*np.array([.495 if t=='NCHS'else 0. for t in part.station])
        for q,v0 in zip(x,y):
            a.text(q,v0*1.32,('%.4f'%(math.floor(10000*v0)/10000)),color=cols[j],ha='center',va='bottom',fontsize=8.55)
        dot(a,x,y,j,labs[j],ms=4.55,mfc='white'if not j else cols[j])
    a.set_xticks([0,1],['NCHS','WBFS'])
    logaxis(a,'y',[.01,.1,1.,10,100])
    axes(a,'Station','Gap bound (% of half-width)',xl=(-.58,1.39),yl=(.01,100))
    p.legend(a)
    p.done()
