from artwork import *
from foundation import compact
def fS28():
    from angular import envelope
    import angular as ae
    p=Plate('S28',h=363)
    base=out/'sectors/all'
    d=p.data('offset',rd('geometry',base))
    a=p.panel(0,0,left=42)
    ref(a)
    for key0,l,i in [('dx_mm','X',4),('dy_mm','Y',2)]:
        dot(a,d.node,d[key0],i,l,ms=3.9)
    axes(a,'Joint number','Projection shift (mm)',[1,5,10,15,20,25,30],[-.4,-.2,0,.2,.4],(.0,31.),(-.5,.5))
    compact(p,a,2)
    r=rd('summary',base)
    r['scaled']=1000*r.range_pp
    p.data('symmetry',r)
    a=p.panel(0,1,left=42)
    for j,i in [(8,0),(16,2)]:
        s=r[(r.geometry=='reported')&(r.nf==j)]
        dot(a,s.minimum,s.scaled,i,str(j)+' elements',ms=4.1)
    axes(a,'Minimum contrast (%)','Sector spread (×10⁻³ pp)',[4.8,5.2,5.6,6,6.4],[0,.3,.6,.9,1.2,1.5],(4.55,6.52),(-.09,1.54))
    compact(p,a,2)
    a=p.panel(1,0,left=43)
    h=rd('harmonics',out/'frame_time/all/16')
    z=h[(h.channel=='moment')&(h.station=='GRZ')]
    A,B=[envelope(z[z.b_m==j])for j in [5,8]]
    _,kn=ae.arcs(A,B,.05)
    v=np.rad2deg(kn)*.5
    curves=[]
    for j in range(3):
        x=v-j*60
        x=np.unique(np.r_[np.linspace(43.09,43.65,501),x[(x>43.09)&(x<43.65)]])
        y=ae.ratio(A,B,np.deg2rad(2*(x+j*60)))
        L(a,x,y,[0,1,2][j],'Sector '+str(j+1),lw=1.16)
        curves.append(pd.DataFrame(dict(event='2026p336037',sector=j+1,angle=x+60*j,folded=x,contrast_pct=y)))
    p.data('GRZ',pd.concat(curves))
    ref(a,5,color=grey)
    axes(a,'Angle within sector at GRZ (°)','Moment contrast (%)',[43.1,43.2,43.3,43.4,43.5,43.6],[5.,5.01,5.02,5.03,5.04,5.05],(43.08,43.66),(4.989,5.056))
    compact(p,a,3)
    a=p.panel(1,1,left=50,ygrid=False)
    order=['RPZ','WCDS','GRZ'];yy=np.arange(3)
    def rows(j):
        return r[(r.geometry==j)&(r.nf==16)].set_index('station').loc[order]
    rep=rows('reported');proj=rows('projected')
    assert np.all(rep.xor_lo>proj.xor_hi)and np.all(proj.xor_lo==0.)
    for v0 in yy:a.axhline(v0,lw=.35,color=grid,zorder=.5)
    a.errorbar(rep.xor_pct,yy,xerr=np.stack([rep.xor_pct-rep.xor_lo,rep.xor_hi-rep.xor_pct]),
            color=blue,marker='o',mfc=blue,ms=3.9,linestyle='none',capsize=3.,label='Reported',zorder=3)
    dot(a,proj.xor_hi,yy,1,'Symmetric upper bound',ms=4.6,marker='<')
    a.set_yticks(yy,order)
    logaxis(a,'x',[.0002,.001,.005,.02,.1,.3])
    axes(a,'Angles changing class (%)','Record',xl=(.00011,.44),yl=(-.46,2.46))
    compact(p,a,2)
    p.done()
