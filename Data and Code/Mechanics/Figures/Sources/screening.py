from artwork import *
from foundation import compact, cohorts, groupmarks
rp=out/'resampling/all'
archive=out/'archive'
groups=cohorts[1:]
names=[g[0]for g in groups]
titles=[k[2]for k in groups]
contrasts=[('D',r'$J-D$'),('R',r'$J-R$'),('PGA',r'$J-\mathrm{PGA}$'),('RSSfit',r'$J-\mathrm{RSS}_{\mathrm{fit}}$')]

def fS2():
    p=Plate('S2',h=350)
    q=rd('frontier',archive)
    q=p.data('frontiers',q[q.state.isin(['DS2','DS3'])])
    assert len(q)==816
    for j,(s,d) in enumerate([('DS2','X'),('DS2','Y'),('DS3','X'),('DS3','Y')]):
        a=p.panel(j//2,j%2,left=36,top=28)
        z=q[(q.state==s)&(q.axis==d)]
        L(a,[0,50],[0,50],5,ls=dots,lw=.85,zorder=1)
        for scen,key,t,i,v in [('possible','extra_common','All slots',1,'all'),
                                  ('forced','extra_common','Shared',0,'all'),
                                  ('forced','extra_by_cell','Per cell',2,'all'),
                                  ('forced','extra_common','Complete',3,'complete')]:
            g=z[(z.scenario==scen)&(z.subset==v)]
            assert len(g)==51
            L(a,g.miss_cap,g[key],i,t,True,markevery=(i,7),drawstyle='steps-post',ms=3.0,lw=1.08)
        ticks=np.arange(0,51,10)
        axes(a,d+' axis, '+s+' miss cap','Minimum extra labels',ticks,ticks,(-1,51),(-1.8,51))
        compact(p,a,2,lower=4)
    p.done()
