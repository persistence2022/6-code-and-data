from artwork import *
cohorts=[('development',0,'Dev.'),('evaluation',2,'Holdout'),('dates',1,'Dates'),('new',3,'Sites')]
def groupmarks(ax,d,x,y):
    for tag,i,label in cohorts:
        q=d[d.group==tag]
        if len(q):dot(ax,q[x],q[y],i,label,ms=3.7)
def compact(p,ax,n=4,**kw):
    p.legend(ax,n,handlelength=1.16,columnspacing=.62,handletextpad=.36,**kw)
