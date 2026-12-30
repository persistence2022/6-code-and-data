from pathlib import Path
from collections import defaultdict, Counter
from decimal import Decimal as D
from itertools import combinations, product
import csv, sys
import numpy as np

BASE=Path(__file__).resolve().parent
def read(filename):
    with (BASE/filename).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def put(filename,header,rows):
    with (BASE/filename).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
def units(x):

    n=D(str(x))*10**8
    assert n==n.to_integral_value()
    return 2*int(n)
R=units('0.005')
E=units('0.0001')
def tick(k):
    return float(k)/2e8
def scans(samples,v,r,e,N=50,custom=None):
    lo=np.array(v)-r
    hi=np.array(v)+r
    if custom is None:
        points=np.array([x for w in samples for x in w])
        b=np.unique(np.r_[0,lo,hi,points-e,points+e])
        b=b[b>=0]
        grid=np.sort(np.r_[b,(b[1:]+b[:-1])//2,b[-1]+2])
    else:
        grid=np.array(custom)


    forced=[]; possible=[]; misses=[]; maxmiss=[]
    for i,x in enumerate(samples):
        m=len(x)
        assert m<=N


        def count(arr,a,b,extra):
            ys=np.sort(np.asarray(arr,dtype=np.int64))
            if extra:
                return len(ys)-np.searchsorted(ys,a,side='left')
            return np.searchsorted(ys,b,side='left')
        fs=count(x[x+e<lo[i]]-e,grid,grid,True)
        fm=count(x[x-e>=hi[i]]+e,grid,grid,False)
        ps=np.where(grid<hi[i],N-m+count(x[x-e<hi[i]]+e,grid,grid,True),0)
        pm=np.where(grid>lo[i],N-m+count(x[x+e>=lo[i]]-e,grid,grid,False),0)
        assert not (fs*fm).any()
        forced.append(fs+fm); possible.append(np.maximum(ps,pm))
        misses.append(fm); maxmiss.append(pm)
    return grid,np.array(forced),np.array(possible),np.array(misses),np.array(maxmiss)
def mini(g,f,p,mi,ma):
    a=f.max(0); b=p.max(0)
    return (int(a.min()),int(b.min()),int(a[mi.max(0)==0].min()),
            int(b[ma.max(0)==0].min()),int(g[b.argmin()]))
def bound(g,f,mi,no_miss=False):
    a=f.max(0)
    ok=mi.max(0)==0 if no_miss else np.ones(len(g),dtype=bool)
    cand=np.nonzero(ok&(a==a[ok].min()))[0]
    i=cand.min(); j=cand.max()
    assert (j-i+1)==len(cand)

    return (float('-inf') if i==0 else tick(g[i-1]),
            float('inf') if j==len(g)-1 else tick(g[j]))
def small_oracle():



    n=0
    for d1,d2,a,r,e in product([4,6,8],[4,6,8],[4,6,8],[0,2],[0,2]):
        grid=np.arange(0,13,dtype=np.int64)
        _,f,p,m,h=scans([np.array([d1,d2])],[a],r,e,3,grid)
        for j,t in enumerate(grid):
            outcomes=[]
            for s in range(a-r,a+r+1):
                u=[np.arange(x-e,x+e+1) for x in (d1,d2)]+[grid]
                err=[(x>=s)!=(x>=t) for x in u]
                outcomes.append((sum(v.all() for v in err[:2]),sum(v.any() for v in err),sum(((x>=s)&(x<t)).any() for x in u)))
            assert f[0,j]==min(z[0] for z in outcomes)
            assert p[0,j]==max(z[1] for z in outcomes)
            assert m[0,j]==(f[0,j] if t>a+r else 0)
            assert h[0,j]==max(z[2] for z in outcomes)
            n+=1
    return n
def load_inputs():
    raw=defaultdict(list); label={}
    for x in read('points.csv'):
        tag=(x['axis'],x['IM'],int(x['levelIndex']))
        raw[tag,x['model']].append(units(x['drift_pct']))
        label[tag]=(x['level'],x['IMunit'])
    t={(a,x['state'],x['model']):units(x[a+'_pct']) for x in read('thresholds.csv') for a in 'XY'}
    return raw,t,label
MOD=['FB','LSSI','NPS']; IM=['PGA','Sa(4.5s)','AvgSa','SMV']
def main():
    oracle=small_oracle()
    raw,t,label=load_inputs()
    gtab=read('pilot_grid.csv')
    groups=defaultdict(list); vals=defaultdict(list)
    assert len(gtab)==270 and len(label)==90
    seen=set(); witness=[]; comparisons=[]
    for row in gtab:
        a='XY'[int(row['axisID'])-1]; ds='DS'+row['stateID']
        q=(a,IM[int(row['imID'])-1],int(row['levelIndex']))
        assert (q,ds) not in seen and D(row['level'])==D(label[q][0])
        seen.add((q,ds))
        X=[np.array(raw[q,h],dtype=np.int64) for h in MOD]
        assert [len(x) for x in X]==[int(row['n'+h]) for h in MOD]
        assert int(row['full'])==int(all(len(x)==50 for x in X))
        v=[t[a,ds,h] for h in MOD]
        r=R if ds!='DS1' else 0
        g,f,p,mi,ma=scans(X,v,r,E)
        k,w,no,wn,tw=mini(g,f,p,mi,ma)
        lo,hi=bound(g,f,mi)
        _,up=bound(g,f,mi,True)
        checks={'K':k,'Kworst':w,'minExtraNoMiss':no,'worstExtraNoMiss':wn,
            'tWorst':tick(tw),'L_excl':lo,'U_incl':hi,'Uzero':up,
            'Knom':mini(*scans(X,v,0,0))[0],
            'Kunique':mini(*scans([np.unique(x) for x in X],v,r,E))[0],
            'KtenEps':mini(*scans(X,v,r,10*E))[0],'KtwoFloor':max(0,k-2)}
        fixed=scans(X,v,r,E,custom=v+[(v[0]+v[2])//2])[1].max(0)
        for name,b in zip(['fixFB','fixLSSI','fixNPS','fixMid'],fixed):
            checks[name]=b
        for i,j in combinations(range(3),2):
            checks[MOD[i]+'_'+MOD[j]]=f[[i,j],:].max(0).min()
        if ds=='DS2':
            checks['KlateFloor']=mini(*scans(X,[v[0],v[1],t[a,'DS3','NPS']],r,E))[0]
        for key,z in checks.items():
            assert float(row[key])==float(z),(q,ds,key,z,row[key])
        if ds=='DS2' and k:



            minus=[sorted([(x-E) for x in xx if x+E<vv-r],reverse=True) for xx,vv in zip(X,v)]
            plus=[sorted([(x+E) for x in xx if x-E>=vv+r]) for xx,vv in zip(X,v)]
            lb,i=max((u[k-1],h) for h,u in enumerate(minus) if len(u)>=k)
            ub,j=min((u[k-1],h) for h,u in enumerate(plus) if len(u)>=k)
            assert lb>=ub and i!=j
            witness.append([a,q[1],*label[q],row['full'],k,MOD[i],f'{tick(lb):.8f}',
                            MOD[j],f'{tick(ub):.8f}',f'{tick(lb-ub):.8f}',lo,hi])
        groups[a,ds].extend(X); vals[a,ds].extend(v)
        comparisons.append([a,ds,q[1],*label[q],row['full'],k,w,no,wn,len(g),len(checks)])
    axes=read('pilot_axis.csv')
    assert len(axes)==6
    for row in axes:
        a='XY'[int(row['axisID'])-1]; ds='DS'+row['stateID']
        r=R if ds!='DS1' else 0
        g,f,p,mi,ma=scans(groups[a,ds],vals[a,ds],r,E)
        lo,hi=bound(g,f,mi)
        _,up=bound(g,f,mi,True)
        k,_,no,_,_=mini(g,f,p,mi,ma)
        for field,z in zip(['Kaxis','L_excl','U_incl','minExtraNoMiss','Uzero'],[k,lo,hi,no,up]):
            assert float(row[field])==z,(row,field,z)
    put('conflict_witness.csv',['axis','IM','level','unit','full','K','extra_model','L_prev_excl',
        'miss_model','U_prev_incl','gap_pp','L_at_K_excl','U_at_K_incl'],witness)
    put('enumeration.csv',['axis','state','IM','level','unit','full','K','Kworst','noMiss','worstNoMiss',
        'candidates','fields_checked'],comparisons)
    print('Reference cases',oracle)
    print(len(comparisons),'cases,',sum(x[-1] for x in comparisons),'field checks,',
          sum(x[-2] for x in comparisons),'thresholds,',len(axes),'pooled rows;',len(witness),'DS2 conflict certificates')
if __name__=='__main__':
    main()
