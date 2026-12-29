from pathlib import Path
from decimal import Decimal
import argparse, csv, sys, itertools
import numpy as np
root=Path(__file__).resolve().parent
folder=root/'input/stage1'; dest=root/'results/archive'
sys.path.insert(0,str(folder))
from verify_pilot import scans,mini
def read(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,list(rows[0].keys()));w.writeheader();w.writerows(rows)
def units(x):
    n=Decimal(str(x))*10**8
    assert n==int(n)
    return int(n)*2
N=50; INF=10**14
def ranks(x,v,r,e,count=N):
    a,b=v-r,v+r
    d=count-len(x)
    assert d>=0 and b>=a>0 and e>=0
    fp=sorted((z-e for z in x if z+e<a),reverse=True)
    fn=sorted(z+e for z in x if z-e>=b)
    pp=sorted((z+e for z in x if z-e<b),reverse=True)
    pn=sorted(z-e for z in x if z+e>=a)
    lo=[max(0,p+1) for p in fp]+[0]*(count+1-len(fp))
    hi=fn+[INF]*(count+1-len(fn))
    lmax=[b]*d+[max(0,min(b,p+1))for p in pp]+[0]*(count+1-len(pp)-d)
    hmax=[a]*d+[max(a,p)for p in pn]+[INF]*(count+1-len(pn)-d)
    return np.array([lo,hi,lmax,hmax],dtype='int64')
def joint(w):
    t=np.stack(w)
    return np.asarray([t[:,i].max(0)if i%2==0 else t[:,i].min(0)for i in range(4)])
def costs(row):
    a,b,p,q=row
    def first(x):return int(np.flatnonzero(x)[0])
    return [first(a<=b),first(p<=q),first(a<=b[0]),first(p<=q[0])]
def info(row,k):
    z=row[k]
    return None if z==INF else float(z)/2e8
def compare_with_grid(samples,values,r,e,row,count=N):
    g,f,p,m,w=scans([np.array(x,dtype=np.int64)for x in samples],values,r,e,N=count)
    expected=mini(g,f,p,m,w)[:4]
    assert list(expected)==costs(row),[expected,costs(row)]


    a0=np.zeros_like(g);a1=np.zeros_like(g)
    for x,v in zip(samples,values):
        negative=np.array([z-e for z in x if z+e<v-r],dtype='int64')
        plausible=np.array([z+e for z in x if z-e<v+r],dtype='int64')
        a0=np.maximum(a0,len(negative)-np.searchsorted(np.sort(negative),g))
        a1=np.maximum(a1,np.where(g<v+r,count-len(x)+len(plausible)-np.searchsorted(np.sort(plausible),g),0))
    for x,y,u,v in [(a0,m.max(0),row[0],row[1]),(a1,w.max(0),row[2],row[3])]:
        for i in range(count+1):
            j=int(np.flatnonzero(u<=v[i])[0])
            assert j==int(x[y<=i].min()),(i,j)
            allowed=np.flatnonzero((x<=j)&(y<=i))
            assert allowed.size>0 and g[allowed[0]]>=u[j] and g[allowed[-1]]<=v[i]
    return len(g)
def test():
    n=0
    for x1,x2,v,r,e,d in itertools.product([2,4,6,8],[2,4,6,8],[4,6,8],[0,2],[0,2],[0,1]):
        z=[[x1,x2],[4][:1-d]]
        values=[v,6]
        row=joint([ranks(xx,s,r,e,2)for xx,s in zip(z,values)])
        compare_with_grid(z,values,r,e,row,2);n+=1
    print('Synthetic tie, equality, missing, and rank checks',n)
def main(pilot):
    dest.mkdir(exist_ok=True,parents=True)
    points=read(folder/'points.csv');cuts=read(folder/'thresholds.csv')
    by={}; keys={}
    for p in points:
        key=p['axis'],p['IM'],p['levelIndex']
        keys[key]=p['level'],p['IMunit']
        by.setdefault((key,p['model']),[]).append(units(p['drift_pct']))
    assert len(points)==11009 and len(keys)==90 and len(by)==270
    t={(p['state'],m,p['model']):units(p[m+'_pct'])for p in cuts for m in 'XY'}
    ref={(p['axis'],p['state'],p['IM'],Decimal(p['level'])):p for p in read(folder/'enumeration.csv')}
    blocks=['FB','LSSI','NPS']
    cells=[]; pooled=[]; front=[]
    for axis,state in itertools.product('XY',['DS1','DS2','DS3']):
        sets={'all':[],'complete':[]}
        e=units('.0001');r=0 if state=='DS1'else units('.005')
        v=[t[state,axis,j]for j in blocks]
        for key,(lvl,unit) in keys.items():
            a,im,index=key
            if axis!=a:continue
            x=[by[key,m] for m in blocks];full=int(all(len(xx)==50 for xx in x))
            row=joint([ranks(xx,s,r,e)for xx,s in zip(x,v)])
            n=compare_with_grid(x,v,r,e,row)
            baseline=ref[axis,state,im,Decimal(lvl)]
            cost=costs(row);k,w,nm,wm=cost
            assert [int(baseline[q])for q in ['K','Kworst','noMiss','worstNoMiss','full','candidates']]==cost+[full,n]
            cells.append(dict(axis=axis,state=state,IM=im,level=lvl,unit=unit,complete=full,rows=sum(map(len,x)),
                   min_changes=k,worst_changes=w,no_miss=nm,worst_no_miss=wm,candidates=n))
            for part in (['all','complete']if full else ['all']):sets[part].append((row,x,v,cost))
        for part,groups in sets.items():
            row=joint([u[0]for u in groups]);x=sum([u[1]for u in groups],[]);values=sum([u[2]for u in groups],[])
            n=compare_with_grid(x,values,r,e,row)
            local=np.max([u[3]for u in groups],axis=0);cost=costs(row)
            assert (cost>=local).all()
            k,w,nm,wm=cost
            pooled.append(dict(axis=axis,state=state,subset=part,cells=len(groups),rows=sum(map(len,x)),
                      max_local=local[0],common=k,max_local_pess=local[1],common_pess=w,
                      no_miss_local=local[2],no_miss_common=nm,no_miss_local_pess=local[3],no_miss_common_pess=wm,
                      common_lo_excl=(row[0,k]-1)/2e8 if row[0,k] else None,common_hi_incl=info(row[1],k),
                      no_miss_hi_incl=info(row[1],0),candidates=n))
            for inc,word in [(0,'forced'),(2,'possible')]:
                for i in range(51):
                    a1,b1=row[inc:inc+2];j=int(np.flatnonzero(a1<=b1[i])[0])
                    g=max(int(np.flatnonzero(u[0][inc]<=u[0][inc+1,i])[0])for u in groups)
                    assert g<=j
                    front.append(dict(axis=axis,state=state,subset=part,scenario=word,miss_cap=i,extra_common=j,extra_by_cell=g,
                        lo_pct=(a1[j]//2)/1e8,lo_inclusive=int(a1[j]%2==0),hi_inclusive_pct=info(b1,i)))
        if pilot:
            print('Pooled test',pooled[:1]);return
    assert len(cells)==270 and len(pooled)==12 and len(front)==1224
    write(dest/'local.csv',cells);write(dest/'axis.csv',pooled);write(dest/'frontier.csv',front)
    print('Rank and direct enumeration agree',len(cells),len(pooled),len(front))
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--test',action='store_true');arg.add_argument('--pilot',action='store_true')
    a=arg.parse_args()
    if a.test:test()
    else:main(a.pilot)
