from collections import defaultdict
import numpy as np
from verify_pilot import read, put, MOD, IM, units, E, tick

def main():
    t={(a,i+1):units(next(r[a+'_pct']for r in read('thresholds.csv')if r['model']==m and r['state']=='DS2')) for a in 'XY' for i,m in enumerate(MOD)}
    masks=[[(1,2,3)],[(1,2),(3,)],[(1,3),(2,)],[(1,),(2,3)],[(1,),(2,),(3,)]]
    schemes=['FB + LSSI + NPS','FB + LSSI / NPS','FB + NPS / LSSI','FB / LSSI + NPS','FB / LSSI / NPS']
    raw=defaultdict(list)
    for r in read('points.csv'):
        raw[r['axis'],1+MOD.index(r['model']),1+IM.index(r['IM']),int(r['levelIndex'])].append(units(r['drift_pct']))
    sub={(int(r['axisID']),int(r['scheme']),int(r['modelID']),int(r['imID']),int(r['levelIndex'])):r
        for r in read('bands_by_level.csv')}
    rows=read('bands.csv');assert len(rows)==240 and len(sub)==1350
    result=defaultdict(lambda:np.zeros(5,dtype=np.int64));n=0
    for r in rows:
        ai,j,m,g=[int(r[k])for k in ['axisID','scheme','modelID','groupID']]
        a='XY'[ai-1];group=masks[j-1][g-1];assert m in group
        v=[t[a,k]for k in group];delta=units(r['radius_pp']); step=units(r['grid_pp'])
        l=units(r['lower_pp']);h=units(r['upper_pp'])

        assert l%step==0 and h%step==0
        assert all(l+E<=w-delta and h-E>=w+delta for w in v)
        assert any(l+step+E>w-delta for w in v)
        assert any(h-step-E<w+delta for w in v)
        count=np.zeros(5,dtype=np.int64)
        for b in range(1,5):
            for k in range(1,16 if b==1 else 11):
                x=np.array(raw[a,m,b,k],dtype=np.int64)
                neg=x<l;pos=x>=h;hold=~(neg|pos)
                can0=np.logical_or.reduce([x-E<w+delta for w in v])
                can1=np.logical_or.reduce([x+E>=w-delta for w in v])
                assert not np.any((neg&can1)|(pos&can0))
                if step==2:assert np.all((can0&can1)==hold)
                c=np.array([len(x),neg.sum(),hold.sum(),pos.sum(),50-len(x)])
                if delta==units('.005')and step==2:
                    row=sub[ai,j,m,b,k];n+=1
                    assert list(c)==[int(row[i])for i in ['visible','below','review','above','missing']]
                count+=c
        assert list(count)==[int(r[i])for i in ['visible','below','review','above','missing']]
        for z in ('XY',a):result[z,j,delta,step]+=count
    assert n==len(sub)
    out=[]
    for (a,j,r,b),q in sorted(result.items(),key=lambda t:(t[0][2]!=units('.005'),t[0][3],t[0][2],len(t[0][0])==1,t[0][0],t[0][1])):
        own=result[a,5,r,b][2]
        assert own<=q[2]<=result[a,1,r,b][2]
        out.append(['XY' if a=='XY' else a,j,schemes[j-1],tick(r),tick(b),*q,f'{100*q[2]/q[0]:.4f}',q[2]-own])
    put('review_by_policy.csv',['axis','policy_id','shared_groups','threshold_radius_pp','boundary_grid_pp','visible','definitely_below','review','definitely_above','empty_slots','review_pct_of_visible','extra_reviews_vs_individual'],out)

    joint=read('bands_joint.csv')
    assert len(joint)==240
    pair=defaultdict(dict)
    for r in rows:
        for ai in [0,int(r['axisID'])]:
            pair[ai,units(r['radius_pp']),units(r['grid_pp']),int(r['scheme'])][r['axisID'],r['modelID']]=r
    base=[]
    for r in joint:
        key=int(r['axisID']),units(r['radius_pp']),units(r['grid_pp'])
        i=int(r['schemeI']);j=int(r['schemeJ'])
        L=pair[key+(i,)];R0=pair[key+(j,)]
        d,lo,hi=0,0,0
        for u,x in L.items():
            y=R0[u]
            vals={0}
            for v in [x,y]:
                vals.add(units(v['lower_pp']));vals.add(units(v['upper_pp']))
            def cost(o,w):
                return int(units(o['lower_pp'])<=w<units(o['upper_pp']))
            dd=[cost(y,w)-cost(x,w)for w in vals]
            d+=int(y['review'])-int(x['review'])
            lo+=min(dd)*int(x['missing']);hi+=max(dd)*int(x['missing'])
        assert [d,-lo,hi,d+lo,d+hi]==[int(r[k])for k in ['deltaVisible','maxLossFromMissing','maxGainFromMissing','deltaMin','deltaMax']]
        if key==(0,units('.005'),2):base.append([i,j,schemes[i-1],schemes[j-1],d,d+lo,d+hi])
    put('paired_review_differences.csv',['base_id','comparison_id','base_groups','comparison_groups','visible_difference','paired_lower','paired_upper'],base)
    print('Shared completions. All 240 paired ranges verified.')


    ctab=read('policy_cost.csv')
    checks=0
    for rr,bb in sorted({(units(r['radius_pp']),units(r['grid_pp']))for r in joint}):
        allrows=[r for r in joint if int(r['axisID'])==0 and units(r['radius_pp'])==rr and units(r['grid_pp'])==bb]
        assert len(allrows)==10
        for crit in [1,2]:
            slopes=np.array([1,2,2,2,3],dtype=np.int64)
            upper=np.zeros((5,5),dtype=np.int64)
            for row in allrows:
                i=int(row['schemeI'])-1;j=int(row['schemeJ'])-1
                upper[j,i]=int(row['deltaVisible' if crit==1 else 'deltaMax'])
                upper[i,j]=-int(row['deltaVisible' if crit==1 else 'deltaMin'])
            intervals=[r for r in ctab if int(r['criterion'])==crit and units(r['radius_pp'])==rr and units(r['grid_pp'])==bb]
            limit=int(upper.max()-upper.min()+2)
            assert float(intervals[0]['costFrom'])==0 and np.isinf(float(intervals[-1]['costTo']))
            assert [e['costTo']for e in intervals[:-1]]==[e['costFrom']for e in intervals[1:]]
            for off in range(0,24*limit+1,8000):
                grid=np.arange(off,min(off+8000,24*limit+1),dtype=np.int64)
                delta=slopes[:,None]-slopes[None,:]
                values=(upper*24+grid[:,None,None]*delta).max(axis=2)
                best=values.min(axis=1)
                for iv in intervals:
                    low=round(float(iv['costFrom'])*24)
                    high=round(float(iv['costTo'])*24) if np.isfinite(float(iv['costTo']))else 24*limit+1
                    idx=int(iv['scheme'])-1
                    sel=(grid>=low)&(grid<=high)
                    assert np.all(values[sel,idx]==best[sel])
                    assert np.all(np.isclose(best[grid==low],24*float(iv['regretAtLeft']),rtol=0,atol=1e-6))
                checks+=len(grid)
    print('Five-policy cost and common-completion regret. Integer-grid checks',checks)
    print('Independent decisions. 240 thresholds rows and 1350 group rows verified.')
    for item in out[:5]:print(item[2],int(item[7]),item[10])
if __name__=='__main__':main()
