from pathlib import Path
import numpy as np
from collections import Counter
from itertools import product,combinations_with_replacement
from math import inf,pi,sqrt,cos,sin,radians
import csv
from verify_pilot import read,put,load_inputs,MOD,IM,E,R,tick,mini,scans
BASE=Path(__file__).resolve().parent
prior=BASE/'context'
def earlier(n):
    with (prior/n).open('r',encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def zero_cost(samples,thresholds):

    total=[x for ds in samples for x in ds]
    best=1000
    for z in sorted(set(total+[max(total)+1])):
        if all(all(x<tt or x>=z for x in d)for d,tt in zip(samples,thresholds)):
            best=min(best,max(sum(z<=x<tt for x in d)for d,tt in zip(samples,thresholds)))
    return best
def bounds(sets,cut,N,k,e,r):
    a,h,b,d=cut
    xx,yy,zz=sets
    u=min(sorted([q+e for q in x if q>=v+e+r]+[inf]*(k+1))[k] for x,v in zip(sets[:2],[a,h]))
    lssi_cap=min(N,N-len(yy)+k+sum((a-r-e)<=z<h+r+e for z in yy))
    cnt=lambda y:max(0,len([q for q in zz if y+e<=q<d-r-e])-k)
    w=cnt(b+r); m=cnt(min(u,h+r))
    change=0 if u>=b-r else min(w,max(0,m-lssi_cap))
    return u,w,m,lssi_cap,change
def exhaustive():

    xs=list(combinations_with_replacement(range(7),2));n=0
    for draws in product(xs,repeat=3):
        early=zero_cost(draws,[1,2,4])
        delta=bounds(draws,[1,2,4,5],2,0,0,0)[-1]
        for late in [5,6,7]:
            assert zero_cost(draws,[1,2,late])-early>=delta
            n+=1
    return n
def main():
    print('Enumerated comparisons of two labels/model',exhaustive())
    raw,t,label=load_inputs();base=read('pilot_grid.csv');mor=read('event_control.csv')
    priorrows={(x['axis'],x['IM'],float(x['level']),x['state']):x for x in earlier('comparisons.csv')}
    earlierEvent={(x['axis'],x['IM'],float(x['level'])):x for x in earlier('event_decomposition.csv')}
    counts=Counter();report=[];deltas=[];sens=[];examples=[];display=[]
    for x in base:
        a='XY'[int(x['axisID'])-1]; q=(a,IM[int(x['imID'])-1],int(x['levelIndex']))
        ds='DS'+x['stateID']; lvl=float(x['level'])
        key=(a,q[1],lvl)
        X=[np.array(raw[q,m],np.int64)for m in MOD]
        old=priorrows[(*key,ds)]
        assert all(int(old['n_'+name])==len(xx) for name,xx in zip(MOD,X))
        s=int(x['K']); n=int(x['minExtraNoMiss']); full=int(x['full'])
        groups=['All',a,q[1],a+' '+q[1],'Complete in all three models'if full else'Missing points in at least one model',a+(' complete'if full else' incomplete')]
        for gr in groups:counts[ds,gr]+=1
        report.append((ds,groups,s,n,full,x))
        if ds!='DS2':continue
        cuts=[t[a,ds,m]for m in MOD]+[t[a,'DS3','NPS']]
        late=int(x['KlateFloor']);delta=[]
        for k in range(3):
            rec=next(y for y in mor if all(x[c]==y[c]for c in ['axisID','imID','levelIndex'])and int(y['replacements'])==k)
            u,w,m,h,b=bounds(X,cuts,50,k,E,R)
            assert tick(u)==float(rec['posCap']) and tick(cuts[2]-R)==float(rec['Bmin'])
            for count,field in zip([w,m,h,b],['NPSbandMin','NPSbelowDmin','LSSIextraMax','noMissCostReductionMin']):
                assert count==int(rec[field])
            if k==0:
                priorCount=int(earlierEvent[key]['guarded_rotation_min'])
                assert priorCount==w
            delta.append(b)

        deltas.append([*key,label[q][1],full,*[len(y)for y in X],old['original'],old['M_original'],
                       s,x['Kworst'],n,x['worstExtraNoMiss'],late,late-s,priorCount,*delta])
        for rad in (0,R,2*R,4*R,10*R,20*R):
            k=mini(*scans(X,cuts[:3],rad,E))[0]
            sens.append([*key,full,tick(rad),tick(E),k])
        if a=='Y' and q[1]=='AvgSa' and lvl in (.5,.7):
            for name,d0 in zip(MOD,X):
                for thresh in sorted(set([*cuts[:3],(cuts[0]+cuts[2])//2,int(round(float(x['U_incl'])*2e8)),int(round(float(x['Uzero'])*2e8))])):
                    own=t[a,ds,name]
                    examples.append([a,q[1],lvl,name,len(d0),tick(own),tick(thresh),
                        sum(d0>=own),sum(d0>=thresh),sum((d0<own)&(d0>=thresh)),sum((d0>=own)&(d0<thresh))])
    for st,group in counts:
        z=[row for row in report if row[0]==st and group in row[1]]
        display.append([st,group,len(z),sum(r[4]for r in z),sum(r[2]>0 for r in z),sum(r[2]>2 for r in z),
            max(r[2]for r in z),sum(r[3]>r[2]for r in z),max(r[3]for r in z),
            *[sum(int(y[-1][b])>0 for y in z)for b in ['FB_LSSI','FB_NPS','LSSI_NPS']],
            *[sum(int(y[-1][b])>y[2]for y in z)for b in ['fixFB','fixLSSI','fixNPS','fixMid']]])
    assert len(deltas)==90 and len(mor)==270
    put('ranking_and_thresholds.csv',['axis','measure','level','unit','full','n_FB','n_LSSI','n_NPS','ranking_reversal','ranking_margin','K','robust_cost_upper','no_miss_extra_lower','no_miss_extra_upper','delayed_yield_lower','lower_difference','early_band_min','no_miss_gain_min','gain_one_replacement','gain_two_replacements'],deltas)
    put('threshold_groups.csv',['damage_state','group','cases','full','K_positive','K_above_two','K_max','no_miss_increases','no_miss_max_lower','FB_LSSI_positive','FB_NPS_positive','LSSI_NPS_positive','fixed_FB_above_minimum','fixed_LSSI_above_minimum','fixed_NPS_above_minimum','midpoint_above_minimum'],display)
    put('threshold_sensitivity.csv',['axis','IM','level','full','radius_pp','driftError_pp','K'],sens)
    put('count_examples.csv',['axis','IM','level','model','n','own_pp','cutoff_pp','own_exceedance','common_exceedance','extra','missed'],examples)
    for r in read('rotation_secant.csv'):
        a='XY'[int(r['axisID'])-1];d=tick(t[a,'DS3','NPS']-t[a,'DS2','NPS'])
        g=radians(0.2)*100
        for result,key in zip([d,g,d-g,d/g,(d-.01)/g,(d+.01)/g,d*1.8/pi,max(0,d-.01-g)*1.8/pi],list(r)[1:]):
            assert abs(result-float(r[key]))<1e-12
    print('Old ranking vs K>0',Counter((x[8],x[10]>0) for x in deltas))
    print('Guaranteed event-cost decreases after replacing 0 / 1 / 2 inputs',*[sum(x[i]>0 for x in deltas) for i in [17,18,19]])
    print('Sensitivity radius, K positive, maximum',[(d,sum(x[-1]>0 for x in sens if x[-3]==d),max(x[-1] for x in sens if x[-3]==d)) for d in sorted(set(x[-3] for x in sens))])
    print('Positive paired guarantees from complete cases',sum(x[4]>0 and x[17]>0 for x in deltas))
    assert not any(x[15]<0 for x in deltas)
    motion=earlier('component_candidates.csv')
    results=[]
    for y in motion:
        p=float(y['PEER_RotD50_PGA_g']); lim=float(y['A1_PGA_g'])+.005
        f=p/sqrt(2);s=p/(cos(radians(23))+sin(radians(23)))
        assert ('VIOLATION' if f>lim else 'NOT_EXCLUDED')==y['necessary_condition']
        results.append([y['A1_row'],y['candidate_RSN'],y['EQID'],y['PEER_event'],y['A1_station'],y['match'],
            y['A1_PGA_g'],p,lim,f,s,int(f>lim),int(s>lim),y['H1_file'],y['H2_file'],y['COSMOS_station_url']])
    put('motion_review.csv',['row','RSN_candidate','EQID','event','station','match','PGA_print','RotD50','PGA_upper','universal_floor','uniform_floor','universal_conflict','uniform_conflict','file1','file2','station_url'],results)
    print('Candidates RSN/EQID',len(set(r[1] for r in results)),len(set(r[2] for r in results)))
    print('PGA necessary condition violations', [r[0] for r in results if r[11]],'uniform-angle sensitivity',[r[0] for r in results if r[12]])
if __name__=='__main__':main()
