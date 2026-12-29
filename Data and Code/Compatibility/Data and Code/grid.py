from domains import *
import geometry as rg
from functools import lru_cache
safety=32*np.finfo(float).eps
channels=[(0,),(1,),(0,1)]
tags=['2.5','6','2.5+6']
def data(cases,d):
    training=defaultdict(dict)
    for r in load(O/'joint/all/decisions.csv'):
        if r['mesh_m']=='0.5'and r['group']=='development':
            training[key(r)][D.index(format(float(r['depth_m']),'g'))]=r
    assert len(training)==18 and len(set(k[1]for k in training))==9
    assert set(k[1]for k in cases).isdisjoint(k[1]for k in training)
    need={**training,**d}
    libraries={}
    for folder in ('joint/all','interior_test/all'):
        for k,z in itertools.groupby(load(O/folder/'library.csv'),key):
            if k not in need:continue
            assert k not in libraries
            m=sorted(z,key=lambda a:float(a['interface_m']))
            t=np.array([[float(w[c])for w in m]for c in ('interface_m','target','d2p5','d6','d19p5','d20')])
            np.testing.assert_array_equal(t[0],5+np.arange(769)/256)
            assert np.min(t)>0 and float(need[k][0]['reference'])==t[3,::64].max()
            r=need[k];y=np.array([float(r[i]['signal'])for i in range(4)])
            libraries[k]=(t[2:],t[1],y,float(r[0]['target']))
    assert libraries.keys()==need.keys()
    return training,libraries

def calibrate(cases,d,cal,lib,root,pilot):
    station={k:r[0]['station']for k,r in cal.items()}
    assert len(set(station.values()))==7
    targets={};signals={};scale={}
    for k,(x,t,y,z)in lib.items():
        if k not in cal: continue
        s=int(k[2])*256-1280
        signals[k]=abs(y/x[:,s]-1)
        targets[k]=abs(z/t[s]-1)
        scale[k]=x[1,::64].max()
    fitrows={(r['omitted'],r['layout']):r for r in load(src/'influence/fits.csv')}
    check={(r['omitted'],r['setting'],r['layout'],r['event'],r['b_m']):r for r in load(src/'influence/station_cases.csv')}
    summary={(r['omitted'],r['setting'],r['comparison']):r for r in load(src/'influence/station_summary.csv')}
    out=[];details=[]
    menu=[(i,) for i in range(4)]+list(edges)
    for omit in ['Full',*sorted(set(station.values()))]:
        keys=[k for k in cal if station[k]!=omit]
        v=max(targets[k]for k in keys)+safety
        u=np.max([signals[k]for k in keys],axis=0)+safety
        h=.1*np.median([scale[k]for k in keys])
        hi={g:np.inf for g in menu}
        for k in keys:
            x,t,y,z=lib[k];j=(int(k[2])-5)*256
            a,b=rg.edges(x,u[:,None])
            assert np.all((a[:,j]<=y)&(y<=b[:,j]))and t[j]*(1-v)<=z<=t[j]*(1+v)
            for g,val in rg.limits(a,b,t,v,np.full(4,h)).items():
                hi[g]=min(hi[g],val[0])
        selects=[max((g for g in menu if len(g)==n),key=hi.get)for n in (1,2)]
        for g,label in zip(menu,D+names):
            r=fitrows[omit,label]
            assert int(r['selected'])==int(g in selects)
            np.testing.assert_allclose([h,hi[g]*100,v*100,*(u*100)], [float(r[c])for c in 'h_MNm min_high_pct delta_T_pct delta_d2p5_pct delta_d6_pct delta_d19p5_pct delta_d20_pct'.split()],rtol=3e-11,atol=3e-13)
        chosen=[(D+names)[menu.index(g)]for g in selects]
        assert chosen[1]=='2.5+6'
        status=defaultdict(list)
        tolerance=[min(1.,hi[g])/2 for g in selects]
        for k in sorted(cases):
            if k[0]!='0.5':continue
            x,t,y,z=lib[k];a,b=rg.edges(x,u[:,None])
            ok=(t*(1-v)<=z)&(z<=t*(1+v))
            upper=rg.limits(a[:2],b[:2],t,v,np.full(2,h))
            for label in dict.fromkeys(chosen+['6']):
                axis=menu[(D+names).index(label)]
                args=(a[list(axis)][:,ok],b[list(axis)][:,ok],y[list(axis)],np.full(len(axis),h))
                low=rg.floor_threshold(*args);high=upper[axis][0]
                for n,e in enumerate(tolerance,1):
                    r=check[omit,str(n),label,k[1],k[2]]
                    arr=(int(low<=e),int(e<high),int(low<=e<high))
                    assert arr==tuple(int(r[nm])for nm in ['covers','precise','joint'])
                    assert arr[0]==rg.direct(*args,e)
                    status[n,label,k[1]].append(arr)
                    details.append(dict(omitted=omit,**record(k,d),setting=n,layout=label,coverage=arr[0],precision=arr[1],joint=arr[2]))
        for n,e in enumerate(tolerance,1):
            for analysis,one in [('selected',chosen[0]),('fixed','6')]:
                v1,v2=[np.array([np.min(status[n,label,event],axis=0)for event in sorted({k[1]for k in cases})])for label in (one,'2.5+6')]
                a,b=v1[:,2],v2[:,2]
                nums=[*v1.sum(axis=0),*v2.sum(axis=0),sum(a>b),sum(b>a)]
                cols='single_covers single_precise single_joint pair_covers pair_precise pair_joint only_single only_pair'.split()
                r=summary[omit,str(n),analysis]
                assert r['single']==one and r['pair']=='2.5+6'and abs(e*1e6-float(r['e_ppm']))<1e-8
                if not pilot:assert nums==[int(r[nm])for nm in cols]
                out.append(dict(omitted=omit,setting=n,comparison=analysis,n=len(v1),single=one,pair='2.5+6',e_ppm=e*1e6,floor_kNm=e*1000*h,**dict(zip(cols,nums))))
    save(root/'results/calibration.csv',out)
    save(root/'results/station_cases.csv',details)
    print('Calibration rows',len(details),'summary',len(out))

def diagnose(x,t,y,z,u,v,boundary,e,h):
    s=(int(boundary)-5)*256
    for arm in ['Base','Signal','Target','Both']:
        w=np.maximum(u,abs(y/x[:,s]-1)+safety)if arm in ('Signal','Both') else u
        m=max(v,abs(z/t[s]-1)+safety)if arm in ('Target','Both')else v
        eligible=(t*(1-m)<=z)&(z<=t*(1+m))
        a,b=rg.edges(x[:,eligible],w[:,None])
        for axis,tag in zip(channels,tags):
            i=list(axis)
            covered=rg.direct(a[i],b[i],y[i],h[i],e)
            yield arm,tag,int(covered)

def discrete(root,cases,d,lib):
    e,h=map(float,parameters());h=np.full(2,h)
    base={(key(r),r['layout']):r for r in load(src/'all/cases.csv')if key(r)in cases}
    original={(key(r),r['layout']):r for r in load(src/'signs/cases.csv')if key(r)in cases}
    restoration={(key(r),r['arm'],r['layout']):r for r in load(src/'influence/restoration_cases.csv')if key(r)in cases}
    out=[];diag=[]
    for k in sorted(cases):
        x,t,y,z=lib[k];x=x[:2];y=y[:2];u=np.array([float(d[k][j]['signal_margin'])for j in [0,1]])
        v=float(d[k][0]['target_margin'])
        a,b=rg.edges(x,u[:,None])
        ok=(t*(1-v)<=z)&(z<=t*(1+v))
        precise=rg.precision_direct(a,b,t,v,h,e)
        for arm,tag,covered in diagnose(x,t,y,z,u,v,k[2],e,h):
            r=restoration[k,arm,tag]
            assert covered==int(r['all_explained'])
            diag.append(dict(**record(k,d),arm=arm,layout=tag,coverage=covered))
        for axis,tag in zip(channels,tags):
            i=list(axis)
            lo=a[i][:,ok];hi=b[i][:,ok];truth=y[i,None]
            masks=[(l<=val,r>=val)for l,r,val in zip(lo,hi,truth)]
            corners=[''.join('LH'[p]for p in sign) for sign in itertools.product(range(2),repeat=len(axis))
                     if not np.logical_and.reduce([masks[j][p]for j,p in enumerate(sign)]).any()]
            if not np.any(ok):state='No target'
            elif not all(l.any()and r.any()for l,r in masks):state='Single'
            elif corners:state='Joint'
            elif np.any(((lo<=truth)&(hi>=truth)).all(axis=0)):state='Fixed'
            else:state='Switch'
            cov=int(rg.direct(lo,hi,y[i],h[i],e))
            pc=int(precise[axis])
            r=base[k,tag];z0=original[k,tag]
            assert state==z0['state']and int(r['target_candidates'])==int(ok.sum())
            assert (cov,pc,cov*pc)==tuple(int(r['fitted1_'+c])for c in ['covers','precise','joint'])
            out.append(dict(**record(k,d),layout=tag,candidates=ok.sum(),state=state,missing=' '.join(corners),
                            coverage=cov,precision=pc,joint=cov*pc))
    save(root/'results/grid.csv',out)
    save(root/'results/diagnostics.csv',diag)
    print('Grid',len(out),'diagnostics',len(diag),'pair failures',Counter((r['mesh_m'],r['state'])for r in out if r['layout']=='2.5+6'and not r['coverage']))
    print('After expansion',Counter((r['mesh_m'],r['arm'])for r in diag if r['layout']=='2.5+6'and not r['coverage']))
    return out
