from pathlib import Path
import numpy as np
from itertools import combinations
import csv, argparse

home=Path(__file__).resolve().parent
def read(f):
    with f.open(encoding='utf-8-sig',newline='')as stream:return list(csv.DictReader(stream))
def emit(file,cols,s):
    with file.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(cols);w.writerows(s)

def screen(R,head,L,indices):


    X=L.T@head[:2];Y=L.T@head[2:]
    l1=(X*X).sum(axis=0)+(Y*Y).sum(axis=0)
    norm=np.sqrt(l1)
    aa=np.linalg.solve(L,R.T).T
    t0=np.flatnonzero(norm>=norm.max()*(1-1.e-13))
    at=(R@head[:2,t0])**2+(R@head[2:,t0])**2
    bound=np.sqrt(np.max(at))

    capacity=np.linalg.norm(aa,axis=1).max()
    mask=capacity*norm>=(1-1.e-10)*bound
    assert mask.any()
    worst=0.;depth=0;tt=0
    active=np.flatnonzero(mask)
    for start in range(0,len(active),1500):
        t=active[start:start+1500]
        u=head[:,t]
        val=(R@u[:2])**2+(R@u[2:])**2
        j,i=divmod(int(val.argmax()),len(t));v=val[j,i]
        if v>worst:worst=v;depth=j;tt=t[i]


    u,v=head[:,tt].reshape((2,2))
    x,y=R[depth]
    peak=float(np.sqrt((x*u[0]+y*u[1])**2+(x*v[0]+y*v[1])**2))
    assert abs(peak-float(np.sqrt(worst)))<2e-13*peak
    assert capacity*norm[~mask].max(initial=0.)<peak
    return peak,depth/8,int(indices[tt]),len(active),float(capacity*norm[~mask].max(initial=0.)),head[:,tt]

def main(series=None,out=None):
    truth=read(home/'input/event_peaks.csv')
    ref={(int(v['family']),v['event'],v['axis'],int(v['head']),float(v['b_m'])):v for v in truth}
    assert len(truth)==len(ref)==3900
    raw=np.loadtxt(home/'production/results/main/recovery.csv',skiprows=1,delimiter=',')
    rig=read(home/'results/certificate/all/constants.csv')
    data={};sel={};runs=[];answers={};errs=[];ratios=[]
    if not series:
        for a in read(home/'input/governing_samples.csv'):
            key=(int(a['family']),a['event'],a['axis'],int(a['head']))
            data.setdefault(key,[]).append((int(a['index']),[float(a[v]) for v in ('u1_m','beta1_rad','u2_m','beta2_rad')]))
    conditions=sorted(set(k[:3] for k in ref))
    assert len(conditions)==100 and len(set(v[1] for v in conditions))==25
    assert all({(f,ax)for f,e,ax in conditions if e==ev}=={(f,ax)for f in [75,80]for ax in 'XY'}for ev in set(k[1]for k in conditions))
    for count,(family,event,axis) in enumerate(conditions):
        r=next(q for q in rig if int(q['family'])==family)
        L=np.linalg.cholesky(np.array([[r['K11'],r['K12']],[r['K12'],r['K22']]],float))
        if series:
            with np.load(series/f'K{family}_{axis}_{event}.npz',allow_pickle=False)as d:
                full=d['head'];assert float(d['dt_s'])==0.005
            assert full.shape[0]==12 and np.isfinite(full).all()
        for p in range(3):
            key=(family,event,axis,16+p)
            if series:
                state=full[4*p:4*p+4];ids=np.arange(state.shape[1])
            else:
                ids=np.asarray([g[0] for g in data[key]]);state=np.array([g[1] for g in data[key]]).T
            groups=raw[raw[:,0]==family]
            for b in np.arange(5,8.125,.25):
                R=groups[groups[:,1]==b,-2:]
                assert R.shape==(521,2)
                peak,z,k,n,omax,w=screen(R,state,L,ids)
                v=ref[key+(b,)]
                de=abs(peak/float(v['peak_MNm'])-1)
                assert de<5.e-11 and z==float(v['depth_m']) and k==int(v['index']),(key,b,de,z,k)
                sel[key+(k,)]=w.tolist()
                runs.append([*key,b,len(ids),n,omax,peak,z,k,de])
                errs.append(de)
                h=key[:3]+(b,)
                answers[h]=max(peak,answers.get(h,0))
        if series and count%10==9:print('Head histories',count+1,flush=True)
    high=read(home/'results/geometry/all/histories.csv')
    for f in (75,80):
        share=[]
        for i,j in combinations(np.arange(5,8.125,.25),2):
            g=next(x for x in high if int(x['family'])==f and float(x['b1'])==i and float(x['b2'])==j and x['scope']=='assembly')
            vals=[]
            for cfg in conditions:
                if cfg[0]!=f:continue
                a,b=answers[cfg+(i,)],answers[cfg+(j,)]
                vals.append(100*abs(a-b)/(a+b))
            u=float(g['upper_radius_pct'])
            assert len(vals)==50 and abs(max(vals)-float(g['max_radius_pct']))<1.e-10 and max(vals)<u+1.e-9
            share.append(100*max(vals)/u)
            ratios.append([f,i,j,len(vals),max(vals),u,share[-1]])
        print('Family',f,'median percentage',np.median(share))
        assert round(float(np.median(share)),4)=={75:38.9804,80:86.1816}[f]
    if out:
        out.mkdir(exist_ok=True,parents=True)
        emit(out/'governing_samples.csv',['family','event','axis','head','index','u1_m','beta1_rad','u2_m','beta2_rad'],([*k,*sel[k]]for k in sorted(sel)))
        emit(out/'recovered_peaks.csv',['family','event','axis','head','b_m','time_samples','explicit_samples','omitted_upper_MNm','peak_MNm','depth_m','index','relative_error'],runs)
        emit(out/'fractions.csv',['family','b1','b2','cases','max_radius_pct','upper_radius_pct','percentage'],ratios)
    print('Peaks',len(runs),'governing states',len(sel),'largest relative difference',max(errs))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    parser=argparse.ArgumentParser()
    parser.add_argument('--series',type=Path,help='Folder holding the complete head histories')
    parser.add_argument('--output',type=Path)
    a=parser.parse_args()
    main(a.series,a.output)
