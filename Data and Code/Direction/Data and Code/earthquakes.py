import os, sys, json, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tempfile import TemporaryDirectory
from functools import lru_cache
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
for lib in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[lib]=str(json.loads((ROOT/'config.json').read_text())['cpu_blas'])
import numpy as np
import pandas as pd
import frame, transient
import direction as dr
import exchange as ex
from base import CFG, table, output
NEAR = ('2020p391429','2026p336037','2023p707798','1612426')
PROBE = ('2020p391429','2022p030948','2023p707798','2025p506857','1612426','2376455','2020p092995','2026p336037','2026p866048')
CUTS = (80,110,150,200)
RPZ='2023p707798'
WTMC='2016p858000'

@lru_cache(None)
def records():
    entries = dr.records()
    source = {row['event']:(folder,row) for folder,row in entries}
    assert len(source)==59 and len({row['sha256'] for folder,row in entries})==59
    return source

def getgroup(m):
    return 'dates' if m['split'] in ('earlier','later') else m['split']

def model(family,b,nf,ns,cut):
    f=frame.solve_structure(f'P{family}d{b}',CFG,nf=nf,ns=ns,cut=cut)
    assert 0<f['om'][-1]/(2*np.pi)<=cut*(1+1e-12)
    return f

def single_axis(spec):
    family,nf,ns,cut,events,axes,folder=spec
    fs=[model(family,b,nf,ns,cut) for b in (5,8)]
    rows=[]
    step=1/ns
    with TemporaryDirectory() as temporary:
        for event in events:
            m,g,_=dr.inputs(records()[event])
            for axis in axes:
                pieces=[]
                for b,f in zip((5,8),fs):
                    path=Path(temporary)/(str(b)+'.npz')
                    row=transient.transient(f,m,g,axis,CFG['damping'],tail=CFG['tail_s'],save=path,light=True)[0]
                    with np.load(path) as z:
                        moments=z['pile_depth_MNm']
                        h=z['head']
                        a,err=ex.recover(h,ex.kernels(family,step))
                        assert err<1.e-8 and moments.shape==(3,65*ns+1)
                        assert np.isclose(moments.max(),row['bending_pile_MNm'],rtol=1e-12)
                        assert np.isclose(z['pile_MNm'].max(),moments.max(),rtol=1e-12)
                        pieces.append((row,moments,a))
                        if (event,axis,family,nf,ns,cut)==(WTMC,'Y',80,8,2,110):
                            k=z['kinematic']
                            time=np.arange(k.shape[1])*float(z['dt_s'])
                            ix=(time>=67)&(time<=76)
                            traces=pd.DataFrame(dict(time_s=time[ix],tower=k[0,ix],distortion=k[2,ix],moment_MNm=z['pile_MNm'][ix]))
                            peaks=pd.DataFrame(moments.T,columns=['p16','p17','p18'])
                            peaks.insert(0,'depth_m',np.arange(len(peaks))*step)
                            output(folder/f'WTMC_history_{b}.csv',traces)
                            output(folder/f'WTMC_depth_{b}.csv',peaks)
                D=np.array([v[0]['D'] for v in pieces])
                J=np.array([v[0]['J'] for v in pieces])
                for interval in sorted({step,.5}):
                    stride=round(interval*ns)
                    y=np.stack([v[1][:,::stride] for v in pieces])
                    crossed=np.stack([v[2][:,:,::stride] for v in pieces],axis=1)
                    full=y.max(axis=(1,2))
                    recovered=crossed.max(axis=(2,3))
                    drift=100*(D[0]/D[1]-1)
                    pile=100*(full[0]/full[1]-1)
                    row=dict(event=event,station=m['station'],group=getgroup(m),axis=axis,family=family,nf=nf,cut=cut,
                             mesh_m=step,depth_grid_m=interval,drift_pct=drift,pile_pct=pile,screen=abs(drift)<=1 and abs(pile)>5,
                             **ex.decompose(full,recovered))
                    for i,b in enumerate((5,8)):
                        row[f'D{b}']=D[i]
                        row[f'J{b}']=J[i]
                        row[f'dynamic{b}_MNm']=full[i]
                        p,q=np.unravel_index(y[i].argmax(),y[i].shape)
                        row[f'peak{b}_pile']=16+p
                        row[f'peak{b}_m']=q*interval
                        for j,d in enumerate((5,8)):
                            row[f'M{b}{d}_MNm']=recovered[i,j]
                    rows.append(row)
                print('Single',family,nf,ns,cut,event,axis,flush=True)
    return rows

def paired(spec):
    nf,ns,cut,b,events=spec
    f=model(80,b,nf,ns,cut)
    all_data=[]
    for key in events:
        item=records()[key]
        info=dr.solve(f,item,ns)
        info.update(nf=nf,ns=ns,cut=cut,b=b,meta=f['meta'])
        if (nf,ns,cut)==(16,8,110) and key in NEAR:
            independent=dr.compute(f,dr.inputs(item),ns,True)
            for channel,pair in zip(info['data'],independent['records']):
                a=tuple(map(np.asarray,channel['initial']))
                q=tuple(map(np.asarray,pair))
                t=np.unique(np.r_[a[0],q[0],np.arange(3601)*np.pi/1800])
                error=np.max(np.abs(dr.ae.eval2(a,t)/dr.ae.eval2(q,t)-1))
                assert error<1e-8 and independent['direct']<1e-8
                channel.update(relerr=error,direct=independent['direct'])
        all_data.append(info)
        print('Rotation',nf,ns,cut,b,key,flush=True)
    return all_data

def write_pairs(data,folder):
    results=[];angles=[];harmonics=[];checks=[];samples=[]
    for key in sorted(data):
        nf,ns,cut=key
        for v,w in zip(data[key][5],data[key][8],strict=True):
            tags=dict(event=v['event'],station=v['station'],group=getgroup(v),nf=nf,ns=ns,cut=cut,pile_m=1/ns)
            vals,sectors,diagnostics=dr.extract(v,w)
            results.append(dict(**tags,**vals))
            raw=[tuple(map(np.asarray,ch['initial'])) for rec in (v,w) for ch in rec['data']]
            sampled,_=dr.ae.analyse(raw[0],raw[2],raw[1],raw[3])
            samples.append(dict(**tags,real_sampled=sampled['M_min_pct'],refined=vals['M_min_pct']))
            angles.extend(dict(**tags,from_deg=a,to_deg=b,interior_pass=int(ok)) for a,b,ok in sectors)
            checks.extend(dict(**tags,**k) for k in diagnostics)
            for s in (v,w):
                for channel in s['data']:
                    edges,coefs=channel['envelope']
                    for lo,hi,(a,c,d) in zip(edges[:-1],edges[1:],coefs,strict=True):
                        harmonics.append(dict(**tags,b_m=s['b'],channel=channel['name'],from_deg=np.rad2deg(lo)/2,to_deg=np.rad2deg(hi)/2,a=a,b=c,c=d))
    output(folder/'directional_peaks.csv',results)
    output(folder/'directional_arcs.csv',angles)
    output(folder/'active_harmonics.csv',harmonics)
    output(folder/'modal_properties.csv',checks)
    output(folder/'time_sampling.csv',samples)
    common=intersections(pd.DataFrame(results),pd.DataFrame(angles))
    if common:
        output(folder/'intersection.csv',common)

def intersections(z,arcs):
    y=z[(z.nf==16)&(z.ns==8)]
    output_rows=[]
    for event,q in y.groupby('event'):
        rows=q.sort_values('cut')
        if tuple(rows.cut)!=CUTS:
            continue
        sets=[]
        for cut in CUTS:
            s=arcs[(arcs.event==event)&(arcs.nf==16)&(arcs.ns==8)&(arcs.cut==cut)].sort_values('from_deg')
            sets.append((np.r_[s.from_deg,s.to_deg.iat[-1]],s.interior_pass.to_numpy(int)))
        edges,bits,weights,nominal=dr.overlay(sets)
        np.testing.assert_allclose(weights@bits,rows.success_fraction,rtol=0.,atol=2.e-12)
        bounds=dr.enclose(nominal,weights@bits,rows.success_fraction_lo.to_numpy(),rows.success_fraction_hi.to_numpy())
        output_rows.append(dict(event=event,station=rows.station.iat[0],group=rows.group.iat[0],**bounds))
    return output_rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['single','sensitivity','rotations','critical','mesh','resolution','all','test'])
    p.add_argument('destination',type=Path)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    if not __debug__:
        raise ValueError('Assertions are required')
    if args.destination.resolve().is_relative_to(ROOT.parent):
        raise ValueError('Choose a separate output folder')
    folder=args.destination.resolve()
    if folder.is_dir() and any(folder.iterdir()):
        raise ValueError('Use a new or empty destination')
    folder.mkdir(exist_ok=True,parents=True)
    params=records()
    base=list(params)
    early=[k for k in params if params[k][0]==ROOT/'input']
    assert len(early)==25
    if args.task=='test':
        dr.ae.test()
        dr.te.test()
        return
    work=[];pairs=[]
    if args.task in ('sensitivity','all'):
        for nf,ns,cut in [(8,2,110),(8,4,110),(16,2,110),(16,4,110),(16,8,110),(16,8,80),(16,8,150),(16,8,200)]:
            work.append((single_axis,(75,nf,ns,cut,[RPZ],'Y',folder)))
    if args.task in ('mesh','all'):
        for fam in (75,80):
            work.append((single_axis,(fam,16,2,110,early,'Y',folder)))
    if args.task in ('single','all'):
        for fam,ns,events,axes in [(80,2,base,'Y'),(80,2,early,'X'),(75,2,early,'XY'),(80,4,base,'Y')]:
            work.append((single_axis,(fam,8,ns,110,events,axes,folder)))
    if args.task in ('critical','rotations','all'):
        small=args.task=='critical'
        for nf,cut in [(16,110),(16,80),(16,150),(16,200),(8,110),(12,110)]:
            selected=NEAR if small else base
            if nf==12:
                if args.task=='all':
                    continue
                selected=('2026p336037',)
            for b in (5,8):
                work.append((paired,(nf,8,cut,b,selected)))
    if args.task in ('resolution','all'):
        for nf,ns,cut,events in [(12,8,110,PROBE),(16,16,110,PROBE),(16,16,200,NEAR)]:
            for b in (5,8):
                work.append((paired,(nf,ns,cut,b,events)))
    entries=[];pairs={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks={pool.submit(fn,spec):(fn,spec) for fn,spec in work}
        for job in as_completed(tasks):
            fn,spec=tasks[job]
            data=job.result()
            if fn==single_axis:
                family,nf,ns,cut,events,axes,_=spec
                tag='sensitivity' if len(events)==1 else ('mesh' if nf==16 else 'single')
                output(folder/f'{tag}_{family}_{nf}_{ns}_{cut}_{axes}.csv',data)
                if tag=='single':
                    entries.extend(data)
            else:
                nf,ns,cut,b,_=spec
                pairs.setdefault((nf,ns,cut),{})[b]=data
    if entries:
        assert len(entries)==252
        output(folder/'single_axis.csv',pd.DataFrame(entries).sort_values(['axis','family','mesh_m','depth_grid_m','event']))
    if pairs:
        write_pairs(pairs,folder)
if __name__=='__main__':
    main()
