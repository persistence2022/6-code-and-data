import cache_guard
import sys,os,itertools,hashlib,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'src'))
sys.dont_write_bytecode=True
from base import *
import frame,transient,pile
from scipy import linalg
import psutil
V=ROOT/'results'/'validation'
def make_cache_key():
    return hashlib.sha256((identity()['key']+filehash(Path(__file__))).encode()).hexdigest()
def cases():

    yield 'base',{}
    for label,variants in [('nf',[1,4,8]),('nt',[2,4]),('ns',[1,4]),('cut',[55,200]),
                           ('div',[2,4]),('zeta',[.01,.05]),('tm',[.9,1.1]),('project',[True])]:
        for v in variants:yield label+str(v),{label:v}
def run():
    V.mkdir(exist_ok=True,parents=True);key=make_cache_key();start=time.perf_counter()
    from tempfile import gettempdir
    cache=Path(gettempdir())/'validation'/key; cache.mkdir(parents=True,exist_ok=True)
    eqs=CFG['check_seeds'];motions=[read_motion(r)for r in getmotions().itertuples()if r.event in eqs]
    print('Validation',stamp(),key,flush=True)
    assert len(motions)==3 and all(m[0]['split']=='development'for m in motions)
    rows=[];first=[];meta=[];cost=[]
    for label in ['P80d5','P80d8','K80']:
        for case,options in cases():
            if label=='K80' and case.startswith('ns'):continue
            if label=='P80d8' and (case.startswith(('tm','project'))):continue
            target=cache/(label+'_'+case+'.json')
            if cache_guard.signed(target,key):
                obj=load_json(target)
            else:
                zeta=options.pop('zeta',CFG['damping']);div=options.pop('div',1)
                t=time.perf_counter(); f=frame.solve_structure(label,CFG,**options)
                obj=[[],[],dict(f['meta'],case=case),[]]
                for ev,g in motions:
                    r,c,_,_,stats=transient.transient(f,ev,g,'Y',zeta,div,save=None,light=True)
                    obj[0].append(dict(r,case=case));obj[1].extend(dict(y,case=case)for y in c);obj[3].append(dict(stats,case=case))
                del f;gc.collect()
                print(stamp(),label,case,round(time.perf_counter()-t,1),'s',flush=True)
                s=json.dumps(obj,default=lambda x:x.item())
                new=target.with_suffix('.part');new.write_text(s);new.replace(target);cache_guard.attach(target,key)
            rows.extend(obj[0]);first.extend(obj[1]);meta.append(obj[2]);cost.extend(obj[3])
    d=output(V/'sensitivity.csv',rows)
    c=output(V/'validation_crossings.csv',first);output(V/'matrices.csv',meta);output(V/'timing.csv',cost)
    pairs={'mesh_jacket':['nf1','base','nf4','nf8'],'mesh_tower':['base','nt2','nt4'],
           'mesh_pile':['ns1','base','ns4'],'time_step':['base','div2','div4'],'mode_cut':['cut55','base','cut200'],
           'damping':['zeta0.01','base','zeta0.05'],'top_mass':['tm0.9','base','tm1.1'],'projection':['base','projectTrue']}
    cmp=[];cw=[]
    for (eq,label),t in d.groupby(['event','model']):
        t=t.set_index('case')
        for attr,vv in pairs.items():
            for j,(co,fi) in enumerate(zip(vv,vv[1:])):
                if co not in t.index or fi not in t.index:continue
                u,v=t.loc[co],t.loc[fi]
                out=dict(model=label,event=eq,study=attr,coarse=co,fine=fi,last=(fi==vv[-1]))
                x=dict(out,same_peak_member=u.member==v.member and u.end==v.end)
                for k in ['D','R','J','peak_MPa','critical_g','bending_pile_MNm','mud_angle_rad']:
                    x[k+'_pct']=100*(u[k]/v[k]-1)
                x['peak_ok']=max(abs(x[k+'_pct']) for k in ('D','J','peak_MPa','bending_pile_MNm'))<1.
                cmp.append(x)
                dat=c[(c.event==eq)&(c.model==label)]
                for a,b in zip(dat[dat.case==co].itertuples(),dat[dat.case==fi].itertuples()):
                    assert a.level_g==b.level_g
                    delta=abs(a.first_s-b.first_s) if a.above and b.above else np.nan
                    consistent=a.above==b.above
                    loc=a.member==b.member and a.end==b.end
                    cw.append(dict(out,original=a.original,level_g=a.level_g,coarse_cross=a.above,fine_cross=b.above,
                        dt_s=v.dt_s,delta_s=delta,same_event=consistent,same_end=loc,within_two_steps=consistent and
                        loc and (not a.above or delta<=2*v.dt_s+1e-9)))
    e=output(V/'refinements.csv',cmp);p=output(V/'first_passage_refinement.csv',cw)
    groups=[]
    for (s,co,fi),g in e.groupby(['study','coarse','fine']):
        h=p[(p.study==s)&(p.coarse==co)&(p.fine==fi)]
        item=dict(study=s,coarse=co,fine=fi,n=len(g),last=bool(g['last'].iloc[0]),positive=int(h.fine_cross.sum()),
              peak_ok=g.peak_ok.sum(),switched=(~g.same_peak_member).sum(),calls=len(h),
              different=(~h.same_event).sum(),different_end=(~h.same_end).sum(),
              first_fail=(~h.within_two_steps).sum(),max_dt_s=h.delta_s.max())
        for k in ['D','J','peak_MPa','bending_pile_MNm','critical_g']:
            item[k+'_max_pct']=abs(g[k+'_pct']).max()
        groups.append(item)
    output(V/'convergence.csv',groups)
    dump_json(V/'completed.json',dict(key=key,finished=stamp(),elapsed_s=time.perf_counter()-start,
        runs=len(d),checks=len(e),history_comparisons=len(p)))
if __name__=='__main__':run()
