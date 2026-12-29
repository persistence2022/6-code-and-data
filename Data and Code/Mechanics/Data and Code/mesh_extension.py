from pathlib import Path
import sys,os,time,gc,json,hashlib
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root/'src'))
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
from base import *
import frame,transient
def main():
    dest=root/'results'/'finer_mesh';dest.mkdir(exist_ok=True,parents=True)
    key=hashlib.sha256((identity()['key']+filehash(__file__)).encode()).hexdigest()
    obs=[read_motion(r) for r in getmotions().itertuples()if r.event in CFG['check_seeds']]
    assert len(obs)==3 and all(m[0]['split']=='development' for m in obs)
    allrows=[];cc=[];meta=[];summary=[]
    print('Start',stamp(),key,flush=True)
    for label in ('P80d5','P80d8','K80','Fix','Head'):
        for n in [8,12,16]:
            path=dest/f'{label}_n{n}.json'
            if path.exists() and load_json(path)['key']==key:
                dd=load_json(path)
            else:
                start=time.perf_counter()
                f=frame.solve_structure(label,CFG,nf=n)
                dd=dict(key=key,model=f['meta'],records=[],crossings=[])
                for m,g in obs:
                    r,c,_,_,_=transient.transient(f,m,g,'Y',CFG['damping'],light=True)
                    dd['records'].append(dict(r,nf=n));dd['crossings'].extend(dict(z,nf=n) for z in c)
                dd['seconds']=time.perf_counter()-start
                del f;gc.collect()
                path.write_text(json.dumps(dd,default=lambda x:x.item()),encoding='utf8')
            print(stamp(),label,n,round(dd['seconds'],2),flush=True)
            allrows.extend(dd['records']);cc.extend(dd['crossings']);meta.append(dd['model'])
    d=output(dest/'finer.csv',allrows);z=output(dest/'passage.csv',cc);output(dest/'systems.csv',meta)
    for (label,event),x in d.groupby(['model','event']):
        x=x.set_index('nf');y=z[(z.event==event)&(z.model==label)]
        for a,b in [(8,12),(12,16),(8,16)]:
            r=dict(model=label,event=event,low=a,high=b,same_member=bool(x.loc[a].member==x.loc[b].member and x.loc[a].end==x.loc[b].end))
            for item in ['D','J','peak_MPa','critical_g','bending_pile_MNm']:
                r[item+'_pct']=100*(x.loc[a,item]/x.loc[b,item]-1)
            c=y[y.nf==a].reset_index(drop=True);f=y[y.nf==b].reset_index(drop=True)
            assert (c.level_g==f.level_g).all()
            r.update(n=len(c),fine_hits=f.above.sum(),class_changes=(f.above!=c.above).sum(),
                end_changes=((f.member!=c.member)|(f.end!=c.end)).sum(),
                max_time_shift_s=abs(f.first_s-c.first_s).max(),
                shifts_over_two_steps=(abs(f.first_s-c.first_s)>.01000001).sum())
            summary.append(r)
    s=output(dest/'comparison.csv',summary)
    print('End',stamp(),s.groupby(['low','high'])[['D_pct','J_pct','peak_MPa_pct','bending_pile_MNm_pct']].agg(lambda z:abs(z).max()))
    dump_json(dest/'completed.json',dict(key=key,runs=len(d),complete=True,time=stamp()))
if __name__=='__main__':main()
