import sys,os,time,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'));sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
from base import *
import frame,transient
from study import configure
def run():
    key=hashlib.sha256((configure()['key']+filehash(__file__)).encode()).hexdigest()
    dest=ROOT/'results'/'positive_checks';dest.mkdir(exist_ok=True,parents=True)
    select=['2013p124917','2013p944608']
    obs=[read_motion(t)for t in getmotions().itertuples()if t.event in select]
    assert len(obs)==2 and all(r['split']=='development'for r,_ in obs)
    cc=[];rr=[]
    for model in ['P80d5','P80d8','K80','Fix','Head']:
        for n in (8,12):
            path=dest/(model+'_'+str(n)+'.json')
            if path.exists()and load_json(path)['key']==key:d=load_json(path)
            else:
                f=frame.solve_structure(model,CFG,nf=n);d=dict(key=key,passes=[],peak=[])
                for div in [1,2,4] if n==8 else [1]:
                    for meta,g in obs:
                        a,b,_,_,_=transient.transient(f,meta,g,'Y',div=div,light=True,skiprecover=True)
                        d['peak'].append(dict(a,nf=n,div=div));d['passes'].extend(dict(s,nf=n,div=div)for s in b)
                path.write_text(json.dumps(d,default=lambda r:r.item()),encoding='utf8')
            cc.extend(d['passes']);rr.extend(d['peak']);print(stamp(),model,n,flush=True)
    z=output(dest/'crossings.csv',cc)
    output(dest/'peak.csv',rr);rows=[]
    for (event,m,o,pga),df in z.groupby(['event','model','original','level_g']):
        q=df.set_index(['nf','div'])
        for name,a,b in [('mesh',(8,1),(12,1)),('half',(8,1),(8,2)),('quarter',(8,2),(8,4))]:
            i,j=q.loc[a],q.loc[b]
            loc=i.member==j.member and i.end==j.end
            delta=abs(i.first_s-j.first_s)if j.above and i.above else np.nan
            rows.append(dict(event=event,model=m,original=o,pga_g=pga,test=name,coarse_cross=i.above,fine_cross=j.above,
                coarse_t=i.first_s,fine_t=j.first_s,delta_s=delta,dt_fine=.005/b[1],same_end=loc,coarse_id=i.member,fine_id=j.member,
                ok=(i.above==j.above and loc and (j.above==0 or delta<=.010/b[1]+1.e-10))))
    out=output(dest/'assessment.csv',rows)
    print(out.groupby('test').agg({'ok':['size','sum'],'fine_cross':'sum','delta_s':'max','same_end':'sum'}))
    dump_json(dest/'completed.json',dict(key=key,finished=stamp(),runs=len(rr),checked=len(rows)))
if __name__=='__main__':run()
