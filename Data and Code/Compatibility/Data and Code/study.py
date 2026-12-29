from pathlib import Path
import argparse,sys,subprocess,os,shutil
sys.dont_write_bytecode=True
for key0 in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key0]='1'
import numpy as np
import corners,intervals,grid,choices,continuous,recovery
from domains import O,src,names,edges,meshes,levels,D,MOM,TICK,Q,parameters,load,key,interval,save,decisions,record
def tests():
    recovery.unit()
    corners.selftest()
    intervals.check_masks()
    y=np.array([2.,2.]);h=np.array([1.,1.])
    a=np.array([[1.,3.],[1.,3.]])
    assert all(grid.rg.direct(a[i:i+1],a[i:i+1],y[i:i+1],h[i:i+1],0.5,True)for i in [0,1])
    assert not grid.rg.direct(a,a,y,h,.5,True)
    assert grid.rg.direct(np.c_[a,y],np.c_[a,y],y,h,.5,True)
    assert grid.rg.direct(np.c_[a,y],np.c_[a,y],y,h,0.)
    assert grid.rg.scalar(a[0],a[0],2.,1.)==1/3
    assert parameters()[0]>0

def widths(root,d,groups):
    e,h=parameters()
    ref={(key(r),r['side']):r for r in load(src/'selection_bound/corners.csv')if key(r)in d}
    den=1<<56
    gaps={}
    for r in load(src/'selection_bound/signals.csv.gz'):
        k=key(r)
        if k not in d or r['start']==r['end'] or groups[k]['LLHH']:continue
        y,u=choices.data(k,d)
        a,b,w=choices.windows(r,y,u,e,h,False)
        z=[m[0]+1 if j<2 else 1-m[1] for j,m in enumerate(w)]
        bound=min(max(z[i],z[j])for i,j in edges)
        gaps[k]=min(gaps.get(k,bound),bound)
    result=[]
    for k,mask in groups.items():
        for side,outcome in mask.items():
            r=ref[k,side]
            assert outcome.bit_count()==int(r['not_excluded']) and int(not outcome)==int(r['excluded'])
        if mask['LLHH']:continue
        r=ref[k,'LLHH']
        assert k[2]=='5'and gaps[k]>0
        t=(gaps[k]*den).__floor__()
        assert t==int(r['gap_units'])
        fraction=min(Q(1),Q(t,2*den))
        assert float(fraction)==float(r['box_halfwidth_fraction'])
        result.append(dict(**record(k,d),side='LLHH',safe_inward_pct=float(fraction*100)))
    if result:save(root/'results/excluded_widths.csv',result)
    print('Corner masks',len(ref),'simultaneous LLHH exclusions',len(result))

def analyse(root,pilot):
    groups,direct=corners.calculate(root,pilot)
    d=decisions(groups)
    recovery.analyse(root,d,pilot)
    widths(root,d,groups)
    cal,lib=grid.data(groups,d)
    result=grid.discrete(root,groups,d,lib)
    grid.calibrate(groups,d,cal,lib,root,pilot)
    branch=continuous.continuous(root,groups,d)
    event=choices.compare(root,groups,d,result,branch,pilot)
    choices.menus(root,groups,direct,d,event,pilot)

def main():
    here=Path(__file__).resolve().parent
    if not __debug__:raise RuntimeError('Use an interpreter with assertions enabled')
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--test',action='store_true')
    group.add_argument('--example',action='store_true')
    p.add_argument('--figures',action='store_true')
    p.add_argument('--emf',action='store_true')
    a=p.parse_args()
    if a.test:
        tests();return
    if not a.output:p.error('Provide an output folder')
    if a.example and (a.figures or a.emf):p.error('Figures require the full dataset')
    root=a.output.resolve()
    if root.is_relative_to(here.parent) or (root.exists() and (not root.is_dir() or any(root.iterdir()))):
        p.error('Use a new or empty folder outside the source tree')
    if a.emf and sys.platform!='win32':p.error('EMF requires Windows GDI')
    root.mkdir(parents=True,exist_ok=True)
    analyse(root,a.example)
    if a.example:return
    command=[sys.executable,'-B','-u','-X','utf8']
    if a.figures or a.emf:
        target=root/'artwork'
        subprocess.run(command+[str(here/'rebuild.py'),str(target)]+(['--emf']if a.emf else []),check=True)
        for p in (target/'Tables').glob('*.csv'):shutil.copyfile(p,root/'Tables'/p.name)
    else:subprocess.run(command+[str(here/'tables.py'),str(root/'Tables')],check=True)
if __name__=='__main__':main()
