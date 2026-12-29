from pathlib import Path
import sys, csv, hashlib
import numpy as np
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home/'input/stage1'))
from verify_pilot import load_inputs,scans,mini,tick,R,E,IM,MOD

def run():
    raw,t,labels=load_inputs()
    rows=[]
    for axis,im,n in sorted(labels,key=lambda q:(q[0],IM.index(q[1]),q[2])):
        X=[np.asarray(raw[(axis,im,n),m],np.int64) for m in MOD]
        cuts=[t[axis,'DS2',m] for m in MOD]
        full=int(all(len(xx)==50 for xx in X))
        for rad in (0,R,2*R,4*R,10*R,20*R):
            rows.append([axis,im,float(labels[axis,im,n][0]),full,tick(rad),tick(E),mini(*scans(X,cuts,rad,E))[0]])
    assert len(rows)==540
    target=home/'results/replay/threshold_sensitivity.csv'
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.with_suffix('.part').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow('axis IM level full radius_pp driftError_pp K'.split())
        w.writerows(rows)
    if target.exists():
        with target.open(encoding='utf-8-sig',newline='')as f:
            ref=list(csv.reader(f))[1:]
        assert len(ref)==len(rows)
        def canonical(data):
            return sorted((str(r[0]),str(r[1]),*(float(v) for v in r[2:])) for r in data)
        assert canonical(ref)==canonical(rows),'Disagreement with the existing threshold grid'
        target.with_suffix('.part').unlink()
    else:
        target.with_suffix('.part').replace(target)
    print('Recomputed',len(rows),'DS2 cells from',sum(map(len,raw.values())),'visible points')
if __name__=='__main__':run()
