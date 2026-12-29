import csv,gzip,itertools
from fractions import Fraction as Q
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from corners import O,src,D,names,edges,levels,meshes,key,interval,load
from intervals import TICK,MOM
def save(file,rows):
    file.parent.mkdir(exist_ok=True,parents=True)
    with file.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def q(r):return Q(float(r))
def parameters():
    a,=[z for z in load(src/'all/selection.csv') if z['layout']=='6'and z['chosen']=='1']
    e=0.5*(float(a['min_high_pct'])/100)
    h=0.1*float(a['scale_MNm'])
    assert e*100==float(a['setting_pct']) and e*h*1000==float(a['floor_kNm'])
    assert Q(e)==Q(8807841655040739,36893488147419103232) and Q(h)==Q(1428636760092811,2251799813685248)
    return Q(e),Q(h)
def decisions(cases):
    a=defaultdict(dict)
    for folder in ('joint/all','interior_test/all'):
        for r in load(O/folder/'decisions.csv'):
            k=key(r)
            if k not in cases:continue
            j=D.index(format(float(r['depth_m']),'g'))
            assert j not in a[k]and r['group']!='development'
            a[k][j]=r
    assert set(a)==set(cases)and all(len(z)==4 for z in a.values())
    for z in a.values():
        assert len({(r['station'],r['target_margin'],r['target'])for r in z.values()})==1
    return a
def record(k,d):return dict(mesh_m=k[0],event=k[1],station=d[k][0]['station'],b_m=k[2])
