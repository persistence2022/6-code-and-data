from pathlib import Path
from decimal import Decimal as F
import csv
here=Path(__file__).resolve().parent
with (here/'context'/'ground_motion_summary.csv').open(encoding='utf-8-sig',newline='') as f:
    desc=list(csv.DictReader(f))
t=[(F(r['pga_g']),F(r['sa_g']))for r in desc]
assert len(t)==50
vals=[]
with (here/'pilot_grid.csv').open(encoding='utf-8-sig',newline='') as f:
    for r in csv.DictReader(f):
        if r['stateID']!='2' or r['imID']!='2':continue
        z=F(r['level']); d=F('.005')
        lower=sum(z*max(0,p-d)>3*(sa+d)for p,sa in t)
        upper=sum(z*(p+d)>3*max(0,sa-d)for p,sa in t)
        nom=sum(z*p>3*sa for p,sa in t)
        n=[int(r[k])for k in ['nFB','nLSSI','nNPS']];k=int(r['K'])
        vals.append(['XY'[int(r['axisID'])-1],z,nom,lower,upper,50-lower,*n,
            *[max(0,i-(50-lower))for i in n],k,max(0,k-upper)])
assert len(vals)==20 and vals[-1][2:4]==[28,27]
with (here/'scale_cap.csv').open('w',newline='',encoding='utf-8-sig')as f:
    w=csv.writer(f)
    w.writerow(['axis','Sa4p5_g','PGAover3_nom','PGAover3_min','PGAover3_max','atMostUnderGlobalCap',
        'nFB','nLSSI','nNPS','excessFB','excessLSSI','excessNPS','K','deletionFloorUsingUpper'])
    w.writerows(vals)
print('Hypothetical global cap violated in cells',[(v[0],str(v[1]),v[9:12])for v in vals if max(v[9:12])>0])
