from pathlib import Path
import math,sys,csv,hashlib,json,statistics
home=Path(__file__).resolve().parent;out=home/'results';main=home/'production/results/main'
folder=home/'table_data'
def rows(path):
    with path.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def save(name,fields,data):
    with (folder/('Table'+name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(fields.split())
        for r in data:
            assert len(r)==len(fields.split())
            w.writerow(r)
def run():
    folder.mkdir(exist_ok=True)
    cfg=json.loads((home/'config.json').read_text(encoding='utf8'))
    r=rows(main/'motions.csv')+rows(out/'dates/motions.csv')+rows(out/'new/motions.csv')
    assert len(r)==len(set(x['event']for x in r))==len(set(x['sha256']for x in r))==59
    assert len(set(x['station']for x in r))==51
    A=[]
    for group in ['development','evaluation','earlier','later','new']:
        g=[x for x in r if x['split']==group]
        first=min(x['event_date']for x in g);last=max(x['event_date']for x in g)
        p=[float(x['pga_g'])for x in g]
        A.append([group,first,last,len(g),len(set(x['station']for x in g)),min(p),statistics.median(p),max(p)])
    save('S3','group first last n stations min_g median_g max_g',A)
    A=[]
    for name in ['75','80']:
        q=next(r for r in rows(main/'impedance.csv')if r['family']==name and r['f_Hz']=='0')
        for r in rows(main/'profiles.csv'):
            if r['family']==name and r['interface_m']in ('5','8'):
                A.append([int(name)/100,r['interface_m'],r['k1'],r['k2'],r['k3'],q['k11'],q['k12'],q['k22']])
    save('S4','coupling b_m k1_MN_m2 k2_MN_m2 k3_MN_m2 K11_MN_m K12_MN K22_MNm',A)
    A=[]
    v=rows(out/'validation/convergence.csv')
    keys=['D','J','peak_MPa','bending_pile_MNm']
    for lo,hi,tag in [('nf1','base','1 to 2'),('base','nf4','2 to 4'),('nf4','nf8','4 to 8')]:
        r=next(e for e in v if e['coarse']==lo and e['fine']==hi)
        A.append(['Member',tag,r['n'],*[r[k+'_max_pct']for k in keys]])
    for i,j in [(8,12),(12,16)]:
        g=[r for r in rows(out/'finer_mesh/comparison.csv')if int(r['low'])==i and int(r['high'])==j]
        A.append(['Member',f'{i} to {j}',len(g),*[max(abs(float(r[k+'_pct']))for r in g if r[k+'_pct']!='') for k in keys]])
    for k,n,z in [('mesh_tower','Tower','2 to 4'),('mesh_pile','Pile','0.5 to 0.25'),('mode_cut','Cutoff','110 to 200'),('time_step','Step','2.5 to 1.25')]:
        r=next(e for e in v if e['study']==k and e['last']=='True')
        A.append([n,z,r['n'],*[r[m+'_max_pct']for m in keys]])
    save('S5','study change n D_pct J_pct stress_pct pile_pct',A)
    A=[]
    for axis in 'XY':
        for stage in ['DS1','DS2','DS3']:
            g=[q for q in rows(main/'legacy.csv')if q['axis']==axis and q['state']==stage]
            e=[q for q in g if q['full']=='1']
            A.append([axis,stage,len(g),len(e),sum(int(q['K'])>0 for q in e),sum(int(q['Kworst'])>0 for q in g),
                      max(int(q['K'])for q in g),max(int(q['noMiss'])for q in g)])
    save('S1','axis state n complete forced_complete upper_positive max_lower max_no_miss',A)
    A=[]
    for z in rows(out/'certificate/all/enclosures.csv'):
        if z['scope']=='continuous':
            A.append([int(z['family'])/100,round(1/float(z['step_m'])),z['gap_lower_MNm'],z['gap_upper_MNm'],
                      z['radius_lower_pct'],z['radius_upper_pct']])
    assert len(A)==8
    save('S6','eta per_m gap_lo gap_hi radius_lo radius_hi',A)
    A=[]
    for r in rows(out/'archive/axis.csv'):
        if r['state']=='DS1':continue
        A.append([r['axis'],r['state'],'All'if r['subset']=='all'else'Full',*[r[k]for k in 'cells max_local common common_pess no_miss_local no_miss_common no_miss_common_pess'.split()]])
    save('S2','axis state set groups local joint upper no_miss_local no_miss_joint worst_no_miss',A)
    A=[]
    for q in rows(out/'angle_refine/comparisons.csv'):
        A.append([q[k] for k in 'previous later n flips prior now M_min_pct_max M_min_pct_median D_max_abs_pct_max'.split()])
    save('S7','from to n flips before after max_min median_min max_drift',A)
    A=[]
    levels=rows(out/'frame_time/all/levels.csv')
    sim=rows(out/'temporal/all/critical.csv')
    for q in sim:
        d={t['subdivisions']:t for t in levels if t['event']==q['event']}
        assert len(d)==3
        t=d['16']
        A.append([q['station'],q['event'],q['M_min_pct_8'],q['M_min_pct_16'],d['12']['M_min_pct'],t['M_min_pct'],
                t['M_min_deg'],100*float(t['success_fraction_lo']),100*float(t['success_fraction_hi'])])
    assert len(A)==9
    save('S8','station event base finer n12 n16 angle_deg lower_pct upper_pct',sorted(A,key=lambda v:float(v[5])))

if __name__=='__main__':run()
