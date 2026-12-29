from pathlib import Path
import math,sys,csv,hashlib,json,statistics
home=Path(__file__).resolve().parent;out=home/'results';main=home/'production/results/main'
folder=home.parent/'Tables'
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
    A=[];data=rows(main/'energy_pairs.csv')
    for fam in ['75','80']:
        g=[q for q in data if q['family']==fam]
        assert len(g)==78
        r=next(q for q in g if q['low_m']=='5'and q['high_m']=='8')
        v=next(q for q in rows(main/'identity.csv')if q['family']==fam)
        z=[q for q in rows(main/'directional.csv')if q['family']==fam]
        assert len(z)==181 and abs(float(v['peak_bound_MNm'])-float(r['peak_gap_MNm']))<1e-9
        h=next(q for q in rows(out/'geometry/all/bounds.csv')if q['family']==fam and q['b1']=='5' and q['b2']=='8')
        assert max(abs(float(e['peak5'])-float(e['peak8']))for e in z)<=float(h['peak_MNm'])+1e-9
        assert max(float(e['minimax_pct'])for e in z)<=float(h['radius_pct'])+1e-9
        A.append([int(fam)/100,r['depth_m'],r['peak_gap_MNm'],r['unit_u_m'],1000*float(r['unit_beta_rad']),h['peak_MNm'],h['radius_pct']])
    save('2','coupling z_m section_gap_MNm translation_m rotation_mrad peak_gap_MNm minimax_pct',A)
if __name__=='__main__':run()
