from pathlib import Path
import csv,math,sys
home=Path(__file__).resolve().parent
out=home/'input'
folder=Path(sys.argv[1])
folder.mkdir(exist_ok=True,parents=True)
def rows(path):
    with path.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def save(name,fields,data):
    with (folder/('Table'+name+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(fields.split())
        for r in data:
            assert len(r)==len(fields.split())
            w.writerow(r)
def run():
    v=out/'turning/all'
    h=rows(v/'summary.csv')
    A=[]
    for r in sorted(h,key=lambda r:(r['target'],-float(r['mesh_m']),-float(r['spacing_m']))):
        A.append([r['mesh_m'],r['spacing_m'],'All'if r['target']=='any'else 'Pair',*[r[k]for k in
            'events rise lock_positive flips new_section median_change median_locked median_gain max_endpoint_pct'.split()]])
    save('S21','mesh sections piles n rise locked flipped moved full lock gain excess',A)
    v=out/'bands/span'
    A=[];d=rows(v/'extrema.csv')
    assert len(d)==236
    for a in rows(v/'summary.csv'):
        s=[r for r in d if r['cut']==a['cut']]
        assert len(s)==59
        A.append([a[k]for k in 'cut events all_count partial ambiguous minimum max_drift_bound min_separate'.split()]+[
            min(float(r['M_min_pct_lo'])for r in s),100*min(float(r['success_fraction_lo'])for r in s),
            min(s,key=lambda t:float(t['M_min_pct']))['station']])
    save('S22','Hz n all mixed unresolved minimum max_drift separate lower fraction station',A)
    v=out/'paired_sensors'
    A=[]
    d=rows(v/'all/summary.csv')
    for w in rows(v/'all/selection.csv'):
        a={r['rule']:r for r in d if r['layout']==w['layout'] and float(r['mesh_m'])==.5 and r['group']=='nondev'}
        assert len(a)==4
        z=a['fitted1']
        A.append([w['layout'],w['min_high_pct'],z['events'],z['precise'],z['covers'],z['both'],
                  a['fitted2']['both'],a['tight']['both'],a['nominal']['both'],z['feasible']])
    save('S23','depths cutoff_pct n precise cover both pairset tight nominal feasible',A)
    A=[]
    d=[r for r in rows(v/'policy/summary.csv') if r['group']=='nondev']
    for r in sorted(d,key=lambda r:(r['unit'],-float(r['mesh_m']),('2.5','6','2.5+6').index(r['layout']))):
        A.append([r[k]for k in 'n mesh_m layout guaranteed any_empty every every_good uncovered_issue any_error max_error_pct'.split()])
    assert len(A)==12
    save('S24','n mesh depths guaranteed empty every accurate outside unsafe maximum',A)

    s=v/'influence'
    A=[]
    groups=rows(s/'station_summary.csv')
    assert len(groups)==32
    for r in groups:
        if r['setting']!='1' or r['comparison']!='selected':continue
        d={(m['comparison'],m['setting']):m for m in groups if m['omitted']==r['omitted']}
        f=d['fixed','1'];g=d['selected','2']
        assert r['n']=='50' and f['single']=='6' and r['pair']==f['pair']=='2.5+6'
        A.append([r[k]for k in ['omitted','single','e_ppm','single_joint','pair_joint','only_single','only_pair']]+[
            f['single_joint'],g['e_ppm'],g['single_joint'],g['pair_joint']])
    assert len(A)==8
    save('S25','omitted single e1 single_pass pair_pass single_only pair_only six_pass e2 single_alt pair_alt',A)


    A=[]
    for r in rows(v/'policy/cases.csv'):
        if not int(r['some']):continue
        l,u,z,q,rad,err=[float(r[n])for n in ['lo','hi','target','worst_estimate','predicted_pct','max_error_pct']]
        assert 0<l<=u and z>0
        rho=(u-l)/(u+l)
        assert math.isclose(q,2*l*u/(l+u),rel_tol=4e-14)
        assert abs(rad-100*rho)<4e-12 and abs(abs(q/z-1)*100-err)<4e-12
        if l<=z<=u:
            assert err<=rad+4e-12 and not int(r['any_error'])
            continue
        d=max(l-z,z-u)/z
        factor=(1+rho if z<l else 1-rho)
        limit=(.01-rho)/factor
        assert abs(100*(rho+factor*d)-err)<4e-12
        assert int(r['any_error'])==int(d>limit)
        if d>limit:
            A.append([r[k]for k in ['mesh_m','event','station','b_m','layout']]+[z,l,u,q,rad,100*d,100*limit,err])
    assert len(A)==6
    save('S26','mesh event station b_m layout target lower upper estimate radius_pct miss_pct allowed_pct error_pct',
         sorted(A,key=lambda r:(-float(r[0]),r[2],len(r[4]))))

if __name__=='__main__':run()
