from pathlib import Path
import csv,sys,datetime as dt,collections,io
import acquire as a
from concurrent.futures import ThreadPoolExecutor
home=Path(__file__).resolve().parent
def screen(label,x,y):
    p=a.dest/'geonet'/(label+'.csv')
    if not p.exists():
        link=a.CAT.split('&startdate')[0]+'&startdate='+x+'&enddate='+y
        p.write_bytes(a.get(link)[0])
    train=[q for q in csv.DictReader((home/'input/selection.csv').read_text().splitlines())if q['filter']=='retained']
    base=[(r['event'],dt.date.fromisoformat(r['date'])) for r in train]
    allr=list(csv.DictReader(p.read_text(encoding='utf-8-sig').splitlines()))
    rows=[];original={}
    for r in sorted(allr,key=lambda r:(-float(r['magnitude']),r['publicid'])):
        e=r['publicid'];d=r['origintime'][:10];date=dt.date.fromisoformat(d)
        if not x<=d<y:stat='boundary'
        elif r['eventtype']!='earthquake':stat='type'
        else:
            match=next((k for k,z in base if abs((date-z).days)<=30),None)
            if match:stat='time-window '+match
            else:base.append((e,date));stat='retained'
        rows.append((r,stat))
    print(label,len(rows),'selected',sum(s=='retained' for r,s in rows))
    return [(k,l,label) for k,l in sorted(rows,key=lambda q:q[0]['origintime'])]
def extract(q):
    r,stat,label=q
    row=a.process((r,stat))
    row['split']=label
    if row['filter']=='retained' and row['rank']!=1:row['filter']='top record absent'
    return row
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Supply a new acquisition directory outside the distribution.')
    a.dest=Path(sys.argv[1]).resolve()
    if a.dest.is_relative_to(home.parent):raise ValueError('Use a separate acquisition directory')
    if a.dest.exists() and any(a.dest.iterdir()):raise FileExistsError('The acquisition directory must be empty')
    for n in ['motions','geonet']:(a.dest/n).mkdir(parents=True,exist_ok=True)
    cat=screen('earlier','2000-01-01','2013-01-01')+screen('later','2026-01-01','2026-12-01')
    with ThreadPoolExecutor(3) as pool: rows=list(pool.map(extract,cat))
    with (a.dest/'selection.csv').open('w',encoding='utf8',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        w.writeheader();w.writerows(rows)
    print(collections.Counter((x['split'],x['filter'].split(' ')[0]) for x in rows))
    if any('retrieval failed' in q['filter'] for q in rows):sys.exit(1)
