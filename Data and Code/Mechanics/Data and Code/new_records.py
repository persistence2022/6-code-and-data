import acquire as a
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import csv,io,sys,gzip,json,collections,re,zipfile,os,zlib
home=Path(__file__).resolve().parent
CAT='https://quakesearch.geonet.org.nz/csv?bbox=165,-48,180,-34&minmag=5.25&maxmag=5.75&startdate=2000-01-01&enddate=2026-12-01'
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,q):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in q for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(q)
def screen(root,fetch=False):
    cat=root/'geonet/catalogue.csv'
    if not cat.exists() and fetch:cat.write_bytes(a.get(CAT)[0])
    prev=rows(home/'input/selection.csv')+rows(home/'external/dates/selection.csv')
    used={s['event']for s in prev};old=[s for s in prev if s['filter']=='retained']
    assert len(old)==40
    occupied=[(r['event'],date.fromisoformat(r['date'])) for r in old]
    inventory=rows(cat);assert len(inventory)==len(set(r['publicid'] for r in inventory))
    people={s['station']:s['event']for s in old}
    result=[]
    for r in sorted(inventory,key=lambda x:(-float(x['magnitude']),x['publicid'])):
        name=r['publicid'];assert re.fullmatch('[0-9p]+',name)
        day=r['origintime'][:10];d=date.fromisoformat(day)
        row=dict(event=name,date=day,magnitude=r['magnitude'],catalogue_type=r['eventtype'],
            depth_km=r['depth'],latitude=r['latitude'],longitude=r['longitude'],split='new',filter='waveform candidate',duplicate='')
        result.append(row)
        if name in used:row['filter']='prior catalogue'
        elif r['eventtype']!='earthquake':row['filter']='type'
        elif not ('2000-01-01'<=day<'2026-12-01' and 5.25<=float(r['magnitude'])<5.75):row['filter']='boundary'
        else:
            match=next((e for e,z in occupied if abs((d-z).days)<=30),None)
            if match:row.update(filter='time window',duplicate=match)
            else:occupied.append((name,d))
    def summary(row):
        if row['filter']!='waveform candidate':return
        e=row['event'];pre='0000'if e.isdigit()else e[:4]
        path=root/'geonet'/(e+'.csv');key=f'id_prefix={pre}/{e}'
        link=a.URL+'summary-latest/'+key+'.summary.geocsv.csv'
        row.update(summary_url=link,archive=a.URL+'filtered-ts/'+key+'.filtered-ts.geocsv.csv.zip')
        if not path.exists() and fetch:
            data=a.get(link)[0]
            if data:path.write_bytes(data)
        if not path.exists():
            row['filter']='no summary';return
        data=path.read_bytes();row['summary_sha256']=a.sha(data)
        info=list(csv.reader(q for q in data.decode('utf-8-sig').splitlines()if q and not q.startswith('#')))
        assert info[0][13]=='PGA Horizontal 1' and all(r[0]==e for r in info[1:])
        rank=sorted([s for s in info[1:] if s[5]=='NZ' and s[13] and float(s[13])>0],key=lambda s:(-float(s[13]),s[6],s[7]))
        if not rank:row['filter']='no NZ horizontal';return
        site=rank[0]
        row.update(station=site[6],location=site[7],rank=1,pga1_mm_s2=site[13],distance_km=site[11],
                   site_lat=site[8],site_lon=site[9])
    with ThreadPoolExecutor(3)as pool:list(pool.map(summary,result))
    for row in result:
        if row['filter']!='waveform candidate':continue
        s=row['station']
        if s in people:
            row.update(filter='prior station' if people[s] in used else 'repeat station',duplicate=people[s])
        else:people[s]=row['event']
    return result
def acquire(root,row):
    if row['filter']!='waveform candidate':return
    e=row['event'];key=f"{e}_NZ_{row['station']}_{row['location']}"
    url=row['archive'];dest=root/'motions'/(e+'.csv.gz');j=root/'geonet'/(e+'.json')
    try:
        if dest.exists() and j.exists():
            m=json.loads(j.read_text(encoding='utf-8'))
            if m['summary_sha256']==row['summary_sha256'] and m['sha256']==a.sha(gzip.decompress(dest.read_bytes())):
                row.update(m);return
        try:
            with zipfile.ZipFile(a.RangeFile(url)) as z:
                names=sorted(n for n in z.namelist()if key in n and n.endswith('.csv'))
                if not names:row['filter']='top record absent';return
                n=names[0];info=z.getinfo(n)
                z.fp.seek(info.header_offset);z.fp.read(info.compress_size+512)
                x=z.read(n);crc=info.CRC
        except zipfile.BadZipFile:
            try:
                n,crc,x=a.recover_member(url,key);row['recovery']='local ZIP record'
            except OSError as exc:
                if 'Strongest component missing' not in str(exc):raise
                data=a.get(url)[0]
                if b'PK\x05\x06' in data[-65557:]:raise
                position=data.find(key.encode('ascii'))
                if position<0:reason='top member absent before end of truncated archive'
                else:
                    import struct
                    at=data.rfind(b'PK\x03\x04',0,position)
                    if at<0:raise
                    ln,le=struct.unpack_from('<HH',data,at+26)
                    dc=zlib.decompressobj(-15)
                    dc.decompress(data[at+30+ln+le:])
                    if dc.eof:raise
                    reason='top member stops inside DEFLATE stream'
                row.update(filter='archive unavailable',problem=reason,archive_bytes=len(data),archive_hash=a.sha(data));return
        assert zlib.crc32(x)==crc and key in n
        head=x[:1500].decode('utf8','ignore').splitlines()
        assert e in head[1] and row['station'] in head[2] and 'm/s/s,m/s/s,m/s/s' in head[6]
        row.update(filter='retained',member=n,crc32=hex(crc),sha256=a.sha(x),nbytes=len(x))
        dest.write_bytes(gzip.compress(x,compresslevel=6,mtime=0))
        j.write_text(json.dumps(row,indent=2),encoding='utf8')
        print('Retrieved',e,row['station'],len(x),flush=True)
    except Exception as ex:
        row.update(filter='retrieval failed',problem=str(ex));print(e,'retrieval failed',repr(ex),flush=True)
def verify(root):
    tab=screen(root);records=rows(root/'selection.csv')
    ranked=rows(root/'summary_selection.csv')
    assert len(tab)==len(ranked)
    for expected,actual in zip(tab,ranked,strict=True):
        assert all(str(expected.get(k,''))==actual.get(k,'') for k in expected.keys()|actual.keys())
    assert len(tab)==len(records) and all(q['filter'] not in ('waveform candidate','retrieval failed') for q in records)
    old=rows(home/'input/selection.csv')+rows(home/'external/dates/selection.csv')
    primary=[r for r in old if r['filter']=='retained']
    kept=[]
    for t,r in zip(tab,records):
        assert all(str(v)==r[k] for k,v in t.items() if k!='filter')
        if t['filter']!='waveform candidate':assert r['filter']==t['filter']
        else:assert r['filter'] in ['retained','top record absent','archive unavailable']
        if r['filter']!='retained':continue
        content=gzip.decompress((root/'motions'/(r['event']+'.csv.gz')).read_bytes())
        assert int(r['nbytes'])==len(content) and a.sha(content)==r['sha256'] and hex(zlib.crc32(content))==r['crc32']
        kept.append(r)
    for k in ['event','station','sha256']:
        assert len({r[k]for r in kept})==len(kept)>0
        assert set(r[k]for r in kept).isdisjoint(r[k]for r in primary)
    all_dates=sorted(date.fromisoformat(r['date']) for r in kept+primary)
    assert all((d-c).days>30 for c,d in zip(all_dates,all_dates[1:]))
    print('Verified',len(kept),'distinct new stations and events',collections.Counter(r['filter']for r in records))
    return kept
if __name__=='__main__':
    if len(sys.argv)==1:verify(home/'external/new')
    else:
        root=Path(sys.argv[1]).resolve()
        if root==home or home in root.parents:raise ValueError('Use an external acquisition directory')
        for folder in ['geonet','motions']:(root/folder).mkdir(exist_ok=True,parents=True)
        tab=screen(root,True);save(root/'summary_selection.csv',tab)
        print('Before retrieval',collections.Counter(r['filter'] for r in tab),flush=True)
        with ThreadPoolExecutor(3) as pool:list(pool.map(lambda row:acquire(root,row),tab))
        save(root/'selection.csv',tab)
        verify(root)