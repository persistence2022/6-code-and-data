import sys, pathlib, csv, datetime as dt, io, zipfile, re, hashlib, time, requests, json, os
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from pathlib import Path
URL='https://geonet-open-data.s3.ap-southeast-2.amazonaws.com/seismic-products/strong-motion/geocsv/'
CAT='https://quakesearch.geonet.org.nz/csv?bbox=165,-48,180,-34&minmag=5.75&startdate=2013-01-01&enddate=2026-01-01'
root=Path(__file__).resolve().parent
def sha(x): return hashlib.sha256(x).hexdigest()
def get(url,ran=None):
    err=''
    for a in range(4):
        try:
            headers={'Range':'bytes='+ran} if ran else {}
            with requests.get(url,timeout=(12,60),headers=headers,stream=True) as r:
                if r.status_code==404: return None,None
                r.raise_for_status()
                if ran and r.status_code!=206:raise ValueError('Range not supported')
                return r.content,r.headers.get('Content-Range','')
        except Exception as exc:
            err=str(exc)
            time.sleep(1.2*2**a)
    raise IOError(err)
class RangeFile:
    def __init__(self,url):
        self.url=url
        self.tail,h=get(url,'-131072')
        if self.tail is None: raise FileNotFoundError(url)
        self.n=int(h.split('/')[-1]);self.i=0;self.store=(self.n-len(self.tail),self.tail)
    def tell(self):return self.i
    def seekable(self):return True
    def seek(self,off,whence=0):
        self.i=[0,self.i,self.n][whence]+off
        if self.i<0:raise OSError()
        return self.i
    def read(self,n=-1):
        end=self.n if n<0 else min(self.i+n,self.n)
        if end<=self.i:return b''
        pos,b=self.store
        if not pos<=self.i<end<=pos+len(b):
            pos=self.i
            b,h=get(self.url,str(pos)+'-'+str(min(self.n-1,max(end,pos+4096)-1)))
            if not h.startswith('bytes '+str(pos)+'-'): raise IOError('Unexpected response range')
            self.store=(pos,b)
        data=b[self.i-pos:end-pos]; self.i=end
        return data
def recover_member(link,key):
    import struct,zlib
    buf=b''; target=key.encode('ascii'); pos=0
    with requests.get(link,timeout=(15,80),stream=True)as response:
        response.raise_for_status()
        for chunk in response.iter_content(1024*1024):
            buf+=chunk
            while True:
                i=buf.find(b'PK\x03\x04')
                if i<0:buf=buf[-4:];break
                if i>0: buf=buf[i:]
                if len(buf)<512: break
                sig,ver,flags,method,_,_,_,_,_,ln,le=struct.unpack('<4s5H3I2H',buf[:30])
                if method!=8 or not flags&8 or target not in buf[30:30+ln]:
                    buf=buf[4:];continue
                j=30+ln+le; d=zlib.decompressobj(-15)
                x=d.decompress(buf[j:])
                if not d.eof or len(d.unused_data)<16:break
                s,crc,cs,us=struct.unpack('<4s3I',d.unused_data[:16])
                if s!=b'PK\x07\x08' or crc!=zlib.crc32(x) or us!=len(x) or cs!=len(buf)-j-len(d.unused_data):
                    raise ValueError('ZIP data descriptor check')
                return buf[30:30+ln].decode(),crc,x
    raise IOError('Strongest component missing from archived members')
def select(c):
    rows=list(csv.DictReader(c.decode('utf-8-sig').splitlines()))
    keep=[];status={}
    for r in sorted(rows,key=lambda r:(-float(r['magnitude']),r['publicid'])):
        t=dt.datetime.fromisoformat(r['origintime'][:10]); e=r['publicid']
        if r['eventtype']!='earthquake': status[e]='type';continue
        match=next((k for k,d in keep if abs((t-d).days)<=30),None)
        if match: status[e]='time-window '+match;continue
        keep.append((e,t)); status[e]='retained'
    return [(r,status[r['publicid']])for r in sorted(rows,key=lambda r:r['origintime'])]
def process(row):
    r,stat=row;e=r['publicid'];p=dest/'geonet'/f'{e}.csv'
    record={'event':e,'date':r['origintime'][:10],'magnitude':r['magnitude'],'filter':stat,'split':'development' if int(e[:4])<2018 else 'evaluation'}
    if stat!='retained':return record
    prefix='0000' if e.isdigit() else e[:4]
    summary=URL+f'summary-latest/id_prefix={prefix}/{e}.summary.geocsv.csv'
    data=URL+f'filtered-ts/id_prefix={prefix}/{e}.filtered-ts.geocsv.csv.zip'
    record.update(summary_url=summary,archive=data)
    try:
        y=p.read_bytes() if p.exists() else get(summary)[0]
        if not y:record['filter']='no GeoCSV summary';return record
        p.write_bytes(y)
        record.update(summary_sha256=sha(y))
        rows=list(csv.reader(a for a in y.decode('utf-8-sig').splitlines()if a and not a.startswith('#')))
        if rows[0][13]!='PGA Horizontal 1':raise ValueError('Horizontal 1 schema')
        rank=sorted([s for s in rows[1:]if s[5]=='NZ' and s[13] and float(s[13])>0],key=lambda s:(-float(s[13]),s[6],s[7]))
        if not rank: record['filter']='no NZ horizontal';return record
        f=dest/'motions'/f'{e}.csv.gz'
        import gzip
        meta=dest/'geonet'/f'{e}.json'
        if f.exists() and meta.exists():
            x=json.loads(meta.read_text(encoding='utf-8'))
            if x['sha256']==sha(gzip.decompress(f.read_bytes())) and x['summary_sha256']==record['summary_sha256']:return x
        try:zf=zipfile.ZipFile(RangeFile(data))
        except zipfile.BadZipFile:
            site=rank[0];key=f'{e}_NZ_{site[6]}_{site[7]}'
            n,crc,x=recover_member(data,key)
            record.update(station=site[6],location=site[7],rank=1,pga1_mm_s2=site[13],distance_km=site[11],member=n,crc32=hex(crc),sha256=sha(x),nbytes=len(x),recovery='member CRC + both sizes')
            f.write_bytes(gzip.compress(x,compresslevel=6,mtime=0))
            meta.write_text(json.dumps(record,indent=2),encoding='utf8')
            return record
        with zf as z:
            for order,site in enumerate(rank,1):
                key=f'{e}_NZ_{site[6]}_{site[7]}'
                cand=sorted(n for n in z.namelist()if key in n and n.endswith('.csv'))
                if not cand:continue
                n=cand[0]; it=z.getinfo(n)
                z.fp.seek(it.header_offset)
                z.fp.read(it.compress_size+512)
                x=z.read(n)
                h=x[:1500].decode('utf8','ignore').splitlines()[:10]
                if not any('m/s/s,m/s/s,m/s/s' in v for v in h):continue
                record.update(station=site[6],location=site[7],rank=order,pga1_mm_s2=site[13],distance_km=site[11],member=n,crc32=hex(it.CRC),sha256=sha(x),nbytes=len(x))
                f.write_bytes(gzip.compress(x,compresslevel=6,mtime=0))
                meta.write_text(json.dumps(record,indent=2),encoding='utf8')
                print(e,site[6],order,len(x),flush=True)
                return record
        record['filter']='no matching trace'
    except Exception as err:
        print(e,repr(err),flush=True)
        record['filter']='retrieval failed '+str(err)
    return record
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Supply a new acquisition directory outside the distribution.')
    dest=Path(sys.argv[1]).resolve()
    if dest.is_relative_to(root.parent):raise ValueError('Use a separate acquisition directory')
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('The acquisition directory must be empty')
    for folder in ['motions','geonet']: (dest/folder).mkdir(exist_ok=True,parents=True)
    p=dest/'geonet/catalog.csv'
    if not p.exists():p.write_bytes(get(CAT)[0])
    catalog=select(p.read_bytes())
    with ThreadPoolExecutor(3) as pool: rows=list(pool.map(process,catalog))
    with (dest/'selection.csv').open('w',encoding='utf8',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        w.writeheader();w.writerows(rows)
    from collections import Counter
    print(Counter(r['filter'].split(' ')[0] for r in rows))
    if any(r['filter'].startswith('retrieval failed')for r in rows):sys.exit(1)
