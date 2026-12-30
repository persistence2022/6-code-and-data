from pathlib import Path
import argparse,hashlib,csv,json,zipfile,os,re
root=Path(__file__).resolve().parent/'external/midas'
doi='10.4121/d04edde3-c05d-4818-9f64-bf1a2f3f86a6.v1'
link='https://data.4tu.nl/file/d04edde3-c05d-4818-9f64-bf1a2f3f86a6/4a214cd7-6bb4-46e6-8975-8e45c9d69297'
expected='3b22040b9ec7a5d0384b71d443e229d48402909ab06310fb33225c57914ec4de'
def sha(s):return hashlib.file_digest(s,'sha256').hexdigest()
def doc(archive,dest):
    with archive.open('rb')as f:
        if sha(f)!=expected:raise ValueError('Different MIDAS archive')
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    with zipfile.ZipFile(archive)as z:
        for member in z.infolist():
            if not member.filename.lower().endswith('.csv'):continue
            name=Path(member.filename).name
            i=re.fullmatch(r'TU_80_18_90_90_100_([MC][0-9]+)\.csv',name)
            assert i
            code=i.group(1)
            with z.open(member)as f:h=sha(f)
            take=code in ['M1','M2']
            if take:
                target=dest/name
                if target.is_file():
                    with target.open('rb')as f:assert sha(f)==h
                else:target.write_bytes(z.read(member))
            rows.append(dict(test=code,file=name,taken=int(take),bytes=member.file_size,sha256=h,
                 protocol='monotonic'if take else 'cyclic',reason='same static loading path'if take else 'cyclic load history'))
    assert len(rows)==23 and sum(x['taken']for x in rows)==2
    with (dest/'inventory.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    (dest/'dataset.json').write_text(json.dumps(dict(doi=doi,archive=link,archive_sha256=expected,
       publisher='4TU.ResearchData',year=2026,creator=['Huan Wang','Amin Askarinejad','Federico Pisanò'],
       title='MIDAS centrifuge dataset: Cyclic lateral response of monopiles in sand from centrifuge tests conducted at TU Delft',
       license='https://creativecommons.org/licenses/by/4.0/',use='M1 and M2 are unmodified CSV files in model units. Only derived results are transformed.'),
       ensure_ascii=False,indent=2),encoding='utf8')
def files(dest=root):
    q=json.loads((dest/'dataset.json').read_text(encoding='utf8'))
    assert q['doi']==doi and q['archive_sha256']==expected
    with (dest/'inventory.csv').open(encoding='utf-8-sig',newline='')as f:rows=list(csv.DictReader(f))
    assert len(rows)==len({r['test']for r in rows})==23
    a={}
    for r in rows:
        if r['taken']!='1':assert r['test'].startswith('C');continue
        path=dest/r['file'];assert path.stat().st_size==int(r['bytes'])
        with path.open('rb')as s:assert sha(s)==r['sha256']
        a[r['test']]=path
    assert set(a)=={'M1','M2'}
    return a
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path)
    ap.add_argument('--output',type=Path,default=root)
    ap.add_argument('--download',action='store_true')
    a=ap.parse_args()
    if a.download:
        import requests
        assert a.archive and not a.archive.exists()
        with requests.get(link,stream=True,timeout=90)as response:
            response.raise_for_status()
            with a.archive.open('xb')as f:
                for v in response.iter_content(1024*512):f.write(v)
    if a.archive:doc(a.archive,a.output)
    print('Verified model-scale series',list(files(a.output)))
