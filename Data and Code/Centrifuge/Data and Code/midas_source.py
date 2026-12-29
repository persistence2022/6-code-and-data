from pathlib import Path
import hashlib,csv,json
root=Path(__file__).resolve().parent/'input'
doi='10.4121/d04edde3-c05d-4818-9f64-bf1a2f3f86a6.v1'
link='https://data.4tu.nl/file/d04edde3-c05d-4818-9f64-bf1a2f3f86a6/4a214cd7-6bb4-46e6-8975-8e45c9d69297'
expected='3b22040b9ec7a5d0384b71d443e229d48402909ab06310fb33225c57914ec4de'
def sha(s):return hashlib.file_digest(s,'sha256').hexdigest()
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
