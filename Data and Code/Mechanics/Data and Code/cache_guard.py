from pathlib import Path
import hashlib,json
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
GUARD_DIGEST=sha(__file__)
def side(p):return p.with_name(p.name+'.receipt')
def record(p,key):
    return {'key':key,'item':p.name,'sha':sha(p),'length':p.stat().st_size,'guard':GUARD_DIGEST}
def signed(p,key):
    try:return p.is_file() and side(p).is_file() and json.loads(side(p).read_text(encoding='utf8'))==record(p,key)
    except (OSError,ValueError):return False
def attach(p,key):
    dest=side(p);q=dest.with_suffix('.writing')
    q.write_text(json.dumps(record(p,key),sort_keys=True),encoding='utf8');q.replace(dest)
    assert signed(p,key)
def test():
    import tempfile
    with tempfile.TemporaryDirectory()as a:
        p=Path(a)/'first.json';q=p.with_name('second.json')
        p.write_bytes(b'123')
        assert not signed(p,'A')
        attach(p,'A')
        assert not signed(p,'B')
        q.write_bytes(b'123');side(q).write_bytes(side(p).read_bytes())
        assert not signed(q,'A')
        p.write_bytes(b'321')
        assert not signed(p,'A')
        attach(p,'A')
        side(p).write_bytes(b'"')
        assert not signed(p,'A')
        print('Cache identity, missing receipt, name swap, payload and receipt corruption passed')
if __name__=='__main__':test()
