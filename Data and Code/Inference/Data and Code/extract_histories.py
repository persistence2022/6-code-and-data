from pathlib import Path
import csv
import argparse
import numpy as np
import hashlib
import zipfile
import shutil
from support import pack

code = Path(__file__).resolve().parent
def rows(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def assemble(base, folder):
    main = base / 'production/results/main'
    r = base / 'results'
    folders = [main, r/'dates', r/'new', r/'fine', r/'interior/all', r/'interior/fine']
    history = {f: {a['stem']: a['digest'] for a in rows(f/'histories.csv')} for f in folders}
    counts = 0
    for x in rows(code/'input/earthquakes.csv'):
        event = x['event']
        group = x['group']
        data = dict(event=np.array(event))
        source = {'development':main, 'evaluation':main, 'dates':r/'dates', 'new':r/'new'}[group]
        cases = [] if group == 'new' else [('K80', source)]
        for size, edges, middle in [('50', source, r/'interior/all'), ('25', r/'fine', r/'interior/fine')]:
            cases.extend((f'P{size}_{d}', edges if d in (5, 8) else middle) for d in range(5, 9))
        for key, loc in cases:
            name = ('K80' if key == 'K80' else 'P80d'+key[-1])+'_Y_'+event
            path = loc/'histories'/(name+'.npz')
            if digest(path) != history[loc][name]:
                raise ValueError('Mismatched history '+name)
            with np.load(path, allow_pickle=False) as a:
                head = data[key+'_head'] = a['head']
                assert head.shape[0] == 12 and np.isfinite(head).all()
                if key != 'K80':
                    curve = data[key+'_moment'] = a['pile_depth_MNm']
                    assert curve.shape == (3, 131 if key.startswith('P50') else 261)
                    assert np.isfinite(curve).all()
            counts += 1
        np.savez(folder/(event+'.npz'), **data)
    assert counts == 512


def compare(x, ref):
    with np.load(x,allow_pickle=False) as a, np.load(ref,allow_pickle=False) as b:
        assert set(a.files)==set(b.files)
        dx=0.0
        for k in a.files:
            actual=a[k]
            reference=b[k]
            assert actual.shape==reference.shape
            if actual.dtype.kind in 'fc':
                np.testing.assert_allclose(actual,reference,rtol=1e-10,atol=2e-10,err_msg=x.stem+' '+k)
                dx=max(dx,float(np.max(np.abs(actual-reference))))
            else:
                np.testing.assert_array_equal(actual,reference)
        return len(a.files),dx


def run():
    parser=argparse.ArgumentParser(description='Map a complete mechanics run to the head motion and moment arrays used for inference.')
    parser.add_argument('source', type=Path, help='Data and Code directory from a full mechanics run or Head_histories.zip')
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    s=args.source.resolve()
    d=args.destination.resolve()
    if not __debug__ or d.exists() or d.is_relative_to(code.parent.parent.parent):
        parser.error('Use a new output directory outside the package and leave assertions on')
    folder=d/'histories'
    reduced=d/'peaks'
    for path in (folder,reduced):
        path.mkdir(parents=True)
    events=rows(code/'input/earthquakes.csv')
    names={'histories/'+r['event']+'.npz' for r in events}
    assert len(names)==len(events)==59
    if s.is_dir():
        assemble(s,folder)
    else:
        with zipfile.ZipFile(s) as z:
            assert set(z.namelist())==names and len(z.namelist())==len(names)
            for n in sorted(names):
                assert (d/n).resolve().parent==folder
                with z.open(n) as src,(d/n).open('xb') as dest:
                    shutil.copyfileobj(src,dest)
    summary=[]
    for n in sorted(names):
        file=d/n
        dst=reduced/file.name
        table=pack(file,dst)
        ref=code/'input/peaks'/file.name
        count,error=compare(dst,ref)
        summary.append([file.stem,len(table)//3,count,format(error,'.17g'),digest(file),digest(dst),digest(ref)])
    assert sum(x[1] for x in summary)==512
    with (d/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['event','responses','arrays','max_absolute_difference','input_sha256','output_sha256','reference_sha256'])
        w.writerows(summary)
    print('Earthquakes',len(summary),'responses',sum(x[1]for x in summary),'arrays',sum(x[2]for x in summary),'max absolute difference',max(float(x[3])for x in summary))

if __name__=='__main__':
    run()
