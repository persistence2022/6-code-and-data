import csv,hashlib,math,shutil,sys,re,subprocess,os,tempfile,xml.etree.ElementTree as ET
from pathlib import Path
root=Path(__file__).resolve().parent
inputs=root/'input';orig=inputs/'stage1'
def data(f):
    with f.open('r',encoding='utf-8-sig',newline='')as s:return list(csv.DictReader(s))
def archived():
    points=data(orig/'points.csv')
    limits={(r['model'],r['state']):r for r in data(orig/'thresholds.csv')}
    assert len(points)==11009 and len(limits)==9
    passed=[];offset=0
    for i in range(24):
        axis='XY'[i//12];model=['FB','LSSI','NPS'][(i%12)//4]
        im=['PGA','Sa(4.5s)','AvgSa','SMV'][i%4];label=f"{8+i//12}({chr(97+i%12)})"
        name='image'+str(50+i*2)+'.svg'
        blob=(root/'external/drift'/name).read_bytes()
        panel=ET.fromstring(blob);lines={}
        grid=[]
        for g in panel.findall('.//{*}g'):
            for path in g.findall('{*}path'):
                m=re.fullmatch(r'M67 ([0-9.]+) 373 \1',path.get('d',''))
                if not m:continue
                color=g.get('stroke')
                if color=='#D6D6D6':grid.append(float(m[1]))
                if color in ('#596673','#B86E30','#AD3338'):lines[color]=float(m[1])
        y0=max(grid);y1=lines['#596673']
        def convert(y):return 0.5*(y0-y)/(y0-y1)
        dev=max(abs(convert(lines[color])-float(limits[model,'DS'+str(j)][axis+'_pct'])) for j,color in
            enumerate(['#596673','#B86E30','#AD3338'],1))
        assert dev<0.0001
        err=0.;obs=0;off=[];n=15 if im=='PGA'else 10
        for j,q in enumerate(panel.findall('.//{*}circle')):
            x,y=float(q.get('cx')),float(q.get('cy'))
            index=(x-67)*n/306+0.5
            if not 1<=round(index)<=n or abs(index-round(index))>0.001:
                off.append((x,y));continue
            r=points[offset];obs+=1;offset+=1
            assert (r['axis'],r['IM'],r['panel'],r['model'])==(axis,im,label,model)
            assert r['source_svg']=='word/media/'+name and int(r['svg_order'])==j+1
            assert int(r['levelIndex'])==round(index)
            assert abs(float(r['level'])-round(index)*(10 if im=='SMV' else .1))<1e-9
            assert r['IMunit']==('cm/s'if im=='SMV'else 'g')
            err=max(err,abs(convert(y)-float(r['drift_pct'])))
        assert err<=5.001e-9 and obs>0
        assert off==([]if im!='PGA'else[(240.756,59.)]if axis=='X'else[(250.,60.)])
        passed.append((label,name,hashlib.sha256(blob).hexdigest(),obs,len(off),50*n-obs,err,dev))
    assert offset==len(points) and sum(x[5] for x in passed)==2491
    print('Archived SVGs',len(passed),'on-grid',offset,'off-grid',sum(x[4] for x in passed),
          'max drift error in percentage points',max(x[6]for x in passed),'max threshold error',max(x[7]for x in passed))
    return passed
def public():
    with tempfile.TemporaryDirectory(prefix='jacket_reference_')as work:
        d=Path(work);ref=inputs/'reference'
        script=shutil.copy2(orig/'extract_reference.py',d)
        subprocess.run([sys.executable,'-B',script,'--cache',str(ref/'upstream')],cwd=d,check=True,stdout=subprocess.PIPE)
        tables=list((d/'reference').glob('*.csv'))
        assert len(tables)==7
        h=[]
        for f in sorted(tables):
            x=f.read_bytes();y=(ref/f.name).read_bytes()
            if x!=y:
                assert data(f)==data(ref/f.name),f.name
            h.append((f.name,hashlib.sha256(x).hexdigest(),x==y))
        print('Reference tables',len(h),'byte matches',sum(q[-1]for q in h))
        return h
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    archived();public()
