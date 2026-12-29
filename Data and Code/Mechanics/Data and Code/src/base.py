from pathlib import Path
import os, sys, csv, hashlib, json, time, gzip, io, platform, datetime, sysconfig, contextlib
import numpy as np
import scipy
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/'input';REF=IN/'reference';OLD=IN/'stage1'
CFG=json.loads((ROOT/'config.json').read_text(encoding='utf8'))
G=CFG['gravity'];FY=CFG['nominal_MPa']; HEIGHT=114.386; ZREF=30.
def filehash(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def table(p):return pd.read_csv(p,encoding='utf-8-sig',keep_default_na=False,float_precision='round_trip',dtype={'event':str,'station':str,'location':str})
def stamp(): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def output(path,items):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    frame=items if isinstance(items,pd.DataFrame) else pd.DataFrame(items)
    assert not frame.columns.duplicated().any()
    tmp=path.with_suffix('.part')
    frame.to_csv(tmp,index=False,encoding='utf-8-sig',lineterminator='\n',float_format='%.17g')
    tmp.replace(path)
    return frame
def environment():
    from threadpoolctl import threadpool_info
    return dict(python=sys.version,platform=platform.platform(),architecture=platform.machine(),
        numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,
        blas=[{k:i.get(k)for k in ('internal_api','version','num_threads','architecture')}for i in threadpool_info()])
def identity():
    src=[ROOT/'config.json',ROOT/'run.py',*sorted((ROOT/'src').glob('*.py')),*sorted(q for q in IN.rglob('*')if q.is_file()and '__pycache__' not in q.parts)]
    dig={q.relative_to(ROOT).as_posix():filehash(q)for q in src}
    env=environment()
    ident=hashlib.sha256(json.dumps([dig,env],sort_keys=True).encode()).hexdigest()
    return dict(key=ident,files=dig,environment=env)
def getmotions():
    a=table(IN/'selection.csv')
    return a[a['filter']=='retained'].copy().sort_values('date')
def read_motion(r,folder=None):
    data=gzip.decompress(((IN if folder is None else Path(folder))/'motions'/(r.event+'.csv.gz')).read_bytes())
    assert hashlib.sha256(data).hexdigest()==r.sha256
    h=data[:1300].decode('utf8','ignore').splitlines()
    assert str(r.event) in h[1] and r.station in h[2] and 'm/s/s,m/s/s,m/s/s' in h[6]
    a=pd.read_csv(io.BytesIO(data),comment='#',float_precision='round_trip')
    t=pd.to_datetime(a.Time,format='ISO8601').to_numpy('datetime64[us]').astype('int64')
    dif=np.diff(t);dt=float(np.median(dif))/1.e6
    assert np.min(dif)>0 and np.max(dif)-np.min(dif)<=1,(r.event,np.unique(dif)[:10])
    assert a.Stream.nunique()==1 and a.Stream.iloc[0].split('_')[1]==r.station

    assert abs((t[-1]-t[0])/1.e6-(len(t)-1)*dt)<1.e-6
    assert dt>0
    g=a['Horizontal 1'].to_numpy(float)
    assert np.all(np.isfinite(g)) and dt<=.02 and len(g)>1000
    ag=float(max(abs(g)));pga=float(r.pga1_mm_s2)*1.e-3


    review=abs(ag/pga-1)>1e-3
    if review and abs(ag-pga)>.5e-6:raise ValueError((r.event,ag,pga))
    meta=dict(event=r.event,split=r.split,station=r.station,rank=int(r.rank),event_date=r.date,mag=float(r.magnitude),
        distance_km=float(r.distance_km),stream=a.Stream.iloc[0],first_utc=a.Time.iloc[0],n=len(g),dt_s=dt,
        duration_s=(t[-1]-t[0])/1.e6,component=h[5].split(',')[-2],filter=h[4].split(',')[-1],pga_ms2=ag,pga_g=ag/G,
        pga_catalog_ms2=pga,precision_review=int(review),pga_absdiff_ms2=abs(ag-pga),pga_rel_pct=100*(ag/pga-1),mean_ms2=g.mean(),last_ms2=g[-1],sha256=r.sha256)
    return meta,g
def qc(dest,only=None):
    a=getmotions()
    assert not a.event.duplicated().any() and not a.sha256.duplicated().any()
    assert all((a.date.str.slice(0,4).astype(int)<CFG['eq_year_cut'])==(a.split=='development'))
    out=[]
    for r in a.itertuples():
        if only is not None and r.event not in only:continue
        meta,_=read_motion(r);out.append(meta)
    f=output(dest/'motions.csv',out)
    assert not f.stream.isna().any()
    ref=np.loadtxt(REF/'properties.csv',skiprows=1,delimiter=',')
    assert np.all(ref[:,4]>2*ref[:,5]) and ref[4,4]==3
    print('QC:',len(f),'events,',len(set(f.station)),'stations. Max absolute PGA difference',f.pga_absdiff_ms2.max(),'m/s^2')
    return f
def dump_json(path,v):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def load_json(p):return json.loads(Path(p).read_text(encoding='utf8'))