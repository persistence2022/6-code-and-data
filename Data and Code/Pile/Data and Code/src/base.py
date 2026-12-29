from pathlib import Path
import os, sys, csv, hashlib, json, time, gzip, io, platform, datetime, sysconfig, contextlib
import numpy as np
import scipy
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/'input';REF=IN/'reference';SEEDS=IN/'seeds'
CFG=json.loads((ROOT/'config.json').read_text(encoding='utf8'))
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
