from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import argparse

root=Path(__file__).resolve().parent


def run(destination, mode, workers, emf):
    destination.mkdir(exist_ok=True,parents=True)
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'}
    for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key]='1'
    def call(script,*args):
        subprocess.run([sys.executable,'-X','utf8','-B','-u',str(root/script),*map(str,args)],
                       env=env,check=True,cwd=root)
    d=destination/'results'
    def sensitivity(short=False):
        opts=['--example'] if short else []
        call('head_control.py',d/'head',*opts)
        call('head_envelopes.py',d/'head',*opts)
        call('position.py',d,d/'contrast',*opts)
        call('peak_location.py',d/'location')
        call('motion_error.py',d,d/'gain',*opts)
    if mode=='example':
        call('mass.py',d/'mass','example')
        call('roles.py',d/'roles','--example')
        call('margin.py',d/'margin','pilot')
        sensitivity(True)
        return
    if mode=='plots':
        d=root/'results'
    elif mode=='response':
        call('static_recovery.py',d/'static')
        def mass(label):
            call('mass.py',d/'mass',label)
        with ThreadPoolExecutor(max_workers=min(workers,3)) as pool:
            list(pool.map(mass,('point','rotor','wet')))
        call('margin.py',d/'margin','all')
        call('observations.py',d/'observations')
        call('roles.py',d/'roles')
        call('summaries.py',d)
        sensitivity()
    else:
        raise ValueError(mode)
    call('render.py',destination/'art','--results',d,*(['--emf'] if emf else []))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('mode',choices=('example','response','plots'))
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--emf',action='store_true')
    a=parser.parse_args()
    dest=a.destination.resolve()
    if dest.exists() or dest.is_relative_to(root.parent) or not (1<=a.workers<=8):
        parser.error('Use a new folder outside the source tree and one to eight workers')
    run(dest,a.mode,a.workers,a.emf)
