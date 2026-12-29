import sys
import argparse
import subprocess
import shutil
import os
from pathlib import Path

root=Path(__file__).resolve().parent


def plot(out, results, metafile):
    code=out/'Data and Code'
    plotdir=out/'Figures/Sources'
    code.mkdir(parents=True,exist_ok=False)
    plotdir.mkdir(parents=True,exist_ok=False)
    shutil.copytree(results, code/'results')
    shutil.copy2(root/'Compatibility/Data and Code/vector_emf.py',code)
    shutil.copy2(root/'Compatibility/Figures/Sources/artwork.py',plotdir)
    shutil.copy2(root/'Tolerance/measurement.py',plotdir)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(out/'fonts'))
    for script,args in [(plotdir/'measurement.py',[])] + ([(code/'vector_emf.py',['S37'])] if metafile else []):
        if args:
            (out/'Figures/EMF').mkdir()
        subprocess.run([sys.executable,'-X','utf8','-B',str(script),*args],cwd=script.parent,env=env,check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description='Render the effect of instrument tolerance from calculated event decisions.')
    cli.add_argument('destination',type=Path)
    cli.add_argument('--results',type=Path,default=root/'Tolerance/results')
    cli.add_argument('--emf',action='store_true')
    a=cli.parse_args()
    out=a.destination.resolve()
    if out.is_relative_to(root.parent) or out.exists() or not __debug__:
        cli.error('Choose a new directory outside the article with assertions enabled')
    if a.emf and sys.platform!='win32':
        cli.error('EMF export uses Windows GDI')
    plot(out,a.results,a.emf)
