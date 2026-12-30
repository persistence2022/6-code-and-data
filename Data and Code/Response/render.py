from pathlib import Path
import os
import sys
import shutil
import subprocess
import argparse

root = Path(__file__).resolve().parent
data = root.parent


def render(destination, results, emf):
    destination.mkdir(exist_ok=False,parents=True)
    src=destination/'Figures'/'Sources'
    code=destination/'Data and Code'
    src.mkdir(parents=True)
    code.mkdir()
    shutil.copyfile(root/'plates.py',src/'plates.py')
    shutil.copyfile(data/'Compatibility'/'Figures'/'Sources'/'artwork.py',src/'artwork.py')
    env={**os.environ,'MPLCONFIGDIR':str(destination/'diagnostics'/'fonts')}
    exe=[sys.executable,'-B','-X','utf8','-u']
    subprocess.run(exe+[str(src/'plates.py'),str(results)],check=True,env=env)
    if emf:
        (destination/'Figures'/'EMF').mkdir()
        shutil.copyfile(data/'Screening'/'Data and Code'/'vector_emf.py',code/'vector_emf.py')
        subprocess.run(exe+[str(code/'vector_emf.py'),'15','S38','S39','S40','S41','S42','S43'],check=True,env=env)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('destination',type=Path)
    cli.add_argument('--results',type=Path,default=root/'results')
    cli.add_argument('--emf',action='store_true')
    args=cli.parse_args()
    dst=args.destination.resolve()
    if dst.is_relative_to(data) or dst.exists():
        cli.error('Use a new output folder outside the source tree')
    render(dst,args.results.resolve(),args.emf)
