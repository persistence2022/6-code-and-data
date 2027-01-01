from pathlib import Path
import os
import sys
import shutil
import subprocess

root = Path(__file__).resolve().parent
data = root.parent


def export(destination, results, emf, trial):
    destination.mkdir(exist_ok=False,parents=True)
    src=destination/'Figures'/'Sources'
    code=destination/'Data and Code'
    src.mkdir(parents=True)
    code.mkdir()
    shutil.copyfile(root/'demand_plots.py',src/'demand_plots.py')
    shutil.copyfile(data/'Compatibility'/'Figures'/'Sources'/'artwork.py',src/'artwork.py')
    env={**os.environ,'MPLCONFIGDIR':str(destination/'diagnostics'/'fonts')}
    exe=[sys.executable,'-B','-X','utf8','-u']
    subprocess.run(exe+[str(src/'demand_plots.py'),str(results)]+(['--trial'] if trial else []),check=True,env=env)
    if emf:
        (destination/'Figures'/'EMF').mkdir()
        shutil.copyfile(data/'Screening'/'Data and Code'/'vector_emf.py',code/'vector_emf.py')
        subprocess.run(exe+[str(code/'vector_emf.py'),'S44','S45','S47']+([] if trial else ['S46','S48','S49']),check=True,env=env)
