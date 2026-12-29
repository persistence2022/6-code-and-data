from pathlib import Path
import sys, subprocess, shutil, argparse, tempfile, os
root=Path(__file__).resolve().parent
sources=root.parent/'Figures'/'Sources'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('--emf',action='store_true')
    parser.add_argument('--layers',type=Path,help='Output folder from layer_moments.py')
    a=parser.parse_args()
    out=a.destination.resolve()
    if out.is_relative_to(root.parent) or (out.is_dir() and any(out.iterdir())):
        parser.error('Supply a new or empty directory outside the source folders')
    if a.emf and sys.platform!='win32':
        parser.error('EMF export uses Windows GDI')
    dst=out/'Data and Code'
    src=out/'Figures'/'Sources'
    dst.mkdir(exist_ok=True,parents=True)
    for p in list(root.glob('*.py'))+[root/'config.json']:
        shutil.copyfile(p,dst/p.name)
    for f in ['src','results']:
        shutil.copytree(root/f,dst/f,ignore=shutil.ignore_patterns('__pycache__'))
    if a.layers:
        for item in ['layer_cases.csv','layer_integrals.csv','layer_intervals.csv']:
            shutil.copyfile(a.layers/item,dst/'results'/item)
    for rel in ['soil/layer_profiles.csv','reference/pile_stiffness.csv','reference/properties.csv','reference/members.csv','reference/joints.csv']:
        q=dst/'input'/rel
        q.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(root/'input'/rel,q)
    shutil.copytree(sources,src,ignore=shutil.ignore_patterns('__pycache__'))
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':str(out/'diagnostics'/'fonts')}
    def call(path,*args):
        subprocess.run([sys.executable,'-B','-X','utf8','-u',str(path),*args],cwd=path.parent,env=env,check=True)
    call(dst/'reduce_results.py')
    call(src/'seismic_response.py')
    if a.emf:
        (out/'Figures'/'EMF').mkdir()
        call(dst/'vector_emf.py','6','7','8')
if __name__=='__main__':
    main()
