from pathlib import Path
import sys, subprocess, shutil, argparse, os
root=Path(__file__).resolve().parent
sources=root.parent/'Figures'/'Sources'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    parser.add_argument('--emf',action='store_true')
    parser.add_argument('--from-analysis',type=Path,default=root/'results')
    a=parser.parse_args()
    out=a.destination.resolve()
    inputs=a.from_analysis.resolve()
    if out.is_relative_to(root.parent) or out.is_relative_to(inputs) or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        parser.error('Supply a new or empty directory outside the source folders')
    if a.emf and sys.platform!='win32':
        parser.error('EMF export uses Windows GDI')
    dst=out/'Data and Code'
    src=out/'Figures'/'Sources'
    dst.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(root/'vector_emf.py',dst/'vector_emf.py')
    shutil.copytree(inputs,dst/'results',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(sources,src,ignore=shutil.ignore_patterns('__pycache__'))
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':str(out/'diagnostics'/'fonts')}
    def call(path,*args):
        subprocess.run([sys.executable,'-B','-X','utf8','-u',str(path),*args],cwd=path.parent,env=env,check=True)
    call(src/'centrifuge.py')
    if a.emf:
        (out/'Figures'/'EMF').mkdir()
        call(dst/'vector_emf.py','9','S11','S12')
    (out/'Tables').mkdir()
    for name in ['Table4.csv','TableS9.csv','TableS10.csv']:
        shutil.copyfile(inputs/'interpretation'/name,out/'Tables'/name)

if __name__=='__main__':
    main()
