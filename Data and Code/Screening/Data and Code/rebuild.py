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
    for name in ('vector_emf.py','config.json'):
        shutil.copyfile(root/name,dst/name)
    shutil.copytree(inputs,dst/'results',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(sources,src,ignore=shutil.ignore_patterns('__pycache__'))
    env={**os.environ,'JACKET_REFERENCE':str(root/'input/reference'),'PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':str(out/'diagnostics'/'fonts')}
    def call(path,*args):
        subprocess.run([sys.executable,'-B','-X','utf8','-u',str(path),*args],cwd=path.parent,env=env,check=True)
    call(src/'figures.py')
    if a.emf:
        (out/'Figures'/'EMF').mkdir()
        call(dst/'vector_emf.py','15','16',*['S'+str(x)for x in range(19,28)])
    for kind in ('PDF','EMF','SVG'):
        if kind=='EMF' and not a.emf:continue
        target=out/'Figures'/kind/('FigS18.'+kind.lower())
        shutil.copyfile(sources.parent/kind/target.name,target)
    if (root/'tables.py').exists():
        call(root/'tables.py',inputs,out/'Tables')
if __name__=='__main__':main()
