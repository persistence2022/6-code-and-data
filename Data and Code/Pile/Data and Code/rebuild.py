import argparse, os, shutil, subprocess, sys, tempfile, json
from pathlib import Path

here=Path(__file__).resolve().parent
art=here.parent/'Figures'/'Sources'

def call(folder,program,*options):
    subprocess.run([sys.executable,'-B','-X','utf8','-u',program+'.py',*map(str,options)],
                   check=True,cwd=folder)

def main():
    ap=argparse.ArgumentParser(description='Recompute the section quantities in a separate, initially empty workspace.')
    ap.add_argument('action',choices=['figures','mechanics','all'])
    ap.add_argument('--output',type=Path,help='New, empty directory for outputs and the working copy')
    ap.add_argument('--emf',action='store_true',help='Also export vector EMF files using PDFium and Windows GDI')
    a=ap.parse_args()
    if not __debug__:raise RuntimeError('Enable Python assertions.')
    if a.emf and sys.platform!='win32':ap.error('EMF export requires Windows.')
    if a.output:
        out=a.output.resolve()
        if out.is_relative_to(here) or out.is_relative_to(art):ap.error('Select a folder outside the source tree.')
        out.mkdir(exist_ok=True,parents=True)
        if any(out.iterdir()):ap.error('The output folder must be empty.')
    else:out=Path(tempfile.mkdtemp(prefix='pile_work_'))
    print('Output',out,flush=True)
    d=out/'Data and Code'
    src=out/'Figures'/'Sources'
    shutil.copytree(art,src,ignore=shutil.ignore_patterns('__pycache__'))
    d.mkdir();shutil.copytree(here/'src',d/'src',ignore=shutil.ignore_patterns('__pycache__'))
    for p in [*here.glob('*.py'),here/'config.json']:shutil.copyfile(p,d/p.name)
    for n in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[n]=str(json.loads((d/'config.json').read_text())['cpu_blas'])
    os.environ['MPLCONFIGDIR']=str(out/'diagnostics'/'matplotlib')
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    os.environ['PYTHONUTF8']='1'
    (out/'diagnostics').mkdir()
    shutil.copytree(here/'input',d/'input')
    if a.action=='figures':
        for fld in ('production','results'):shutil.copytree(here/fld,d/fld)
    else:
        call(d,'solve')
        call(d,'peak_geometry')
        call(d,'certificate')
        call(d,'peak_sections',d/'results/geometry/all/peak_sections.csv')
        if a.action=='all':call(d,'continuation')
    call(d,'make_table')
    call(src,'draw')
    if a.emf:
        (out/'Figures'/'EMF').mkdir()
        call(d,'vector_emf','3','4','5')
    if a.action=='all':
        call(d,'section_check','--all','--out',d/'results/section_check')
        call(d,'compensation')
        call(d,'check_mechanics')
        call(d,'recover_peaks')
    print('Completed',a.action,'in',out)
if __name__=='__main__':main()
