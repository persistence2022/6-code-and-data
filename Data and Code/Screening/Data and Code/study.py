from pathlib import Path
import os,sys,json,subprocess,argparse,datetime

root=Path(__file__).resolve().parent

def execute():
    parser=argparse.ArgumentParser(description='Stress screening from recorded accelerograms')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--test',action='store_true')
    group.add_argument('--example',action='store_true')
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--emf',action='store_true')
    a=parser.parse_args()
    if not 1<=a.jobs<=8:parser.error('Choose one to eight workers')
    if a.emf and (sys.platform!='win32' or a.example or a.test):
        parser.error('EMF requires a full run on Windows')
    if not a.test:
        if a.output is None:parser.error('Specify an empty destination with --output')
        out=a.output.resolve()
        if out.is_relative_to(root.parent) or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
            parser.error('Use a new or empty directory outside the manuscript files')
        out.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1'}
    def call(file,*opts):
        print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),file,flush=True)
        subprocess.run([sys.executable,'-B','-X','utf8','-u',str(root/file),*map(str,opts)],env=env,check=True,cwd=root)
    if a.test:
        call('response.py','--test')
        call('inference.py','--test')
        return
    dst=out/'results'
    cli=['--output',dst]+(['--example'] if a.example else [])
    call('response.py',*cli,'--jobs',a.jobs)
    call('inference.py',*cli)
    if a.example:return
    call('controls.py','--output',dst)
    call('bound.py',dst)
    call('rebuild.py',out/'generated','--from-analysis',dst,*(['--emf'] if a.emf else []))
if __name__=='__main__':
    execute()
