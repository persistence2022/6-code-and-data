from pathlib import Path
import shutil,sys,os,subprocess,datetime,tempfile,hashlib,platform
ROOT=Path(__file__).resolve().parent
def run(folder):
    folder=Path(folder).resolve()
    folder.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix='jacket_h2_')as d:
        dst=Path(d)/'predecessor';shutil.copytree(ROOT/'input/stage1',dst)
        shutil.copytree(ROOT/'input/reference',dst/'reference')
        exe=os.environ.get('MATLAB') or shutil.which('matlab')
        if not exe:raise RuntimeError('MATLAB R2024b is required for this independent replay only')
        with (folder/'replay.log').open('w',encoding='utf-8')as log:
            for cmd in ([exe,'-batch',"assert(strcmp(version('-release'),'2024b')); disp(license('test','MATLAB')); run_stage1('all')"],
                        [sys.executable,'-B','-X','utf8','verify_stage1.py']):
                print(datetime.datetime.now().isoformat(),cmd,flush=True,file=log)
                p=subprocess.run(cmd,cwd=dst,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                try:s=p.stdout.decode('utf-8')
                except UnicodeDecodeError:s=p.stdout.decode('gb18030',errors='replace')
                print(s,file=log,flush=True)
                if p.returncode:raise RuntimeError(s[-1500:])
        for name in ('enumeration','layer_profiles','layer_response','matched_support','observation_value','matched_flexibility','bands'):
            a=(dst/(name+'.csv')).read_bytes();b=(ROOT/'input/stage1'/(name+'.csv')).read_bytes()
            if a!=b:raise AssertionError('Replay mismatch '+name)
        for f in dst.glob('*.csv'):
            if not (ROOT/'input/stage1'/f.name).exists():shutil.copyfile(f,folder/f.name)
        with (folder/'replay.log').open('a',encoding='utf-8')as log:print('Seven inherited CSV files matched byte for byte.',file=log)
        print('Archived drift calculations reproduced')
if __name__=='__main__':run(ROOT/'results/replay')
