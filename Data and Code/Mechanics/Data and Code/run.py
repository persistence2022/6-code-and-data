import sys,os,json,subprocess,tempfile,datetime,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def invoke(program,*args):
    subprocess.run([sys.executable,'-B',str(ROOT/program),*args],check=True,cwd=ROOT)
class Log:
    def __init__(self,p):
        self.f=p.open('a',encoding='utf8');self.s=sys.stdout
    def write(self,s):self.f.write(s);self.s.write(s)
    def flush(self):self.f.flush();self.s.flush()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('step',choices=['test','small','main','analysis','validate','figures','replay','check','all'])
    ap.add_argument('--cache',type=Path,default=Path(tempfile.gettempdir())/'jacket_records')
    a=ap.parse_args()
    if a.step in ('figures','replay'):
        invoke('plot.py'if a.step=='figures'else 'replay.py');sys.exit()
    n=json.loads((ROOT/'config.json').read_text())['cpu_blas']
    for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]=str(n)
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(ROOT/'src'))
    import pipeline
    from base import identity,CFG,load_json,stamp
    if not __debug__:raise RuntimeError('Python assertions required')
    logdir=ROOT/'results/logs';logdir.mkdir(parents=True,exist_ok=True)
    sys.stdout=Log(logdir/(datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+a.step+'.log'))
    sys.stderr=sys.stdout
    print('Start',stamp(),a.step,flush=True)
    settings=identity()
    print('Key',settings['key'],'environment',settings['environment'],flush=True)
    def stage(s):
        if s=='validate':invoke('validate.py')
        elif s=='figures':invoke('plot.py')
        elif s=='check':print(pipeline.verify_products(ROOT/'results/main'))
        else:pipeline.experiment(s,settings,a.cache)
    steps={'analysis':['test','small','main'],'all':['test','small','main','validate','figures','check']}
    for step in steps.get(a.step,[a.step]):stage(step)
    print('End',stamp(),flush=True)
