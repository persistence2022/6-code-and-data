import os,sys,datetime,json,hashlib,tempfile,subprocess,argparse
from pathlib import Path
home=Path(__file__).resolve().parent
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]=str(json.loads((home/'config.json').read_text())['cpu_blas'])
sys.path.insert(0,str(home/'src'));sys.dont_write_bytecode=True
import pipeline,checks,frame
from base import *
from run import Log
def configure():
    p=load_json(home/'production.json')
    CFG['subframes']=p['subframes']
    pipeline.ROOT=home/'production'
    x=identity()
    for q in ('production.json','study.py'):
        x['files'][q]=filehash(home/q)
    x['key']=hashlib.sha256(json.dumps([x['files'],x['environment']],sort_keys=True).encode()).hexdigest()
    return x
def invoke(*args):
    subprocess.run([sys.executable,'-B','-u',*args],cwd=home,check=True)
def main():
    if not __debug__:raise RuntimeError('Run without -O')
    arg=argparse.ArgumentParser()
    arg.add_argument('stage',nargs='?',default='study',choices=['test','small','main','study','baseline','refinement','sensitivity','extend','check','plots','replay','all'])
    arg.add_argument('--cache',type=Path,default=Path(tempfile.gettempdir())/'jacket_records')
    a=arg.parse_args()
    if a.stage in ('baseline','all'):invoke('run.py','analysis','--cache',str(a.cache))
    if a.stage in ('refinement','all'):
        invoke('run.py','validate');invoke('mesh_extension.py')
    if a.stage=='replay':invoke('replay.py');return
    ctx=configure();out=pipeline.ROOT/'results'
    logs=out/'logs';logs.mkdir(parents=True,exist_ok=True)
    sys.stdout=Log(logs/(datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+a.stage+'.log'));sys.stderr=sys.stdout
    print('Start',stamp(),a.stage,'n_jacket',CFG['subframes'],'key',ctx['key'],flush=True)
    for s in ['test','small','main']:
        if a.stage in (s,'study','all'):pipeline.experiment(s,ctx,a.cache)
    if a.stage in ('check','study','all'):
        assert load_json(out/'main/completed.json')['key']==ctx['key']
        print(pipeline.verify_products(out/'main'))
    if a.stage in ('sensitivity','all'):invoke('sensitivity.py')
    if a.stage in ('extend','all'):invoke('extend.py')
    if a.stage in ('plots','all'):invoke('plot.py')
    print('Finished',stamp(),flush=True)
if __name__=='__main__':main()
