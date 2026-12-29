from pathlib import Path
import os,sys,argparse
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
sys.dont_write_bytecode=True
import monopile as mp
import one_load
home=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=('test','example','solve','sensitivity','refine','dense','complete'))
    parser.add_argument('destination',type=Path,nargs='?')
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    mp.midas_source.files()
    if args.task=='test':
        mp.test()
        one_load.validate()
        return
    if args.destination is None:
        parser.error('Choose an output directory')
    dest=args.destination.resolve()
    if dest.is_relative_to(home.parent) or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        parser.error('Choose a new or empty output directory outside the distributed materials')
    dest.mkdir(exist_ok=True,parents=True)
    fields={'section':('LoadCell','SG'),'slope':('LoadCell','SG'),'sensors':('LoadCell','SG'),'common':('LoadCell',)}
    suites={'example':['section'],'solve':['section'],'sensitivity':['slope','sensors','common'],'refine':['section'],'dense':['section']}
    import numpy as np
    for action in (['solve','refine','dense','sensitivity'] if args.task=='complete' else [args.task]):
        factor={'refine':2,'dense':8}.get(action,1)
        mp.grid=np.unique(np.r_[np.arange(40*factor,90*factor+1)/(100*factor),2/3])
        one_load.E=np.logspace(-6,0,48*factor+1)
        mp.levels=[6.] if action=='dense' else [.5,1.,2.,4.,6.,8.,10.]
        for mode in suites[action]:
            folder=dest/action/mode
            mp.run(folder,pilot=action=='example',readout=mode,selected=fields[mode])
            one_load.run(folder)
    if args.task=='complete':
        from diagnostics import summarize
        summarize(dest)

if __name__=='__main__':
    main()
