from pathlib import Path
import sys,os,tempfile,subprocess,shutil
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from study import configure
from base import *
import frame,transient
from scipy.io import savemat
from scipy import sparse
def run():
    config=configure()
    dest=ROOT/'results/matlab';dest.mkdir(exist_ok=True,parents=True)
    matlab=os.environ.get('MATLAB') or shutil.which('matlab')
    assert matlab
    a=getmotions()
    r=next(x for x in a.itertuples()if x.event=='2013p124917')
    m,g=read_motion(r);ag,dt=transient.ground(g,m['dt_s'],1,CFG['tail_s'])
    with tempfile.TemporaryDirectory(prefix='paired_matlab_')as temp:
        temp=Path(temp);shutil.copy2(ROOT/'independent_modal.m',temp/'independent_modal.m')
        names=['K80','P80d5']
        for name in names:
            st=frame.structure(name,nf=CFG['subframes'])
            f=frame.modes(st,CFG['cut_hz'])
            r,*_=transient.transient(f,m,g,'Y',save=temp/'py.npz',skiprecover=True,light=True)
            with np.load(temp/'py.npz')as z:
                py=np.vstack([z['kinematic'][[0,1,2]],z['jacket_MPa']])
                if name.startswith('P'):py=np.vstack([py,z['pile_MNm']])
            data=dict(mass=sparse.csc_matrix(st.M),stiff=sparse.csc_matrix(st.K),inertia=st.P[:,1],
                ag=ag,dt=dt,zeta=CFG['damping'],cutoff=CFG['cut_hz'],strain=st.stress@st.R,
                motion=st.meas[:3,1,:],pile=st.mom@st.R,ref=py,refom=f['om'],reference_r=FY,
                event=m['event'])
            savemat(temp/(name+'.mat'),data,do_compression=True)
            del data,st,f
        p=subprocess.run([matlab,'-batch',"assert(license('test','MATLAB')); independent_modal"],
            cwd=temp,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:log=p.stdout.decode('utf8')
        except UnicodeDecodeError:log=p.stdout.decode('gb18030',errors='replace')
        (dest/'calculation.log').write_text(log,encoding='utf8')
        print(log[-950:])
        if p.returncode:raise RuntimeError('MATLAB error')
        shutil.copy2(temp/'crosscheck.csv',dest/'crosscheck.csv')
        dump_json(dest/'completed.json',dict(scientific_key=config['key'],date=stamp(),
                  code=filehash(__file__),matlab=filehash(ROOT/'independent_modal.m')))
if __name__=='__main__':run()
