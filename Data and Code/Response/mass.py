from pathlib import Path
import sys
here=Path(__file__).resolve().parent
src=here.parent/'Screening'/'Data and Code'
from_source=here.parent/'Direction'/'Data and Code'
sys.path[:0]=[str(src),str(src/'src')]
import response as run
from response import inertia,frame,transient
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits


def read(p):
    return pd.read_csv(p, dtype={'event':str,'station':str},keep_default_na=False)
def test():
    a=read(from_source/'results/single_axis.csv')
    x=a[(a.axis=='Y')&(a.mesh_m==0.5)&(a.depth_grid_m==0.5)&(a.family==80)&(a.nf==8)&(a.cut==110)].copy()
    assert len(x)==59 and len(set(x.event))==59
    ev=run.events()
    assert set(x.event)==set(ev)
    return x.set_index('event')
def peak(sol,acc,dt,zeta):
    a,dt=transient.ground(acc,dt,1,30)
    q=transient.modal(a,dt,sol['om'],sol['F'][:,1],zeta)
    tower=float(np.max(np.abs(sol['meas'][0,1,:]@q)))
    op=sol['mom']
    count=op.shape[0]//6
    assert count==131
    best=np.zeros((3,count))
    for i in range(0,len(a),3072):
        mom=(op@q[:,i:i+3072]).reshape(3,2,count,-1)
        best=np.maximum(best,np.max(mom[:,0]**2+mom[:,1]**2,axis=2))
    n,z=np.unravel_index(best.argmax(),best.shape)
    return [tower,np.sqrt(best.max()),16+n,z/2,np.sqrt(best[1:].max())]

def cases(folder,label,ids,zetas):
    x=test()
    variants={'point':'baseline','rotor':'rotor','wet':'rotor_wet'}
    states={}
    rows=[]
    modes=[]
    for b in [5,8]:
        system=inertia.create('P80d'+str(b),variants[label])
        states[b]=frame.modes(system,110)
        m=states[b]['meta']
        assert m['nf']==8 and m['ns']==2
        modes.append(dict(mass=label,b_m=b,f1_Hz=m['f1_Hz'],modes=m['nmode'],active=m['active']))
    for key in ids:
        m,v=run.motion(key)
        assert m['station']==x.loc[key,'station'] and m['dt_s']==.005
        for zeta in zetas:
            row=dict(event=key,station=m['station'],group=x.loc[key,'group'],mass=label,zeta=zeta)
            for b in [5,8]:
                vals=peak(states[b],v,m['dt_s'],zeta)
                for u,s in zip(vals,['D','P_MNm','pile','depth_m','other_MNm']):
                    row[s+str(b)]=u
                if label=='point' and zeta==.02:
                    for a,f in [(0,'D'+str(b)),(1,'dynamic'+str(b)+'_MNm')]:
                        assert abs(vals[a]/x.loc[key,f]-1)<1.e-7
            for name,col in [('D','D'),('P','P_MNm'),('other','other_MNm')]:
                row[name+'_pct']=100*(row[col+'5']/row[col+'8']-1)
            row['joint']=int(abs(row['D_pct'])<=1 and row['P_pct']>5)
            rows.append(row)
    frame_out=pd.DataFrame(rows)
    assert len(frame_out)==len(ids)*len(zetas)
    for name,table in [('response',frame_out),('modes',pd.DataFrame(modes))]:
        table.to_csv(folder/(name+'_'+label+'.csv'),index=False,float_format='%.17g')


def run_cases(folder,kind):
    folder.mkdir(exist_ok=True,parents=True)
    ids=list(test().index)
    with threadpool_limits(2):
        if kind=='example':
            cases(folder,'point',['2013p124917','3528839'],[.02])
        else:
            for label in (['point','rotor','wet'] if kind=='all' else [kind]):
                cases(folder,label,ids,[.02,.05])


if __name__=='__main__':
    run_cases(Path(sys.argv[1]).resolve(),sys.argv[2])
