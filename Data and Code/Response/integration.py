from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import sys
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

root=Path(__file__).resolve().parent
g=root.parent/'Screening'/'Data and Code'
sys.path[:0]=[str(g),str(g/'src')]
import response as paper
assert Path(paper.__file__).resolve()==g/'response.py'


def state(f,b):
 model=paper.inertia.create('P80d'+str(b),{'point':'baseline','rotor':'rotor','wet':'rotor_wet'}[f])
 eig,U=eigh(model.K,model.M,driver='gvd',check_finite=False)
 sel=(eig<=(2*np.pi*110)**2)
 w=np.sqrt(eig[sel]); V=U[:,sel]
 y=V.T@model.P[:,1];M=model.mom@(model.R@V)
 drift=model.meas[0,1]@V
 assert len(M)==3*2*131 and np.min(w)>1
 return w,y,M,drift


def coeff(w,gamma,dt,zeta,n=16):
 x,u=np.polynomial.legendre.leggauss(n)
 x=(x+1)/2;u=u/2
 wd=w*np.sqrt(1-zeta*zeta)
 s=(-zeta*w+1j*wd)*dt
 propag=np.exp(s[:,None]*(1-x[None,:]))
 k= -gamma*dt/wd
 left=(propag@(u*(1-x)))*k
 right=(propag@(u*x))*k
 return np.exp(s),left,right


def calculate(motion,bl,ym,coef):
 w,y,m,d=ym
 acc=np.r_[motion,np.zeros(round(30/.005)+1)]
 power=np.zeros((3,131));drift=0.
 rho,j0,j1=coef
 prev=np.zeros_like(j1)
 for k in range(1,len(acc),bl):
  n=min(len(acc)-k,bl)
  amp=np.empty((len(w),n));z=acc[k:k+n];z0=acc[k-1]
  for j in range(len(w)):
   p,last=lfilter([j1[j],j0[j]],[1.,-rho[j]],z,zi=[prev[j]+j0[j]*z0])
   prev[j]=rho[j]*p[-1]
   amp[j]=p.imag
  out0=(m@amp).reshape(3,2,131,n)
  energy=out0[:,0]**2+out0[:,1]**2
  np.maximum(power,energy.max(axis=-1),out=power)
  drift=max(drift,abs(d@amp).max())
 return np.array([drift,np.sqrt(power.max()),np.sqrt(power[1:].max())])


def run(job):
 family,b,small,D=job
 data=pd.read_csv(D/('mass/response_'+family+'.csv'),dtype={'event':str})
 if small:
  data=data[data.station.isin(['GODS','GRZ','KUZ'])]
 records=[]
 with threadpool_limits(limits=2):
  y=state(family,b)
  for zeta,q in data.groupby('zeta'):
   coef=coeff(y[0],y[1],.005,zeta)
   cof8=coeff(y[0],y[1],.005,zeta,10)
   gap=max(np.max(abs(xx-yy))for xx,yy in zip(coef,cof8))
   for _,event in q.iterrows():
    info,acc=paper.motion(event.event)
    assert info['station']==event.station and info['dt_s']==.005
    vals=calculate(acc,5000,y,coef)
    ex=event[[c+str(b) for c in ('D','P_MNm','other_MNm')]].values.astype(float)
    dr=vals/ex-1
    line=[family,b,event.event,event.station,zeta,len(y[0]),y[0][0]/2/np.pi,*vals,*dr,gap]
    records.append(line)
 return pd.DataFrame(records,columns='mass b event station zeta modes first_Hz D P other drD drP drother gap10vs16'.split())


def evaluate(path,dest,workers,pilot):
 dest.mkdir(parents=True,exist_ok=False)
 jobs=[(k,b,pilot,path) for k in ('point','rotor','wet') for b in (5,8)]
 with ProcessPoolExecutor(max_workers=min(6,workers)) as pool:
  t=pd.concat(pool.map(run,jobs),ignore_index=True)
 group=t.pivot(index=['mass','event','station','zeta'],columns='b',values=['D','P','other'])
 pairs=100*(group.xs(5,axis=1,level=1)/group.xs(8,axis=1,level=1)-1.)
 assert np.isfinite(pairs.to_numpy()).all()
 assert len(pairs)*2==len(t) and (pilot or len(t)==708)
 assert t[['drD','drP','drother']].abs().to_numpy().max()<1.e-4
 m=pd.concat([pd.read_csv(r,dtype={'event':str}) for r in sorted((path/'mass').glob('response_*.csv'))],ignore_index=True)
 q=m.merge(pairs.reset_index(),on=['mass','zeta','event','station'],validate='1:1')
 assert len(q)==len(pairs)
 q['difference_pp']=q.P-q.P_pct
 q['other_difference_pp']=q.other-q.other_pct
 q['joint_alternative']=(abs(q.D)<=1)&(q.P>5)
 assert q.joint_alternative.eq(q.joint).all()
 t.to_csv(dest/'responses.csv',index=False,float_format='%.17g')
 q.to_csv(dest/'pairs.csv',index=False,float_format='%.17g')


if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('destination',type=Path)
 parser.add_argument('--results',type=Path,default=root/'results')
 parser.add_argument('--workers',type=int,default=3)
 parser.add_argument('--pilot',action='store_true')
 a=parser.parse_args()
 if a.destination.resolve().is_relative_to(root.parent) or a.destination.exists() or not 1<=a.workers<=8:
  parser.error('Select a new folder outside the article tree and one to eight workers')
 evaluate(a.results.resolve(),a.destination.resolve(),a.workers,a.pilot)
