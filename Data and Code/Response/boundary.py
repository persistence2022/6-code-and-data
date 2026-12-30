from pathlib import Path
import csv
import math
import argparse
import itertools
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull
from scipy.optimize import brentq
from scipy.integrate import quad
from functools import lru_cache


def readcsv(path):
 with path.open(encoding='utf-8-sig',newline='') as f:
  return list(csv.DictReader(f))


def writecsv(path,keys,rows):
 with path.open('w',encoding='utf-8',newline='') as f:
  writer=csv.writer(f)
  writer.writerow(keys)
  writer.writerows(rows)


root=Path(__file__).resolve().parent
G=root.parent
Z=G/'Mechanics'/'Data and Code'/'table_data'
p=G/'Pile/Data and Code/input'
i=G/'Inference/Data and Code/input'
_,E,GG,rho,d,th=np.genfromtxt(p/'reference/properties.csv',delimiter=',',skip_header=1)[4]
nu=E/(2*GG)-1; L=65.
r=((d-2*th)/d)**2
kf=6*(1+nu)**2/(7+14*nu+8*nu**2+(4*r/(1+r)**2)*(5+10*nu+4*nu**2))
EI=E*math.pi*(d**4-(d-2*th)**4)/64e6
GA=GG*math.pi*th*(d-th)*kf/1.e6


def forward(k,h,n=16):
 a=np.array([[0.,1.,1.e3/GA,0.],[0.,0.,0.,1.e3/EI],[k/1.e3,0.,0.,0.],[0.,0.,-1.,0.]])*h
 t=np.eye(4); y=t.copy()
 for j in range(1,n+1):
  t=t@a/j
  y+=t
 return y
@lru_cache

def structure(N):
 col=4*np.arange(N)[:,None,None]+np.arange(4)[None,None,:]+np.zeros((1,4,1),int)
 row=2+4*np.arange(N)[:,None,None]+np.arange(4)[None,:,None]+np.zeros((1,1,4),int)
 tot=4*(N+1)
 rows=np.r_[row.ravel(),np.arange(tot)]
 cols=np.r_[col.ravel(),0,1,np.arange(4,tot),tot-2,tot-1]
 rhs=np.zeros((tot,2));rhs[:2]=np.eye(2)
 return rows,cols,rhs

def global_state(b,k,ds=.5,order=16):
 N=round(L/ds)
 e=np.arange(N)*ds
 kt=np.array(k)
 mats=np.stack([forward(v,ds,order)for v in kt])
 F=mats[np.searchsorted([2,b],e,side='right')]
 if b%ds:
  j=int(b/ds)
  F[j]=forward(k[2],ds-b%ds,order)@forward(k[1],b%ds,order)
 rows,cols,rhs=structure(N)
 mat=coo_matrix((np.r_[-F.ravel(),np.ones(len(rhs))],(rows,cols)),shape=(len(rhs),len(rhs))).tocsc()
 s=spsolve(mat,rhs).reshape(N+1,4,2)
 return -1.e3*s[0,2:],1.e3*s[:,3,:]

def convex(a,b):

 hulls=[ConvexHull(np.vstack((mat,-mat)))for mat in (a,b)]
 aa,bb=[h.points[h.vertices] for h in hulls]
 normals=np.vstack([h.equations[:,:2]for h in hulls])
 pa=(aa@normals.T).max(0);pb=(bb@normals.T).max(0)
 r=np.max(abs(pa-pb)/(pa+pb))

 def directed(A,B,H):
  keep=(A@H.equations[:,:2].T+H.equations[:,2]).max(1)>0
  if not np.any(keep):return 0.
  u=A[keep,None,:]-B[None,:,:]
  v=np.roll(B,-1,axis=0)-B
  t=np.clip(np.sum(u*v,axis=-1)/np.sum(v*v,axis=-1),0.,1.)
  return np.max(np.min(np.linalg.norm(u-t[:,:,None]*v[None,:,:],axis=-1),axis=1))
 hd=max(directed(aa,bb,hulls[1]),directed(bb,aa,hulls[0]))
 return hd,100*r

def boundary(D,H):
 heads={}
 for r in readcsv(Z/'TableS4.csv'):
  x,y,w=[float(r[o]) for o in ['K11_MN_m','K12_MN','K22_MNm']]
  heads[round(100*float(r['coupling']))]=np.array([[x,y],[y,w]])
 ks={}
 for a in readcsv(p.parent/'results/certificate/all/inclusion.csv'):
  fam=int(a['family']);b=float(a['b_m'])
  ks[(fam,b)]=[(int(a[j+'_lo'])+int(a[j+'_hi']))/(2**305)for j in ('k1','k2','k3')]

 dirs={}; audit=[]; tol=[]; dif=[];pure=[]
 for fam,b in sorted(ks):
  k=ks[fam,b];K=heads[fam];K2,R=global_state(b,k,.125)
  tol.append(np.max(abs(K2/K-1)))
  L0=np.linalg.cholesky(K)
  X=np.linalg.solve(L0,R.T).T
  dirs[fam,b]=X
  pure.append([fam,b,float(np.max(abs(X[:,1]))),np.argmax(abs(X[:,1]))*.125,abs(X[0,1])-np.max(abs(X[1:,1]))])
  yield_k=K2
  uc=np.linalg.solve(yield_k,[0,1])[0];cc=-k[0]*uc
  for QN in (10,100,1000):
   Q=QN/1.e6
   init=np.r_[np.linalg.solve(yield_k,[-Q,1]),Q/1.e3,-1.e-3]
   shear=lambda z:1.e3*forward(k[0],z)[2]@init
   z=brentq(shear,0,1,xtol=1.e-15)
   gain=quad(shear,0,z,epsabs=1.e-21)[0]
   audit.append([fam,b,QN,cc,z,gain,100*abs(z*cc/Q-1),100*abs(gain*2*cc/Q**2-1)])
 assert len(ks)==26 and max(tol)<1.e-8 and all(q[3]==0 and q[4]>0 for q in pure)
 for a in readcsv(D/'static/polygon_distances.csv'):
  f,l,h=int(a['family']),float(a['b1']),float(a['b2'])
  X,Y=dirs[f,l],dirs[f,h]
  peak,radius=convex(X,Y)
  section=np.linalg.norm(X-Y,axis=1)
  sign=abs(X[:,1]-Y[:,1])
  dif.append([f,l,h,section.max(),np.argmax(section)*.125,peak,radius,sign.max(),np.argmax(sign)*.125,abs(peak-float(a['peak'])),abs(section.max()-float(a['section'])),abs(radius-float(a['radius_pct']))])
 assert len(dif)==156 and max(max(x[-3:])for x in dif)<1.e-7
 writecsv(H/'distances.csv','eta100 b1 b2 section_MNm section_depth_m peak_MNm radius_pct couple_diff_MNm couple_at_m delta_peak_MNm delta_section_MNm delta_radius_pp'.split(),dif)
 writecsv(H/'couples.csv','eta100 b peak_MNm peak_on_grid_m lead_over_buried_MNm'.split(),pure)
 writecsv(H/'shears.csv','eta100 b Q_N c_MN_per_m critical_m gain_MNm rel_depth_pct rel_gain_pct'.split(),audit)
 rows=readcsv(i/'layers.csv')
 ops=[];ec=[];dc=[];targets=[]
 for a in rows:
  b=float(a['interface_m']);k=[float(a[j])for j in ('k1','k2','k3')]
  K,R=global_state(b,k)
  ec.append(np.max(abs(K/heads[80]-1)))
  if b%0.25==0:
   _,R2=global_state(b,k,.25,20)
   dc.append(np.max(abs(R-R2[::2]))/np.max(abs(R2)))
  ops.append(R)
  targets.append([b,ec[-1],*K[np.triu_indices(2)]])
 assert len(ops)==769 and max(ec)<1.e-8 and max(dc)<1.e-9
 writecsv(H/'matrices.csv',['interface_m','relative_error','K11_MN_m','K12_MN','K22_MNm'],targets)
 return np.array(ops)


def signals(dir0,dest,op):
 events=pd.read_csv(i/'earthquakes.csv',dtype={'event':str})
 assert len(events)==59 and events.event.nunique()==59
 train=events.query('group=="development"')
 sets=events.query('group!="development"')
 assert len(train)==9 and len(sets)==50 and sets.station.nunique()==45
 assert set(train.station)&set(sets.station)=={'TBAS'} and not(set(train.event)&set(sets.event))
 nodes=[5,12]
 def peak(u,hs):

  a=u.reshape(-1,2)
  res=np.empty(len(a))

  X=hs[:2];Y=hs[2:]
  for j in range(0,len(a),4096):
   s=a[j:j+4096]
   res[j:j+len(s)]=np.sqrt(np.max((s@X)**2+(s@Y)**2,axis=1))
  return res.reshape(u.shape[:-1])
 def cases(sel,typ='P50'):
  for meta in sel.itertuples():
   cyclic=meta.group!='development'
   with np.load(i/'peaks'/(meta.event+'.npz')) as file:
    for bb in ([5,6,7,8] if cyclic else [5,8]):
     name=f'{typ}_{bb}'
     d=file[name+'_moment'][:,::(1 if typ=='P50' else 2)]
     assert d.shape==(3,131)
     s=file[name+'_head_16']
     y=peak(op[:,nodes],s).T
     t=np.maximum.reduce([peak(op,file[name+'_head_'+str(k)]).max(axis=1) for k in (17,18)])
     yield dict(event=meta.event,station=meta.station,group=meta.group,b=bb,mesh=0.5 if typ=='P50' else 0.25), y,t, d[0,nodes], d[1:].max()
 def constraints(y,t,u,v,tau=.01):

  o=np.argsort(t)
  low=(1-v)*t[o];high=(1+v)*t[o]
  left,right=np.where((1-tau)*high[None,:]>(1+tau)*low[:,None])
  a=y*(1-u[:,None]);b=y*(1+u[:,None])
  A=np.maximum(a[:,o[left]],a[:,o[right]])
  B0=np.minimum(b[:,o[left]],b[:,o[right]])
  return a,b,A,B0
 def cut(x):
  if x.shape[1]==0:return np.inf,np.inf
  return x[1].min(),x.max(axis=0).min()

 tr=list(cases(train))
 u=np.max([abs(Y/y[:,256*(m['b']-5)]-1.) for m,y,t,Y,T0 in tr],axis=0)+32*np.finfo(float).eps
 v=np.max([abs(T0/t[256*(m['b']-5)]-1.) for m,y,t,Y,T0 in tr])+32*np.finfo(float).eps
 scale=np.median([np.max(y[1,::64])for _,y,_,_,_ in tr])/10
 ec=[]
 for meta,y,t,Y,T0 in tr:
  a,b,A,B0=constraints(y,t,u,v)
  ec.append(cut((A-B0)/(A+B0+2*scale)))
 e=min(np.min(ec,axis=0))/2;f=e*scale
 def check(L,U):
  a=(L<=1).all(axis=0)&(U>=0).all(axis=0)&(U>=L).all(axis=0)
  if not a.any():return False
  L=L[:,a];U=U[:,a]
  if np.any(((L<=0)&(U>=1)).all(axis=0)):return True
  def line(l,h):
   perm=np.argsort(l)
   pp=np.maximum.accumulate(h[perm])
   return bool(len(perm) and l[perm[0]]<=0 and pp[-1]>=1 and (l[perm[1:]]<=pp[:-1]).all())
  if len(L)==1:return line(L[0],U[0])
  y=np.unique(np.clip(np.r_[0.,1.,L[1],U[1]],0.,1.))
  for p,q in zip(y,y[1:]):
   ids=(L[1]<=p)&(U[1]>=q)
   if not line(L[0,ids],U[0,ids]): return False
  return True
 def subtest(A,B,T1,T2,Y,T0,h,box,eps):
  a,b,c,d=box
  eligible=(T1*d<=T0*(1-eps))&(T2*c>=T0*(1+eps))
  lo=(b*(1-e)*A[:,eligible]+Y[:,None]*(eps-1+e))/(2*h[:,None])
  hi=1+(a*(1+e)*B[:,eligible]-Y[:,None]*(1+e+eps))/(2*h[:,None])
  return check(lo,hi)
 def subdivide(A,B,T1,T2,Y,T0,delta):
  h=f+e*Y
  args=(A,B,T1,T2,Y,T0,h)
  queue=[(1-delta,1+delta,1-delta,1+delta)]
  visits=0
  while queue:
   box=queue.pop()
   visits+=1
   if visits>12000:raise ArithmeticError('Subdivision budget exceeded')
   if subtest(*args,box,1.e-9):continue
   a,b,c,d=box
   x,y=(a+b)/2,(c+d)/2
   for g,h0 in itertools.product([x,a,b],[y,c,d]):
    if not subtest(*args,(g,g,h0,h0),-1.e-9):return 0,visits
   assert b-a>1e-13
   queue.extend([(a,x,c,y),(a,x,y,d),(x,b,c,y),(x,b,y,d)])
  return 1,visits

 z=pd.read_csv(dir0/'uniform_cases.csv',dtype={'event':str,'layout':str})
 idx=['event','mesh_m','b_m','layout','band_pct']
 cases0=z.set_index(idx).to_dict(orient='index')
 rows=[];gain=[]
 for m,x,t,y,T0 in itertools.chain(cases(sets),cases(sets,'P25')):
  A,B,A1,B1=constraints(x,t,u,v)
  c=cut(((1-e)*A1-(1+e)*B1)*.5)
  T1,T2=t*(1-v),t*(1+v)
  for j,layout in enumerate(['6','2.5+6']):
   ix=[1]if j==0 else [0,1]
   args=A[ix],B[ix],T1,T2,y[ix],T0
   for w in [0,.05,.1,.2,.5]:
    ids=[m['event'],m['mesh'],m['b'],layout,w]
    t0=cases0[tuple(ids)]
    pr=int(c[j]*(1-w/100.)>f)
    cv,nn=subdivide(*args,w/100.)
    if not t0['coverage']:
     g,H0=t0['uncovered_gain16'],t0['uncovered_gain17_18']
     assert max(abs(g-1),abs(H0-1))<=w/100.+1.e-14
     assert not subtest(*args,e*y[ix]+f,(g,g,H0,H0),-1.e-11)
    rows.append(ids+[pr,cv,pr*cv,nn])
    assert (pr,cv,pr*cv)==tuple(t0[s]for s in ['precision','coverage','joint']),rows[-1]
   for name,g1,g2,f0 in [('common',g,g,f) for g in [-1,-.5,-.2,-.1,-.05,0,.05,.1,.2,.5,1]]+[('measured',g,0,f)for g in [-.1,.1]]+[('target',0,g,f)for g in [-.1,.1]]+[('floor',0,0,q*EI/1.5e6)for q in [.005,.01,.02,.05,.1,.2,1.]]:
    a1=1+g1/100.;b1=1+g2/100.
    pr=int(c[j]*a1>f0)
    cv=int(subtest(*args,e*y[ix]+f0,(a1,a1,b1,b1),0.))
    gain.append([m['event'],m['mesh'],m['b'],layout,name,g1,g2,round(f0*1.5e6/EI,7),pr,cv,pr*cv])
 out1=pd.DataFrame(rows,columns=idx+['precision','coverage','joint','visits'])
 assert len(rows)==4000
 out1.drop(columns='visits').to_csv(dest/'bands.csv',index=False)
 k=idx[:-1]+['kind','bias16_pct','bias17_18_pct','floor_ue']
 out2=pd.DataFrame(gain,columns=k+['precision','coverage','joint'])
 r=pd.read_csv(dir0/'specified_cases.csv',dtype={'layout':str,'event':str});r.floor_ue=r.floor_ue.round(7)
 u1=out2.merge(r,on=k,validate='1:1')
 assert len(u1)==len(gain)==17600
 for q in ['precision','coverage','joint']:assert (u1[q+'_x']==u1[q+'_y']).all()


if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('destination',type=Path)
 parser.add_argument('--results',type=Path,default=root/'results')
 args=parser.parse_args()
 target=args.destination.resolve()
 if target.is_relative_to(root.parent) or target.exists():
  parser.error('Select a new directory outside the article tree')
 target.mkdir(parents=True)
 with threadpool_limits(1):
  op=boundary(args.results,target)
  signals(args.results/'gain',target,op)
