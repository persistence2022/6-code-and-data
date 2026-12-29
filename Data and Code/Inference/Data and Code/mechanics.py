from pathlib import Path
import json,functools
import numpy as np
import pandas as pd
from scipy.linalg import expm
from functools import lru_cache
home=Path(__file__).resolve().parent
data=home/'input'
cfg=json.loads((data/'mechanics.json').read_text(encoding='utf8'))
depths=np.array(cfg['depths_m'])
dense=5+np.arange(769)/256
cols=['d2p5','d6','d19p5','d20']

def read_table(file):
    return pd.read_csv(file,dtype={'event':str,'station':str})
def save(where,name,values):
    df=pd.DataFrame(values)
    df.to_csv(where/(name+'.csv'),index=False,float_format='%.17g',lineterminator='\n')
    return df

@functools.lru_cache(8000)
def propag(k,h):
    return expm(np.array([[0.,1,1/cfg['GA_s_MN'],0],[0,0,0.,1/cfg['EI_MN_m2']],[k,0.,0.,0],[0.,0.,-1.,0.]])*h)

def transfer(b,ks,ds):

    n=len(b);m=int(65/ds);x=np.arange(n)
    assert m*ds==65 and (2/ds)%1==0
    j=np.floor(b/ds).astype(int);shaft=(b-ds*j)
    def blocks(z,h):
        return np.stack([propag(float(k),float(d))for k,d in zip(z,np.broadcast_to(h,z.shape))])
    f1,f2,f3=(blocks(k,ds)for k in ks.T)
    cut=blocks(ks[:,2],ds-shaft)@blocks(ks[:,1],shaft)
    T=np.zeros((n,m+1,2,2));inc=np.zeros((n,m,2,2))
    for i in range(m-1,-1,-1):
        if i<2/ds:p=f1
        elif i<5/ds:p=f2
        elif i>8/ds:p=f3
        else:p=np.where((i<j)[:,None,None],f2,np.where((i>j)[:,None,None],f3,cut))
        f=p[:,2:]+T[:,i+1]@p[:,:2]
        T[:,i]=np.linalg.solve(f[:,:,2:],f[:,:,:2])
        inc[:,i]=p[:,:2,:2]-p[:,:2,2:]@T[:,i]
    u=np.zeros_like(T);u[:,0]=np.eye(2)
    for i in range(m):u[:,i+1]=inc[:,i]@u[:,i]
    return -(T@u)[:,:,1,:],T[:,0]

@lru_cache(maxsize=2)
def operator(spacing):
    ks=read_table(data/'layers.csv')
    np.testing.assert_array_equal(ks.interface_m.values,dense)
    assert np.min(ks.k1)>0 and np.all((ks.k1<ks.k2)&(ks.k2<ks.k3))
    rows,head=transfer(dense,ks[['k1','k2','k3']].values,spacing)
    tol=np.max(abs(head/np.array(cfg['K80'])-1))
    assert tol<1e-7
    return rows,tol

def envelope(hist,op,nb=96):

    X=np.concatenate([hist[:2],hist[2:]],axis=1)
    eig,Q=np.linalg.eigh(X@X.T)
    sig=np.maximum(eig, max(np.max(eig)*1e-14,1e-300))**.5
    B=Q*sig
    invB=Q.T/sig[:,None]
    tx,rx=invB@hist[:2];ty,ry=invB@hist[2:]
    d0=tx**2+ty**2;d1=rx**2+ry**2
    c=.5*(d0+d1);u=.5*(d0-d1);v=tx*rx+ty*ry
    a=op.reshape(-1,2)@B
    keys=np.mod(np.arctan2(a[:,1],a[:,0])/np.pi,1)
    ind=np.minimum((keys*nb).astype(int),nb-1)
    pad=np.hypot(u,v)*(np.pi/nb)+64*np.finfo(float).eps*max(1e-300,c.max())
    ix=np.argsort(ind);boundary=np.r_[0,np.cumsum(np.bincount(ind,minlength=nb))]
    h=np.stack([tx,rx,ty,ry])
    z=np.zeros(len(ind));seq=[]
    for k in range(nb):
        r=ix[boundary[k]:boundary[k+1]]
        if not len(r):continue
        ang=2*np.pi*(k+.5)/nb
        center=c+u*np.cos(ang)+v*np.sin(ang)
        keep=np.nonzero(center+pad>=(center-pad).max())[0]
        seq.append(len(keep))
        l=h[:,keep]
        for start in range(0,len(keep),320):
            p=l[:,start:start+320];x=a[r]
            now=(x@p[:2])**2+(x@p[2:])**2
            z[r]=np.maximum(z[r],now.max(axis=1))
    return np.sqrt(z).reshape(op.shape[:-1]),max(seq)
def scalar_check(h,a,z):
    scale=np.max(z);err=0.
    for i in range(0,len(a),8):
        op=a[i:i+8]
        v=np.hypot(op@h[:2],op@h[2:]).max(axis=1)
        err=max(err,np.max(abs(v-z[i:i+8])))
    assert err/scale<1e-9
    return err/scale

def evaluate_heads(archive,name,full=False):
    condensed=name=='K80'
    step=.125 if condensed else .5
    op,_=operator(step)
    sensors=np.arange(41)*4 if condensed else (depths*2).astype(int)
    target=np.zeros(len(dense))
    discrepancy=0.
    for j in range(3):
        vec=archive[name+'_head'][4*j:4*j+4]if full else archive[name+'_head_'+str(16+j)]
        rows=op if j else op[:,sensors,:]
        z,_=envelope(vec,rows)

        ind=np.unique(np.r_[np.linspace(0,z.size-1,23,dtype=int),np.arange(0,len(dense),256)*z.shape[1]+min(z.shape[1]-1,int(6/step))])
        discrepancy=max(discrepancy,scalar_check(vec,rows.reshape(-1,2)[ind],z.ravel()[ind]))
        if j:
            target=np.maximum(target,z.max(axis=1))
        else:
            signals=z.T.copy()
    assert (target>0).all()and(signals>0).all()
    return signals,target,discrepancy

def split(q,pitch):

    assert q.shape==(4,round(65/pitch)+1) and np.isfinite(q).all() and q.min()>=0
    peak=q.max(axis=1);z=q.argmax(axis=1)
    assert min(peak)>0 and q[2:,z[2:]].min()>0
    v3=q[2,z[2]];v4=q[3,z[3]]
    full=np.log(v4/v3);pre=np.log(q[3,z[2]]/v3);gain=np.log(v4/q[3,z[2]])
    post=np.log(v4/q[2,z[3]]);loss=np.log(q[2,z[3]]/v3)
    err=max(abs(pre+gain-full),abs(loss+post-full))
    assert err<1e-12 and gain>=0 and loss<=0 and pre<=full+1.e-14 and post>=full-1.e-14
    return dict(**{f'M{k+5}':a for k,a in enumerate(peak)},z7_m=z[2]*pitch,z8_m=z[3]*pitch,
       old7=q[2,z[2]],old8=q[3,z[2]],new7=q[2,z[3]],new8=q[3,z[3]],
       total=full,locked7=pre,reselect8=gain,locked8=post,reselect7=loss,identity=err,
       rebound=int(full>0),enabled=int(pre<=0<full),already=int(pre>0),
       changes=int(z[2]!=z[3]),argmin_m=peak.argmin()+5,
       endpoint_excess_pct=100*(min(peak[0],peak[3])/min(peak)-1))
def controlled(x,y):
    assert len(x)==len(y)==769 and np.allclose(x,5+np.arange(769)/256,rtol=0,atol=1e-12)
    assert min(y)>0
    a=np.log(y[-1]/y[512])
    return dict(total=a,rise=int(a>0),best_m=x[np.argmin(y)],worst_m=x[np.argmax(y)],
           four_min_m=x[::256][np.argmin(y[::256])],five=y[0],seven=y[512],eight=y[768],minimum=min(y),
           endpoint_pct=100*(min(y[0],y[-1])/min(y)-1),four_pct=100*(min(y[::256])/min(y)-1))

def process_history(job):
    event,station,group,full=job
    lib=[];records=[];reversal=[];frozen=[];static=None
    directory='histories' if full else 'peaks'
    with np.load(data/directory/(event+'.npz'),allow_pickle=False)as archive:
        assert str(archive['event'])==event
        if group!='new':
            x,t,err=evaluate_heads(archive,'K80',full)
            static=(event,station,group,x,t,err)
        for mesh,key in ((.5,'P50'),(.25,'P25')):
            measured=[]
            for b in range(5,9):
                label=key+'_'+str(b)
                x,t,err=evaluate_heads(archive,label,full)
                z=archive[label+'_moment'];measured.append(z)
                section=z[:,::int(.5/mesh)]
                assert section.shape==(3,131)
                y=section[0,(depths*2).astype(int)];peak=section[1:].max()
                base=dict(event=event,station=station,group=group,b_m=b,mesh_m=mesh)
                lib.append(pd.DataFrame(dict(**base,interface_m=dense,target=t,**dict(zip(cols,x)))))
                i=(b-5)*256
                for j,d in enumerate(depths):
                    records.append(dict(**base,depth_m=d,signal=y[j],target=peak,reference=x[1,::64].max(),
                        bias_x=abs(y[j]/x[j,i]-1),bias_t=abs(peak/t[i]-1),finer_target=z[1:].max(),projection_residual=err))
                frozen.append(dict(event=event,station=station,mesh_m=mesh,driving_b_m=b,**controlled(dense,t)))
            for step in ([.5] if mesh==.5 else [.25,.5]):
                m=np.stack(measured)[:,:,::int(step/mesh)]
                for label,j in [('any',0),('other',1)]:
                    reversal.append(dict(mesh_m=mesh,spacing_m=step,event=event,station=station,target=label,
                                         **split(m[:,j:].max(axis=1),step)))
    return pd.concat(lib,ignore_index=True),records,reversal,frozen,static
