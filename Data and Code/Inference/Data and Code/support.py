import numpy as np

def support(hist, sectors=128):

    x=np.concatenate((hist[:2],hist[2:]),axis=1)
    eig,q=np.linalg.eigh(x@x.T)
    inv=q.T/np.maximum(eig,max(eig.max()*1e-14,1e-300))[:,None]**.5
    tx,rx=inv@hist[:2];ty,ry=inv@hist[2:]
    d0=tx*tx+ty*ty;d1=rx*rx+ry*ry
    c=.5*(d0+d1);u=.5*(d0-d1);v=tx*rx+ty*ry
    pad=np.hypot(u,v)*(np.pi/sectors)+128*np.finfo(float).eps*max(1e-300,c.max())

    active=np.zeros(len(c),dtype=bool)
    for i in range(sectors):
        a=(2*i+1)*np.pi/sectors
        z=c+u*np.cos(a)+v*np.sin(a)
        active|=(z+pad>=(z-pad).max())
    return np.flatnonzero(active)

def pack(src,dest):
    data={};rows=[]
    with np.load(src,allow_pickle=False)as f:
        for name in f.files:
            a=f[name]
            if not name.endswith('_head'):
                data[name]=a
                continue
            assert a.shape[0]==12
            data[name+'_length']=a.shape[1]
            for j in range(3):
                h=a[4*j:4*j+4];idx=support(h)
                key=name+'_'+str(16+j);data[key]=h[:,idx];data[key+'_index']=idx
                rows.append([src.stem,name[:-5],16+j,a.shape[1],len(idx)])
    np.savez_compressed(dest,**data)
    return rows

if __name__=='__main__':
    from pathlib import Path
    import argparse
    p=argparse.ArgumentParser(description='Reduce the event archives described in the guide.')
    p.add_argument('histories',type=Path)
    p.add_argument('destination',type=Path)
    args=p.parse_args()
    args.destination.mkdir(exist_ok=True,parents=True)
    sources=sorted(args.histories.glob('*.npz'))
    assert len(sources)==59 and args.histories.resolve()!=args.destination.resolve()
    for src in sources:
        pack(src,args.destination/src.name)
