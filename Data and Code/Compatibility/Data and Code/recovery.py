from domains import *
import json
from functools import lru_cache
from scipy.linalg import expm
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import splu
from scipy.optimize import root as solve
data_folder=O/'mechanics'
cfg=json.loads((data_folder/'mechanics.json').read_text(encoding='utf8'))
K=np.array(cfg['K80'])
layers=np.array([[float(r[k]) for k in ('interface_m','k1','k2','k3')]for r in load(data_folder/'layers.csv')])
assert np.array_equal(layers[:,0],5.+np.arange(769)/256)
length=cfg['length_m']
step=cfg['section_step_m']
first=cfg['first_boundary_m']
sections=np.arange(int(length/step)+1)*step
sensor_positions=np.array(cfg['depths_m'])
sensor_idx=np.rint(sensor_positions/step).astype(int)
assert len(sections)==131 and np.array_equal(sections[sensor_idx],sensor_positions)
scale=np.array([1.,0.1,1000.,10000.])
def segment(k,l):
    A=np.array([[0.,1.,1./cfg['GA_s_MN'],0.],[0.,0.,0.,1./cfg['EI_MN_m2']],
                [k,0.,0.,0.],[0.,0.,-1.,0.]])
    return expm(A*l*scale[None,:]/scale[:,None])

def multiple_shooting(b,ks):
    nodes=np.unique(np.r_[sections,first,b])
    n=len(nodes);idx=np.searchsorted(nodes,sections)
    mid=(nodes[1:]+nodes[:-1])/2
    layer=np.where(mid<first,0,np.where(mid<b,1,2))
    I=np.eye(4)

    block=np.zeros((2*n,4,4));block[0,:2,:2]=np.eye(2);block[1,2:,2:]=np.eye(2)
    block[3::2]=I
    for j in range(3):
        m=(layer==j)
        for l in np.unique(np.diff(nodes)[m]):
            ids=np.flatnonzero(m&(np.diff(nodes)==l))
            block[2+2*ids]=-segment(float(ks[j]),float(l))
    cols=np.array([0,n-1]+[v for j in range(n-1) for v in (j,j+1)],dtype=np.int32)
    mat=bsr_matrix((block,cols,np.arange(0,2*n+1,2)),shape=(4*n,4*n)).tocsc()
    rhs=np.zeros((4*n,2));rhs[:2]=np.diag(1/scale[:2])
    coeff=splu(mat).solve(rhs)
    assert np.max(abs(mat@coeff-rhs))<2e-10
    states=coeff.reshape(n,4,2)*scale[None,:,None]
    assert np.max(abs(states[-1,2:]))<1e-8
    return -states[0,2:],states[idx,3]

@lru_cache(maxsize=1792)
def operator(b):
    assert 5<=b<=8
    pos=(float(b)-5)*256
    if pos==int(pos):
        ks=layers[int(pos),1:]
    else:
        k0=np.array([np.interp(b,layers[:,0],col)for col in layers[:,1:].T])
        def eq(z):
            kk,_=multiple_shooting(b,k0*np.exp(z))
            return (kk/K-1)[np.triu_indices(2)]
        sol=solve(eq,np.zeros(3),tol=1e-10)
        ks=k0*np.exp(sol.x)
    head,mat=multiple_shooting(float(b),ks)
    err=float(np.max(abs(head/K-1)))
    assert 0<ks[0]<ks[1]<ks[2] and err<1e-8,(b,err)
    return mat,ks,err

def recover(head,r):

    return np.hypot(r@head[:2],r@head[2:]).max(axis=-1)

def unit():
    a=np.array([[1.,0.,1.],[0.,1.,1.],[0.,1.,1.],[1.,0.,0.]])
    assert recover(a,np.array([1.,0.]))==np.sqrt(2)
    for b in [5.,5.9775390625,8.]:
        v,ks,err=operator(b)
        np.testing.assert_allclose(v[0],-K[1],atol=1.e-5,rtol=1.e-8)
        assert max(abs(v[-1]))<1e-9
        print('Bending operator',b,err)

def inputs(k,d,arc):
    prefix=('P50_'if k[0]=='0.5'else'P25_')+k[2]
    r=d[k]
    native=arc[prefix+'_moment']
    block=native[:,::int(step/float(k[0]))]
    assert block.shape==(3,131)
    ref=np.r_[block[0,sensor_idx],block[1:].max()]
    target=np.array([float(r[j]['signal'])for j in range(4)]+[float(r[0]['target'])])
    np.testing.assert_allclose(ref,target,atol=1e-14,rtol=5e-14)
    h=[]
    for pile in range(16,19):
        tag=prefix+'_head_'+str(pile)
        ix=arc[tag+'_index'];u=arc[tag]
        assert u.shape==(4,len(ix))and ix.min()>=0 and ix.max()<int(arc[prefix+'_head_length'])
        h.append(u)
    return h,ref

def targets(head,op,block=25):
    out=np.empty((len(op),5));out[:,:4]=recover(head[0],op[:,sensor_idx])
    out[:,4]=0.
    for u in head[1:]:
        for i in range(0,len(op),block):
            r=slice(i,i+block)
            out[r,4]=np.maximum(out[r,4],recover(u,op[r]).max(axis=1))
    return out
def points(k,head,ref,d,examples):
    params=[float(d[k][j]['signal_margin'])for j in range(4)]+[float(d[k][0]['target_margin'])]
    items=[]
    for b,role in examples:
        op,ks,error=operator(b)
        predicted=targets(head,op[None])[0]
        margin=np.array(params)-abs(ref/predicted-1.)
        if role=='target':check=[0,1,4]
        elif role in names:check=list(edges[names.index(role)])
        else:check=[]
        if check:assert margin[check].min()>-2e-9,(k,b,role,margin)
        items.append(dict(**record(k,d),candidate_m=b,role=role,k1=ks[0],k2=ks[1],k3=ks[2],
                          head_relative_error=error,**dict(zip(['d2p5','d6','d19p5','d20','target'],predicted)),
                          slack=min(margin[check])if check else None))
    return items

def analyse(root,d,pilot):
    tests=defaultdict(list)
    for r in load(src/'target/witnesses.csv'):
        if key(r)in d:tests[key(r)].append((float(r['witness_m']),'target'))
    for r in load(src/'attainment/points.csv'):
        if key(r)in d:tests[key(r)].append((5+int(r['tick'])/TICK,r['role']))
    if not pilot:
        for r in load(root/'Tables/Table6.csv'):
            tests[key(r)].append((float(r['admissible_interface_m']),'required'))
        for mesh in meshes:
            for dep in [5.98828125,5.9921875,5.6015625,5.60546875]:
                tests[mesh,'2020p092995','8'].append((dep,'conflict'))
            for dep in [5.9765625,5.98046875]:
                tests[mesh,'2020p391429','6'].append((dep,'adjacent'))
            tests[mesh,'2026p866048','7'].append((7.,'section'))
    op=np.stack([operator(b)[0]for b in layers[:,0]])
    print('Largest matrix discrepancy',max(operator(b)[2]for b in layers[:,0]))
    results=[];residuals=[]
    stored={}
    for folder in ('joint/all','interior_test/all'):
        for k,rows in itertools.groupby(load(O/folder/'library.csv'),key):
            if k not in d:continue
            g=sorted(rows,key=lambda t:float(t['interface_m']))
            stored[k]=np.array([[float(r[t])for t in ('d2p5','d6','d19p5','d20','target')]for r in g])
    for ev in sorted({k[1]for k in d}):
        with np.load(data_folder/'peaks'/(ev+'.npz'),allow_pickle=False)as arc:
            assert str(arc['event'])==ev
            for k in sorted(k for k in d if k[1]==ev):
                head,base=inputs(k,d,arc)
                predicted=targets(head,op)
                ref=stored[k]
                assert ref.shape==predicted.shape==(769,5) and (ref>0).all()
                residual=abs(predicted-ref);rel=float(np.max(residual/ref))
                assert rel<5e-8,(k,rel)
                residuals.append(dict(**record(k,d),profiles=769,max_relative=rel,max_absolute_MNm=float(np.max(residual))))
                results.extend(points(k,head,base,d,tests[k]))
    save(root/'results/recovery.csv',results)
    save(root/'results/residuals.csv',residuals)
    assert len(residuals)==len(d)
    print('Continuity solve',len(residuals)*769*5,'peak comparisons and',len(results),'point checks. Largest relative difference',max(r['max_relative']for r in residuals))
