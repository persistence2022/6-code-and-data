from pathlib import Path
import sys,os,re,gc,time,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'));sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
from base import *
from scipy.linalg import block_diag,solve
import frame,transient,assessment
from study import configure
EXT=ROOT/'external'
OUT=ROOT/'results/rotor'
def offsets():
    path=EXT/'IEA-15-240-RWT_ElastoDyn_blade.dat'
    assert filehash(path)==load_json(EXT/'source.json')['sha256']
    t=np.loadtxt(io.StringIO('\n'.join(path.read_text().split('EdgStff')[-1].splitlines()[2:52])))
    assert t.shape==(50,6) and t[0,0]==0. and t[-1,0]==1.
    text=(REF/'upstream/IEA-15-240-RWT-Jacket_ElastoDyn.dat').read_text()
    def get(n):return float(re.search(r'^\s*(\S+)\s+'+re.escape(n)+r'\s',text,re.M).group(1))
    phi=np.deg2rad(get('ShftTilt'));cone=np.deg2rad(get('PreCone(1)'))
    axis=np.array([np.cos(phi),0,np.sin(phi)]);vertical=np.array([-np.sin(phi),0.,np.cos(phi)])
    hub=axis*get('OverHang')+np.array([0.,0.,get('Twr2Shft')])
    R=get('HubRad');L=get('TipRad')-R
    def point(x):
        T=np.c_[np.eye(3),-frame.skew(x)]
        return T.T@T
    A=get('YawBrMass')*point([0,0,0])+get('HubMass')*point(hub)
    A+=get('NacMass')*point([get(k)for k in ['NacCMxn','NacCMyn','NacCMzn']])
    A[3:,3:]+=np.outer(axis,axis)*get('HubIner');A[5,5]+=get('NacYIner')

    z,w=np.polynomial.legendre.leggauss(3)
    bm=0.
    for i in range(3):
        u=vertical*np.cos(2*np.pi*i/3)+np.array([0.,1.,0.])*np.sin(2*np.pi*i/3)
        for t0,t1 in zip(t[:-1],t[1:]):
            for s,ws in zip((z+1)/2,w/2):
                station=t0+s*(t1-t0)
                mass=ws*station[3]*(t1[0]-t0[0])*L
                x=station[0]*L
                y=hub+R*u+x*(np.cos(cone)*u+np.sin(cone)*axis)
                A+=mass*point(y);bm+=mass
    assert np.min(np.linalg.eigvalsh(A))>0
    return A,bm/3
def inertial_extension(st):
    t,m=frame.topdata();n=len(t)-1
    assert st.meta['nt']==1
    b=np.zeros((n+1,n+1));torsion=0
    for i,(u,v) in enumerate(zip(t[:-1],t[1:])):
        L=HEIGHT*(v[0]-u[0]);EI=(u[2]+v[2])/2
        b[i:i+2,i:i+2]+=EI/L*np.array([[4,2],[2,4]])
        torsion+=L/(2*EI*80.77/210.)
    h=np.linalg.solve(b[1:,1:],np.eye(n)[:,-1])

    k=np.diag([1/h[-1],1/h[-1],1/torsion])
    Rt=st.R[frame.idx(st.top)]
    A,bmass=offsets()
    diff=A-np.diag([m,m,m,0.,0.,0.])
    q=np.c_[Rt,np.vstack((np.zeros((3,3)),np.eye(3)))]
    ix=np.flatnonzero(np.max(abs(q),axis=0)>0)
    st.K=block_diag(st.K,k);st.M=block_diag(st.M,np.zeros((3,3)))
    st.M[np.ix_(ix,ix)]+=q[:,ix].T@diff@q[:,ix]
    st.P=np.vstack([st.P,np.zeros((3,3))])+q.T@diff[:,:3]
    check=abs(q[:3]@np.r_[np.zeros((st.K.shape[0]-3,3)),np.eye(3)]).max()
    assert check<1e-12
    R=np.zeros((st.R.shape[0],3))
    for i in range(n):
        j=st.top-(n-1)+i
        R[frame.idx(j)[3:6],:]=np.diag([h[i]/h[-1],h[i]/h[-1],
                 sum(HEIGHT*(v[0]-u[0])/((u[2]+v[2])*80.77/210) for u,v in zip(t[:i+1],t[1:i+2]))/torsion])
    st.R=np.c_[st.R,R];st.head=np.pad(st.head,[(0,0),(0,3)])
    st.meas=np.pad(st.meas,[(0,0),(0,0),(0,3)])
    st.meta.update(blade_kg=bmass,top_kg=A[0,0],active=len(st.K),zero_mass=st.meta['zero_mass']-3)
    st.meta['total_horiz_kg']+=A[0,0]-m
    np.testing.assert_allclose(st.R[frame.idx(st.top)],q,atol=1e-12)
    return st
def wet(st):
    nf=st.meta['nf'];d=0;growth=water=hydro=0.;added=np.zeros(3)
    block=np.zeros((31+len(frame.BAR)*(nf-1),3,3))
    for nr,n1,n2,sec,_,_ in frame.BAR:
        D,t=frame.SECT[sec-1,-2:];a=frame.POINT[n1-1];b=frame.POINT[n2-1]
        e=(b-a)/np.linalg.norm(b-a);unit=np.eye(3)-np.outer(e,e)
        shape=[n1-1]+list(range(31+d,31+d+nf-1))+[n2-1];d+=nf-1
        for j in range(nf):
            x=a+(b-a)*j/nf;dx=(b-a)/nf
            z=x[-1];de=dx[-1]
            cuts=sorted([0.,1.]+[float((h-z)/de)for h in [-40.,0.,13.]if de!=0 and 0<(h-z)/de<1])
            for xi,xj in zip(cuts,cuts[1:]):
                mid=(xi+xj)/2;z0=z+mid*de
                dl=np.linalg.norm(dx)*(xj-xi)
                od=D+.10 if -40<=z0<=13 else D
                mg=1325*dl*np.pi*(od**2-D**2)/4
                w=1025*dl*np.pi*(D-2*t)**2/4 if nr<=15 and z0<0 else 0.
                am=.2*1025*dl*np.pi*od**2/4 if z0<0 else 0.
                B=(mg+w)*np.eye(3)+am*unit
                block[shape[j]]+=B*(1-mid);block[shape[j+1]]+=B*mid
                water+=w;growth+=mg;hydro+=am;added+=B.diagonal()
    for j,A in enumerate(block):
        q=st.R[frame.idx(j)[:3]]
        s=np.flatnonzero(np.max(abs(q),axis=0)>0)
        if len(s):
            T=q[:,s];st.M[np.ix_(s,s)]+=T.T@A@T;st.P[s]+=T.T@A
    st.meta.update(growth_kg=growth,contained_kg=water,normal_coefficient_kg=hydro,added_x_kg=added[0],added_y_kg=added[1])
    st.meta['total_horiz_kg']+=added[1]
    return st
def create(model,level):
    st=frame.structure(model,nf=CFG['subframes'])
    if 'wet' in level:wet(st)
    if 'rotor' in level:inertial_extension(st)
    return st
def fields(f):
    w=f['om'];gamma=f['F'];m=f['meta']
    rows=[]
    for i in (0,1):
        pair=[0,1];idx=np.argmax(abs(gamma[:2,i]))
        hz=w[idx]/(2*np.pi)
        comp=[.213,.211][i]
        rows.append(dict(model=m['label'],axis='XY'[i],Hz=hz,publication_Hz=comp,rel_pct=100*(hz/comp-1),mode=idx+1))
    return rows
def run(pre=False):
    t0=time.perf_counter()
    key=hashlib.sha256((configure()['key']+filehash(__file__)+filehash(EXT/'source.json')).encode()).hexdigest()
    OUT.mkdir(exist_ok=True,parents=True)
    records=[];ml=[];pk=[];minfo=[]
    if pre:
        for stage in ['point','wet','rotor','rotor_wet']:
            st=create('Head',stage);f=frame.modes(st,12)
            print(stage,[round(r['Hz'],6)for r in fields(f)],st.meta['top_kg'],flush=True)
        return
    events=[read_motion(r)for r in getmotions().itertuples()]
    for name in ['Head','Fix','K80','P80d5','P80d8']:
        for level in (['point','wet','rotor','rotor_wet'] if name=='Head'else ['rotor_wet']):
            path=OUT/(name+'_'+level+'.json')
            if path.is_file()and load_json(path)['key']==key:o=load_json(path)
            else:
                st=create(name,level)
                f=frame.modes(st,CFG['cut_hz'])
                vel=fields(f)
                o=dict(key=key,modes=[dict(r,scenario=level)for r in vel],meta=dict(st.meta,scenario=level),peak=[],records=[])
                if level=='rotor_wet':
                    for m,g in events:
                        r,_,_,p,_=transient.transient(f,m,g,'Y',light=True)
                        o['records'].append(r);o['peak'].extend(p)
                del st,f;gc.collect()
                temp=path.with_suffix('.part')
                temp.write_text(json.dumps(o,default=lambda x:x.item()),encoding='utf8');temp.replace(path)
            records.extend(o['records']);ml.extend(o['modes']);pk.extend(o['peak']);minfo.append(o['meta'])
            print(stamp(),name,level,[r['Hz']for r in o['modes']],flush=True)
    d=output(OUT/'demands.csv',records);output(OUT/'frequencies.csv',ml);output(OUT/'properties.csv',minfo)
    pp=output(OUT/'pile_peaks.csv',pk)
    assessment.profile_analysis(OUT,d,pp)
    pred,fit=assessment.fit_predict(d[d.split=='development'],d[d.split=='evaluation'])
    output(OUT/'fits.csv',fit);output(OUT/'predictions.csv',pred)
    output(OUT/'contrasts.csv',assessment.contrast(pred,'Y','rotor_wet'))
    dump_json(OUT/'completed.json',dict(key=key,runs=len(d),seconds=time.perf_counter()-t0,time=stamp()))
if __name__=='__main__':run('--test'in sys.argv)
