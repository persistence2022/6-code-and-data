from earthquakes import ROOT, records, model, dr, transient, CFG, getgroup, np, pd, output
from pathlib import Path
import argparse

def scan(f, g, meta, ns):
    ag,dt = transient.ground(g,meta['dt_s'],1,CFG['tail_s'])
    q = transient.modal(ag,dt,f['om'],f['F'][:,1],CFG['damping'])
    nd = 65*ns+1
    history = np.zeros(len(ag))
    peak = np.zeros((3,nd))
    drift = 0.
    for j in range(0,len(ag),2048):
        u = q[:,j:j+2048]
        p = (f['mom']@u).reshape(3,2,nd,-1)
        sx = p[:,0]**2+p[:,1]**2
        history[j:j+u.shape[1]] = sx.max(axis=(0,1))
        np.maximum(peak,sx.max(axis=2),out=peak)
        drift = max(drift,np.abs(f['meas'][0,1]@u).max())
    k,z = np.unravel_index(peak.argmax(),peak.shape)
    assert (peak.max()==history.max()>0) and drift>0
    single = (np.sum(peak==peak.max())==1 and np.sum(history==history.max())==1)
    peak = np.sqrt(peak)
    gap = (peak.max()-np.partition(peak.ravel(),-2)[-2])/peak.max()
    return peak,16+k,z/ns,int(history.argmax()),single,gap,drift

def contrast(x):
    return 100*(x[0]/x[1]-1)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('destination',type=Path)
    out=parser.parse_args().destination.resolve()
    if not __debug__ or out.is_relative_to(ROOT.parent):
        raise ValueError('Enable assertions and choose a separate output folder')
    profiles=[]
    loc=[]
    for ns in (2,4):
        rows=[]
        pair=[model(80,b,8,ns,110) for b in (5,8)]
        for event,record in records().items():
            m,g,_=dr.inputs(record)
            a,b=(scan(f,g,m,ns) for f in pair)
            sec = a[1:3]==b[1:3]
            tim = a[3]==b[3]
            diff=contrast([a[0].max(),b[0].max()])
            joint=abs(contrast([a[6],b[6]]))<=1 and abs(diff)>5
            rows.append([event,m['station'],getgroup(m),a[1],b[1],a[2],b[2],a[3],b[3],diff,sec,tim,sec and tim,joint,a[4] and b[4],a[5],b[5]])
            if ns==4:
                assert all(x[1]==16 and x[0][:,::2].argmax()<131 for x in (a,b))
                mat=np.stack([a[0][0],b[0][0]])
                for d,v in zip((5,8),mat):
                    profiles.extend([event,m['station'],d,k/4,v[k]] for k in range(20,29))
                p=mat.max(axis=1)
                c=mat[:,::2].max(axis=1)
                h=mat.argmax(axis=1)
                k=mat[:,::2].argmax(axis=1)*2
                w=mat[:,24]
                diff_at=contrast(mat)
                assert diff_at[h[1]]<=diff<=diff_at[h[0]]
                loc.append([event,m['station'],*(k/4),*(h/4),contrast(c),diff,contrast(w),diff_at[h[1]],diff_at[h[0]],*p,*c,*w,int(contrast(c)>5),int(diff>5),int(contrast(w)>5)])
            print('Section',ns,event,flush=True)
        name='governing_sections_fine' if ns==4 else 'governing_sections'
        cols='event station group pile5 pile8 depth5_m depth8_m sample5 sample8 pile_pct same_section same_time same_section_and_time joint unique gap5 gap8'.split()
        output(out/(name+'.csv'),pd.DataFrame(rows,columns=cols))
    output(out/'pile16_profiles.csv',pd.DataFrame(profiles,columns='event station b_m depth_m peak_MNm'.split()))
    cols='event station coarse_z5 coarse_z8 fine_z5 fine_z8 coarse_pct fine_pct fixed6_pct at_z8_pct at_z5_pct P5 P8 C5 C8 Q5 Q8 coarse_pass fine_pass fixed6_pass'.split()
    output(out/'peak_location.csv',pd.DataFrame(loc,columns=cols))
if __name__=='__main__':
    main()
