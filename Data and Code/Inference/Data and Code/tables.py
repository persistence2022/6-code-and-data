from pathlib import Path
import pandas as pd,numpy as np,sys
def produce(folder,out):
    def read(name):
        return pd.read_csv(folder/(name+'.csv'),dtype={'event':str,'station':str})
    out.mkdir(exist_ok=True,parents=True)
    def put(label,head,seq):
        pd.DataFrame(seq,columns=head.split()).to_csv(out/('Table'+label+'.csv'),index=False,float_format='%.17g',lineterminator='\n')
    d=read('fixed_floor');x=d[d.group!='development']
    def common(z):
        h=z.groupby('event')
        l=h.same_lo_pct.max();u=h.upper_pct.min()
        return int(h.one_candidate.min().sum()),int((l<np.minimum(100,u)).sum())
    rows=[]
    for name,bs in [('Ends',[5,8]),('Interior',[6,7])]:
        for dep,z in x[(x.mesh_m==.5)&x.b_m.isin(bs)].groupby('depth_m'):
            assert len(z)==100 and z.event.nunique()==50
            rows.append([name,dep,len(z),z.valid.sum(),z.one_candidate.sum(),z.fixed_candidate.sum(),
                         z.covers_profile.sum(),z.one_candidate.sum()-z.covers_profile.sum(),*common(z)])
    put('5','Interfaces Depth_m Cases Valid Cover Fixed Generator Other Both_events Common_events',rows)
    r=read('central_reading');rows=[]
    for split,step,name in [('evaluation',.5,'Holdout'),('evaluation',.25,'Finer'),('dates',.5,'Added')]:
        for z in [6,19.5]:
            for mode in ['none','both']:
                c=r[(r.group==split)&(r.mesh_m==step)&(r.rule==mode)&(r.depth_m==z)]
                assert c.event.nunique()*2==len(c)==c.none.sum()+c.contains.sum()+c.outside.sum()
                rows.append([name,z,mode.capitalize(),len(c),c.contains.sum(),c.outside.sum(),c.none.sum(),c.relative_halfwidth.median()])
    put('S11','Group Depth_m Allowance Cases Inside Outside Empty Radius_pct',rows)
    r=read('critical_floor');rows=[]
    for label,split in [('Calibration','development'),('Holdout','evaluation'),('Added','dates')]:
        for z in [2.5,6,19.5,20]:
            v=r[(r.relative_pct==1)&(r.group==split)&(r.depth_m==z)].critical_floor_pct
            rows.append([label,z,len(v),v.min(),v.median(),sum(v>0),sum(v>.1)])
    put('S12','Set Depth_m Events Minimum_pct Median_pct Pass_zero Pass_floor',rows)
    lim=read('single_bounds')
    r13=[];r14=[]
    for label,split in [('Holdout','evaluation'),('Added','dates')]:
        for z,c in x[(x.mesh_m==.5)&(x.group==split)&x.b_m.isin([5,8])].groupby('depth_m'):
            r13.append([label,z,c.signal_margin.iat[0]*100,len(c),c.covers_centre.sum(),c.valid.sum(),
                        c.covers_all.sum(),c.groupby('event').covers_all.min().sum(),c.covers_profile.sum(),c.worst_pct.median()])
            q=lim[(lim.group==split)&(lim.mesh_m==.5)&(lim.depth_m==z)]
            u=q[q.floor_pct==0].critical_pct;v=q[q.floor_pct>0].critical_pct
            assert len(u)==len(v)==len(c)
            r14.append([label,z,len(c),u.min(),u.median(),sum(u>1),v.min(),v.median(),sum(v>0),sum(v>1)])
    put('S13','Set Depth_m Signal_pct Cases Centre Valid Hull Events Generator Radius_pct',r13)
    put('S14','Set Depth_m Cases Min_zero_pct Med_zero_pct Pass_zero Min_floor_pct Med_floor_pct Positive Pass_floor',r14)
    rows=[]
    for mesh in [.5,.25]:
        for z,c in x[x.mesh_m==mesh].groupby('depth_m'):
            assert len(c)==200
            both,shared=common(c)
            rows.append([mesh,z,len(c),c.one_candidate.sum(),c.covers_profile.sum(),both,c.met.sum(),c.interval.sum(),shared])
    put('S15','Mesh_m Depth_m Cases Cover Generator Four_events Precise Feasible Joint_events',rows)
if __name__=='__main__':
    base=Path(__file__).resolve().parent
    produce(Path(sys.argv[1])if len(sys.argv)>1 else base/'results',Path(sys.argv[2])if len(sys.argv)>2 else base.parent/'Tables')
