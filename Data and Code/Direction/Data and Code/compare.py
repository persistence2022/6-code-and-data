from pathlib import Path
import argparse
from earthquakes import ROOT,table,pd,np,PROBE,NEAR,CUTS,records,dr
REFERENCE=ROOT/'results'

def match(actual,reference,keys,cols=None,atol=1e-8):
    actual=actual.sort_values(keys).reset_index(drop=True)
    ref=reference.sort_values(keys).reset_index(drop=True)
    assert len(actual)==len(ref)>0
    assert not ref.duplicated(keys).any() and not actual.duplicated(keys).any()
    compare=cols or list(ref.columns)
    for col in dict.fromkeys([*keys,*compare]):
        a,b=actual[col].to_numpy(),ref[col].to_numpy()
        if a.dtype.kind in 'fiu' and b.dtype.kind in 'fiu':
            assert np.isfinite(a).all() and np.isfinite(b).all()
            if col in keys or col in ['sample5','sample8','pile5','pile8','depth5_m','depth8_m','interior_pass']:
                np.testing.assert_array_equal(a,b,err_msg=col)
            else:
                np.testing.assert_allclose(a,b,rtol=0,atol=atol,err_msg=col)
        else:
            np.testing.assert_array_equal(a,b,err_msg=col)
    return len(actual)

def ref(key):
    return table(REFERENCE/(key+'.csv'))

def response(p,task):
    names=['single','mesh','sensitivity'] if task=='all' else [task]
    key=['event','axis','family','nf','cut','mesh_m','depth_grid_m']
    for name in names:
        cols={'single':'single_axis','mesh':'member_mesh','sensitivity':'RPZ'}
        files=sorted(p.glob(name+'_[78]*.csv'))
        z=pd.concat([table(v) for v in files],ignore_index=True)
        r=ref(cols[name])
        n=match(z,r,key,atol=1.e-9)
        if name=='single':
            match(table(p/'single_axis.csv'),r,key,atol=1.e-9)
            for b in (5,8):
                for v,x in [('history','time_s'),('depth','depth_m')]:
                    fname=f'WTMC_{v}_{b}'
                    match(table(p/(fname+'.csv')),ref(fname),[x],atol=1.e-9)
        print(name,n,'paired rows')

def sections(p):
    for fname in ('governing_sections','governing_sections_fine','peak_location','pile16_profiles'):
        key=['event','b_m','depth_m'] if fname=='pile16_profiles' else ['event']
        print(fname,match(table(p/(fname+'.csv')),ref(fname),key,atol=1.e-9),'rows')

def rotation(p,task):
    z=table(p/'directional_peaks.csv')
    key=['event','nf','ns','cut']
    assert not z.duplicated(key).any()
    planned=set()
    if task in ('critical','rotations','all'):
        selected=set(NEAR) if task=='critical' else set(records())
        planned.update((e,16,8,c) for e in selected for c in CUTS)
        planned.update((e,8,8,110) for e in selected)
        planned.add(('2026p336037',12,8,110))
    if task in ('resolution','all'):
        planned.update((e,f,n,110) for e in PROBE for f,n in [(12,8),(16,16)])
        planned.update((e,16,16,200) for e in NEAR)
    assert set(z[key].itertuples(index=False,name=None))==planned
    assert z.state.isin(['partial','all']).all()
    assert (z.M_min_pct_lo>5).equals(z.state=='all') and (z.D_abs_upper<1).all()
    z16=z.query('nf==16 and ns==8')
    z8=z.query('nf==8 and ns==8')
    probe=z.query('ns==16')
    if len(z16):
        e=ref('directional_peaks')
        fields='station group state D_abs_upper D_min_pct D_max_pct M_min_pct M_max_pct separate_pct M_min_pct_lo M_min_pct_hi success_fraction success_fraction_lo success_fraction_hi'.split()
        match(z16,e[e.event.isin(z16.event)],key,fields)
        a=table(p/'directional_arcs.csv').query('nf==16 and ns==8')
        b=ref('directional_arcs')
        a=a.sort_values(key+['from_deg']).copy()
        b=b[b.event.isin(z16.event)].sort_values(key+['from_deg']).copy()
        for u in (a,b):
            u['ordinal']=u.groupby(key).cumcount()
        match(a,b,[*key,'ordinal'],['from_deg','to_deg','interior_pass'],atol=2.e-6)
        x=table(p/'intersection.csv')
        y=table(ROOT/'derived/common_directions.csv')
        match(x,y[y.event.isin(z16.event)],['event'],atol=2.e-7)
        c=table(p/'modal_properties.csv')
        check=c[(c.nf==16)&(c.ns==8)&(c.cut==110)&c.event.isin(NEAR)]
        assert len(check)==16 and check.direct_rel.astype(float).abs().max()<1.e-8
    if len(z8):
        e=ref('member_angles').rename(columns={k+'_8':k for k in ('M_min_pct','D_abs_upper','state')})
        match(z8,e[e.event.isin(z8.event)],['event'],['M_min_pct','D_abs_upper','state'])
    if len(probe):
        match(probe,ref('depth_resolution'),key)
    m=z[(z.ns==8)&(z.cut==110)&z.event.isin(PROBE)].rename(columns={'nf':'subdivisions'})
    v=ref('directional_resolution')
    v=v.merge(m[['event','subdivisions']],on=['event','subdivisions'],validate='one_to_one')
    match(m,v,['event','subdivisions'],['M_min_pct','M_min_pct_lo','M_min_pct_hi','D_abs_upper'])
    if (p/'time_sampling.csv').exists() and len(z8):
        f=table(p/'time_sampling.csv').query('nf==8 and ns==8')
        g=ref('time_sampling')
        match(f,g[g.event.isin(f.event)],['event'])
    print(task,len(z),'paired directional cases')

def main():
    if not __debug__:
        raise ValueError('Enable Python assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['single','mesh','sensitivity','critical','resolution','rotations','sections','all'])
    parser.add_argument('results',type=Path)
    a=parser.parse_args()
    folder=a.results.resolve()
    if not folder.is_dir() or folder.is_relative_to(ROOT.parent):
        raise ValueError('Supply a separately generated output directory')
    if a.task in ('single','mesh','sensitivity','all'):
        response(folder,a.task)
    if a.task in ('critical','resolution','rotations','all'):
        rotation(folder,a.task)
    if a.task=='sections':
        sections(folder)
if __name__=='__main__':
    main()
