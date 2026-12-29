from study import *
import mode_contrast,cohorts,directional
def run():
    ctx=configure()
    base=home/'results';root=base/'graphic'
    mode_contrast.out=root
    data=cohorts.motions('new')
    mode_contrast.spectra(list(data.values()))
    a=table(root/'spectra.csv')
    b=table(base/'modal/spectra.csv')
    assert len(a)==19*248 and len(b)==40*248
    spectra=pd.concat([b,a],ignore_index=True)
    assert not spectra.duplicated(['event','period_s','damping']).any()
    output(root/'all_spectra.csv',spectra)

    m,g,h=directional.inputs(next(v for v in directional.records() if v[1]['event']=='2016p858000'))
    n=np.hypot(g,h).argmax()
    assert n>68 and n+69<len(g) and m['station']=='WTMC'
    t=np.arange(n-68,n+69)
    output(root/'pulse.csv',pd.DataFrame(dict(event=m['event'],index=t,elapsed_s=t*m['dt_s'],forward=g[t],left=h[t])))
    d=table(base/'angles/all/angles.csv');d=d[d.station=='RPZ']
    assert len(d)==181
    output(root/'rotation.csv',d)
    c=table(base/'monopile/all/profiles.csv')
    c=c[(c.force=='LoadCell')&(c['mode']=='load')&(c.form=='power')&(c.level_pct==2)]
    assert len(c)==14
    output(root/'section.csv',c)


    e=table(base/'joint/all/decisions.csv')
    a=e[(e.mesh_m==.5)&(e.event==CFG['pilot'][0])&(e.b_m==5)&e.depth_m.isin([2.5,6,19.5])]
    assert len(a)==3 and a.valid.min()==1
    output(root/'widths.csv',a.sort_values('depth_m'))
    dump_json(root/'settings.json',dict(key=ctx['key'],complete=True,events=59,finished=stamp()))
if __name__=='__main__':run()
