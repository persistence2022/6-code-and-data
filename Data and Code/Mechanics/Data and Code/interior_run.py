from study import *
import cohorts,density,pile
out=home/'results'
def run():
    cfg=configure()
    which='pilot'if '--pilot' in sys.argv else 'fine'if '--fine'in sys.argv else 'all'
    ns=4 if which=='fine'else 2
    root=out/'interior'/which;root.mkdir(exist_ok=True,parents=True)
    profiles=table(out/'density/all/profiles.csv')
    for b in [6,7]:
        ks=pile.spec(80,b)
        np.testing.assert_allclose(ks,profiles.loc[profiles.interface_m==b,['k1','k2','k3']].values.ravel(),rtol=1e-7)
        np.testing.assert_allclose(pile.impedance(ks,b,1/ns)[1][0],pile.head(80),rtol=1e-7)
    if which!='pilot':assert load_json(root.parent/'pilot/completed.json')['complete']
    units={}
    for g in (['pilot']if which=='pilot'else ['initial','dates','new']):
        sampled=cohorts.motions(g);assert not set(units)&set(sampled)
        units.update(sampled)
    assert len(units)==(4 if which=='pilot'else 59)
    extras=[Path(__file__),out/'density/all/profiles.csv']+[x for x in sorted((home/'external').rglob('*'))if x.is_file()and x.relative_to(home/'external').parts[0]in ('new','dates')]
    key=cohorts.register(cfg,root,'interior_'+which,units,ns,extras)
    t0=time.perf_counter()
    output(root/'motions.csv',[m for m,g in units.values()])
    result=cohorts.solve(units,root,key,models=['P80d6','P80d7'],ns=ns)
    a=result[0]
    assert set(a.model)=={'P80d6','P80d7'} and a.event.nunique()==len(units)
    for e in CFG['pilot']:
        for k in (6,7):
            name='P80d'+str(k)
            h=cohorts.history(root,name,e)
            with np.load(h)as z:
                p=z['pile_depth_MNm']
                assert p.shape==(3,65*ns+1)
                np.testing.assert_allclose(p.max(),z['pile_MNm'].max(),rtol=1e-12)
    dump_json(root/'completed.json',dict(complete=True,key=key,elapsed_s=time.perf_counter()-t0,
               study=cfg['key'],events=len(units),runs=len(a),finished=stamp()))
if __name__=='__main__':run()
