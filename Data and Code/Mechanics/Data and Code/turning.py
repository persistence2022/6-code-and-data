from study import *
from functools import lru_cache
import cohorts
o=home/'results';base=home/'production/results/main';dest=o/'turning'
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
def tests():
    q=np.ones((4,131));q[2,10]=1.5;q[3,12]=2.
    a=split(q,.5);assert a['enabled'] and abs(a['total']-np.log(4/3))<1e-15
    q[3,10]=1.8;assert split(q,.5)['already']
    q[3,10]=q[2,10]=2.
    r=split(q,.5);assert r['total']==r['reselect8']==0.
    x=np.linspace(5,8,769);u=controlled(x,1+(x-6.5)**2)
    assert u['endpoint_pct']==225. and u['four_pct']==25. and u['best_m']==6.5
    rng=np.random.default_rng(CFG['seed'])
    for j in range(500):
        q=np.exp(rng.normal(size=(4,131)))
        t=split(q,.5);assert abs(t['total']-np.log(max(q[3])/max(q[2])))<1e-13
        assert t['rebound']==t['enabled']+t['already']
    print('Locked depths and moving maxima verified on ties, sign changes and 500 random arrays.')
def run(pilot):
    ctx=configure()
    path=dest/('pilot' if pilot else 'all')
    if not pilot:assert load_json(dest/'pilot/status.json')['complete']
    dump_json(path/'status.json',dict(complete=False))
    ref=table(o/'interior_test/all/ordering.csv')
    coarse=[];rows=[];controls=[];sources={}
    for mesh in [.5,.25]:
        if pilot and mesh!=.5:continue
        folders=([base,o/'dates',o/'new',o/'interior/all']if mesh==.5 else[o/'fine',o/'interior/fine'])
        packs={};peaks={}
        for root in folders:
            assert load_json(root/'completed.json')['complete']
            for name in ['histories.csv','pile_peaks.csv']:
                p=root/name;sources[p.relative_to(home).as_posix()]=filehash(p)
            peaks0=table(root/'pile_peaks.csv')
            peaks0=peaks0[(peaks0.axis=='Y')&peaks0.model.str.startswith('P80d')]
            for (event,b),t in peaks0.groupby(['event','b_m']):
                if pilot and event not in CFG['pilot']:continue
                assert len(t)==3 and (event,b)not in peaks
                peaks[event,b]=t.sort_values('head').peak_MNm.to_numpy()
                assert t['head'].nunique()==3
                packs[event,b]=(root,t.iloc[0].station)
        eids=sorted(set(k[0] for k in peaks))
        assert len(eids)==(4 if pilot else 59)
        for event in eids:
            full=[];station=None
            for b in range(5,9):
                root,lab=packs[event,b]
                assert station is None or lab==station
                station=lab
                p=cohorts.history(root,'P80d'+str(b),event)
                with np.load(p,allow_pickle=False)as v:
                    z=v['pile_depth_MNm']
                    assert z.shape==(3,round(65/mesh)+1)
                    np.testing.assert_allclose(z.max(axis=1),peaks[event,b],rtol=1e-12,atol=1e-15)
                full.append(z)
            levels=[mesh]if mesh==.5 else[.5,.25]
            for step in levels:
                a=np.stack(full)[:,:,::round(step/mesh)]
                for name,h in [('any',0),('other',1)]:
                    q=a[:,h:].max(axis=1)
                    z=split(q,step)
                    if mesh==step:
                        u=ref[(ref.mesh_m==mesh)&(ref.event==event)&(ref.target==name)]
                        assert len(u)==1 and z['argmin_m']==u.trough_m.iat[0]
                        np.testing.assert_allclose(q.max(axis=1),u[['P%d_MNm'%i for i in range(5,9)]].values[0],rtol=1e-12,atol=1e-16)
                    rows.append(dict(mesh_m=mesh,spacing_m=step,event=event,station=station,target=name,**z))
                    if name=='other' and mesh==step:
                        for j in range(4):
                            coarse.extend(dict(mesh_m=mesh,event=event,station=station,b_m=j+5,z_m=i*step,moment_MNm=v)
                                   for i,v in enumerate(q[j]))
        for name in ['joint','interior_test']:
            pp=o/name/'all/library.csv'
            sources[pp.relative_to(home).as_posix()]=filehash(pp)
            d=table(pp)
            d=d[(d.mesh_m==mesh)&(d.event.isin(eids))]
            for (ev,k),q in d.groupby(['event','b_m']):
                v=q.sort_values('interface_m')
                z=controlled(v.interface_m.to_numpy(),v.target.to_numpy())
                controls.append(dict(mesh_m=mesh,event=ev,station=v.station.iat[0],driving_b_m=k,**z))
    q=output(path/'decomposition.csv',rows)
    b=output(path/'fixed_paths.csv',controls)
    output(path/'profiles.csv',coarse)
    assert len(q)==(8 if pilot else 354)and len(b)==(16 if pilot else 472)
    assert not q.duplicated(['mesh_m','spacing_m','event','target']).any()
    assert not b.duplicated(['mesh_m','event','driving_b_m']).any()
    z=q.groupby(['mesh_m','spacing_m','target']).agg(events=('event','size'),rise=('rebound','sum'),lock_positive=('already','sum'),
        flips=('enabled','sum'),new_section=('changes','sum'),median_change=('total','median'),median_locked=('locked7','median'),
        median_gain=('reselect8','median'),max_endpoint_pct=('endpoint_excess_pct','max'),median_endpoint_pct=('endpoint_excess_pct','median')).reset_index()
    print(output(path/'summary.csv',z).to_string(index=False))
    v=b.groupby(['mesh_m','event','station']).agg(min_rise=('total','min'),max_rise=('total','max'),n_rises=('rise','sum'),
        min_location=('best_m','min'),max_location=('best_m','max'),max_endpoint=('endpoint_pct','max'),max_four=('four_pct','max')).reset_index()
    x=q[(q.target=='other')&(q.spacing_m==.5)].merge(v,on=['mesh_m','event','station'],validate='one_to_one')
    print(output(path/'comparison.csv',x).groupby(['mesh_m','rebound','n_rises']).size())
    stat=b.groupby(['mesh_m','driving_b_m']).agg(events=('event','size'),rise=('rise','sum'),min_location=('best_m','min'),max_location=('best_m','max'),
       median_location=('best_m','median'),median_endpoint_pct=('endpoint_pct','median'),max_endpoint_pct=('endpoint_pct','max'),
       median_four_pct=('four_pct','median'),max_four_pct=('four_pct','max')).reset_index()
    print(output(path/'controls.csv',stat).to_string(index=False))
    dump_json(path/'status.json',dict(complete=True,model=ctx['key'],entry=filehash(Path(__file__)),source=sources,finished=stamp()))
if __name__=='__main__':
    if '--test'in sys.argv:tests()
    else:run('--pilot'in sys.argv)

