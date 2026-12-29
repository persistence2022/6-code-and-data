from study import *
import cohorts,density,pile,transfer_study as ts,joint_limits as jl
out=home/'results'
def recovering(small,root):
    prof=table(out/'density/all/profiles.csv')
    op,H=density.transfer(prof.interface_m.to_numpy(),prof[['k1','k2','k3']].to_numpy(),.5)
    assert np.max(abs(H/pile.head(80)-1))<1e-7
    m=table(out/'dynamic_transfer/all/margins.csv')
    assert (m.n==18).all()
    rows=[];lib=[]
    for part in (['pilot'] if small else ['all','fine']):
        d=out/'interior'/part;assert load_json(d/'completed.json')['complete']
        spacing=.25 if part=='fine'else .5
        for n,r in enumerate(table(d/'motions.csv').itertuples()):
            for k in [6,7]:
                code='P80d'+str(k)
                group='dates'if r.split in ['earlier','later']else r.split
                tag=dict(event=r.event,group=group,station=r.station,b_m=k,mesh_m=spacing)
                with np.load(cohorts.history(d,code,r.event),allow_pickle=False)as f:
                    X,T,sig,z,z2,err=ts.recovery(f['head'],f['pile_depth_MNm'],op)
                assert err<1e-9
                ref=float(X[1,::64].max())
                idx=(k-5)*256
                assert prof.interface_m.iat[idx]==k
                lib.append(pd.DataFrame(dict(**tag,interface_m=density.dense,target=T,d2p5=X[0],d6=X[1],d19p5=X[2],d20=X[3])))
                for j,v in enumerate(m.itertuples()):
                    assert v.depth_m==ts.depths[j]
                    vals=jl.classify(X[j],T,sig[j],z,v.signal,v.target,.001*ref,idx,deep=small or n%17==0)
                    rows.append(dict(**tag,depth_m=v.depth_m,signal=sig[j],target=z,finer_target=z2,
                      reference=ref,signal_margin=v.signal,target_margin=v.target,scalar_err=err,
                      bias_x=abs(sig[j]/X[j,idx]-1),bias_t=abs(z/T[idx]-1),**vals))
            if n%10==9:print(part,n+1,stamp(),flush=True)
    output(root/'library.csv',pd.concat(lib,ignore_index=True))
    return output(root/'decisions.csv',rows)
def shape_check(root):
    diagnostics=[]
    for s in ['all','fine']:
        q=[home/'production/results/main',out/'dates',out/'new'] if s=='all'else[out/'fine']
        q.append(out/'interior'/s)
        a=pd.concat([table(p/'pile_peaks.csv') for p in q],ignore_index=True)
        a=a[(a.axis=='Y')&a.model.str.startswith('P80d')].copy()
        assert len(a)==59*4*3
        for (event,split),g in a.groupby(['event','split']):
            cohort='dates'if split in ('earlier','later')else split
            for target,h in [('any',g),('other',g[g['head']!=16])]:
                y=h.groupby('b_m').peak_MNm.max().sort_index().to_numpy()
                assert len(y)==4
                diagnostics.append(dict(mesh_m=.5 if s=='all'else .25,event=event,group=cohort,target=target,
                    **{'P%d_MNm'%(i+5):v for i,v in enumerate(y)},peak_m=5+int(y.argmax()),trough_m=5+int(y.argmin()),
                    endpoint_max=int(y.argmax()in [0,3]),endpoint_min=int(y.argmin()in [0,3]),
                    decreasing=int(np.all(np.diff(y)<0)),increasing=int(np.all(np.diff(y)>0)),
                    max_increase_pct=100*max(np.diff(y)/y[:-1]),spread_pct=100*(y.max()/y.min()-1)))
    z=output(root/'ordering.csv',diagnostics)
    output(root/'order_summary.csv',z.groupby(['mesh_m','target'],as_index=False).agg(events=('event','size'),
        decreasing=('decreasing','sum'),increasing=('increasing','sum'),edge_max=('endpoint_max','sum'),
        edge_min=('endpoint_min','sum'),min_spread=('spread_pct','min'),max_spread=('spread_pct','max')))
def paired(z,root):
    rows=[];summary=[]
    keys=['mesh_m','depth_m','group','event','station']
    flags=['valid','covers_all','one_candidate','covers_profile','includes_profile','met','combined',
           'low_finite','precision_possible','interval','same_every','compensated','outer_only','empty_one','bias_only']
    assert z[flags[:10]].notna().all().all()


    z['same_every']=z.fixed_candidate.astype(int)
    assert (z.same_every<=(z.same_lo_pct==0).astype(int)).all()
    z['compensated']=z.one_candidate-z.covers_profile
    z['outer_only']=z.covers_all-z.one_candidate
    z['empty_one']=1-z.valid
    z['bias_only']=z.valid-z.covers_all
    assert (z.same_every>=z.covers_profile).all()and (z.same_every<=z.one_candidate).all()
    for i,g in z.groupby(keys):
        assert set(g.b_m)=={5,6,7,8}and len(g)==4
        for name,h in [('end',g[g.b_m.isin([5,8])]),('inner',g[g.b_m.isin([6,7])]),('all',g)]:
            v=dict(zip(keys,i));v['set']=name
            for k in flags:
                v[k]=int(h[k].sum());v['every_'+k]=int(h[k].min())
            v.update(n=len(h),common_low_pct=h.same_lo_pct.max(),common_high_pct=h.upper_pct.min(),
                     shared=int(h.same_lo_pct.max()<min(100,h.upper_pct.min())))
            rows.append(v)
    a=output(root/'paired.csv',rows)
    for (mesh,depth,s),g in a.groupby(['mesh_m','depth_m','set']):
        for label,h in [('all',g),*list(g.groupby('group')),('nondev',g[g.group!='development']),
                 ('new_excluding_KUZ',g[(g.group=='new')&(g.station!='KUZ')])]:
            v=dict(mesh_m=mesh,depth_m=depth,set=s,group=label,n=h.n.sum(),events=len(h),shared=h.shared.sum())
            for k in flags:
                v[k]=h[k].sum();v['every_'+k]=h['every_'+k].sum()
            assert sum(v[k]for k in ['covers_profile','compensated','outer_only','empty_one','bias_only'])==v['n']
            summary.append(v)
    d=output(root/'profile_summary.csv',summary)
    print(d[(d.mesh_m==.5)&(d.group=='nondev')][['depth_m','set','n','valid','one_candidate','covers_profile','same_every','compensated','shared']].to_string(index=False))

    ids=['mesh_m','group','station','event','b_m']
    q=z[z.depth_m==2.5].merge(z[z.depth_m==6],on=ids,validate='one_to_one',suffixes=('_a','_b'))
    q['set']=np.where(q.b_m.isin([5,8]),'end','inner')
    q['both_valid']=(q.valid_a*q.valid_b).astype(int)
    q['gain_pp']=pd.to_numeric(q.shrink_pct_a,errors='coerce')-pd.to_numeric(q.shrink_pct_b,errors='coerce')
    assert (q.both_valid.astype(bool)==q.gain_pp.notna()).all()
    outrows=[]
    for (mesh,s),h in q.groupby(['mesh_m','set']):
        for name,g in [('nondev',h[h.group!='development']),*list(h.groupby('group'))]:
            x=g[g.both_valid==1]
            item=dict(mesh_m=mesh,set=s,group=name,n=len(g),common=len(x),wins=(x.gain_pp>0).sum(),
                losses=(x.gain_pp<0).sum(),gain_min=x.gain_pp.min(),gain_median=x.gain_pp.median(),gain_max=x.gain_pp.max())
            for k in flags[:8]:
                f=g[k+'_a'];t=g[k+'_b']
                item.update({k+'_shallow_only':sum(f>t),k+'_six_only':sum(t>f),k+'_both':sum(f*t)})
            outrows.append(item)
    output(root/'depth_comparison.csv',outrows)
def mainrun(small):
    configure()
    assert load_json(out/'joint/all/status.json')['complete']
    path=out/'interior_test'/('pilot'if small else'all')
    if not small:assert load_json(path.parent/'pilot/status.json')['complete']
    dump_json(path/'status.json',dict(complete=False))
    t=recovering(small,path)
    assert len(t)==(32 if small else 944)
    if not small:
        jl.summarize(t,path)
        p=table(out/'joint/all/decisions.csv')
        j=pd.concat([p,t],ignore_index=True)
        assert len(j)==1888 and j.event.nunique()==59
        paired(j,path)
        shape_check(path)
    dump_json(path/'status.json',dict(complete=True,n=len(t),finished=stamp(),code=filehash(__file__),
              checks=int(t.endpoint_checks.sum())))
if __name__=='__main__':mainrun('--pilot'in sys.argv)
