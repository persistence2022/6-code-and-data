from study import *
import rectangle as rr, fixed_readings as fr, reading_rule as policy
root=home/'results'
obs=root/'paired_sensors'
safety=32*np.finfo(float).eps
main_layouts=[(0,),(1,),(0,1)]
names={v:k for k,v in fr.tags.items()}

def fitted(cal,X,measured,omitted):
    w=measured[measured.station!=omitted]
    events=set(w.event)
    assert events and set(w.b_m)=={5,8} and len(w)==8*len(events)
    s=cal[cal.event.isin(events)].copy()
    d=X[X.event.isin(events)].copy()
    assert len(s)==len(w) and len(d)==len(events)*2*769
    if omitted!='Full':assert not events.intersection(measured[measured.station==omitted].event)
    u=w.groupby('depth_m').signal_bias.max()+safety
    v=w.target_bias.max()+safety
    s.loc[:,'signal_margin']=s.depth_m.map(u)
    s.loc[:,'target_margin']=v
    h=.1*float(s.groupby(fr.keys).reference.first().median())
    axis=np.full(4,h)
    limits=[]
    for key,q,A,B,t,v,y,ok in fr.units(s,d):
        ix=int((key[2]-5)*256)
        assert ok[ix] and ((A[:,ix]<=y)&(y<=B[:,ix])).all()
        a=rr.limits(A,B,t,v,axis)
        limits.extend(dict(event=key[1],b_m=key[2],layout=fr.tags[k],bound=a[k][0])for k in fr.channels)
    r=pd.DataFrame(limits)
    l=r.groupby('layout').bound.min()
    choices=[]
    details=[]
    for n in [1,2]:
        keys=[k for k in fr.channels if len(k)==n]
        k=max(keys,key=lambda k:l[fr.tags[k]])
        e=min(1.,l[fr.tags[k]])/2
        if e<=0:raise ValueError('No positive calibration setting')
        choices.append((k,e))
        for j in keys:
            m=fr.tags[j]
            z=r[(r.layout==m)&(r.bound==l[m])].iloc[0]
            details.append(dict(omitted=omitted,events=len(events),stations=w.station.nunique(),channels=n,
                layout=m,selected=int(j==k),min_high_pct=l[m]*100,setting_ppm=1e6*e if j==k else None,
                witness_event=z.event,witness_b_m=z.b_m,h_MNm=h,delta_T_pct=100*v,
                **{'delta_'+col+'_pct':100*value for col,value in zip(fr.cols,u.to_numpy())}))
    return u,v,h,choices,details

def station(cal,X,dec,lib,small):
    data=table(root/'dynamic_transfer/all/cases.csv')
    w=data[(data.group=='base')&(data.split=='development')].copy()
    assert len(w)==72 and w.station.nunique()==7 and set(w.event)==set(cal.event)
    ref=table(obs/'all/cases.csv').set_index([*fr.keys,'layout'])
    pick=dec[dec.mesh_m==.5]
    pick=pick[pick.event.isin(CFG['pilot'])] if small else pick[pick.group!='development']
    x=lib[(lib.mesh_m==.5)&lib.event.isin(set(pick.event))]
    if not small:assert not set(pick.event)&set(cal.event) and pick.event.nunique()==50
    rows=[];fits=[];tests=0
    for drop in ['Full',*sorted(w.station.unique())]:
        u,v,h,choices,details=fitted(cal,X,w,drop)
        if drop=='Full':
            tab=table(obs/'all/selection.csv').set_index('layout')
            np.testing.assert_allclose([r['min_high_pct'] for r in details],[tab.loc[r['layout'],'min_high_pct']for r in details],rtol=3e-13,atol=1e-13)
            assert all(tab.loc[fr.tags[k],'chosen']==1 for k,e in choices)
        fits.extend(details)
        m=pick.copy()
        m.loc[:,'signal_margin']=m.depth_m.map(u)
        m.loc[:,'target_margin']=v
        layouts=sorted({(1,),(0,1),*(k for k,e in choices)})
        print('Without',drop,'evaluating',layouts,stamp(),flush=True)
        H=np.full(4,h)
        for j,(key,z,A,B,t,v,y,ok) in enumerate(fr.units(m,x)):
            high=rr.limits(A,B,t,v,H)
            lows={}
            for k in layouts:
                c=list(k)
                lows[k]=rr.floor_threshold(A[c][:,ok],B[c][:,ok],y[c],H[c])
            for n,(_,e) in enumerate(choices,1):
                check=small and j<2 or j%25==0
                if check:bounds=rr.precision_direct(A,B,t,v,H,e)
                for k in layouts:
                    c=list(k)
                    lo=lows[k];hi=high[k][0]
                    if check:
                        assert (e<hi)==bounds[k]
                        assert (lo<=e)==rr.direct(A[c][:,ok],B[c][:,ok],y[c],H[c],e)
                        tests+=1
                    if drop=='Full':
                        rt=ref.loc[(*key,fr.tags[k])]
                        assert (e<hi)==rt['fitted%d_precise'%n] and (lo<=e)==rt['fitted%d_covers'%n]
                    rows.append(dict(omitted=drop,event=key[1],b_m=key[2],station=z.station.iat[0],
                       group=z.group.iat[0],setting=n,layout=fr.tags[k],e_ppm=1e6*e,low_pct=100*lo,high_pct=100*hi,
                       covers=int(lo<=e),precise=int(hi>e),joint=int(lo<=e<hi)))
    cases=pd.DataFrame(rows)
    group=['omitted','setting','event','station','group','layout']
    assert (cases.groupby(group).size()==4).all()
    ev=cases.groupby(group,as_index=False)[['covers','precise','joint']].min()
    assert (ev.joint==ev.covers*ev.precise).all()
    ft=pd.DataFrame(fits);summ=[]
    for (drop,idx),g in ev.groupby(['omitted','setting']):
        t=ft[(ft.omitted==drop)&(ft.selected==1)].sort_values('channels')
        for kind,(one,two) in [('selected',t.layout.to_list()),('fixed',('6','2.5+6'))]:
            a,b=[g[g.layout==k].set_index('event').sort_index()for k in [one,two]]
            assert a.index.equals(b.index)and len(a)==pick.event.nunique()
            summ.append(dict(omitted=drop,setting=idx,comparison=kind,n=len(a),single=one,pair=two,
                 e_ppm=t.setting_ppm.iat[idx-1],floor_kNm=t.setting_ppm.iat[idx-1]*t.h_MNm.iat[0]*1e-3,
                 single_covers=a.covers.sum(),single_precise=a.precise.sum(),single_joint=a.joint.sum(),
                 pair_covers=b.covers.sum(),pair_precise=b.precise.sum(),pair_joint=b.joint.sum(),
                 only_single=((a.joint==1)&(b.joint==0)).sum(),only_pair=((a.joint==0)&(b.joint==1)).sum()))
    return dict(fits=ft,station_cases=cases,station_events=ev,station_summary=pd.DataFrame(summ)),tests

def corrected(X,u,t,v,source,signal,target,mask):

    if mask&1:u=np.maximum(u,abs(signal/X[:,source]-1.)+safety)
    if mask&2:v=max(v,abs(target/t[source]-1.)+safety)
    a,b=rr.edges(X,u[:,None])
    return a,b,v,u

def restore(dec,lib,small):
    f=table(obs/'all/settings.csv').set_index('rule').loc['fitted1']
    e=f.e_pct/100;h=np.full(4,.1*f.scale_MNm)
    m=dec[dec.event.isin(CFG['pilot'])] if small else dec[dec.group!='development']
    x=lib[lib.event.isin(m.event)]
    baseline=table(obs/'policy/cases.csv').set_index([*fr.keys,'layout'])
    rows=[];lookup=x.groupby(fr.keys)
    for j,(key,z,A,B,t,v,y,ok) in enumerate(fr.units(m,x)):
        if j%100==0:print('Discrepancy',j,stamp(),flush=True)
        target=z.target.iat[0];source=int(256*(key[-1]-5))
        u=z.signal_margin.to_numpy(float)
        x0=(A/(1-u[:,None]))

        profiles=lookup.get_group(key).sort_values('interface_m')[fr.cols].to_numpy(float).T
        np.testing.assert_allclose(profiles,x0,rtol=1e-15)
        for k in main_layouts:
            ch=list(k);r=baseline.loc[(*key,fr.tags[k])]
            cache={};marks=[]
            for mask,name in enumerate(['Base','Signal','Target','Both']):
                a,b,vv,uu=corrected(profiles,u,t,v,source,y,target,mask)
                km=tuple([*uu[ch],vv])
                if km not in cache:
                    d=policy.evaluate(a[ch],b[ch],t,vv,y[ch],h[ch],e,target)
                    cache[km]=d
                else:d=cache[km]
                marks.append(d)
                if mask==0:
                    for col in ['all_explained','any_empty','every','too_wide','uncovered_issue','any_error','every_good']:
                        assert d[col]==r[col],(key,k,col)
                    if d['some']:assert abs(d['max_error_pct']-float(r.max_error_pct))<2e-11
                if mask&1:
                    assert not d['any_empty']
                if mask==3:
                    assert d['all_explained'] and not d['any_error'] and not d['uncovered_issue']
                rows.append(dict(mesh_m=key[0],event=key[1],station=z.station.iat[0],group=z.group.iat[0],
                   b_m=key[2],layout=fr.tags[k],arm=name,signal_change=int((uu[ch]>u[ch]).any()),
                   target_change=int(vv>v),signal_ratio=max(abs(y[ch]/profiles[ch,source]-1.)/u[ch]),
                   target_ratio=abs(target/t[source]-1.)/v,delta_T_pct=100*vv,delta_1_pct=100*uu[ch[0]],
                   delta_2_pct=100*uu[ch[-1]]if len(ch)==2 else None,**d))
            for i,jj in [(0,1),(0,2),(1,3),(2,3)]:
                assert marks[i]['all_explained']<=marks[jj]['all_explained']
                assert marks[i]['too_wide']<=marks[jj]['too_wide']
            for i,jj in [(0,2),(1,3)]:assert marks[i]['any_empty']==marks[jj]['any_empty']
    a=pd.DataFrame(rows)
    assert len(a)==(384 if small else 4800)
    yes='all_explained every every_good'.split()
    no='signal_change target_change any_empty too_wide uncovered_issue any_error some'.split()
    group=['mesh_m','event','station','group','layout','arm']
    assert (a.groupby(group).size()==4).all()
    ev=a.groupby(group,as_index=False).agg({**{c:'min' for c in yes},**{c:'max' for c in no+['max_error_pct']}})
    summ=[]
    for unit,q in [('case',a),('event',ev)]:
        for key,p in q.groupby(['mesh_m','layout','arm']):
            base=q[(q.mesh_m==key[0])&(q.layout==key[1])&(q.arm=='Base')]
            ids=['event','b_m'] if unit=='case'else ['event']
            xy=p.merge(base[ids+['all_explained','every_good','any_error']],on=ids,suffixes=('','_0'),validate='one_to_one')
            summ.append(dict(mesh_m=key[0],layout=key[1],arm=key[2],unit=unit,n=len(p),
                 **{c:p[c].sum() for c in yes+no},max_error_pct=p.max_error_pct.max(),
                 saved=((xy.every_good_0==0)&(xy.every_good==1)).sum(),lost=((xy.every_good_0==1)&(xy.every_good==0)).sum(),
                 recovered=((xy.all_explained_0==0)&(xy.all_explained==1)).sum(),
                 new_error=((xy.any_error_0==0)&(xy.any_error==1)).sum()))
    return dict(restoration_cases=a,restoration_events=ev,restoration_summary=pd.DataFrame(summ))

def tests():
    rng=np.random.default_rng(20261222);calls=0
    for size in [1,2,4,8,19]:
        for i in range(36):
            n=1+i%2
            X=rng.uniform(.95,1.05,(n,size));t=rng.uniform(.99,1.01,size)
            source=i%size;signal=rng.uniform(.94,1.06,n);target=rng.uniform(.97,1.03)
            u=np.full(n,.001);v=.003
            for flag in range(4):
                a,b,w,q=corrected(X,u,t,v,source,signal,target,flag)
                out=policy.evaluate(a,b,t,w,signal,np.ones(n)*.3,.004,target,deep=True)
                if flag&1:assert not out['any_empty']
                if flag==3:assert out['all_explained'] and not out['any_error']
                calls+=1
    print('Truth-assisted checks',calls)

def run(small):
    meta=configure();target=obs/('influence_pilot'if small else 'influence')
    dep=[root/k for k in ('joint/all/library.csv','joint/all/decisions.csv','interior_test/all/library.csv',
          'interior_test/all/decisions.csv','dynamic_transfer/all/cases.csv')]
    dep+=[obs/q for q in ['all/selection.csv','all/cases.csv','all/settings.csv','policy/cases.csv']]
    dep+=[home/n for n in ['fixed_readings.py','reading_rule.py','rectangle.py',Path(__file__).name]]
    info=dict(core=meta['key'],sources={p.relative_to(home).as_posix():filehash(p)for p in dep})
    key=pipeline.checksum(info)
    if not small:
        hist=load_json(obs/'influence_pilot/status.json')
        assert hist['complete'] and hist['key']==key
    dump_json(target/'status.json',dict(complete=False,key=key,inputs=info))
    cal,X,d,g=fr.data()
    out,t=station(cal,X,d,g,small)
    out.update(restore(d,g,small))
    for name,a in out.items():output(target/(name+'.csv'),a)
    if not small:assert filehash(target/'fits.csv')==filehash(obs/'influence_pilot/fits.csv')
    print(out['station_summary'].query('setting==1 and comparison=="selected"').to_string(index=False))
    dump_json(target/'status.json',dict(complete=True,key=key,inputs=info,extra_checks=t,finished=stamp()))
if __name__=='__main__':
    if '--test'in sys.argv:tests()
    else:run('--pilot'in sys.argv)

