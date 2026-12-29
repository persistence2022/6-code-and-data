from pathlib import Path
import sys
import numpy as np
from scipy.optimize import least_squares
import monopile as mp
import one_load
from datasets import output,table

def surface_equations(dest):
    obs=[]
    for case,file in mp.midas_source.files().items():
        meta,t,depth,mom=mp.read(file)
        p=mp.Pile(meta)
        y=np.array([p.upper,p.lower])
        phi=np.deg2rad(t[:,7])
        H=t[:,5]
        modeled=t[:,6,None]+phi[:,None]*y[None,:]+H[:,None]*y**2*(3*p.e-y)/(6*p.EI)
        dx=modeled-t[:,2:4]
        np.testing.assert_allclose(mom[:,1],p.e*H,atol=5e-14,rtol=1e-14)
        assert np.max(abs(dx))<1.e-14
        for j,r in enumerate(t):
            obs.append(dict(run=case,step=int(r[0]),F_cell_N=r[4],F_strain_N=r[5],u_mm=r[6]*1000,
                tilt_rad=phi[j],beta_cell_rad=r[4]/p.GA-phi[j],beta_strain_rad=r[5]/p.GA-phi[j],
                upper_residual_m=dx[j,0],lower_residual_m=dx[j,1],moment_residual_Nm=mom[j,1]-p.e*r[5]))
    output(dest/'readings.csv',obs)

def match_peak(folder,dest):
    p=mp.Pile(mp.read(mp.midas_source.files()['M1'])[0])
    records=table(folder/'fits.csv')
    data=table(folder/'path/profiles.csv')
    search=table(folder/'path/search.csv')
    vals=[]
    profiles=[]
    for key in ['LoadCell','SG']:
        fit=records.query("level_pct==6 and form=='power' and force==@key").iloc[0]
        d=data.query('level_pct==6 and force==@key')
        measured=d.measured_Nm.to_numpy()
        z=d.depth_mm.to_numpy()/1000
        ks=fit[['k1','k2','k3']].to_numpy(dtype=float)
        load=fit.load_N
        K=p.head(ks,2/3)
        q=np.linalg.solve(K,p.force)
        target=np.max(np.abs(measured))
        T=one_load.perturb(K,q)
        def curve(x):
            op,h=p.basis(np.exp(x),2/3,z/p.L)
            return h@q,load*p.L*(op@q)
        def objective(x):
            r,m=curve(x)
            return np.r_[r-p.force,np.max(abs(m))/target-1]
        c=search.query("level_pct==6 and force==@key and state=='matched'")
        idx=(c.model_peak_Nm.astype(float)-target).abs().idxmin()
        prior=c.loc[idx,['k1','k2','k3']].to_numpy(dtype=float)
        estimates=[]
        for start in [prior,ks]:
            r=least_squares(objective,np.log(start),xtol=1e-13,gtol=1e-13,ftol=1e-13,max_nfev=300)
            assert r.success and max(abs(r.fun))<1e-10
            s=np.exp(r.x)
            assert np.all(np.diff(s)>0)
            estimates.append(s)
        np.testing.assert_allclose(estimates[0],estimates[1],atol=1e-9,rtol=1e-9)
        h=p.head(s,2/3)
        xi=np.linalg.det(h)/np.linalg.det(K)-1
        assert xi>-1 and min(np.linalg.eigvalsh(h))>0
        np.testing.assert_allclose(K+xi*T,h,atol=1e-10,rtol=1e-11)
        force,m=curve(r.x)
        errors=mp.metrics(measured,m,z)
        check=mp.controls(p,s,2/3,z/p.L)
        vals.append(dict(level_pct=6,force=key,load_N=load,k1=s[0],k2=s[1],k3=s[2],xi=xi,
            equilibrium_residual=max(abs(force-p.force)),head_rel_error=max(abs(np.linalg.solve(h,p.force)/q-1)),
            matrix_residual=np.max(abs(h-K-xi*T)),**errors,**check))
        for j,w in enumerate(m):
            profiles.append(dict(level_pct=6,force=key,depth_mm=z[j]*1e3,reference_Nm=measured[j],
                constrained_Nm=w,difference_Nm=w-measured[j],sensor_peak_Nm=target))
    output(dest/'peak_constraints.csv',vals)
    output(dest/'constrained_profiles.csv',profiles)

def compare_conditions(root,dest):
    summary=[]
    records=[]
    levels=[]
    for action,mode in [('solve','section'),('refine','section'),('dense','section'),
                        ('sensitivity','slope'),('sensitivity','sensors'),('sensitivity','common')]:
        q=root/action/mode
        fits=table(q/'fits.csv')
        tests=table(q/'path/repeat.csv')
        peaks=table(q/'peak_summary.csv')
        items=table(q/'path/ranges.csv')
        points=table(q/'path/profiles.csv')
        for r in items.itertuples(index=False):
            def select(g):
                return g[(g.force==r.force)&(g.level_pct==r.level_pct)]
            p=select(peaks)
            def get(model,motion):
                z=p[(p.form==model)&(p['mode']==motion)]
                assert len(z)==1
                return z.iloc[0]
            ref=get('power','load')
            g=select(fits)
            b=g[g.form=='power'].iloc[0]
            u=select(tests).iloc[0]
            d=select(points)
            assert len(d)==14 and (np.diff(d.depth_mm)>0).all()
            peak=np.max(abs(d.measured_Nm))
            same=(d.low_Nm<=d.measured_Nm)&(d.measured_Nm<=d.high_Nm)
            full=(d.full_low_Nm<=d.measured_Nm)&(d.measured_Nm<=d.full_high_Nm)
            assert int(same.sum())==r.aug_points and int(full.sum())==r.full_points
            near=np.minimum(np.maximum(d.measured_Nm,d.low_Nm),d.high_Nm)
            floor=100*np.mean((near-d.measured_Nm)**2)**.5/peak
            tag=dict(mesh=action,convention=mode,level_pct=r.level_pct,force=r.force)
            for j,(y,n) in enumerate(zip(d.itertuples(),near)):
                records.append(dict(**tag,z_mm=y.depth_mm,observed_Nm=y.measured_Nm,lo_Nm=y.low_Nm,hi_Nm=y.high_Nm,
                    enclosed=int(same.iloc[j]),signed_gap_Nm=n-y.measured_Nm))
            summary.append(dict(**tag,load_N=b.load_N,model_Nm=ref.model_peak_Nm,M2_Nm=peak,error_pct=ref.peak_error_pct,
                depth_mm=ref.model_depth_mm,measured_depth_mm=ref.measured_depth_mm,nrmse_pct=ref.nrmse_pct,
                imposed_pct=get('power','kinematic').nrmse_pct,uniform_pct=get('uniform','load').nrmse_pct,
                repeat_pct=u.M1_M2_nrmse_pct,full=r.full_K_count,added=r.extra_count,full_span_pct=r.full_width_pct,
                span_pct=r.aug_width_pct,lo_Nm=r.low_Nm,hi_Nm=r.high_Nm,peak_inside=r.aug_inside,
                stations=r.aug_points,box_floor_pct=floor))
            if action=='solve' and r.force=='LoadCell':
                levels.append(dict(level=r.level_pct,load_N=b.load_N,M2_Nm=peak,pred_Nm=ref.model_peak_Nm,
                    error_pct=ref.peak_error_pct,rms_pct=ref.nrmse_pct,repeat_rms_pct=u.M1_M2_nrmse_pct,
                    z2_mm=ref.measured_depth_mm,zfit_mm=ref.model_depth_mm))
    assert len(levels)==7 and len(summary)==65 and len(records)==910
    output(dest/'conditions.csv',summary)
    output(dest/'stations.csv',records)
    output(dest/'Table4.csv',levels)

def ordered_limits(folder,dest):
    pile=mp.Pile(mp.read(mp.midas_source.files()['M1'])[0])
    cells=table(folder/'fits.csv')
    grids=table(folder/'path/profiles.csv')
    full=table(folder/'range.csv')
    ordinary=table(folder/'path/search.csv')
    full_cases=table(folder/'cases.csv')
    roots=[]
    ranges=[]
    stations=[]
    for kind in ('LoadCell','SG'):
        fit=cells.query("force==@kind and form=='power' and level_pct==6").iloc[0]
        K=pile.head(fit[['k1','k2','k3']].to_numpy(dtype=float),2/3)
        q=np.linalg.solve(K,pile.force)
        T=one_load.perturb(K,q)
        data=grids.query("force==@kind and level_pct==6")
        v=full[(full.force==kind)&(full['mode']=='load')].iloc[0]
        y=data.measured_Nm.to_numpy()
        z=data.depth_mm.to_numpy()/1000
        sample=ordinary.query("force==@kind and state=='matched'").copy()
        low=data.low_Nm.to_numpy(copy=True)
        high=data.high_Nm.to_numpy(copy=True)
        peaks=[v.low_Nm,v.high_Nm]+sample.model_peak_Nm.astype(float).tolist()
        mid=full_cases[(full_cases.force==kind)&(full_cases['mode']=='load')]
        error=mid.nrmse_pct.tolist()+sample.nrmse_pct.astype(float).tolist()
        assert len(mid)==v.n and len(y)==14
        for name,index in [('upper_equal',[0,0,1]),('lower_equal',[0,1,1])]:
            def loss(x):
                return pile.head(np.exp(x)[index],2/3)@q-pile.force
            seeds=[[fit.k1,fit.k3],[1.,15.]]
            values=[]
            for seed in seeds:
                r=least_squares(loss,np.log(seed),gtol=1.e-13,xtol=1.e-13,ftol=1.e-13,max_nfev=300)
                assert r.success and max(abs(r.fun))<1.e-10 and r.x[0]<r.x[1]
                values.append(np.exp(r.x)[index])
            np.testing.assert_allclose(values[0],values[1],atol=1.e-9,rtol=1.e-9)
            k=values[0]
            op,h=pile.basis(k,2/3,z/pile.L)
            u=np.linalg.solve(h,pile.force)
            xi=np.linalg.det(h)/np.linalg.det(K)-1
            np.testing.assert_allclose(h,K+xi*T,atol=1.e-9,rtol=1.e-10)
            np.testing.assert_allclose(u/q,1.,rtol=1.e-10)
            M=fit.load_N*pile.L*(op@u)
            diag=mp.metrics(y,M,z)
            low=np.minimum(low,M)
            high=np.maximum(high,M)
            peaks.append(diag['model_peak_Nm'])
            error.append(diag['nrmse_pct'])
            roots.append(dict(force=kind,condition=name,k1=k[0],k2=k[1],k3=k[2],xi=xi,**diag,**mp.controls(pile,k,2/3,z/pile.L)))
        covered=(low<=y)&(y<=high)
        delta=np.clip(y,low,high)-y
        box=100*np.mean(delta**2)**.5/np.max(abs(y))
        assert box<=min(error)+1e-9
        ranges.append(dict(force=kind,level_pct=6,fixed_count=v.n,added_count=len(sample)+2,fixed_width_pct=v.span_pct,
            low_Nm=min(peaks),high_Nm=max(peaks),width_pct=100*(max(peaks)-min(peaks))/min(peaks),
            target_Nm=max(abs(y)),enclosed=int(min(peaks)<=max(abs(y))<=max(peaks)),stations=int(covered.sum()),
            field_floor_pct=box,best_profile_pct=min(error)))
        for j,pos in enumerate(z):
            stations.append(dict(force=kind,depth_mm=pos*1000,M2_Nm=y[j],fixed_low_Nm=data.full_low_Nm.iloc[j],
                fixed_high_Nm=data.full_high_Nm.iloc[j],lower_Nm=low[j],upper_Nm=high[j],signed_gap_Nm=delta[j],inside=int(covered[j])))
    output(dest/'order_equalities.csv',roots)
    output(dest/'resolved_ranges.csv',ranges)
    output(dest/'station_intervals.csv',stations)

def tables(root,dest):
    r=table(root/'refine/section/path/ranges.csv')
    firm=table(dest/'resolved_ranges.csv')
    extras=[]
    for x in r.itertuples(index=False):
        if x.level_pct==6:
            g=firm[firm.force==x.force].iloc[0]
            extras.append(dict(level=6,force=x.force,matched=g.fixed_count,added=g.added_count,width=g.fixed_width_pct,expanded=g.width_pct,
                 inside=0,inside_added=g.enclosed,gauges=0,gauges_added=g.stations))
            ref=table(root/'dense/section/path/ranges.csv')
            h=ref[ref.force==x.force].iloc[0]
            assert h.full_inside==0 and h.full_points==0 and g.fixed_count==h.full_K_count
        else:
            extras.append(dict(level=x.level_pct,force=x.force,matched=x.full_K_count,added=x.extra_count,width=x.full_width_pct,
                 expanded=x.aug_width_pct,inside=x.full_inside,inside_added=x.aug_inside,gauges=x.full_points,gauges_added=x.aug_points))
    for c in extras:
        if c['level']==.5:
            assert c['expanded']<1.e-8
    output(dest/'TableS10.csv',extras)
    k=table(root/'solve/section/fits.csv')
    use=k.query("force=='LoadCell' and form=='power'").copy()
    q=use[['level_pct','k1','k2','k3','disp_cal_pct','angle_cal_pct','disp_test_pct','angle_test_pct']]
    q.columns=['level','upper','middle','lower','u1','th1','u2','th2']
    output(dest/'TableS9.csv',q)


def station_shear(dest):
    data=table(dest/'constrained_profiles.csv')
    rows=[]
    checks=table(dest/'peak_constraints.csv')
    p=mp.Pile(mp.read(mp.midas_source.files()['M1'])[0])
    for r in checks.itertuples(index=False):
        f=data[data.force==r.force].sort_values('depth_mm')
        z=f.depth_mm.to_numpy(dtype=float)*1e-3
        obs=f.reference_Nm.to_numpy(dtype=float)
        mod=f.constrained_Nm.to_numpy(dtype=float)
        moduli=[r.k1,r.k2,r.k3]
        h=p.head(moduli,2/3)
        init=np.r_[np.linalg.solve(h,p.force),-p.force]
        ab,wt=np.polynomial.legendre.leggauss(10)
        for j,(za,zb) in enumerate(zip(z[:-1],z[1:])):
            avg=0.
            for s,w in zip(ab,wt):
                depth=(za+zb+s*(zb-za))/(2*p.L)
                state=init.copy()
                for i,k in enumerate(moduli):
                    thickness=min(1./3,max(0.,depth-i/3))
                    if thickness>0:
                        state=p.layer(k,thickness)@state
                avg+=w*state[2]*r.load_N/2
            inferred=(obs[j]-obs[j+1])/(zb-za)
            predicted=(mod[j]-mod[j+1])/(zb-za)
            np.testing.assert_allclose(avg,predicted,atol=2.e-10,rtol=1.e-11)
            rows.append(dict(force=r.force,level_pct=r.level_pct,start_mm=za*1000,end_mm=zb*1000,
                measured_delta_Nm=obs[j+1]-obs[j],constrained_delta_Nm=mod[j+1]-mod[j],
                M2_implied_N=inferred,constrained_N=predicted,integrated_N=avg))
    assert len(rows)==26
    output(dest/'interval_shear.csv',rows)

def summarize(root):
    dest=root/'interpretation'
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(dest)
    surface_equations(dest)
    compare_conditions(root,dest)
    match_peak(root/'refine/section',dest)
    ordered_limits(root/'dense/section',dest)
    tables(root,dest)
    station_shear(dest)

if __name__=='__main__':
    summarize(Path(sys.argv[1]).resolve())
