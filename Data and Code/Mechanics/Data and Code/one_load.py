from study import output,table,dump_json,filehash,stamp
import monopile as mp
from pathlib import Path
import numpy as np
from scipy import optimize
import sys,json
E=np.logspace(-6,0,49)
def perturb(K,q):

    v=np.array([-q[1],q[0]])/np.linalg.norm(q)
    return np.outer(v,v)/(v@np.linalg.solve(K,v))
def validate():
    rng=np.random.default_rng(20261222)
    for i in range(400):
        X=rng.normal(size=(2,2));K=X.T@X+np.eye(2)*.1
        q=rng.normal(size=2);a=10.**rng.uniform(-6,0)*rng.choice([-1,1])
        D=perturb(K,q);A=K+a*D
        np.testing.assert_allclose(A@q,K@q,rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(A)/np.linalg.det(K),1+a,atol=1e-12)
        assert np.linalg.eigvalsh(A)[0]>0
        assert np.linalg.eigvalsh(K-1.01*D)[0]<0
    print('400 symmetric rank-one and definiteness checks passed.')
def constrained(p,k0,K,q):
    T=perturb(K,q)
    for branch in [E,-E[:-1]]:
        seed=k0
        for eta in branch:
            target=K+eta*T
            assert np.min(np.linalg.eigvalsh(target))>0
            scale=np.maximum(abs(target),1.e-14)
            def err(x):
                return ((p.head(np.exp(x),2/3)-target)/scale)[[0,0,1],[0,1,1]]
            r=optimize.least_squares(err,np.log(seed),bounds=(-18.,18.),
               max_nfev=100,xtol=1e-11,gtol=1e-11,ftol=1e-11)
            k=np.exp(r.x);M=p.head(k,2/3)
            u=np.linalg.solve(M,p.force)
            excess=np.max(abs(M-target)/scale)
            delta=np.max(abs(u/q-1))
            state='residual' if max(excess,delta)>1e-7 else 'order' if np.any(np.diff(k)<0) else 'matched'
            if max(excess,delta)<=1e-7:seed=k
            yield dict(eta=eta,k1=k[0],k2=k[1],k3=k[2],K_residual=excess,head_residual=delta,
                delta_K_norm=np.linalg.norm(M-K)/np.linalg.norm(K),state=state,steps=r.nfev),k,u
def run(pilot):
    src=mp.out/('pilot' if pilot else 'all')
    out=src/'path'
    assert json.loads((src/'status.json').read_text())['complete']
    if not pilot:assert json.loads((mp.out/'pilot/path/status.json').read_text())['complete']
    dump_json(out/'status.json',dict(complete=False))
    p=mp.Pile(mp.read(mp.midas_source.files()['M1'])[0])
    fits=table(src/'fits.csv')
    data=table(src/'profiles.csv')
    bounds=table(src/'range.csv')
    checks=table(src/'peak_summary.csv')
    results=[];search=[];repeat=[];curves=[]
    for r in fits[fits.form=='power'].itertuples():
        pair=lambda d:d[(d.level_pct==r.level_pct)&(d.force==r.force)&(d['mode']=='load')]
        z=pair(data);values=z[z.form=='power'];b=z[z.form=='bounds']
        B=pair(bounds).iloc[0];m=pair(checks);m=m[m.form=='power'].iloc[0]
        tag=dict(level_pct=r.level_pct,force=r.force)
        obs=values.observed_Nm.to_numpy(dtype=float);Z=values.depth_mm.to_numpy(dtype=float)/1e3
        first=values.M1_Nm.to_numpy(dtype=float);pred=values.reference_Nm.to_numpy(dtype=float)
        assert len(obs)==14 and np.array_equal(Z,b.depth_mm.to_numpy(dtype=float)/1000)
        u=mp.metrics(obs,first,Z);v=mp.metrics(first,pred,Z)
        a,beta,c=np.log([np.max(abs(y))for y in [pred,first,obs]])
        np.testing.assert_allclose(100*np.expm1((a-beta)+(beta-c)),m.peak_error_pct,atol=1e-12)
        head_eval=max(abs(r.disp_cal_pct),abs(r.angle_cal_pct))
        repeat.append(dict(**tag,load_N=r.load_N,head_cal_max_pct=head_eval,log_model_M1=a-beta,log_M1_M2=beta-c,
           log_total=a-c,M1_M2_pct=u['peak_error_pct'],M1_M2_nrmse_pct=u['nrmse_pct'],M1_M2_shift_mm=u['shift_mm'],
           model_M1_pct=v['peak_error_pct'],model_M1_nrmse_pct=v['nrmse_pct'],
           model_M2_pct=m.peak_error_pct,model_M2_nrmse_pct=m.nrmse_pct,model_M2_shift_mm=m.shift_mm))
        ks=np.array([r.k1,r.k2,r.k3])
        K=p.head(ks,2/3);q=np.linalg.solve(K,p.force)
        np.testing.assert_allclose(K,[[r.k11,r.k12],[r.k12,r.k22]],rtol=1e-13)
        np.testing.assert_allclose(p.basis(ks,2/3,Z/p.L)[0]@q*r.load_N*p.L,pred,rtol=2e-10,atol=1e-12)
        extra=[]
        for s,k,w in constrained(p,ks,K,q):
            row=dict(**tag,**s)
            if s['state']=='matched':
                val=p.basis(k,2/3,Z/p.L)[0]@w*r.load_N*p.L
                row.update(mp.controls(p,k,2/3,Z/p.L),**mp.metrics(obs,val,Z))
                extra.append(val)
            search.append(row)
        assert len(search)==97*(1+len(results))
        stack=np.array([pred]+extra)
        peaks=np.max(abs(stack),axis=1)
        low=min(B.low_Nm,min(peaks));high=max(B.high_Nm,max(peaks))
        lower=np.minimum(b.low_Nm.to_numpy(dtype=float),stack.min(0));upper=np.maximum(b.high_Nm.to_numpy(dtype=float),stack.max(0))
        left=low<=B.target_Nm<=high
        assert low<=B.low_Nm and high>=B.high_Nm and left>=B.encloses
        results.append(dict(**tag,full_K_count=B.n,extra_count=len(extra),full_low_Nm=B.low_Nm,full_high_Nm=B.high_Nm,
            measured_Nm=B.target_Nm,low_Nm=low,high_Nm=high,full_width_pct=B.span_pct,aug_width_pct=100*(high-low)/low,
            same_full_Nm=B.same_depth_gap_Nm,same_aug_Nm=max(upper-lower),full_inside=B.encloses,aug_inside=int(left),
            full_points=B.inside_depths,aug_points=int(((lower<=obs)&(obs<=upper)).sum()),
            added_low_Nm=min(peaks),added_high_Nm=max(peaks)))
        for j,z0 in enumerate(Z):
            curves.append(dict(**tag,depth_mm=z0*1000,measured_Nm=obs[j],ref_Nm=pred[j],
                         low_Nm=lower[j],high_Nm=upper[j],full_low_Nm=b.low_Nm.to_numpy(dtype=float)[j],full_high_Nm=b.high_Nm.to_numpy(dtype=float)[j]))
        print(r.level_pct,r.force,'matched',len(extra),'peak ranges',B.span_pct,results[-1]['aug_width_pct'],flush=True)
    for name,items in [('search',search),('profiles',curves),('ranges',results),('repeat',repeat)]:output(out/(name+'.csv'),items)
    dump_json(out/'status.json',dict(complete=True,code=filehash(__file__),source=filehash(mp.__file__),
           levels=len(results),trials=len(search),finished=stamp()))
if __name__=='__main__':
    if '--test'in sys.argv:validate()
    else:run('--pilot'in sys.argv)
