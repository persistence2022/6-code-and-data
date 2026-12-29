from study import *
import cohorts, density, pile
from functools import lru_cache
out=home/'results';base=home/'production/results/main'
@lru_cache(maxsize=None)
def kernels(family,spacing):
    ans=np.stack([pile.operators(family,b,spacing)[:,3,:]for b in [5,8]])
    fine=np.stack([pile.operators(family,b,.125)[::round(spacing/.125),3,:]for b in [5,8]])
    np.testing.assert_allclose(ans,fine,rtol=1e-8,atol=2e-8)
    return ans
def recover(H,op,full=False):
    values=[];check=0.
    assert H.shape[0]==12 and np.isfinite(H).all()
    for h in np.split(H,3):
        a,_=density.envelope(h,op);values.append(a)
        if full:
            check=max(check,density.scalar_check(h,op.reshape(-1,2),a.ravel()))
        else:

            for k,v in enumerate(a):
                ids=[v.argmax(),0,round(len(v)/5),len(v)-1]
                check=max(check,density.scalar_check(h,op[k,ids],v[ids]))
    return np.stack(values,axis=1),check
def decompose(y,m):

    assert m.shape==(2,2) and np.all(m>0) and np.all(y>0)
    l=np.log(m);t=np.log(y[0]/y[1])
    c5,c8=l[0]-l[1]
    h5,h8=l[:,0]-l[:,1]
    c,h=(c5+c8)/2,(h5+h8)/2
    d5,d8=np.log(y/np.diag(m));d=d5-d8
    error=float(max(abs(t-c-h-d),abs(t-c5-h8-d),abs(t-c8-h5-d)))
    assert error<1e-13
    def dominant(a,b):return bool(a*t>0 and abs(a)>abs(b)+abs(d))
    return dict(total=t,profile=c,trajectory=h,dynamic=d,d5=d5,d8=d8,c5=c5,c8=c8,h5=h5,h8=h8,
                interaction=c5-c8,margin=abs(c)-abs(h)-abs(d),closes=error,
                same_sign=bool(t*c>0),dominant=dominant(c,h),
                both_orders=dominant(c5,h8)and dominant(c8,h5),
                profile_sign_change=bool(c5*c8<0),trajectory_sign_change=bool(h5*h8<0))
def test():
    rng=np.random.default_rng(CFG['seed'])
    for fac in (75,80):
        op=kernels(fac,.5)
        for size in (1e-6,.1,1.,1e4):
            h=rng.standard_normal((12,867))*size
            mat,err=recover(h,op,True)
            a=mat.max(axis=(1,2));m=np.stack([a,a],axis=1)
            b=decompose(a,m)
            assert b['dominant'] and b['both_orders'] and abs(b['dynamic'])<1e-14 and b['trajectory']==0
            b=decompose(a[::-1],m)
            assert not b['same_sign']and not b['dominant']
        for _ in range(100):
            y=np.exp(rng.normal(size=2));m=np.exp(rng.normal(size=(2,2)))
            a=decompose(y,m);t=decompose(y[::-1],m[::-1,::-1])
            assert abs(t['profile']+a['profile'])<1e-13 and a['dominant']==t['dominant']
    print('Swaps, either order, rank and direct maxima passed')
def label(s):return 'dates' if s in ('earlier','later')else s
def case(folder,r,axis,fam,mesh,deep):
    assert all(r.axis==axis) and len(r)==2 and r.event.nunique()==1 and r.split.nunique()==1
    r=r.sort_values('model')
    e=r.event.iloc[0];split=label(r.split.iloc[0]);D=r.D.to_numpy()
    assert r.model.tolist()==['P%dd%d'%(fam,k)for k in (5,8)]
    pieces=[];defect=0.
    for k,p in enumerate(r.itertuples()):
        with np.load(cohorts.history(folder,p.model,e,axis))as z:
            X=z['head'];Z=z['pile_depth_MNm']
            assert Z.shape==(3,1+round(65/mesh))
            np.testing.assert_allclose([Z.max(),z['pile_MNm'].max(),abs(z['kinematic'][0]).max()],
               [float(p.bending_pile_MNm)]*2+[p.D],rtol=1e-11)
            a,err=recover(X,kernels(fam,mesh),deep)
            defect=max(defect,err);pieces.append((Z,a))
    rows=[]
    for spacing in ([mesh]if mesh==.5 else [.25,.5]):
        step=round(spacing/mesh)
        Z=np.stack([u[:,::step]for u,w in pieces])
        M=np.stack([w[:,:,::step]for u,w in pieces],axis=1)
        y=Z.max(axis=(1,2));m=M.max(axis=(2,3))
        ratio=100*(y[0]/y[1]-1);tower=100*(D[0]/D[1]-1)
        keys=dict(event=e,station=r.station.iloc[0],group=split,axis=axis,family=fam,mesh_m=mesh,depth_grid_m=spacing)
        row=dict(**keys,drift_pct=tower,pile_pct=ratio,screen=abs(tower)<=1 and abs(ratio)>5,
                 drift_slack_pp=1-abs(tower),pile_slack_pp=abs(ratio)-5,**decompose(y,m),scan_error=defect,full_scan=int(deep))
        for i,b in enumerate([5,8]):
            a,c=np.unravel_index(Z[i].argmax(),Z[i].shape)
            row['dynamic%d_MNm'%b]=y[i];row['peak%d_pile'%b]=a+16;row['peak%d_m'%b]=c*spacing
            for j,d in enumerate([5,8]):
                a,c=np.unravel_index(M[i,j].argmax(),M[i,j].shape)
                row['M%d%d_MNm'%(b,d)]=m[i,j];row['M%d%d_pile'%(b,d)]=a+16;row['M%d%d_m'%(b,d)]=c*spacing
        rows.append(row)
    return rows
def main(pilot):
    configure()
    tasks=[(base,.5),(out/'dates',.5),(out/'new',.5),(out/'fine',.25)]
    if pilot:tasks=[(out/'main',.5)]
    rows=[]
    for folder,mesh in tasks:
        assert load_json(folder/'completed.json')['complete']
        data=table(folder/'demands.csv')
        events=data.event.unique()
        for axis in (['Y','X']if folder==base else ['Y']):
            for fam in ([75,80]if folder==base else [80]):
                for i,e in enumerate(CFG['pilot']if pilot else events):
                    sub=data[(data.event==e)&(data.axis==axis)&data.model.str.startswith('P%d'%fam)]
                    rows.extend(case(folder,sub,axis,fam,mesh,pilot or i==0))
        print(folder.name,mesh,'cumulative',len(rows),stamp(),flush=True)
    dst=out/'swaps'/('pilot'if pilot else'all')
    z=output(dst/'pairs.csv',rows)
    if pilot:
        assert len(z)==4;return
    assert len(z)==252 and z.event.nunique()==59 and z.station.nunique()==51
    t=z[(z.mesh_m==.5)&(z.axis=='Y')&(z.family==80)].copy()
    for folder in [base,out/'dates',out/'new']:
        if not(folder/'paired.csv').exists():continue
        r=table(folder/'paired.csv');a=r[(r.axis=='Y')&(r.family==80)&(r.target=='All')]
        y=t.merge(a,on='event',validate='one_to_one')
        assert len(y)==len(a) and (y.screen_x==y.screen_y).all()
        np.testing.assert_allclose(y.pile_pct,y.pile_dynamic_pct,atol=1e-10)
    checks=[]
    tz=t.set_index('event').sort_index()
    for depth in [.25,.5]:
        g=z[(z.mesh_m==.25)&(z.depth_grid_m==depth)].set_index('event').loc[tz.index]
        assert len(g)==len(tz)==59
        for event,row in tz.iterrows():
            u=g.loc[event]
            rec=dict(event=event,group=row.group,depth_grid_m=depth,coarse_screen=row.screen,fine_screen=u.screen,
                    coarse_dominant=row.dominant,fine_dominant=u.dominant,coarse_both=row.both_orders,fine_both=u.both_orders)
            for k in ['drift_pct','pile_pct','total','profile','trajectory','dynamic']:
                rec['delta_'+k]=u[k]-row[k]
            for b in (5,8):
                col='dynamic%d_MNm'%b;rec['change%d_pct'%b]=100*(u[col]/row[col]-1)
            checks.append(rec)
    output(dst/'mesh.csv',checks)
    groups=[]
    for keys,a in z.groupby(['axis','family','mesh_m','depth_grid_m']):
        for id,g in [('all',a),*list(a.groupby('group')),('nondev',a[a.group!='development']),('without_KUZ',a[a.station!='KUZ'])]:
            s=dict(zip(['axis','family','mesh_m','depth_grid_m'],keys));s.update(group=id,n=len(g),stations=g.station.nunique())
            for k in ['screen','same_sign','dominant','both_orders','trajectory_sign_change','profile_sign_change']:s[k]=g[k].sum()
            for k in ['drift_pct','pile_pct','total','profile','trajectory','dynamic','d5','d8','margin','interaction']:
                for name,x in [('min',g[k].min()),('median',g[k].median()),('max',g[k].max()),('absmax',abs(g[k]).max())]:s[k+'_'+name]=x
            groups.append(s)
    g=output(dst/'groups.csv',groups)
    output(dst/'exceptions.csv',z[~z.screen|~z.dominant|~z.both_orders])
    print('Worst closure error',z.closes.max(),'worst direct error',z.scan_error.max())
    print(g[g.group.isin(['all','new'])].iloc[:,:11].to_string(index=False))
if __name__=='__main__':
    if '--test'in sys.argv:test()
    else:main('--pilot'in sys.argv)
