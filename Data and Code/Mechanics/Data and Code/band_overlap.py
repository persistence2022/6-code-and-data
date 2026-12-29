from study import *
import itertools
cuts=(80,110,150,200)
base=home/'results/bands'
def union(segments):
    ans=0.;last=0.
    for l,r in sorted(segments):
        if r>last:
            ans+=r-max(l,last)
            last=r
    return ans/180.
def overlay(cases):
    x=np.unique(np.concatenate([c[0]for c in cases]))
    assert x[0]==0. and x[-1]==180.
    good=[];bad=[];bits=[]
    for edges,ok in cases:
        assert edges[0]==0. and edges[-1]==180. and (np.diff(edges)>0).all()
        assert len(edges)==len(ok)+1 and np.isin(ok,[0,1]).all()
        k=np.searchsorted(edges,x[:-1],side='right')-1
        bits.append(ok[k])
        for a,b,right in zip(edges[:-1],edges[1:],ok):
            (good if right else bad).append((a,b))
    z=np.stack(bits,axis=1)
    w=np.diff(x)/180
    m=z.sum(axis=1)
    full=w[m==len(cases)].sum();fail=w[m==0].sum()
    mix=w[(m>0)&(m<len(cases))].sum()
    np.testing.assert_allclose([full,fail,mix],[1.-union(bad),1.-union(good),union(bad)+union(good)-1.],atol=2.e-13,rtol=0)
    assert abs(full+fail+mix-1.)<3.e-13
    return x,z,w,(full,fail,mix)
def enclose(t,cen,lower,upper):
    assert np.all(lower<=cen+2.e-10)and np.all(cen<=upper+2.e-10)
    assert (lower>=0).all()and (upper<=1).all()
    delta=np.maximum(upper-lower,0.).sum()
    p,q,m=t

    a=max(0.,p-delta,1.-(1.-lower).sum())
    b=min(1.,p+delta,upper.min())
    c=max(0.,q-delta,1.-upper.sum())
    d=min(1.,q+delta,1.-lower.max())
    e=max(0.,m-delta,1.-b-d,lower.max()-upper.min())
    f=min(1.,m+delta,1.-a-c)
    vals=dict(uncertainty_pp=100*delta)
    for name,k,l,h in [('pass',p,a,b),('fail',q,c,d),('change',m,e,f)]:
        assert l<=k+2.e-12 and h>=k-2.e-12

        vals[name+'_pct']=100*min(1.,max(0.,k))
        vals[name+'_lo']=100*max(0.,min(k,l))
        vals[name+'_hi']=100*min(1.,max(k,h))
    return vals
def test():
    ex=[(np.array([0.,90.,180.]),np.array([1,0],int)),(np.array([0.,90.,180.]),np.array([0,1],int))]
    x,b,w,t=overlay(ex+ex)
    assert t==(0.,0.,1.)
    x,b,w,t=overlay([ex[0]]*4)
    assert t==(.5,.5,0.)
    rng=np.random.default_rng(20261222)
    k=0
    for _ in range(250):
        n=rng.integers(2,65)
        vals=rng.integers(0,2,(n,4))

        x=np.r_[0.,np.sort(rng.uniform(0,180,n-1)),180.]
        sub=[]
        for v in vals.T:
            i=np.r_[True,v[1:]!=v[:-1]]
            sub.append((np.r_[x[:-1][i],180.],v[i]))
        edges,bits,w,ref=overlay(sub)
        w=np.diff(x)/180.
        def stats(v):
            m=v.sum(axis=1)
            return np.array([w[m==4].sum(),w[m==0].sum(),w[(m>0)&(m<4)].sum()])
        np.testing.assert_allclose(stats(vals),ref,atol=1e-13,rtol=0)
        possible=rng.permutation(4*n)[:6]
        lo=vals.copy();hi=vals.copy();lo.flat[possible]=0;hi.flat[possible]=1
        a=enclose(ref,w@vals,w@lo,w@hi)
        low=np.array([a[t+'_lo']for t in ('pass','fail','change')])
        high=np.array([a[t+'_hi']for t in ('pass','fail','change')])
        q=vals.copy()
        for v in itertools.product([0,1],repeat=len(possible)):
            q.flat[possible]=v;obs=100*stats(q)
            assert (low<=obs+1.e-10).all()and (obs<=high+1.e-10).all()
            k+=1
    assert k==16000
    print('Two analytical cases and',k,'admissible region tests passed.')
def run(pilot=False):
    root=base/('overlap_pilot'if pilot else 'overlap')
    sources=[base/n for n in ['screen','probe']+([]if pilot else['span'])]
    files=[Path(__file__),home/'study.py']
    for p in sources:
        assert load_json(p/'status.json')['complete']
        files+=[p/s for s in ['arcs.csv','extrema.csv']]
    choice={p.relative_to(home).as_posix():filehash(p)for p in files}
    if not pilot:
        old=load_json(base/'overlap_pilot/status.json')
        assert old['complete'] and all(choice[q]==v for q,v in old['sources'].items())
    dump_json(root/'status.json',dict(complete=False,sources=choice))
    def pick(t):return t[(t.nf==16)&(t.ns==8)].copy()
    data=pick(table(sources[-1]/'extrema.csv'))
    n=4 if pilot else 59
    assert len(data)==n*4 and data.event.nunique()==n and not data.duplicated(['event','cut']).any()
    arcs=pick(pd.concat([table(p/'arcs.csv')for p in sources],ignore_index=True))
    g=arcs.groupby(['event','cut'])
    s=[];parts=[]
    for event,t in data.groupby('event'):
        rows=t.sort_values('cut')
        assert tuple(rows.cut)==cuts and (rows.D_abs_upper<1).all()and (rows.M_min_pct_lo>0).all()
        assert rows.station.nunique()==1 and rows.group.nunique()==1
        v=dict(event=event,station=rows.station.iat[0],group=rows.group.iat[0])
        sets=[]
        for cut in cuts:
            a=g.get_group((event,cut)).sort_values('from_deg')
            np.testing.assert_array_equal(a.to_deg.to_numpy()[:-1],a.from_deg.to_numpy()[1:])
            sets.append((np.r_[a.from_deg,a.to_deg.iat[-1]],a.interior_pass.to_numpy(int)))
        x,bits,w,ratio=overlay(sets)
        np.testing.assert_allclose(w@bits,rows.success_fraction,rtol=0.,atol=2.e-12)
        bounds=enclose(ratio,w@bits,rows.success_fraction_lo.to_numpy(),rows.success_fraction_hi.to_numpy())
        s.append(dict(**v,**bounds,passed_cuts=sum(rows.state=='all'),open_cuts=sum(rows.state=='unresolved'),
                      **{'miss_'+str(k):100*(1.-p)for k,p in zip(cuts,rows.success_fraction)}))
        for l,h,z in zip(x[:-1],x[1:],bits):
            parts.append(dict(**v,from_deg=l,to_deg=h,passed=int(z.sum()),**{'ok_'+str(k):t for k,t in zip(cuts,z)}))
    z=output(root/'summary.csv',s);output(root/'arcs.csv',parts)
    if not pilot:
        v=table(base/'overlap_pilot/summary.csv')
        pd.testing.assert_frame_equal(z[z.event.isin(v.event)].reset_index(drop=True),v,check_dtype=False,atol=1e-10,rtol=0)
    print(z[z.passed_cuts<4][['station','event','passed_cuts','fail_lo','fail_hi','change_lo','change_hi']].to_string(index=False))
    dump_json(root/'status.json',dict(complete=True,sources=choice,key=pipeline.checksum(choice),finished=stamp()))
if __name__=='__main__':
    if '--test'in sys.argv:test()
    else:run('--pilot'in sys.argv)

