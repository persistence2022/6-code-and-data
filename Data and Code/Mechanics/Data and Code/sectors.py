from study import *
import angular_envelope as ae, temporal as tp, directional as di, time_enclosure as te
from rotation_report import envelope
from collections import Counter
from math import pi,cos,sin
import gc
base=home/'results';folder=base/'sectors'
alpha=2*pi/3
def geometry():
    x=frame.POINT;y=frame.symmetric_nodes()
    perm=np.arange(30).reshape(-1,3)[:,[1,2,0]].ravel()
    rot=np.array([[cos(alpha),sin(alpha),0],[-sin(alpha),cos(alpha),0],[0,0,1.]])
    np.testing.assert_allclose(y[perm],y@rot.T,atol=5e-14,rtol=0.)
    def members(ids):
        return Counter((*sorted((ids[a-1],ids[b-1])),p,q,t)for _,a,b,p,q,t in frame.BAR)
    assert members(perm)==members(np.arange(30))
    u=y-x
    return [dict(node=j+1,x_m=w[0],y_m=w[1],z_m=w[2],dx_mm=1000*d[0],dy_mm=1000*d[1],
                 distance_mm=1000*np.linalg.norm(d),next_node=perm[j]+1)for j,(w,d) in enumerate(zip(x,u))]
def edges(A,B,tol):
    g=ae.clean(np.r_[A[0],B[0],alpha,2*alpha]);c=.5*(g[1:]+g[:-1])
    X,Y=ae.choose(A,c),ae.choose(B,c)
    points=[];zeros=[]
    for l,h,x,y in zip(g[:-1],g[1:],X,Y):
        a,b,c=x;d,e,f=y
        points.extend(ae.zeros([c*e-b*f,c*d-a*f,a*e-b*d],l,h))
        for r in (1.05,1.05/(1+tol),1.05*(1+tol)):zeros.extend(ae.zeros(x-y*(r*r),l,h))
    return ae.clean(np.r_[g,points]),ae.clean(np.r_[g,zeros])
def bounds(A,B,tol=te.TOL):
    p,g=edges(A,B,tol)

    x=ae.clean(np.r_[g,(g-alpha)%(2*pi),(g+alpha)%(2*pi)])
    mid=(x[1:]+x[:-1])/2;w=np.diff(x)
    def status(t):
        r=ae.ratio(A,B,t)
        return r>5.,r>100*(1.05*(1+tol)-1),r>100*(1.05/(1+tol)-1)
    ok,a,b=status(mid);nxt,c,d=status((mid+alpha)%(2*pi))
    val=ae.ratio(A,B,p)
    assert min(val)>0
    def share(m):return np.clip(100*w[m].sum()/(2*pi),0.,100.)
    out=dict(xor_pct=share(ok^nxt),xor_lo=share((a&~d)|(c&~b)),xor_hi=share((b&~c)|(d&~a)))
    assert out['xor_lo']<=out['xor_pct']+1.e-9 and out['xor_pct']<=out['xor_hi']+1.e-9
    r=[]
    for k in range(3):
        lo=k*alpha;hi=(k+1)*alpha
        sel=(mid>=lo)&(mid<hi)
        u=p[(p>=lo-1e-12)&(p<=hi+1e-12)]
        z=ae.ratio(A,B,u);v=z.min()
        r.append(dict(sector=k+1,from_deg=60*k,angle_deg=u[z.argmin()]*90/pi,folded_deg=u[z.argmin()]*90/pi-60*k,
            minimum=v,minimum_lo=100*((1+v/100)/(1+tol)-1),minimum_hi=100*((1+v/100)*(1+tol)-1),
            share_pct=min(100.,3*share(sel&ok)),share_lo=min(100.,3*share(sel&a)),share_hi=min(100.,3*share(sel&b))))
    q=pd.DataFrame(r)
    out.update(minimum=q.minimum.min(),share_pct=share(ok),range_pp=np.ptp(q.minimum),
          share_range_pp=np.ptp(q.share_pct),largest_bias_pp=abs(q.share_pct-share(ok)).max(),
          sure_all=(q.minimum_lo>5).sum(),sure_partial=(q.minimum_hi<=5).sum())
    assert abs(q.share_pct.mean()-out['share_pct'])<1e-9
    return out,r
def test():
    z=geometry()
    g=np.array([0.,2*pi]);B=(g,np.array([[1.,0.,0.]]))
    a=.05
    A=(g,np.array([[1.05**2,a,0]]))
    q,_=bounds(A,B,0.)
    assert abs(q['share_pct']-50.)<1.e-11 and abs(q['xor_pct']-200/3)<1.e-11
    sym=ae.build(np.array([[1.05**2-.04,.056*cos(u),.056*sin(u)]for u in [0.,alpha,2*alpha]]))
    q,_=bounds(sym,B)
    assert q['range_pp']<1e-10 and q['xor_hi']<.01 and q['xor_pct']<1e-9
    rng=np.random.default_rng(20261222)
    for i in range(40):
        def make(a):return ae.build(np.c_[a+.002*rng.normal(size=8),.008*rng.normal(size=(8,2))])
        A=make(1.05**2+.002);B=make(1.)
        q,s=bounds(A,B)
        t=2*pi*np.arange(120000)/120000
        ok=ae.ratio(A,B,t)>5
        assert abs(q['xor_pct']-100*np.mean(ok^np.roll(ok,-40000)))<.04
        v,_=ae.arcs(A,B,.05)
        assert abs(q['minimum']-v['min_pct'])<1.e-10
    print('Verified member permutation, analytic half-circle and threefold tests and 40 independent dense comparisons.')
def make(phase):
    ctx=configure()
    dest=folder/phase
    if phase=='all':assert load_json(folder/'pilot/status.json')['complete']
    output(dest/'geometry.csv',geometry())
    out=[];sectors=[];arcs=[];diagnostics=[]
    def append(u,v,tag,ref):
        r,part=bounds(u,v)
        assert ref['D_abs_upper']<1 and ref['M_min_pct_lo']>0
        assert abs(r['minimum']-ref['M_min_pct'])<2e-8 and abs(r['share_pct']-100*ref['success_fraction'])<1e-6
        out.append(dict(**tag,drift_upper_pct=ref['D_abs_upper'],**r))
        sectors.extend(dict(**tag,**t)for t in part)
    chosen=['2026p336037','1612426','2023p707798']
    if phase=='pilot':chosen=[CFG['pilot'][0]]
    items=[x for x in di.records()if x[1]['event'] in chosen]
    assert len(items)==len(chosen)
    dump_json(dest/'status.json',dict(complete=False,model=ctx['key'],script=filehash(Path(__file__))))
    for nf,name in [(8,base/'temporal/all/eighth'),(16,base/'frame_time/all/16')]:
        if phase=='pilot' and nf==16:continue
        data=table(name/'harmonics.csv');ref=table(name/'extrema.csv').set_index('event')
        if phase=='pilot':data=data[data.event.isin(chosen)]
        for eid,h in data[data.channel=='moment'].groupby('event'):
            tag=dict(event=eid,station=h.station.iloc[0],nf=nf,ns=8,geometry='reported')
            a,b=[envelope(h[h.b_m==k])for k in [5,8]]
            append(a,b,tag,ref.loc[eid])
        del data
        print('Angles',nf,len(out),flush=True)
    nf,ns=(2,2)if phase=='pilot'else(16,8)
    seq={v:[]for v in chosen}
    for k in [5,8]:
        f=frame.solve_structure('P80d'+str(k),CFG,nf=nf,ns=ns,project=True)
        assert f['meta']['projected']
        for item in items:
            r=tp.solve(f,item,ns)
            ev=r['event']
            tag=dict(event=ev,station=r['station'],nf=nf,ns=ns,geometry='projected')
            for channel in r['data']:
                env=tuple(map(np.asarray,channel['envelope']))
                seq[ev].append(env)
                diagnostics.append(dict(**tag,b_m=k,channel=channel['name'],nmode=f['meta']['nmode'],
                   frame_kg=f['meta']['frame_kg'],eig_error=f['meta']['eig_error'],**channel['details']))
                if channel['name']=='moment':
                    arcs.extend(dict(**tag,b_m=k,from_deg=l*90/pi,to_deg=t*90/pi,a=q[0],b=q[1],c=q[2])
                         for l,t,q in zip(env[0][:-1],env[0][1:],env[1]))
            print('Projected',ev,k,flush=True)
            if k==8:
                q=seq[ev];ref,_=te.analyse(q)
                append(q[1],q[3],tag,ref)
        del f;gc.collect()
    a=output(dest/'summary.csv',out)
    assert len(a)==(2 if phase=='pilot'else 71)
    output(dest/'sectors.csv',sectors);output(dest/'harmonics.csv',arcs);output(dest/'diagnostics.csv',diagnostics)
    print(a[a.geometry=='projected'].to_string(index=False))
    dump_json(dest/'status.json',dict(complete=True,model=ctx['key'],script=filehash(Path(__file__)),finished=stamp()))
if __name__=='__main__':
    if '--test'in sys.argv:test()
    else:make('pilot'if '--pilot'in sys.argv else 'all')

