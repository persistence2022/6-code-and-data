from spatial_cover import *
from typing import NamedTuple
import bisect,collections,hashlib,time

TICK=1<<24
STEP0=TICK//64
FINE=TICK//256
CAP=3*TICK

MOM=1<<64
names=['6','2.5+6']
def strict_prune(data):
    def cut(group,l,r,s,n):
        m=l+r;h=2*s
        a,b,c=max(group,key=lambda z:z[0]*m*m+z[1]*m*h+z[2]*h*h)
        def value(x):return (a*m*(4*x-m)+b*x*4*s+c*4*s*s-1)//4
        v,w=value(l),value(r)
        A,B,C,D,E=l*l,l*s,r*r,r*s,s*s
        keep=[(x,y,z)for x,y,z in group if x*A+y*B+z*E>v or x*C+y*D+z*E>w]
        assert keep
        if len(keep)<=3 or not n:return set(keep)
        return cut(keep,l*2,m,2*s,n-1)|cut(keep,m,r*2,2*s,n-1)
    data=sorted(set(data))
    a=cut(data,-1,1,1,20)
    b=cut([(z,y,x)for x,y,z in data],-1,1,1,20)
    a.update((z,y,x)for x,y,z in b)
    return sorted(a)
class Map:
    def __init__(self):
        where=obs/'spans'
        md=load_json(where/'status.json')
        assert md['complete'] and md['operators']==filehash(where/'operators.csv.gz')
        assert md['derivatives']==filehash(where/'derivatives.csv.gz') and md['setup']['scale']==RS
        self.nodes=load_rows(where,'operators')
        self.slope=load_rows(where,'derivatives')
        self.indices={int(q['index']):list(map(int,q['depth_indices'].split()))for q in read(where/'active.csv')}
        assert len(self.nodes)==769 and len(self.slope)==len(self.indices)==192
        self.C=Continuous()
        self.trials=[];self.places={}
        for p,z in self.indices.items():
            full=[pbox(x,y,s,Rat(1,64)) for x,y,s in zip(self.nodes[4*p],self.nodes[4*p+4],self.slope[p])]
            assert keep(full)==z
    def point(self,tick):
        if tick%FINE==0:return self.nodes[tick//FINE]
        if tick not in self.places:
            b=5+Rat(tick,TICK);p=tick//STEP0
            C=self.C;X,stats=C.B.root(b,seed(C.vals,(b-5)*256))
            assert all(x.l>q.l and x.u<q.u for x,q in zip(X,C.span(p)))
            self.places[tick]=outward_row(transfer(C,b,b,X))
            self.trials.append(dict(tick=tick,segment=p,**stats))
        return self.places[tick]
    @lru_cache(40000)
    def region(self,l,r):
        p=min(191,l//STEP0)
        assert p*STEP0<=l<=r<=(p+1)*STEP0
        z=self.indices[p];a=self.point(l);v=sorted(set(z)|{5,12})
        if l==r:x={i:a[i]for i in v}
        else:
            b=self.point(r);s=self.slope[p];h=Rat(r-l,TICK)
            x={i:pbox(a[i],b[i],s[i],h)for i in v}
        return x[5],x[12],tuple(x[i]for i in z)
def frame(h):


    q,T=gram(h)
    core=strict_prune(q)
    return core,T*RS
def roots(a,b,T):
    return math.isqrt(a*MOM**2)//T,math.isqrt(b*MOM**2)//T+1
def estimates(gramrows,data):

    am,scale=gramrows[0];q,t=gramrows[1]
    lo=hi=0
    for k in data[2]:
        u,v=peak2(q,k)
        lo=max(lo,u);hi=max(hi,v)
    return (*roots(*peak2(am,data[0]),scale),*roots(*peak2(am,data[1]),scale),*roots(lo,hi,t))
class Tile(NamedTuple):
    l:int
    r:int
    raw:tuple

    outer:tuple
    inner:tuple
    actual:tuple
class Rules:
    def __init__(self,e,h,y,u,t,v):
        self.y=y;self.t=t
        self.bt=[((1-e)*(1-z)).as_integer_ratio() for z in u]
        self.tt=[((1+e)*(1+z)).as_integer_ratio() for z in u]
        self.shift=(e*h)*MOM
        self.lowshift=self.shift.__floor__();self.highshift=self.shift.__ceil__()
        self.left=(1-v).as_integer_ratio();self.right=(1+v).as_integer_ratio()
        self.true=(y[1]*(1-e)-e*h)*MOM,(y[1]*(1+e)+e*h)*MOM
        self.ratio=((101*(1-v))/(99*(1+v))).as_integer_ratio()
        self.mul=(1-v),(1+v)
    def tile(self,l,r,x):
        box=[];inside=[]
        for j in range(2):
            p,q=self.bt[j];m,n=self.tt[j];a,b=x[2*j:2*j+2]
            box.extend([a*p//q-self.highshift,-((-b*m)//n)+self.highshift])
            inside.extend([-((-b*p)//q)-self.lowshift,a*m//n+self.lowshift])
        a,b=x[4:];assert 0<a<=b
        c,d=self.left;g,h=self.right


        good=(b*c<=self.t*d*MOM and a*g>=self.t*h*MOM)
        maybe=(a*c<=self.t*d*MOM and b*g>=self.t*h*MOM)
        return Tile(l,r,x,tuple(box),tuple(inside),(good,maybe))
    def precise(self,a,b):
        u,v=self.ratio
        return b*v<=a*u
def reverse_mask(ids):
    return sum(1<<j for j in ids)
def intersect_masks(boxes,k):



    n=len(boxes)
    left=sorted(range(n),key=lambda j:boxes[j][k])
    right=sorted(range(n),key=lambda j:boxes[j][k+1])
    start=[0]*n;v=0;j=0
    for i in right:
        while j<n and boxes[left[j]][k]<=boxes[i][k+1]:
            v|=1<<left[j];j+=1
        start[i]=v
    end=0;j=0
    for i in left:
        while j<n and boxes[right[j]][k+1]<boxes[i][k]:
            end|=1<<right[j];j+=1
        start[i]&=~end
    return start
def overlap(z,pair,inner):
    boxes=[x.inner if inner else x.outer for x in z]
    use=[j for j,b in enumerate(boxes)if b[2]<=b[3]and(not pair or b[0]<=b[1])]
    clear=reverse_mask(use)
    single=intersect_masks(boxes,2)
    if pair:single=[v&w for v,w in zip(single,intersect_masks(boxes,0))]
    return [s&clear if (clear>>j)&1 else 0 for j,s in enumerate(single)]
def scan(rules,cells,pair,inner=False):


    a,b=(5,4)if inner else (4,5)
    z=sorted(cells,key=lambda u:u.raw[a])
    nbr=overlap(z,pair,inner)


    low=[w.raw[a]for w in z]
    u,v=rules.ratio
    touched=0;maxgap=(1,1);best=None
    for j,t in enumerate(z):
        bits=nbr[j]
        if not bits:continue
        m=(bits&-bits).bit_length()-1
        if t.raw[b]*maxgap[0]>maxgap[1]*low[m]:
            maxgap=(low[m],t.raw[b]);best=(z[m],t)
        if t.raw[b]*v<=low[m]*u:continue
        stop=bisect.bisect_right(low,(t.raw[b]*v-1)//u)
        touched|=(bits&((1<<stop)-1))|(1<<j)
    addr={q.l for j,q in enumerate(z)if touched&1<<j}
    assert rules.precise(*maxgap)==(not addr)
    return addr,maxgap,best
def cover(rules,cells):


    def advance(bands):
        left,right=rules.true
        hi=left
        for a,b in sorted(bands):
            if a>hi:break
            hi=max(hi,b)
            if hi>=right:return None
        return hi
    u=advance((q.inner[2],q.inner[3])for q in cells if q.actual[0])
    if u is None:return 1,None
    v=advance((q.outer[2],q.outer[3])for q in cells if q.actual[1])
    if v is not None:


        right=min([rules.true[1]]+[q.outer[2]for q in cells if q.actual[1]and q.outer[2]>v])
        return -1,Rat(v+right)/2
    return 0,u
def parameters():
    z=table(obs/'all/selection.csv')
    s=z[(z.layout=='6')&(z.chosen==1)].iloc[0]
    e=.5*(float(s.min_high_pct)/100)
    h=.1*float(s.scale_MNm)
    assert 100*e==float(s.setting_pct) and h*e*1000==float(s.floor_kNm)
    return fromfloat(e),fromfloat(h)
def unit(u,e,h):
    key,row,x,lib,path=u
    gm=Rules(e,h,list(map(fromfloat,x.signal)),list(map(fromfloat,x.signal_margin)),
             fromfloat(x.target.iat[0]),fromfloat(x.target_margin.iat[0]))
    with np.load(path,allow_pickle=False)as f:Z=f['head']
    tables=(frame(Z[:4]),frame(np.hstack([Z[4:8],Z[8:]])))
    return gm,tables
def check_masks():
    rng=np.random.default_rng(20261223)
    ns=0
    one=Rat(1);g=Rules(Rat(1,50),one,[one,one],[Rat(1,20),Rat(1,100)],one,Rat(3,1000))
    for _ in range(200):
        z=[]
        for j in range(rng.integers(1,25)):
            rows=[]
            for k in range(3):
                x=int(rng.integers(90,105));dx=int(rng.integers(0,9))
                rows.extend([MOM*x//100,MOM*(x+dx)//100])
            z.append(g.tile(j,j+1,rows))
        for inner,pair in itertools.product([False,True],repeat=2):
            bands=[x.inner if inner else x.outer for x in z];allow=overlap(z,pair,inner)
            active=set();valid=0.
            i,j=(5,4)if inner else (4,5)
            for a,b in itertools.product(range(len(z)),repeat=2):
                l,r=bands[a],bands[b]
                hit=all(max(l[k],r[k])<=min(l[k+1],r[k+1])for k in ((0,2)if pair else (2,)))
                ns+=1
                assert hit==bool(allow[a]&(1<<b))
                if hit:
                    valid=max(valid,z[b].raw[j]/z[a].raw[i])
                    if not g.precise(z[a].raw[i],z[b].raw[j]):active.update((a,b))
            who,m,pr=scan(g,z,pair,inner)
            assert who==active and m[1]/m[0]==max(1.,valid)
    assert g.precise(*g.ratio[::-1])and not g.precise(g.ratio[1],g.ratio[0]+1)
    print('Intersection comparisons',ns,'including empty and closed intervals',flush=True)
def check_time():
    rng=np.random.default_rng(21112)
    count=0
    for j in range(6):
        h=rng.normal(size=(4,385))
        if not j:h.fill(0.)
        if j==1:h[1::2]=h[::2]
        allq,w=gram(h);q,t=frame(h);assert t==w*RS
        for _ in range(72):
            r=rng.integers(-120,120,4)
            r=tuple(int(v)for v in np.sort(r.reshape(2,2),axis=1).ravel())
            a,b=peak2(q,r);c,d=peak2(allq,r);assert b==d
            for x,y in vertices(r)+(((r[0]+r[1])//2,(r[2]+r[3])//2),):
                f=lambda g:max(p*x*x+v*x*y+z*y*y for p,v,z in g)
                assert f(allq)==f(q)
                assert a<=f(q)<=b
            count+=1
    print('Unpruned chart tests',count,flush=True)
def check_mechanics():
    C=Map()
    W=Deep(C.C)
    for i in [0,1,255,256,411,768]:
        value=C.nodes[i];other=W.fixed(5+Rat(i,256))
        assert all(max(q[0],v[0])<=min(q[1],v[1])and max(q[2],v[2])<=min(q[3],v[3])
                   for q,v in zip(value,other))
    print('Section check',6*131,flush=True)
def test():
    check_masks();check_time();check_mechanics()
def contains(tile,gm):
    return tile.actual[0]and tile.inner[2]<=gm.true[0] and tile.inner[3]>=gm.true[1]
def radius(g,t):
    lo=g.mul[0]*t[0];hi=g.mul[1]*t[1]
    return (hi-lo)/(hi+lo)
def trial(M,U,args,info,old,journey=False):
    key,r,x,t,pp=U
    mesh,event,b=key
    tag=dict(mesh_m=mesh,event=event,b_m=b,station=r.station.iat[0],group=r.group.iat[0])
    g,Q=unit(U,*args)

    def make(i,j,prior=None):
        raw=estimates(Q,M.region(i,j))
        if prior is not None:
            raw=tuple((min if k%2 else max)(r,prior.raw[k])for k,r in enumerate(raw))
            assert all(raw[k]<=raw[k+1]for k in (0,2,4))
        return g.tile(i,j,raw)
    z=[make(i,i+STEP0) for i in range(0,CAP,STEP0)]

    q6=t.d6.to_numpy()/x.signal.iat[1];qt=t.target.to_numpy()/x.target.iat[0]
    a=x.signal_margin.iat[1];d=x.target_margin.iat[0]
    merit=np.minimum.reduce([1-(1-a)*q6,(1+a)*q6-1,1-(1-d)*qt,(1+d)*qt-1])
    candidate=None
    j=int(merit.argmax())*FINE
    if merit.max()>=-1.e-7:
        w=make(j,j)
        if contains(w,g):candidate=w
    results={};traces=[]
    for iteration in range(19):
        refine=set()
        ck,cut=(1,None)if candidate else cover(g,z)
        if ck==0:

            for w in z:
                if w.actual[1] and w.outer[2]<=cut<=w.outer[3]:refine.add(w.l)
        for pair in (True,False):
            if pair in results:continue
            loose,upper,best=scan(g,z,pair)
            tight,lower,which=scan(g,z,pair,True)
            assert not tight-loose
            traces.append(dict(**tag,layout=names[int(pair)],step=iteration,leaves=len(z),
                uncertain=len(loose),robust_fail=len(tight),radius_lo_pct=float(radius(g,lower)*100),
                radius_hi_pct=float(radius(g,upper)*100),coverage6=ck))
            if not loose or tight:
                results[pair]=(int(not loose),upper,best,lower,which,iteration)
            else:refine.update(loose)
        if journey:print('trace',event,b,iteration,len(z),len(refine),ck,len(M.places),len(results),stamp(),flush=True)
        if ck and len(results)==2:break
        if not refine:raise ArithmeticError('No eligible refinement '+str(key))
        if iteration>=18 or len(z)>16000:raise ArithmeticError('Unresolved interval '+str(key))
        nxt=[]
        for w in z:
            if w.l not in refine:nxt.append(w);continue
            m=(w.l+w.r)//2
            assert w.l<m<w.r
            nxt.extend((make(w.l,m,w),make(m,w.r,w)))
        z=nxt
    for j in range(2):

        passed,upper,best,lower,which,iteration=results[j]
        loose,upper,best=scan(g,z,j)
        tight,lower,which=scan(g,z,j,True)
        assert (not loose or bool(tight)) and passed==int(not loose)
        results[j]=(passed,upper,best,lower,which,iteration)
    assert z[0].l==0 and z[-1].r==CAP and all(a.r==b.l for a,b in zip(z,z[1:]))
    assert ck and results[0][0]<=results[1][0]and int(info.continuous_success)<=int(ck>0)
    rows=[]
    for pair in (False,True):
        passed,upper,best,lower,which,iteration=results[pair]
        layout=names[int(pair)]
        base=old.loc[layout]
        covered=int(info.continuous_success)if pair else int(ck>0)
        a,b0=which if which else (None,None)

        rec=dict(**tag,layout=layout,coverage=covered,precision=passed,joint=covered*passed,
            finite_coverage=int(base.fitted1_covers),finite_precision=int(base.fitted1_precise),
            finite_joint=int(base.fitted1_joint),leaves=len(z),last_step=iteration,
            min_width_m=min(v.r-v.l for v in z)/TICK,kept16=len(Q[0][0]),kept_target=len(Q[1][0]),
            radius_lower_pct=float(radius(g,lower)*100),radius_upper_pct=float(radius(g,upper)*100),
            low_from=5+a.l/TICK if a else None,low_to=5+a.r/TICK if a else None,
            high_from=5+b0.l/TICK if b0 else None,high_to=5+b0.r/TICK if b0 else None,
            whole_profile_m=5+candidate.l/TICK if not pair and candidate else None,
            missed_MNm=float(cut/MOM)if not pair and ck<0 else None)
        rows.append(rec)

    tiles=[(*key,w.l,w.r,*w.raw)for w in z+([candidate]if candidate else [])]
    return rows,traces,tiles
def dependencies(units):
    d=inputs_geometry()+[home/p for p in ['precision_cover.py','cohorts.py']]
    d+=[obs/k/n for k,col in [('all',['selection.csv','settings.csv','cases.csv']),
          ('spans',['operators.csv.gz','derivatives.csv.gz','active.csv']),
          ('target',['cases.csv']),('signs',['signs.csv'])] for n in col]
    d+=[out/k/'all'/n for k in ['joint','interior_test']for n in ('library.csv','decisions.csv')]
    d+=[u[-1]for u in units]
    return {p.relative_to(home).as_posix():filehash(p)for p in d}
def save_gz(file,data):
    with file.with_suffix('.part').open('wb')as stream:
        with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0,compresslevel=4)as gz:
            gz.write(b'mesh_m,event,b_m,start,end,s_lo,s_hi,d_lo,d_hi,t_lo,t_hi\n')
            for x in data:gz.write((','.join(map(str,x))+'\n').encode())
    file.with_suffix('.part').replace(file)
def run(pilot):
    cfg=configure();units=inputs();args=parameters()
    for u in ['spans','target','path','signs']:
        assert load_json(obs/u/'status.json')['complete']
    where=obs/('envelope_pilot'if pilot else 'envelope')
    setup=dict(core=cfg['key'],inputs=dependencies(units),tick=TICK,scale=MOM,maximum_depth=18,
               error=str(args[0]),reference=str(args[1]),threshold='1/100')
    key=pipeline.checksum(setup)
    if not pilot:
        prior=load_json(obs/'envelope_pilot/status.json')
        assert prior['complete']and prior['key']==key
    dump_json(where/'status.json',dict(complete=False,setup=setup))
    candidates=table(obs/'all/cases.csv')
    cols=['mesh_m','event','b_m']
    baseline=candidates[candidates.layout.isin(names)].groupby(cols)
    prev=table(obs/'target/cases.csv').set_index(cols)


    picks={('2020p092995',8),('2020p391429',6),('2026p866048',7),('1874833',7),('2020p198433',5)}
    priority={t.event for t in candidates.itertuples()if t.layout in names and
              t.group!='development'and t.upper_pct<.035 and t.fitted1_precise}
    units.sort(key=lambda u:((u[0][1],u[0][2])not in picks,u[0][1]not in priority,u[0]))
    if pilot:
        units=[u for u in units if (u[0][1],u[0][2])in picks]
        assert len(units)==10
    print('Precision and coverage',len(units),stamp(),flush=True)
    M=Map();detail=[];grid=[];traces=[]
    for i,U in enumerate(units):
        key0=U[0]
        a,b,c=trial(M,U,args,prev.loc[key0],baseline.get_group(key0).set_index('layout'),pilot)
        detail.extend(a);traces.extend(b);grid.extend(c)
        if i%10==0 or pilot or any(w['joint']!=w['finite_joint']for w in a):
            print(i+1,key0,[(v['layout'],v['leaves'],v['joint'],v['finite_joint'])for v in a],len(M.places),stamp(),flush=True)
    d=output(where/'cases.csv',detail)
    output(where/'progression.csv',traces)
    save_gz(where/'tiles.csv.gz',grid)
    if M.trials:output(where/'extra_nodes.csv',M.trials)
    else:output(where/'extra_nodes.csv',pd.DataFrame(columns=['tick','segment']))
    assert len(d)==2*len(units)
    metrics=['coverage','precision','joint','finite_coverage','finite_precision','finite_joint']
    strata=['mesh_m','group','station','event','layout']
    print(d.groupby(['mesh_m','layout'])[metrics].sum())
    if not pilot:
        assert len(d)==800 and d.groupby(strata).size().eq(4).all()
        ev=d.groupby(strata,as_index=False)[metrics].min()
        assert (ev.joint==ev.coverage*ev.precision).all()
        output(where/'events.csv',ev)
        print(ev.groupby(['mesh_m','layout'])[metrics].sum())
    dump_json(where/'status.json',dict(key=key,complete=True,setup=setup,n_profiles=len(M.trials),
              n_parts=len(grid),finished=stamp()))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    if '--test'in sys.argv:test()
    else:run('--pilot'in sys.argv)
