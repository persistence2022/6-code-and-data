from pathlib import Path
import collections,csv,gzip,itertools,math,sys
from fractions import Fraction as Q
import numpy as np
import parametric_rows as pr

DEPTHS=('2.5','6','19.5','20')
PAIRS=tuple(itertools.combinations(range(4),2))
NAMES=tuple('+'.join(DEPTHS[j] for j in pair) for pair in PAIRS)
CORNERS=tuple(map(''.join,itertools.product('LH',repeat=4)))
POSSIBLE=range(1,64)
def bits(mask):
    return tuple(i for i in range(6) if (1<<i)&mask)
def hardware(mask):
    return sorted({j for i in bits(mask) for j in PAIRS[i]})
def allpairs(h):
    return sum(1<<i for i,c in enumerate(PAIRS) if set(c)<=set(h))
def words(mask):
    return ' '.join(NAMES[i] for i in bits(mask))
def key(x):
    return float(x['mesh_m']),x['event'],int(x['b_m'])
def rows(p):
    opener=gzip.open if p.suffix=='.gz' else open
    with opener(p,'rt',encoding='utf-8-sig',newline='') as fp:
        yield from csv.DictReader(fp)
def readpoint(r):
    return tuple(int(r[j+'_'+s]) for j in 'abcd' for s in ['lo','hi'])
def pack(signal):
    return {j+'_'+s:v for j,a,b in zip('abcd',signal[::2],signal[1::2],strict=True)
                 for s,v in [('lo',a),('hi',b)]}
def bands(z,m,inner):
    k=int(inner)
    return tuple(((1-u)*Q(z[2*j+k],pr.MOM),(1+u)*Q(z[2*j+1-k],pr.MOM)) for j,u in enumerate(m))
def required(y,interval,side,h):

    a,b=interval
    assert 0<a<=b and y>0 and h>0
    if side=='L':
        assert a<=y
        return max(Q(0),((y+h)**2-(b+h)**2)/((y+h)**2+(b+h)**2))
    assert side=='H' and b>=y
    return max(Q(0),((a+h)**2-(y+h)**2)/((a+h)**2+(y+h)**2))
def normalized(z,m,y,e,h,inner):

    return tuple((((1-e)*a-e*h-v)/(e*(v+h)),((1+e)*b+e*h-v)/(e*(v+h)))
                 for (a,b),v in zip(bands(z,m,inner),y,strict=True))
def gap(v,side):
    s=-1 if side=='L' else 1
    return max(v[0]-s,s-v[1])
def floor_fraction(q):
    return math.floor(q*10**12)/10**12
def sufficient_ppm(q):
    assert 0<=q<1
    return math.ceil(q*10**12)/10**6
def split_proof(inside,mask):
    trial=[]
    for j in range(4):
        lo=[];hi=[]
        for i in bits(mask):
            if j not in PAIRS[i]:continue
            k=sum(PAIRS[i])-j
            for tick,Z in inside.items():
                if Z[k][0]>-1 or Z[k][1]<1:continue
                a,b=Z[j]
                if a<=-1 and b>=-1:lo.append((min(b,1),tick,k))
                if b>=1 and a<=1:hi.append((max(a,-1),tick,k))
        if lo and hi:
            u=max(lo);v=min(hi)
            if u[0]>=v[0]:trial.append((u[0]-v[0],j,u,v))
    return max(trial) if trial else None

def central_and_signs(k,y,m,h,signed,anchored,pts):

    pos=0;possible=0
    for j,(name,pair) in enumerate(zip(NAMES,PAIRS)):
        feasible=all((name,side) in signed for side in ('LL','LH','HL','HH'))
        possible|=int(feasible)<<j
        if name in anchored:
            Z=bands(anchored[name],m,True)
            assert all(Z[a][0]<=y[a]<=Z[a][1] for a in pair), (k,name)
            pos|=1<<j
    assert pos==possible,(k,pos,possible)

    cert={}
    for (name,side),tick in signed.items():
        if name not in NAMES:continue
        i=NAMES.index(name)
        point=bands(pts[tick],m,True)
        cert[i,side]=max(required(y[j],point[j],sign,h) for j,sign in zip(PAIRS[i],side))
    req=[]
    for side in CORNERS:
        req.append(tuple(cert.get((i,''.join(side[j]for j in pair)),None) for i,pair in enumerate(PAIRS)))
    return pos,req

def test():
    assert allpairs(range(4))==63 and sum(1 for k in POSSIBLE if allpairs(hardware(k))==k)==11
    assert len({words(i) for i in POSSIBLE})==63

    full=(-1,1);miss=(2,3);weak=(-1,0)
    assert all(gap(full,s)==0 for s in 'LH') and gap(weak,'H')==1
    a={0:[weak,full,miss,miss],1:[(0,1),miss,full,miss]}
    assert split_proof(a,3)[0]==0 and split_proof(a,1) is None
    a[1][0]=(Q(1,10000),1);assert split_proof(a,3) is None
    h=Q(3,10);y=Q(1)
    for i in range(1,31):
        v=Q(i,100)
        q=required(y,(y-v,y-v),'L',h)
        assert (1+q)*(y-v+h)**2==(1-q)*(y+h)**2
        q=required(y,(y+v,y+v),'H',h)
        assert (1-q)*(y+v+h)**2==(1+q)*(y+h)**2
    print('Pair sets, shared corner, meeting and floor identities passed')

def resolve(k,tag,masks,y,m,e,h,prj,trace,outrows):
    union=0;common=63
    for M in masks:union|=M;common&=M
    bypair=bits(union)
    with np.load(trace,allow_pickle=False) as src:
        Y=src['pile_depth_MNm'][0,[round(float(d)/k[0])for d in DEPTHS]]
        assert tuple(map(Q,map(float,Y)))==y
        core,scale=pr.frame(src['head'][:4])
    leaves={};points={};outer={};inner={}
    def interval(l,r):
        z=tuple(a for row in prj.get(l,r)for a in pr.roots(*pr.peak2(core,row),scale))
        if l==r:
            points[l]=z;inner[l]=normalized(z,m,y,e,h,True)
        else:
            leaves[l,r]=z;outer[l,r]=normalized(z,m,y,e,h,False)
    def finish(rec,which):
        assert min(leaves)[0]==0 and max(leaves)[1]==pr.CAP
        V=sorted(leaves)
        assert all(l<r for l,r in V) and all(a[1]==b[0]for a,b in zip(V,V[1:]))
        for (l,r),z in sorted(leaves.items()):
            outrows.append(dict(**tag,start=l,end=r,**pack(z)))
        for tick in which:
            outrows.append(dict(**tag,start=tick,end=tick,**pack(points[tick])))
        return dict(**tag,admissible_sets=len(masks),union=union,intersection=common,leaves=len(leaves),**rec)
    for t in range(0,pr.CAP,pr.STEP0):interval(t,t+pr.STEP0)
    for depth in range(13):

        minimum={side:Q(10**30)for side in CORNERS}
        active=[]
        for lr,v in outer.items():
            if any(all(v[j][0]<=1 and v[j][1]>=-1 for j in PAIRS[i])for i in bits(common)):active.append(lr)
            g=[[gap(ax,s)for s in 'LH']for ax in v]
            for side in CORNERS:
                f=[a[int(b=='H')] for a,b in zip(g,side)]
                value=min(max(f[PAIRS[i][0]],f[PAIRS[i][1]])for i in bypair)
                if value<minimum[side]:minimum[side]=value
        delta,corner=max((v,s)for s,v in minimum.items())
        if delta>0:
            assert floor_fraction(delta)>0
            return finish(dict(accepted=0,side=corner,gap_halfwidth_lower=floor_fraction(delta)),[])
        if depth==12:break
        for l,r in active:interval((l+r)//2,(l+r)//2)
        choice=split_proof(inner,common)
        if choice:
            length,j,u,v=choice
            assert u[2]!=v[2]
            return finish(dict(accepted=1,shared_m=DEPTHS[j],low_partner_m=DEPTHS[u[2]],high_partner_m=DEPTHS[v[2]],
                low_tick=str(u[1]),high_tick=str(v[1]),low_end=floor_fraction(u[0]),high_start=-floor_fraction(-v[0]),
                overlap_lower=floor_fraction(length)),[u[1],v[1]])

        for (l,r),v in list(outer.items()):
            if not any(all(v[j][0]<=1 and v[j][1]>=-1 for j in PAIRS[i]) for i in bypair):continue
            del outer[l,r],leaves[l,r]
            t=(l+r)//2;assert 2*t==l+r
            interval(l,t);interval(t,r)
    raise ArithmeticError((k, 'Unresolved at the fixed tolerance'))

def analyze(pilot):
    cfg=pr.configure();e,h=pr.parameters()
    root=pr.obs;src=root/'selection_bound';att=root/'attainment'
    dest=root/('subsets_pilot' if pilot else 'subsets')
    dest.mkdir(exist_ok=True)
    known=pr.load_json(src/'status.json');witness=pr.load_json(att/'status.json')
    assert known['complete'] and witness['complete'] and known['key']==witness['setup']['source']
    assert Q(known['setup']['relative'])==e and Q(known['setup']['scale'])==h
    assert pr.MOM==known['setup']['signal_units']==witness['setup']['signal_units']
    files=dict(witness['setup']['inputs'])
    for p in [Path(__file__).resolve(),pr.home/'attainment.py',src/'directions.csv',src/'signals.csv.gz',src/'summary.csv',
              att/'cases.csv',att/'profiles.csv',att/'points.csv',att/'events.csv',
              root/'all/selection.csv',root/'polynomial/coefficients.csv',
              *(pr.out/group/'all/decisions.csv' for group in ('joint','interior_test'))]:
        assert p.is_file()
        n=p.relative_to(pr.home).as_posix();hc=pr.filehash(p)
        if n in files:assert files[n]==hc
        files[n]=hc
    setup=dict(core=cfg['key'],inputs=files,attainment=witness['key'],relative=str(e),scale=str(h),
               tick=pr.TICK,signal_units=pr.MOM,depths=DEPTHS)
    code=pr.pipeline.checksum(setup)
    if not pilot:
        old=pr.load_json(root/'subsets_pilot/status.json')
        assert old['complete']and old['key']==code
    pr.dump_json(dest/'status.json',dict(complete=False,setup=setup,key=code))
    cases={key(z):z for z in rows(att/'cases.csv') if not pilot or z['station']in
            ('WBFS','KFHS','NCHS','WCDS','TUWZ','EKTS','FXBS')}
    group=collections.defaultdict(list)
    signed=collections.defaultdict(dict);central=collections.defaultdict(dict)
    points=collections.defaultdict(dict)
    for d in ['joint','interior_test']:
        for r in rows(pr.out/d/'all/decisions.csv'):
            if key(r) in cases:group[key(r)].append((float(r['depth_m']),Q(float(r['signal'])),Q(float(r['signal_margin']))))
    for r in rows(src/'directions.csv'):
        if key(r) not in cases:continue
        if r['decision']=='witness':
            assert int(r['gap_units'])<=0
            signed[key(r)][r['layout'],r['side']]=int(r['tick'])
        else:assert r['decision']=='excluded' and int(r['gap_units'])>0
    for r in rows(src/'signals.csv.gz'):
        if key(r)in cases and r['start']==r['end']:points[key(r)][int(r['start'])]=readpoint(r)
    for r in rows(att/'points.csv'):
        if key(r)in cases and r['role']in NAMES:central[key(r)][r['role']]=readpoint(r)
    details={};traces={}
    for k,r in cases.items():
        z=sorted(group[k]);assert tuple(x[0]for x in z)==tuple(map(float,DEPTHS))
        y=tuple(x[1]for x in z);m=tuple(x[2]for x in z)
        pos,req=central_and_signs(k,y,m,h,signed[k],central[k],points[k])
        assert pos==sum(int(r['pair'+str(i+1)])<<i for i in range(6))
        details[k]=(pos,req)
        traces[k]=(m,y)
    evs=sorted(set((k[0],k[1]) for k in cases))
    assert len(cases)==len(evs)*4
    if not pilot:assert len(evs)==100
    accepted={};unresolved=collections.defaultdict(set);pre={}
    for mesh,event in evs:
        units=[(mesh,event,b)for b in range(5,9)]
        for mask in POSSIBLE:
            invariant=mask
            pending=[];q=Q(0);negative=None
            for k in units:
                pos,req=details[k]
                invariant&=pos
                if mask&pos:continue
                pending.append(k)
                for i,point in enumerate(req):
                    best=min((point[j]for j in bits(mask) if point[j] is not None),default=None)
                    if best is None:
                        negative=(k[2],CORNERS[i]);break
                    q=max(q,best)
                if negative:break
            if negative is None:
                for k in pending:unresolved[k].add(mask)
            pre[mesh,event,mask]=(invariant,pending,negative,q)
    print(len(cases),'generating cases and',len(unresolved),'requiring a calibrated test',flush=True)
    extra=[];tiles=[];operator=pr.PolynomialRows()
    for k in sorted(unresolved):
        mesh,event,b=k;r=cases[k]
        m,y=traces[k];tag=dict(mesh_m=mesh,event=event,b_m=b,station=r['station'],group=r['group'])
        place=(pr.out/'interior'/('all'if mesh==.5 else 'fine')if b in (6,7)
            else pr.out/'fine'if mesh==.25 else pr.home/'production/results/main'if r['group']=='evaluation'else pr.out/r['group'])
        trace=place/'histories'/f'P80d{b}_Y_{event}.npz'
        assert pr.filehash(trace)==files[trace.relative_to(pr.home).as_posix()]
        item=resolve(k,tag,unresolved[k],y,m,e,h,operator,trace,tiles)
        extra.append(item);accepted[k]=item['accepted']
        print(item,flush=True)
    reported=[]
    evref={(float(r['mesh_m']),r['event']):r for r in rows(att/'events.csv')}
    for (mesh,event,mask),(invariant,pending,negative,q) in pre.items():
        upper=negative is None
        setting=int(upper and all(accepted[k] for k in pending))
        assert int(bool(invariant))<=int(not pending)<=setting<=int(upper)
        t=cases[mesh,event,5]
        if mask==63:
            c=evref[mesh,event]
            assert int(c['by_event'])==int(bool(invariant))
            assert int(c['central'])==int(not pending)==setting==int(c['signal_covered'])==int(upper)
        reported.append(dict(mesh_m=mesh,event=event,station=t['station'],group=t['group'],mask=mask,
                common_pair=int(bool(invariant)),zero=int(not pending),setting=setting,supremum=int(upper),
                sufficient_ppm=sufficient_ppm(q) if upper else None,
                blocked_interface=str(negative[0])if negative else '',blocked_corner=negative[1]if negative else '',
                needs_test_m=' '.join(str(k[2])for k in pending) if upper else ''))
    summaries=[];best=[]
    for mesh in [.5,.25]:
        for mask in POSSIBLE:
            v=[x for x in reported if x['mesh_m']==mesh and x['mask']==mask]
            install=hardware(mask)
            summaries.append(dict(mesh_m=mesh,mask=mask,depths_m=' '.join(DEPTHS[j]for j in install),depth_count=len(install),
                complete=int(mask==allpairs(install)),allowed=words(mask),pair_count=len(bits(mask)),events=len(v),
                **{c:sum(x[c]for x in v)for c in ['common_pair','zero','setting','supremum']},
                sufficient_ppm=max([x['sufficient_ppm']for x in v if x['supremum']]+[0.])))
        for kind,counts in [('depths',range(2,5)),('pairs',range(1,7))]:
            for n in counts:
                v=[r for r in summaries if r['mesh_m']==mesh and
                   (r['complete'] and r['depth_count']==n if kind=='depths' else r['pair_count']==n)]
                entry=dict(mesh_m=mesh,resource=kind,count=n,compared=len(v))
                for c in ['common_pair','zero','setting','supremum']:
                    entry[c]=max(x[c]for x in v)
                    entry[c+'_masks']=' '.join(str(x['mask'])for x in v if x[c]==entry[c])
                best.append(entry)
    for a,records in [('cases',extra),('bounds',tiles),('events',reported),('allowed',summaries),('best',best)]:
        assert records
        pr.output(dest/(a+'.csv'),records)
    assert len(summaries)==126 and len(reported)==63*len(evs)
    assert all(r['sufficient_ppm']<1e6 for r in summaries)
    print('Event decisions',len(reported),'lower to upper',collections.Counter((r['zero'],r['setting'],r['supremum']) for r in reported))
    for v in best:print(*[v[c]for c in ['mesh_m','resource','count','zero','setting','supremum','setting_masks']])
    pr.dump_json(dest/'status.json',dict(complete=True,setup=setup,key=code,events=len(evs),combinations=len(reported),
                      additional=len(extra),bounds=len(tiles),finished=pr.stamp()))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    if '--test' in sys.argv:test()
    else:analyze('--pilot'in sys.argv)

