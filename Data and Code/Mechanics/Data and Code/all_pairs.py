from parametric_rows import *
DEPTHS=(2.5,6.,19.5,20.)
LABELS=('2.5','6','19.5','20')
INDEX=(5,12,39,40)
PAIRS=tuple(itertools.combinations(range(4),2))
SINGLES=tuple((j,)for j in range(4))
CHANNELS=SINGLES+PAIRS
def title(k):
    return '+'.join(LABELS[j]for j in k)
def project(pair,bits):
    return tuple(2*j+int(bits[j]=='H')for j in pair)
def direction(key):
    return ''.join('LH'[i%2]for i in key)
def keys(pair):
    return tuple(itertools.product(*[(2*j,2*j+1) for j in pair]))
DIRECTIONS=[key for pair in CHANNELS for key in keys(pair)]
CORNERS=tuple(map(''.join,itertools.product('LH',repeat=4)))
DEN=1<<56
LIMIT=18
def coef(slope,offset):
    d=math.lcm(slope.denominator,offset.denominator)
    return int(slope*d),int(offset*d),d
class Gaps:
    def __init__(self,truth,margin,e,h):
        assert 0<e<1 and h>=0
        self.co=[]
        for y,u in zip(truth,margin,strict=True):
            assert y>0 and 0<=u<1
            z=DEN/(e*(y+h))
            self.co.append(coef(z*(1-e)*(1-u)/MOM,-z*(1-e)*y))
            self.co.append(coef(-z*(1+e)*(1+u)/MOM,z*(1+e)*y))
        assert len(self.co)==8
    def values(self,moments,upper):

        if upper:
            return tuple(-((-a*moments[i^1]-b)//c)for i,(a,b,c)in enumerate(self.co))
        return tuple((a*moments[i]+b)//c for i,(a,b,c)in enumerate(self.co))
def trials(matrix,y,u):

    r=matrix/y
    score=np.stack((1-(1-u)*r,(1+u)*r-1),axis=-1).reshape(769,8)
    return {k:FINE*int(np.argmax(score[:,k].min(axis=1)))for k in DIRECTIONS}
def classify(tag,P,H,rows,guesses,known,tiles):
    core,scale=H
    points={};leaves=[]
    def enclose(l,r):
        pairs=rows.get(l,r)
        return tuple(w for x in pairs for w in roots(*peak2(core,x),scale))
    def sample(tick):
        if tick not in points:
            w=enclose(tick,tick)
            points[tick]=(w,P.values(w,True))
        return points[tick][1]
    hit={}
    for k,t in guesses.items():
        a=sample(t)
        if max(a[j]for j in k)<=0:hit[k]=t
    initial=set(DIRECTIONS)-hit.keys()
    def descend(l,r,test,depth):
        vals=enclose(l,r)
        gap=P.values(vals,False)
        active=[k for k in test if k not in hit and max(gap[j]for j in k)<=0]
        if active and depth<LIMIT:
            mid=(l+r)//2
            assert 2*mid==l+r
            vals0=sample(mid)
            for k in active:
                if max(vals0[j]for j in k)<=0:hit[k]=mid
            if any(k not in hit for k in active):
                descend(l,mid,active,depth+1)
                descend(mid,r,active,depth+1)
                return
        leaves.append((l,r,vals,gap))
    if initial:
        for tick in range(0,CAP,STEP0):descend(tick,tick+STEP0,initial,0)
        assert leaves[0][0]==0 and leaves[-1][1]==CAP
        assert all(l[1]==r[0] for l,r in zip(leaves,leaves[1:]))
    key=tag['mesh_m'],tag['event'],tag['b_m']
    if len(hit)<len(DIRECTIONS):
        for l,r,v,_ in leaves:tiles.append((*key,l,r,*v))
    for t in sorted(set(hit.values())):tiles.append((*key,t,t,*points[t][0]))
    detail=[];bound={}
    for k in DIRECTIONS:
        layout=title(tuple(x//2 for x in k))
        side=direction(k)
        cnt=known[layout,side]
        if k in hit:
            t=hit[k];margin=max(points[t][1][x]for x in k)
            assert margin<=0
            conclusion='witness'
        else:
            t=None
            margin=min(max(q[x]for x in k) for _,_,_,q in leaves)
            conclusion='excluded'if margin>0 else 'open'
        bound[k]=max(margin,0)
        detail.append(dict(**tag,layout=layout,side=side,finite_candidates=cnt,decision=conclusion,
                tick=t if t is not None else '',witness_m=5+t/TICK if t is not None else None,
                gap_units=margin,lower_or_witness=margin/DEN))
    return detail,bound
def summarise(tag,bound,chosen):
    result=dict(**tag)
    for i,k in enumerate(PAIRS):
        result['pair'+str(i+1)]=int(all(bound[u]==0 for u in keys(k)))
    result['by_case']=max(result['pair'+str(k)]for k in range(1,7))
    q=[]
    for side in CORNERS:
        gaps=[bound[project(k,side)]for k in PAIRS]
        singles=sum(bound[project(k,side)]>0 for k in SINGLES)
        zero=sum(x==0 for x in gaps)
        low=min(gaps)


        safe=min(1.,low/(2*DEN))
        assert singles<3 or zero==0
        q.append(dict(**tag,side=side,not_excluded=zero,single_losses=singles,
            excluded=int(not zero),gap_units=low,box_halfwidth_fraction=safe))
    result.update(by_corner=int(not any(x['excluded']for x in q)),lost_corners=sum(x['excluded']for x in q),
        single_joint=int(chosen['6']),pair_joint=int(chosen['2.5+6']))
    assert result['pair1']>=result['pair_joint']
    assert result['by_corner']>=result['by_case']
    return result,q
def levels(frame0):
    labels=['pair'+str(i+1)for i in range(6)]
    m=labels+['by_case','by_corner','single_joint','pair_joint']
    ev=frame0.groupby(['mesh_m','event','station','group'],as_index=False)[m].min()
    ev['by_event']=ev[labels].max(axis=1)
    assert (ev.by_event<=ev.by_case).all() and (ev.by_case<=ev.by_corner).all()
    totals=[]
    for a,t in ev.groupby('mesh_m'):
        r={label:int(t[label].sum())for label in m+['by_event']}
        best=max(r[x]for x in labels)
        assert best<=r['by_event']<=r['by_case']<=r['by_corner']
        totals.append(dict(mesh_m=a,events=len(t),**r,best_fixed=best,
                 single_success_impossible_pair=int(((t.single_joint==1)&(t.by_corner==0)).sum()),
                 common_eligible=int(((t.single_joint==1)&(t.by_corner==1)).sum())))
    return ev,totals
def check_logic():

    assert len(CORNERS)==16 and len(DIRECTIONS)==len(set(DIRECTIONS))==32
    assert title(PAIRS[0])=='2.5+6'and title(PAIRS[-1])=='19.5+20'
    rng=np.random.default_rng(20261223)
    n=0
    for j in range(120):
        e=Rat(j+1,126);h=Rat(j,120)
        y=[Rat(int(x),13)for x in rng.integers(1,50,4)]
        u=[Rat(int(x),60)for x in rng.integers(0,21,4)]
        p=Gaps(y,u,e,h)
        for i in range(4):
            low=[int(x)*MOM//31 for x in rng.integers(0,110,4)]
            high=[l+int(x)*MOM//17 for l,x in zip(low,rng.integers(0,8,4))]
            raw=[w for b in zip(low,high)for w in b]
            left=p.values(raw,False);right=p.values(raw,True)
            for r in (low,high):
                for k in range(4):
                    x=Rat(r[k],MOM)
                    for side in (0,1):
                        b=2*side-1
                        trial=(1+b*e)*(1+b*u[k])*x+b*e*h
                        actual=y[k]+b*e*(y[k]+h)
                        v=(actual-trial)*b*DEN/(e*(y[k]+h))
                        assert left[2*k+side]<=v<=right[2*k+side]
                        n+=1
    y=[Rat(2)]*4;p=Gaps(y,[Rat(0)]*4,Rat(3,100),Rat(1))
    assert not any(p.values([2*MOM]*8,False)) and not any(p.values([2*MOM]*8,True))
    z={k:0 for k in DIRECTIONS}
    for k in PAIRS:z[project(k,'LLHH')]=1
    a,b=summarise({},z,{'6':1,'2.5+6':0})
    assert a['lost_corners']==1 and not a['by_corner']
    assert [(x['side'],x['single_losses'])for x in b if x['excluded']]==[('LLHH',0)]
    z={k:0 for k in DIRECTIONS}

    for i,k in enumerate(PAIRS):z[keys(k)[i%4]]=1
    z[keys(PAIRS[0])[0]]=0;z[keys(PAIRS[0])[3]]=1
    a,_=summarise({},z,{'6':1,'2.5+6':0})
    assert not a['by_case'] and a['by_corner']
    print('Directed rational bounds',n,'synthetic projection tests passed')
def run_adaptive(pilot):
    cfg=configure();units=inputs();e,h=parameters()
    for u in ('envelope','spans','path','signs'):
        assert load_json(obs/u/'status.json')['complete']
    place=obs/('selection_bound_pilot'if pilot else 'selection_bound')
    place.mkdir(exist_ok=True)
    files=dependencies(units)
    for path in (home/'all_pairs.py',home/'parametric_rows.py',obs/'polynomial/coefficients.csv',obs/'envelope/cases.csv',obs/'path/signs.csv'):
        files[path.relative_to(home).as_posix()]=filehash(path)
    setup=dict(core=cfg['key'],inputs=files,depths=DEPTHS,halfwidth_units=DEN,
           tick=TICK,signal_units=MOM,max_depth=LIMIT,relative=str(e),scale=str(h))
    key=pipeline.checksum(setup)
    if not pilot:
        status=load_json(obs/'selection_bound_pilot/status.json')
        assert status['complete']and status['key']==key
    dump_json(place/'status.json',dict(complete=False,setup=setup,key=key))
    keys0=['mesh_m','event','b_m']
    dec=pd.concat([table(out/t/'all/decisions.csv')for t in ('joint','interior_test')]).groupby(keys0)
    known=table(obs/'signs/signs.csv').groupby(keys0)
    score=table(obs/'envelope/cases.csv').groupby(keys0)
    baseline=table(obs/'path/signs.csv').groupby(keys0)
    if pilot:
        eg={('1515717',5),('1612426',5),('2020p391429',6),('2020p092995',8),('2026p866048',7)}
        units=[u for u in units if u[0][1:]in eg]
        assert len(units)==10
    print('Common corner projections',len(units),stamp(),flush=True)
    C=PolynomialRows();signs0=[];corners=[];cases=[];tiles=[]
    for i,(unit,r,_,lib,trace)in enumerate(units):
        mesh,event,layer=unit
        src=dec.get_group(unit).sort_values('depth_m')
        assert tuple(src.depth_m)==DEPTHS
        y=src.signal.to_numpy();u=src.signal_margin.to_numpy()
        P=Gaps(list(map(fromfloat,y)),list(map(fromfloat,u)),e,h)
        with np.load(trace,allow_pickle=False)as raw:
            assert np.array_equal(y,raw['pile_depth_MNm'][0,[int(d/mesh)for d in DEPTHS]])
            H=frame(raw['head'][:4])
        x=lib[['d2p5','d6','d19p5','d20']].to_numpy()
        assert np.array_equal(lib.interface_m,5+np.arange(769)/256)
        prior={(z.layout,z.side):int(z.all_targets)for z in known.get_group(unit).itertuples()}
        assert len(prior)==32
        tag=dict(mesh_m=mesh,event=event,b_m=layer,station=r.station.iat[0],group=r.group.iat[0])
        records,bound=classify(tag,P,H,C,trials(x,y,u),prior,tiles)
        reference={z.side:z.conclusion for z in baseline.get_group(unit).itertuples()}
        assert len(reference)==4
        assert all(t['decision']==reference[t['side']]for t in records if t['layout']=='2.5+6')
        item,more=summarise(tag,bound,{z.layout:z.joint for z in score.get_group(unit).itertuples()})
        signs0.extend(records);corners.extend(more);cases.append(item)
        if i%16==0 or pilot:print(i+1,unit,C.get.cache_info().currsize,len(tiles),stamp(),flush=True)
    assert len(corners)==len(units)*16 and len(signs0)==len(units)*32
    a=output(place/'directions.csv',signs0)
    b=output(place/'corners.csv',corners)
    c=output(place/'cases.csv',cases)
    raw=place/'signals.csv.gz'
    with raw.with_suffix('.part').open('wb')as stream:
        with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0,compresslevel=5)as gz:
            gz.write(b'mesh_m,event,b_m,start,end,a_lo,a_hi,b_lo,b_hi,c_lo,c_hi,d_lo,d_hi\n')
            for row in tiles:gz.write((','.join(map(str,row))+'\n').encode())
    raw.with_suffix('.part').replace(raw)
    if not pilot:
        assert len(c)==400 and c.groupby(['mesh_m','event']).size().eq(4).all()
        d,totals=levels(c)
        output(place/'events.csv',d);output(place/'summary.csv',totals)
        print(totals)
    print('Directions',a.decision.value_counts().to_dict())
    print('Corners excluded',b[b.excluded==1].groupby(['mesh_m','b_m','side']).size())
    print('Signal enclosures',len(tiles),stamp())
    dump_json(place/'status.json',dict(complete=True,setup=setup,key=key,n_cases=len(cases),
                       n_tiles=len(tiles),finished=stamp()))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    if '--test'in sys.argv:check_logic()
    else:run_adaptive('--pilot'in sys.argv)

