from all_pairs import *
from collections import defaultdict,Counter
where=obs/'selection_bound'
names4=['d2p5','d6','d19p5','d20']
def casekey(x):return float(x['mesh_m']),x['event'],int(x['b_m'])
def stored():
    rows=defaultdict(dict)
    with gzip.open(where/'signals.csv.gz','rt')as f:
        for r in csv.DictReader(f):
            if r['start']==r['end']:
                rows[casekey(r)][int(r['start'])]=tuple(int(r[k+'_'+side])for k in 'abcd' for side in ('lo','hi'))
    return rows
def inner(sig,m):
    return [((1-w)*Rat(hi,MOM),(1+w)*Rat(lo,MOM))for w,lo,hi in zip(m,sig[::2],sig[1::2],strict=True)]
def axis(y,u,t,h):
    a,b=u
    if (t=='L' and a>y)or(t=='H'and b<y):return None
    if t=='C':return 0 if a<=y<=b else None
    assert t in ('L','H')
    return max(0,(y-b)/(b+h)if t=='L'else (a-y)/(a+h))
def cut(y,u,v,h):
    assert u[0]<=y and v[1]>=y
    return max(0,(v[0]-u[1])/(v[0]+u[1]+2*h))
def intersect(a,y,e,h):
    l,r=a
    return max(-1,((1-e)*l-e*h-y)/(e*(y+h))),min(1,((1+e)*r+e*h-y)/(e*(y+h)))
def above(x):
    return math.ceil(x*10**12)/10**6
def below(x):return -above(-x)
def test():
    h=Rat(3,2);y=Rat(4)
    assert axis(y,(3,4),'C',h)==0
    assert axis(y,(3,Rat(39,10)),'H',h)is None
    assert cut(y,(3,4),(4,5),h)==0
    rng=np.random.default_rng(20261223);count=0
    for _ in range(300):
        b=Rat(int(rng.integers(10,201)),50);a=Rat(int(rng.integers(200,431)),50)
        h=Rat(int(rng.integers(51)),10)
        u=(b/2,b);v=(a,a+1)
        l,r=axis(y,u,'L',h),axis(y,v,'H',h)
        e=cut(y,u,v,h)
        assert 0<=e<=max(l,r)
        assert (1+e)*b+e*h==(1-e)*a-e*h
        if e>0:
            assert intersect(u,y,e,h)[1]==intersect(v,y,e,h)[0]
            assert intersect(u,y,e/2,h)[1]<intersect(v,y,e/2,h)[0]
            assert intersect(u,y,max(l,r),h)[1]>=0>=intersect(v,y,max(l,r),h)[0]
            count+=1
    print('Switching interval checks',count,flush=True)
def floor_bound(rows,context,y,m,e,tag,log):
    import heapq
    core,scale=context
    def value(l,r,upper):
        vals=tuple(x for v in rows.get(l,r) for x in roots(*peak2(core,v),scale))
        d=[]
        for j,t in enumerate(y):
            lo,hi=map(lambda z:Rat(z,MOM),vals[2*j:2*j+2])
            if upper:lo,hi=hi,lo
            d.append(max(0,(1-e)*(1-m[j])*lo-t,t-(1+e)*(1+m[j])*hi))
        return sorted(d)[1],vals
    heap=[]
    def push(l,r):
        val,p=value(l,r,False)
        heapq.heappush(heap,(val,l,r,p))
    for start in range(0,CAP,STEP0):push(start,start+STEP0)
    best=None
    def trial(t):
        nonlocal best
        val,p=value(t,t,True)
        if best is None or val<best[0]:best=(val,t,t,p)
    trial(0);trial(CAP)
    tol=Rat(1,250000000)
    for _ in range(10000):
        if best[0]-heap[0][0]<=tol:break
        v,l,r,p=heapq.heappop(heap)
        mid=(l+r)//2
        if mid==l:
            heapq.heappush(heap,(v,l,r,p))
            break
        trial(mid)
        push(l,mid);push(mid,r)
    assert 0<=heap[0][0]<=best[0]
    for val,l,r,p in sorted(heap+[best],key=lambda t:(t[1],t[2])):
        log.append(dict(**tag,start=l,end=r,side='lower'if l<r else'upper',
            floor_Nm=float(val*10**6),**{c+'_'+k:n for c,g,h in zip('abcd',p[::2],p[1::2])for k,n in [('lo',g),('hi',h)]}))
    return heap[0][0],best[0],best[1],len(heap)
def analyze(pilot):
    cfg=configure();units=inputs();e,h=parameters()
    status=load_json(where/'status.json')
    assert status['complete'] and status['n_cases']==400
    path=obs/('attainment_pilot'if pilot else 'attainment')
    path.mkdir(exist_ok=True)
    files=dependencies(units)
    for p in [home/'all_pairs.py',home/'attainment.py',home/'parametric_rows.py',obs/'polynomial/coefficients.csv',
              *(where/n for n in ['directions.csv','cases.csv','signals.csv.gz','events.csv','summary.csv'])]:
        files[p.relative_to(home).as_posix()]=filehash(p)
    setup=dict(core=cfg['key'],inputs=files,source=status['key'],relative=str(e),scale=str(h),tick=TICK,signal_units=MOM)
    key=pipeline.checksum(setup)
    if not pilot:
        old=load_json(obs/'attainment_pilot/status.json')
        assert old['complete']and old['key']==key
    dump_json(path/'status.json',dict(complete=False,setup=setup,key=key))
    data=stored()
    dec=pd.concat([table(out/t/'all/decisions.csv')for t in ('joint','interior_test')]).groupby(['mesh_m','event','b_m'])
    cat={casekey(r):r for r in read(where/'cases.csv')}
    assert len(cat)==len(units)==len(data)==400
    if pilot:
        sel={('1612426',5),('1612426',8),('2022p030948',8),('2020p092995',6),('2020p391429',6),('1635267',8)}
        units=[x for x in units if x[0][1:]in sel];assert len(units)==12
    rows=PolynomialRows();anchors=[];switches=[];cases=[];sources=[];log=[]
    def add(tag,mask,num,raw,place):
        sources.append(dict(**tag,role=mask,tick=num,source=place,
            **{k+'_'+tail:val for k,l,r in zip('abcd',raw[::2],raw[1::2],strict=True)for tail,val in [('lo',l),('hi',r)]}))
    for z,(unit,r,_,lib,trace)in enumerate(units):
        mesh,ev,b=unit
        tag=dict(mesh_m=mesh,event=ev,b_m=b,station=r.station.iat[0],group=r.group.iat[0])
        s=dec.get_group(unit).sort_values('depth_m')
        Y,M=s.signal.to_numpy(),s.signal_margin.to_numpy()
        y,m=list(map(fromfloat,Y)),list(map(fromfloat,M))
        raw=data[unit]
        source={t:'enclosed' for t in raw}
        saved={t:inner(sig,m)for t,sig in raw.items()}
        old=cat[unit];context=[]
        X=lib[names4].to_numpy()
        a,c=(1-M)*X,(1+M)*X
        risk=np.maximum(a-Y,Y-c)/(Y+float(h))
        def realize(t):
            if t not in saved:
                assert t%FINE==0 and 0<=t<=CAP
                if not context:
                    assert filehash(trace)==files[trace.relative_to(home).as_posix()]
                    with np.load(trace,allow_pickle=False)as src:context.append(frame(src['head'][:4]))
                core,scale=context[0]
                sig=tuple(z for col in rows.get(t,t)for z in roots(*peak2(core,col),scale))
                raw[t]=sig;source[t]='additional';saved[t]=inner(sig,m)
            return saved[t]
        count=0;result={}
        for i,pair in enumerate(PAIRS,1):
            label='pair'+str(i);keep=int(old[label])
            result[label]=keep
            if not keep:continue
            q=[t for t,v in saved.items()if all(axis(y[j],v[j],'C',h)==0 for j in pair)]
            if not q:
                for n in np.argsort(risk[:,pair].max(axis=1),kind='stable')[:12]:
                    t=int(n)*FINE;v=realize(t)
                    if all(axis(y[j],v[j],'C',h)==0 for j in pair):
                        q=[t];break
            assert q,(unit,pair,'No certified central profile')
            def spare(t):
                return min(g for j in pair for g in ((y[j]-saved[t][j][0])/(y[j]+h),(saved[t][j][1]-y[j])/(y[j]+h)))
            t=max(q,key=lambda t:(spare(t),-t))
            assert spare(t)>=0
            anchors.append(dict(**tag,layout=title(pair),tick=t,interface_m=5+t/TICK,source=source[t],
                           margin_ppm_lower=below(spare(t))))
            add(tag,title(pair),t,raw[t],source[t]);count+=1
        assert int(old['by_case'])==int(count>0)
        adaptive=int(old['by_corner'])
        if not count and adaptive:
            def side(j,k,t):
                mask=(risk[:,k]<=0)&((a[:,j]<=Y[j])if t=='L'else (c[:,j]>=Y[j]))
                order=np.flatnonzero(mask)
                delta=(Y[j]-c[:,j])/(c[:,j]+float(h))if t=='L'else(a[:,j]-Y[j])/(a[:,j]+float(h))
                choices=[]
                for pos in order[np.argsort(delta[order],kind='stable')[:3]]:
                    node=int(pos)*FINE;v=realize(node)
                    cost=axis(y[j],v[j],t,h)
                    if axis(y[k],v[k],'C',h)==0 and cost is not None and cost<=e:
                        choices.append((cost,node,k))
                return min(choices)if choices else None
            pick=[]
            for j in range(4):
                w=[[item for k in range(4)if j!=k and (item:=side(j,k,cue))is not None]for cue in 'LH']
                for L0,H0 in itertools.product(*w):
                    assert L0[2]!=H0[2]
                    pick.append((max(L0[0],H0[0]),j,L0,H0))
            assert pick,(unit,'No constructive split')
            cost,j,L0,H0=min(pick)
            vl,vh=saved[L0[1]][j],saved[H0[1]][j]
            q=cut(y[j],vl,vh,h)
            assert 0<q<=cost<=e
            rec=dict(**tag,split_m=DEPTHS[j],truth_MNm=float(y[j]),split_count=len(pick),
                     meeting_ppm_upper=above(q),centre_ppm_upper=above(cost),setting_ppm=float(e*10**6))
            for (c0,t,k),suffix in zip((L0,H0),['low','high']):
                l0,r0=intersect(saved[t][j],y[j],e,h)
                assert l0<=0<=r0 and (l0==-1 if suffix=='low'else r0==1)
                rec.update({suffix+'_partner_m':DEPTHS[k],suffix+'_tick':t,suffix+'_interface_m':5+t/TICK,
                            suffix+'_ppm_upper':above(c0),suffix+'_left':float(l0),suffix+'_right':float(r0)})
                add(tag,suffix,t,raw[t],source[t])
            sufficient=max(0,((1-e)*vh[0]-(1+e)*vl[1])/2)
            assert 0<=sufficient<=e*h
            assert context
            lb,ub,trial,number=floor_bound(rows,context[0],y,m,e,tag,log)
            assert lb<=sufficient
            rec.update(centre_floor_lo_Nm=below(lb),centre_floor_hi_Nm=above(ub),centre_tick=trial,
                       intervals=number,sufficient_floor_Nm=above(sufficient),actual_floor_Nm=float(e*h*10**6))
            print('Floor',unit,below(lb),above(ub),above(sufficient),number,flush=True)
            switches.append(rec)
        cases.append(dict(**tag,**result,fixed_choices=count,central=int(count>0),
                          switch_only=int(not count and adaptive),signal_covered=adaptive,
                          missed_at_5m=1-int(cat[mesh,ev,5]['by_corner'])))
        if z%60==0:print(z+1,unit,len(anchors),len(switches),stamp(),flush=True)
    for name,d in [('profiles',anchors),('switches',switches),('cases',cases),('points',sources),('floor_cells',log)]:
        output(path/(name+'.csv'),d)
    if not pilot:
        cc=table(path/'cases.csv')
        target=table(where/'events.csv')
        seq=['mesh_m','event']
        cols=['pair'+str(i)for i in range(1,7)]
        ev=cc.groupby(seq,as_index=False)[[*cols,'central','signal_covered']].min()
        ev['by_event']=ev[cols].max(axis=1)
        assert len(ev)==100
        for c in cols+['central','signal_covered','by_event']:
            ref={'central':'by_case','signal_covered':'by_corner'}.get(c,c)
            assert ev.set_index(seq)[c].equals(target.set_index(seq)[ref].sort_index())
        output(path/'events.csv',ev)
    print('Central',len(anchors),'two-piece',len(switches),'extra',sum(x['source']=='additional'for x in sources))
    dump_json(path/'status.json',dict(complete=True,setup=setup,key=key,profiles=len(anchors),switches=len(switches),
                                    cases=len(cases),finished=stamp()))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    if '--test'in sys.argv:test()
    else:analyze('--pilot'in sys.argv)

