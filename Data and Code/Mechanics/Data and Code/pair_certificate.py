import csv,io,sys,hashlib,gzip,itertools,json
from collections import defaultdict,Counter
from fractions import Fraction
from pathlib import Path
S=Path(__file__).resolve().parents[1]
U=S/'Data and Code';O=U/'results';src=O/'paired_sensors'
out=src/'necessity'
D=['2.5','6','19.5','20']
edges=list(itertools.combinations(range(4),2))
names=['+'.join(D[i]for i in edge)for edge in edges]
sides=[''.join(z)for z in itertools.product('LH',repeat=4)]
masks=list(range(1,64))
meshes=['0.5','0.25']
levels=('5','6','7','8')
sources={}
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):
    sources[p.relative_to(S).as_posix()]=sha(p)
    with (gzip.open if p.suffix=='.gz'else open)(p,'rt',encoding='utf-8-sig',newline='')as f:yield from csv.DictReader(f)
def save(name,rows,checking):
    destination=out/(name+'.csv') if name!='Table6' else U/'table_data/Table6.csv'
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    payload=buf.getvalue().encode('utf-8-sig')
    if checking:
        assert destination.read_bytes()==payload, destination
    else:
        destination.parent.mkdir(exist_ok=True,parents=True)
        part=destination.with_suffix('.part')
        part.write_bytes(payload)
        part.replace(destination)
def key(r):return r['mesh_m'],r['event'],r['b_m']
def interval(r):
    left=[int(r[x+'_lo']) for x in 'abcd'];right=[int(r[x+'_hi'])for x in 'abcd']
    assert all(0<a<=b for a,b in zip(left,right))
    return left,right
def select(mask):return ' '.join(name for i,name in enumerate(names)if (mask>>i)&1)
def selftest():


    for e in (Fraction(0),Fraction(1,200),Fraction(999,1000)):
        for y,l,h in [(9,9,10),(9,10,11),(9,4,8)]:
            for f in (0,2,1111):
                assert (((1-e)*l-f<=(1-e)*y-f)==(l<=y))
                assert (((1+e)*h+f>=(1+e)*y+f)==(h>=y))
    v=[(1,1),(3,3)]
    feasible={s for s in ('LL','LH','HL','HH') if any(all((x<=2 if d=='L' else x>=2) for x,d in zip(q,s)) for q in v)}
    assert feasible=={'LL','HH'}
    assert len(sides)==16 and len(edges)==6 and len(masks)==63
    for m in masks:
        assert len(select(m).split())==m.bit_count()
    print('Endpoint, intersection and subset checks passed')
def main(checking=False,pilot=False):
    if not __debug__:raise RuntimeError('Enable assertions')
    sources.clear()
    status=src/'selection_bound/status.json'
    sources[status.relative_to(S).as_posix()]=sha(status)
    s=json.loads(status.read_text(encoding='utf8'))
    assert s['complete']
    conf=s['setup']
    unit=conf['signal_units'];tick=conf['tick']
    assert unit==2**64 and tick==2**24 and conf['depths']==list(map(float,D))
    lines=list(load(src/'subsets/events.csv'))
    assert len(lines)==6300
    ids={r['event']:r['station'] for r in lines}
    events=sorted(ids)
    assert (len(ids),len(set(ids.values())))==(50,45)
    cases=set(itertools.product(meshes,events,levels))
    if pilot:

        events=[next(e for e in events if ids[e]=='NCHS')]
        cases=set(itertools.product(meshes,events,levels))
    dec=defaultdict(dict)
    for file in ('joint/all/decisions.csv','interior_test/all/decisions.csv'):
        for r in load(O/file):
            k=key(r)
            if k not in cases:continue
            j=D.index(format(float(r['depth_m']),'g'))
            assert j not in dec[k] and r['station']==ids[k[1]]

            y,u=Fraction(float(r['signal'])),Fraction(float(r['signal_margin']))
            assert 0<=u<1 and y>0
            dec[k][j]=((u.denominator-u.numerator)*y.denominator,(u.denominator+u.numerator)*y.denominator,
                       y.numerator*u.denominator*unit)
    assert set(dec)==cases and all(len(v)==4 for v in dec.values())
    direct=defaultdict(dict)
    for r in load(src/'attainment/points.csv'):
        if r['role'] not in names:continue
        k=key(r)
        if pilot and k not in cases:continue
        j=names.index(r['role']);low,high=interval(r)
        assert k in cases and j not in direct[k]
        for d in edges[j]:
            a,b,y=dec[k][d]
            assert a*high[d]<=y<=b*low[d],(k,d)
        direct[k][j]=int(r['tick'])




    possible=defaultdict(set);actual=defaultdict(set);nleaves=0;npoints=0
    tiles=defaultdict(list)
    margins={}
    for r in load(src/'selection_bound/signals.csv.gz'):
        k=key(r)
        if pilot and k not in cases:continue
        assert k in cases
        a,b=int(r['start']),int(r['end'])
        assert 0<=a<=b<=3*tick
        lo,hi=interval(r)
        point=(a==b)
        if point:npoints+=1
        else:
            nleaves+=1;tiles[k].append((a,b))
        test=[]
        for d in range(4):
            l,h,y=dec[k][d]
            diff_l=l*(hi if point else lo)[d]-y
            diff_h=y-h*(lo if point else hi)[d]
            test.append({'L':(diff_l,y),'H':(diff_h,y)})
        for j,(v,w)in enumerate(edges):
            for left,right in itertools.product('LH',repeat=2):
                d1,y1=test[v][left];d2,y2=test[w][right]
                code=(j,left+right)
                if d1<=0 and d2<=0:
                    (actual if point else possible)[k].add(code)
                if point:continue
                d,t=(d1,y1)if d1*y2>=d2*y1 else (d2,y2)
                old=margins.get((k,code))
                if old is None or d*old[1]<old[0]*t:margins[k,code]=(d,t)
    assert set(tiles)<=cases and (pilot or len(tiles)==179)
    groups={}
    for k in sorted(cases):
        if k in tiles:
            spans=sorted(tiles[k]);assert spans[0][0]==0 and spans[-1][1]==3*tick and all(i[1]==j[0]for i,j in zip(spans,spans[1:]))
        else:

            assert len(actual[k])==24
            possible[k]=set(actual[k])
        assert possible[k]==actual[k],(k,possible[k]^actual[k])
        for j in direct[k]:
            assert all((j,p)in possible[k] for p in ['LL','LH','HL','HH'])
        groups[k]={s:sum(1<<j for j,(x,y) in enumerate(edges) if (j,s[x]+s[y]) in possible[k])for s in sides}
    verify=0;tested=set()
    for r in load(src/'selection_bound/directions.csv'):
        if r['layout']not in names:continue
        k=key(r)
        if pilot and k not in cases:continue
        j=names.index(r['layout'])
        assert r['decision'] in {'excluded','witness'}
        assert r['decision']==('witness' if (j,r['side'])in actual[k]else 'excluded')
        assert (k,j,r['side']) not in tested and r['side'] in ('LL','LH','HL','HH')
        tested.add((k,j,r['side']))
        verify+=1
    assert verify==24*len(cases)
    if pilot:
        k=('0.25',events[0],'5')
        assert groups[k]['LLHH']==1 and 0 in direct[k]
        print(len(cases),'cases',verify,'directions and an isolated pair checked')
        return


    A=defaultdict(set);B=defaultdict(set)
    for mesh,event in itertools.product(meshes,events):
        sample=[(mesh,event,t)for t in levels]
        positive=[sum(1<<i for i in direct[k])for k in sample]
        negative=[v for k in sample for v in groups[k].values()]
        for mask in masks:
            if all(p&mask for p in positive):A[mesh,mask].add(event)
            if all(p&mask for p in negative):B[mesh,mask].add(event)
    assert len({(r['mesh_m'],r['event'],r['mask']) for r in lines})==6300
    cross=Counter()
    for r in lines:
        event=r['event'];index=r['mesh_m'],int(r['mask'])
        flag=int(event in A[index]),int(r['setting']),int(event in B[index])
        assert int(r['zero'])==flag[0]<=flag[1]<=flag[2]==int(r['supremum'])
        cross[flag]+=1
    assert sum(cross.values())==6300


    forcing=[];rights=[];resources=[];essential={}
    for mesh in meshes:
        base=A[mesh,63]
        assert base==A[mesh,57]==B[mesh,57]==B[mesh,63]
        for v in sorted(base):
            for t in levels:
                k=mesh,v,t;avail=[j for j in direct[k]if 57&(1<<j)]
                assert avail
                j=min(avail)
                rights.append(dict(mesh_m=mesh,event=v,station=ids[v],b_m=t,pair=names[j],tick=direct[k][j],
                                   profile_m=5+direct[k][j]/tick))
        critical=0
        for j,name in enumerate(names):
            without=63-(1<<j)
            for v in sorted(base-B[mesh,without]):
                critical|=(1<<j)
                for t in levels:
                    k=mesh,v,t
                    for side,m in groups[k].items():
                        if m!=1<<j:continue
                        assert j in direct[k]
                        floors=[]
                        for h,(a,b)in enumerate(edges):
                            if h==j:continue
                            u,d=margins[k,(h,side[a]+side[b])]
                            assert u>0
                            floors.append(Fraction(u,d))
                        gap=min(floors)
                        ppm=(gap*10**10).__floor__()/10000
                        assert ppm>0
                        forcing.append(dict(mesh_m=mesh,event=v,station=ids[v],b_m=t,side=side,required_pair=name,
                            alternatives_excluded=len(floors),relative_gap_floor_ppm=ppm,positive_tick=direct[k][j],
                            admissible_interface_m=5+direct[k][j]/tick,mask_without=without))
        essential[mesh]=critical
        for j in range(6):
            assert {v['event']for v in forcing if v['mesh_m']==mesh and v['required_pair']==names[j]}==base-B[mesh,63-(1<<j)]
    assert essential['0.25']==57


    common=A['0.5',63]&A['0.25',63]
    assert len(common)==30
    for mesh in meshes:
        for m in masks:
            assert A[mesh,m]<=B[mesh,m]<=A[mesh,63]
            if mesh=='0.25':
                assert (A[mesh,m]==A[mesh,63])==(B[mesh,m]==B[mesh,63])==(m&57==57)
    for m in masks:
        core=A['0.5',m]&A['0.25',m]
        upper=B['0.5',m]&B['0.25',m]
        assert (core==common)==(upper==common)==(m&57==57)
        assert (all(A[d,m]==A[d,63]for d in meshes))==(all(B[d,m]==B[d,63]for d in meshes))==(m&57==57)
        drop=(A['0.5',63]-B['0.5',m])|(A['0.25',63]-B['0.25',m])
        resources.append(dict(mask=m,pairs=select(m),count=m.bit_count(),coarse_lower=len(A['0.5',m]),coarse_upper=len(B['0.5',m]),
                    fine_lower=len(A['0.25',m]),fine_upper=len(B['0.25',m]),both_lower=len(core),both_upper=len(upper),
                    lost_on_one_or_both=len(drop),events_lost=' '.join(sorted(drop)),covers_at_every_setting=int(m&57==57)))
    short=[]
    for name in names:
        options=[r for r in forcing if r['mesh_m']=='0.25' and r['required_pair']==name and r['event'] in common]
        if options:short.append(min(options,key=lambda r:(int(r['b_m']),r['station'],sides.index(r['side']))))
    assert len(short)==4
    assert len({q['event'] for q in short})==4
    lookup={(r['mesh_m'],r['event'],int(r['mask'])):r for r in lines}
    for r in short:
        item=lookup[r['mesh_m'],r['event'],r['mask_without']]
        assert (r['b_m'],r['side'])==(item['blocked_interface'],item['blocked_corner'])
    assert len(rights)==252 and len(resources)==63
    for name,items in [('corners',forcing),('cover',rights),('options',resources),('input_files',[dict(path=k,sha256=v)for k,v in sorted(sources.items())]),('Table6',short)]:
        save(name,items,checking)
    print('Necessary pairs',len(short),'witnesses,',len(rights),'positive covers,',verify,'directions,',
          nleaves,'tiles,',npoints,'points. Common events',len(common),'additional events',sorted(A['0.25',63]-common))
    print('Subsets retaining both event sets',[x['mask'] for x in resources if x['covers_at_every_setting']])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    import argparse
    args=argparse.ArgumentParser(description='Compulsory pairs from enclosed signal ranges on the matched branch.\n\nEach corner specifies a single four-channel measurement. Project this\nmeasurement on each pair and test whether one profile can support both\ndirections. Check positive coverage separately by a joint profile at each\ncase. These are conditions on signals alone. No target band enters.\n')
    group=args.add_mutually_exclusive_group()
    for mode in ('test','pilot','check'):group.add_argument('--'+mode,action='store_true')
    opt=args.parse_args()
    selftest()
    if not opt.test:main(opt.check,opt.pilot)
