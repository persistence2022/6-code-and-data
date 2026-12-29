from domains import *
from intervals import Rules,scan,cover,radius,contains

def pair_coverage(cases,d,groups):
    cover_reason={}
    target=defaultdict(list)
    for r in load(src/'target/witnesses.csv'):
        k=key(r)
        if k not in cases: continue
        assert k not in cover_reason and 5<=Q(r['witness_m'])<=8
        slack=[]
        for field,j in [('signal2p5',0),('signal6',1),('target',2)]:
            lo,hi=[Q(r[field+a])for a in ('_lo','_hi')]
            assert 0<lo<=hi
            if j==2:
                u=q(d[k][0]['target_margin'])
                for z,a in [(lo,'_lo'),(hi,'_hi')]:
                    assert z==max(Q(r['pile17'+a]),Q(r['pile18'+a]))
            else:u=q(d[k][j]['signal_margin'])
            slack.extend([1-(1-u)*hi,(1+u)*lo-1])
        assert min(slack)>=0 and abs(min(slack)-Q(r['min_slack']))<Q(3,10**14)
        cover_reason[k]=('profile',r['witness_m'],float(min(slack)))
    for r in load(src/'target/target_lower.csv'):
        k=key(r)
        if k not in cases:continue
        assert r['pile']=='17' and Q(r['depth_m'])==Q(11,2)
        v=q(d[k][0]['target_margin'])
        bound=(1-v)*Q(r['ratio_lo'])-1
        assert bound>0 and abs(bound-Q(r['gap_min']))<Q(3,10**14)
        target[k].append((Q(r['from_m']),Q(r['to_m']),bound))
    for k in cases:
        unacceptable=[s[:2] for s,mask in groups[k].items() if not mask&1]
        if unacceptable:
            assert k not in cover_reason and k not in target
            cover_reason[k]=('signal',' '.join(sorted(set(unacceptable))),None)
        if k in target:
            cells=sorted(target[k])
            assert cells[0][0]==5 and cells[-1][1]==8 and all(a[1]==b[0]for a,b in zip(cells,cells[1:]))
            assert all(r[0]<r[1]for r in cells)and k not in cover_reason
            cover_reason[k]=('target','17 at 5.5 m',float(min(r[2]for r in cells)))
        assert k in cover_reason
    return cover_reason

def continuous(root,groups,d):
    e,h=parameters()
    matched=pair_coverage(groups,d,groups)
    base={(key(r),r['layout']):r for r in load(src/'envelope/cases.csv')if key(r)in groups}
    out=[];diagnostics=[];total=points=0
    stream=load(src/'envelope/tiles.csv.gz')
    for k,lines in itertools.groupby(stream,key):
        if k not in groups:continue
        panel=d[k];v=q(panel[0]['target_margin'])
        y=[q(panel[i]['signal'])for i in range(2)]
        u=[q(panel[i]['signal_margin'])for i in range(2)]
        g=Rules(e,h,y,u,q(panel[0]['target']),v)
        cells=[];support=None
        for r in lines:
            a,b=int(r['start']),int(r['end'])
            raw=tuple(int(r[i]) for i in 's_lo s_hi d_lo d_hi t_lo t_hi'.split())
            assert 0<=a<=b<=3*TICK and all(0<raw[i]<=raw[i+1]for i in (0,2,4))
            row=g.tile(a,b,raw)
            if a==b:
                assert support is None and contains(row,g)
                points+=1;support=row
            else:cells.append(row)
        total+=len(cells)
        assert cells[0].l==0 and cells[-1].r==3*TICK and all(a.r==b.l for a,b in zip(cells,cells[1:]))
        hit,cut=(1,None) if support else cover(g,cells)
        assert hit!=0
        for pair,layout in enumerate(('6','2.5+6')):
            coarse,up,w1=scan(g,cells,pair)
            inner,lo,w2=scan(g,cells,pair,True)
            lb=radius(g,lo);ub=radius(g,up)
            assert lb<=ub and not (inner-coarse)
            assert (ub<=Q(1,100)) != (lb>Q(1,100))
            precise=int(ub<=Q(1,100))
            assert precise==int(not coarse)
            if pair:
                why,point,delta=matched[k]
                cov=int(why=='profile')
            else:
                cov=int(hit>0)
                why='profile'if support else ('union'if cov else 'gap')
                point=5+support.l/TICK if support else ''
                delta=float(cut/MOM)if not cov else None
            r=base[k,layout]
            assert (precise,cov,precise*cov,len(cells))==tuple(int(r[t]) for t in ('precision','coverage','joint','leaves'))
            assert all(abs(float(z*100)-float(r[f'radius_{kind}_pct']))<3e-14 for z,kind in [(lb,'lower'),(ub,'upper')])
            gap=''
            if w2:
                p,t=w2
                ranges=[5+u/TICK for u in (p.l,p.r,t.l,t.r)]
                assert ranges==[float(r[name])for name in 'low_from low_to high_from high_to'.split()]
                gap=10**6*(99*(1+v)*t.raw[4]-101*(1-v)*p.raw[5])/(100*MOM)
                assert (gap>0)==(not precise)
                if not precise:
                    vals=[]
                    for j in ([0,1] if pair else [1]):
                        left=max((1-e)*(1-u[j])*cell.raw[2*j+1]/MOM-e*h for cell in w2)
                        right=min((1+e)*(1+u[j])*cell.raw[2*j]/MOM+e*h for cell in w2)
                        assert left<=right
                        vals.extend((float(left),float(right)))
                    if not pair:vals=['','',*vals]
                    diagnostics.append(dict(**record(k,d),layout=layout,x_left_m=ranges[0],x_right_m=ranges[1],
                        y_left_m=ranges[2],y_right_m=ranges[3],overlap2p5_lo_MNm=vals[0],overlap2p5_hi_MNm=vals[1],
                        overlap6_lo_MNm=vals[2],overlap6_hi_MNm=vals[3],gap_lower_Nm=float(gap),
                        gap_floor_Nm=(gap*10000).__floor__()/10000))
            out.append(dict(**record(k,d),layout=layout,coverage=cov,precision=precise,joint=cov*precise,
                reason=why,detail=point,relative_margin=delta if pair else None,uncovered_reading_MNm=None if pair else delta,leaves=len(cells),
                lower_pct=float(100*lb),upper_pct=float(100*ub)))
    assert len(out)==len(base)==2*len(groups)
    save(root/'results/continuous.csv',out)
    if diagnostics:save(root/'results/conflicts.csv',diagnostics)
    print('Tiles, points, decisions, conflicts',total,points,len(out),len(diagnostics))
    print('Pair outcomes',Counter((r['mesh_m'],r['reason'])for r in out if r['layout']=='2.5+6'))
    print('Profile gap at APPS',[(k,float(m[2])) for k,m in matched.items()if m[0]=='target'])
    print('Estimate gaps at TUWZ',[(r['mesh_m'],r['gap_lower_Nm'])for r in diagnostics if r['station']=='TUWZ'and r['b_m']=='8'and r['layout']=='2.5+6'])
    return out
