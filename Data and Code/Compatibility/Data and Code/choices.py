from domains import *
from functools import reduce
import operator
from corners import sides
from math import floor,ceil

def data(k,d):
    return tuple(q(d[k][j]['signal'])for j in range(4)),tuple(q(d[k][j]['signal_margin'])for j in range(4))

def windows(r,y,u,e,h,inner=True):
    low,high=interval(r)
    if inner:low,high=high,low
    a=[(1-z)*Q(x,MOM)for x,z in zip(low,u)]
    b=[(1+z)*Q(x,MOM)for x,z in zip(high,u)]
    normalized=[(((1-e)*l-e*h-t)/(e*(t+h)),((1+e)*v+e*h-t)/(e*(t+h)))for l,v,t in zip(a,b,y)]
    return a,b,normalized

def chain(spans):
    cells=sorted(spans)
    assert cells[0][0]==0 and cells[-1][1]==3*TICK
    assert all(a<b for a,b in cells)and all(x[1]==z[0]for x,z in zip(cells,cells[1:]))

def test_switches(root,d,adaptive):
    e,h=parameters()
    known={key(r):r for r in load(src/'attainment/switches.csv')if key(r)in d}
    assert known.keys()==adaptive
    points={(key(r),r['role']):r for r in load(src/'attainment/points.csv')if r['role']in ('low','high')and key(r)in d}
    leaves=defaultdict(list)
    for r in load(src/'attainment/floor_cells.csv'):
        if key(r) in d:leaves[key(r)].append(r)
    rows=[]
    for k,r in known.items():
        y,u=data(k,d);j=D.index(r['split_m']);pairs=[];limits=[]
        for name in ['low','high']:
            partner=D.index(r[name+'_partner_m'])
            pt=points[k,name]
            assert pt['tick']==r[name+'_tick']
            a,b,w=windows(pt,y,u,e,h)
            assert a[partner]<=y[partner]<=b[partner] and w[partner][0]<=-1 and w[partner][1]>=1
            l,t=max(w[j][0],-1),min(w[j][1],1)
            assert l<=0<=t and (l==-1 if name=='low'else t==1)
            assert abs(float(l)-float(r[name+'_left']))<1e-13 and abs(float(t)-float(r[name+'_right']))<1e-13
            pairs.append((a[j],b[j]))
            limits.append(l if name=='high'else t)
        assert j==2 and r['low_partner_m']=='2.5'and r['high_partner_m']=='20'
        sufficient=max(Q(0),((1-e)*pairs[1][0]-(1+e)*pairs[0][1])/2)
        assert sufficient<=e*h and abs(ceil(sufficient*10**12)/10**6-float(r['sufficient_floor_Nm']))<1e-12
        acc=[];spans=[];pivot=[]
        for z in leaves[k]:
            p,t=int(z['start']),int(z['end'])
            a,b,_=windows(z,y,u,e,h,p==t)
            gap=sorted(max(0,(1-e)*i-v,v-(1+e)*l)for i,l,v in zip(a,b,y))[1]
            assert abs(float(gap*10**6)-float(z['floor_Nm']))<1e-11
            if p==t:pivot.append(gap)
            else:acc.append(gap);spans.append((p,t))
        chain(spans)
        assert len(pivot)==1 and min(acc)<=min(pivot[0],sufficient)
        assert abs(floor(min(acc)*10**12)/10**6-float(r['centre_floor_lo_Nm']))<1e-12
        rows.append(dict(**record(k,d),overlap=float(limits[0]-limits[1]),necessary_floor_Nm=floor(min(acc)*10**12)/10**6,
                         sufficient_floor_Nm=ceil(sufficient*10**12)/10**6))
    if rows:save(root/'results/switches.csv',rows)

def resolve(root,masks,d):
    e,h=parameters()
    setup={key(r):r for r in load(src/'subsets/cases.csv')if key(r)in d}
    assert setup.keys()==masks.keys()
    result={};ranges=defaultdict(list)
    for r in load(src/'subsets/bounds.csv'):
        if key(r)in d:ranges[key(r)].append(r)
    for k,sets in masks.items():
        r=setup[k];y,u=data(k,d)
        union=reduce(operator.or_,sets);shared=reduce(operator.and_,sets)
        assert union==int(r['union'])and shared==int(r['intersection'])and len(sets)==int(r['admissible_sets'])
        spans=[];pts={};outer=[]
        for z in ranges[k]:
            a,b=int(z['start']),int(z['end']);l,f,w=windows(z,y,u,e,h,a==b)
            if a<b:spans.append((a,b));outer.append(w)
            else:pts[a]=w
        chain(spans)
        if pts:
            assert len(pts)==2
            j=D.index(r['shared_m']);reach=[]
            for role in ['low','high']:
                w=pts[int(r[role+'_tick'])]
                v=D.index(r[role+'_partner_m'])
                assert shared & (1<<edges.index(tuple(sorted([j,v]))))
                assert w[v][0]<=-1 and w[v][1]>=1
                if role=='low':assert w[j][0]<=-1<=w[j][1]
                if role=='high':assert w[j][0]<=1<=w[j][1]
                reach.append(min(w[j][1],1)if role=='low'else max(w[j][0],-1))
            assert reach[0]>=reach[1] and abs(float(reach[0]-reach[1])-float(r['overlap_lower']))<=1.001e-12
            status=1
        else:
            side=r['side']
            def worst(box):
                v=[max(a-n,n-b) for (a,b),n in zip(box,[-1 if s=='L'else 1 for s in side])]
                return min(max(v[i],v[j])for p,(i,j)in enumerate(edges)if (1<<p)&union)
            gap=min(worst(w)for w in outer)
            assert gap>0 and abs(float(gap)-float(r['gap_halfwidth_lower']))<=1.001e-12
            status=0
        result[k]=status
        assert status==int(r['accepted'])
    return result

def compare(root,cases,d,grid,continuous,pilot):
    a={(key(r),r['layout']):r for r in grid}
    b={(key(r),r['layout']):r for r in continuous}
    assert all(a[k]['precision']==b[k]['precision']for k in b)
    changes=[k for k in b if a[k]['coverage']!=b[k]['coverage']]
    if not pilot:assert changes==[(('0.5','2020p391429','6'),'2.5+6')]
    out=[];events=[]
    for k in sorted(cases):
        r=dict(**record(k,d))
        for tag,z in [('grid',a),('continuous',b)]:
            single,pair=z[k,'6'],z[k,'2.5+6']
            assert single['precision']<=pair['precision']and single['coverage']>=pair['coverage']
            for name,u in [('single',single),('pair',pair)]:
                for field in ['coverage','precision','joint']:r[f'{tag}_{name}_{field}']=u[field]
            r[tag+'_change']=pair['joint']-single['joint']
        r['both_marginals']=a[k,'2.5']['coverage']*a[k,'6']['coverage']
        r['joint_only_conflict']=r['both_marginals']*(1-a[k,'2.5+6']['coverage'])
        out.append(r)
    for mesh,ev in sorted({k[:2]for k in cases}):
        subset=[r for r in out if r['mesh_m']==mesh and r['event']==ev]
        assert len(subset)==4 and {r['b_m']for r in subset}==set(levels)
        row=dict(mesh_m=mesh,event=ev,station=subset[0]['station'])
        for field in subset[0]:
            if field.startswith(('grid_','continuous_'))and not field.endswith('change')or field=='both_marginals':
                row[field]=min(r[field]for r in subset)
        assert row['both_marginals']==row['grid_pair_coverage']
        assert all(row['grid_'+field]==row['continuous_'+field]for field in ['single_joint','pair_joint'])
        events.append(row)
    save(root/'results/layout_comparison.csv',out)
    save(root/'results/event_comparison.csv',events)
    for mesh in meshes:
        vals=[r for r in out if r['mesh_m']==mesh]
        print(mesh,'shared-profile losses',sum(r['joint_only_conflict']for r in vals))
        print('Gains and losses',Counter((r['continuous_change'],r['b_m'])for r in vals if r['continuous_change']))
        print('Event counts',[(field,sum(r['continuous_'+field]for r in events if r['mesh_m']==mesh))for field in ['single_joint','pair_joint']])
    return {(r['mesh_m'],r['event']):r for r in events}

def menus(root,groups,direct,d,evt,pilot):
    ref={(q['mesh_m'],q['event'],int(q['mask'])):q for q in load(src/'subsets/events.csv')}
    pairs={};pending=defaultdict(set);adaptive=set()
    control={key(r):r for r in load(src/'attainment/cases.csv')if key(r)in d}
    for k,support in groups.items():
        r=control[k];mask=sum(1<<j for j in direct[k])
        assert mask==reduce(operator.and_,support.values())
        assert mask==sum(int(r[f'pair{i+1}'])<<i for i in range(6))
        assert int(r['signal_covered'])==all(support.values())
        if not mask and all(support.values()):adaptive.add(k)
        pairs[k]=mask
    test_switches(root,d,adaptive)
    rows=[];deferred=[]
    for (mesh,ev),event in sorted(evt.items()):
        cases=[(mesh,ev,b)for b in levels]
        for mask in range(1,64):
            same=bool(mask&reduce(operator.and_,(pairs[k]for k in cases)))
            changing=[k for k in cases if not mask & pairs[k]]
            success=all(mask&x for k in changing for x in groups[k].values())
            if success:
                for k in changing:pending[k].add(mask)
            deferred.append((mesh,ev,mask,same,changing,success))
    resolved=resolve(root,pending,d)
    for mesh,ev,mask,same,changing,success in deferred:
        setting=int(success and all(resolved[k]for k in changing))
        values=(int(same),int(not changing),setting,int(success))
        cols=['common_pair','zero','setting','supremum']
        r=ref[mesh,ev,mask]
        assert values==tuple(int(r[c])for c in cols)
        rows.append(dict(mesh_m=mesh,event=ev,station=r['station'],mask=mask,**dict(zip(cols,values))))
    save(root/'results/subset_events.csv',rows)
    results=[];counts=[]
    for mesh in meshes:
        a=[r for r in rows if r['mesh_m']==mesh]
        menu={}
        for mask in range(1,64):
            cases=[r for r in a if r['mask']==mask]
            menu[mask]=[sum(r[c]for r in cases)for c in cols]
            results.append(dict(mesh_m=mesh,mask=mask,pairs=mask.bit_count(),**dict(zip(cols,menu[mask]))))
        ds=[menu[1<<j][2]for j in range(6)]
        fail=[r['event']for r in a if r['mask']==63 and not r['setting']]
        losses=sum(evt[mesh,v]['continuous_single_joint']for v in fail)
        for v in fail:assert not groups[mesh,v,'5']['LLHH']
        full=[r for r in a if r['mask']==63]
        assert all(r['zero']==r['setting']==r['supremum']for r in full)
        n=sum(bool(m)for k,m in pairs.items()if k[0]==mesh)
        m=sum(k[0]==mesh for k in adaptive)
        record0=dict(mesh_m=mesh,best_fixed=max(ds),by_event=menu[63][0],by_case=menu[63][1],by_reading=menu[63][2],
                     excluded=len(fail),joint_single_excluded=losses,one_pair_cases=n,adaptive_cases=n+m)
        counts.append(record0)
        print('Policies',record0)
        if not pilot:
            assert [m for m in range(1,64) if menu[m][1]==menu[63][2]]!=[]
            check=next(r for r in load(src/'selection_bound/summary.csv')if r['mesh_m']==mesh)
            assert ds==[int(check[f'pair{i+1}'])for i in range(6)]
            for f,g in [('best_fixed','best_fixed'),('by_event','by_event'),('by_case','by_case'),('by_reading','by_corner'),('joint_single_excluded','single_success_impossible_pair')]:
                assert int(check[g])==record0[f]
            for r in load(src/'subsets/allowed.csv'):
                if r['mesh_m']==mesh:assert menu[int(r['mask'])]==[int(r[c])for c in cols]
            for r in load(src/'subsets/best.csv'):
                if r['mesh_m']!=mesh:continue
                if r['resource']=='depths':
                    masks=[sum(1<<i for i,p in enumerate(edges)if set(p)<=set(node))for node in itertools.combinations(range(4),int(r['count']))]
                else:masks=[m for m in range(1,64)if m.bit_count()==int(r['count'])]
                assert len(masks)==int(r['compared'])
                for j,c in enumerate(cols):assert int(r[c])==max(menu[m][j]for m in masks)
    save(root/'results/policy.csv',counts)
    save(root/'results/subset_summary.csv',results)
    print('Resolved',len(rows),'event choices with',len(resolved),'supplementary tests')
