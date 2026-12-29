from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from itertools import groupby, product
from pathlib import Path
import argparse
import io
import os
import sys
import zipfile

root = Path(__file__).resolve().parent
mech = root / 'Mechanics' / 'Data and Code'
comp = root / 'Compatibility' / 'Data and Code'
inf = root / 'Inference' / 'Data and Code'
for item in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[item] = '1'
sys.path[:0] = [str(mech), str(comp)]
import precision_cover as pc
import numpy as np
from domains import decisions, load, save, key, meshes, levels, src, parameters, q
from intervals import Rules, scan, radius, contains, cover, TICK, MOM
from continuous import pair_coverage

layouts = ('6', '2.5+6')
criteria = ('precision', 'coverage', 'joint')
outer_error = Fraction(477475, 10**9)


def condition(bounds, e):
    lo, hi = bounds
    return (e < hi, e >= lo, lo <= e < hi)


def gate(folder):
    selections = {a['layout']: a for a in load(folder / 'selection.csv')}
    cal = list(load(folder / 'calibration.csv'))
    assert len(cal) == 180 and {r['b_m'] for r in cal} == {'5', '8'}
    assert len({r['event'] for r in cal}) == 9
    for name, a in selections.items():
        rows = [r for r in cal if r['layout'] == name]
        assert len(rows) == len({(r['event'], r['b_m']) for r in rows}) == 18
        assert Decimal(a['min_high_pct']) == min(Decimal(r['precision_high_pct']) for r in rows)
    for i, name in enumerate(layouts, 1):
        same = [k for k, r in selections.items() if int(r['channels']) == i]
        assert max(same, key=lambda k: Decimal(selections[k]['min_high_pct'])) == name
    limit = min(Decimal(selections[k]['min_high_pct']) for k in layouts) * 10000
    assert 477 < limit and Fraction(limit)/10**6 < outer_error
    assert abs(float(limit) - 2e6*float(parameters()[0])) < 1e-8
    return limit, {r['event'] for r in cal}


def bounds(folder, calibration):
    events = {}
    windows = defaultdict(dict)
    for a in load(folder / 'layouts.csv'):
        if a['group'] == 'development' or a['layout'] not in layouts:
            continue
        m, e, b = key(a)
        assert e not in calibration
        meta = a['station'], a['group']
        assert events.setdefault(e, meta) == meta
        k = (m, e, a['layout'])
        assert b not in windows[k]
        windows[k][b] = tuple(Decimal(a[x+'_pct']) * 10000 for x in ('lower', 'upper'))
    assert len(events) == 50 and len({p[0] for p in events.values()}) == 45
    assert set(windows) == set(product(meshes, events, layouts))
    assert all(set(x) == set(levels) for x in windows.values())
    ranges = {k: (max(a for a,b in v.values()), min(b for a,b in v.values()))
              for k,v in windows.items()}
    seen = set()
    for row in load(folder / 'layout_events.csv'):
        if row['group'] == 'development' or row['layout'] not in layouts:
            continue
        k = row['mesh_m'], row['event'], row['layout']
        assert k not in seen
        seen.add(k)
        assert tuple(Decimal(row[x+'_pct'])*10000 for x in ('lo','hi')) == ranges[k]
    assert seen == ranges.keys()
    return events, windows, ranges


def compare_sets(left, right):
    return dict(single=len(left), pair=len(right), both=len(left & right),
                only_single=len(left-right), only_pair=len(right-left), neither=50-len(left|right))


def finite(folder, reference, dest):
    limit, calibration = gate(folder)
    events, windows, ranges = bounds(folder, calibration)
    nominal = limit/2
    steps, members, deletion, group_rows = [], [], [], []
    comparison = {(r['mesh_m'],r['event']):r for r in load(reference/'event_comparison.csv')}
    assert len(comparison) == 100
    for m in meshes:
        def samples(t, i):
            return [{ev for ev in events if condition(ranges[m,ev,k], t)[i]} for k in layouts]

        ends = sorted({Decimal(0), limit} |
                      {x for (mesh, _, _), ab in ranges.items() if mesh == m for x in ab if 0 < x < limit})
        for a,b in zip(ends,ends[1:]):
            for i, name in enumerate(criteria):
                single, pair = samples(a,i)
                assert samples((a+b)/2,i) == [single,pair]
                if i == 0:
                    assert single <= pair
                if i == 1:
                    assert pair <= single
                for j, passed in enumerate((single,pair)):
                    actual = {ev for ev in events if all(condition(t,a)[i]
                              for t in windows[m,ev,layouts[j]].values())}
                    assert actual == passed
                steps.append(dict(mesh_m=m, from_ppm_inclusive=a, to_ppm_exclusive=b,
                                   metric=name, **compare_sets(single,pair)))
        stations = sorted({s for s,g in events.values()})
        for i, name in enumerate(criteria):
            left,right = samples(nominal,i)
            for ev,(st,cohort) in sorted(events.items()):
                row = comparison[m,ev]
                values = int(ev in left), int(ev in right)
                for j, label in enumerate(('single','pair')):
                    assert int(row['grid_'+label+'_'+name]) == values[j]
                members.append(dict(mesh_m=m, event=ev, station=st, group=cohort,
                                    metric=name, single=values[0], pair=values[1]))
            for drop in ['None'] + stations:
                kept = {ev for ev,(st,_) in events.items() if st != drop}
                a,b = left & kept, right & kept
                deletion.append(dict(mesh_m=m, metric=name, omitted_station=drop,
                                     n=len(kept), single=len(a), pair=len(b),
                                     difference=len(a)-len(b), difference_pp=100*(len(a)-len(b))/len(kept)))
            for field, groups in (('station',stations),('group',sorted({g for s,g in events.values()}))):
                for label in groups:
                    keep = {ev for ev,info in events.items() if info[0 if field=='station' else 1] == label}
                    a,b = left & keep,right & keep
                    group_rows.append(dict(mesh_m=m,metric=name,by=field,unit=label,n=len(keep),
                                           single=len(a),pair=len(b),lost=len(a-b),gained=len(b-a),
                                           difference_pp=100*(len(a)-len(b))/len(keep)))
    save(dest/'intervals.csv',steps)
    save(dest/'at_setting.csv',members)
    save(dest/'omit_evaluation_station.csv',deletion)
    save(dest/'groups.csv',group_rows)
    return events


class Map(pc.Map):
    def __init__(self):
        where = mech / 'results/paired_sensors/spans'
        self.nodes = pc.load_rows(where,'operators')
        self.slope = pc.load_rows(where,'derivatives')
        self.indices = {int(a['index']): list(map(int,a['depth_indices'].split()))
                        for a in load(where/'active.csv')}
        assert len(self.nodes) == 769 and len(self.slope) == len(self.indices) == 192
        assert TICK == pc.TICK and MOM == pc.MOM
        self.C, self.trials, self.places = pc.Continuous(), [], {}
        for p,z in self.indices.items():
            data = [pc.pbox(x,y,s,Fraction(1,64)) for x,y,s in
                    zip(self.nodes[4*p],self.nodes[4*p+4],self.slope[p])]
            assert pc.keep(data) == z


@lru_cache(maxsize=1)
def mapping():
    return Map()


def head(k):
    m,ev,b = k
    label = ('P50_' if m == '0.5' else 'P25_') + b + '_head'
    with zipfile.ZipFile(root/'Histories/Inference.zip') as z:
        with np.load(io.BytesIO(z.read('histories/'+ev+'.npz')),allow_pickle=False) as src0:
            h = src0[label]
    assert h.shape[0] == 12 and np.isfinite(h).all()
    return pc.frame(h[:4]),pc.frame(np.hstack((h[4:8],h[8:])))


def classify(k, values, rules, pair, interior=None):
    cells = [rules.tile(*r) for r in values if r[0] < r[1]]
    assert cells[0].l == 0 and cells[-1].r == 3*TICK
    assert all(a.r == b.l for a,b in zip(cells,cells[1:]))
    frames = None
    for depth in range(19):
        loose, bound, _ = scan(rules,cells,pair)
        tight, base, _ = scan(rules,cells,pair,True)
        upper, lower = radius(rules,bound),radius(rules,base)
        assert lower <= upper and tight <= loose
        if not loose or tight:
            assert (upper <= Fraction(1,100)) != (lower > Fraction(1,100))
            inner_lower = None
            if interior is not None:
                smaller = [interior.tile(r.l,r.r,r.raw) for r in cells]
                _, lo_inside, _ = scan(interior,smaller,pair,True)
                inner_lower = float(100*radius(interior,lo_inside))
            return int(not loose),float(100*lower),float(100*upper),len(cells),depth,inner_lower
        if frames is None:
            frames = head(k)
        parts = []
        for old in cells:
            if old.l not in loose:
                parts.append(old)
                continue
            mid = (old.l+old.r)//2
            assert old.l < mid < old.r
            for a,b in ((old.l,mid),(mid,old.r)):
                vals = pc.estimates(frames,mapping().region(a,b))
                v = tuple((min if i%2 else max)(z, old.raw[i]) for i,z in enumerate(vals))
                assert all(v[j] <= v[j+1] for j in (0,2,4))
                parts.append(rules.tile(a,b,v))
        cells = parts
    raise ArithmeticError(k)


def continuous(reference, events, dest):
    _,h = parameters()
    expected = {key(r)+(r['layout'],):r for r in load(reference/'continuous.csv')}
    assert len(expected) == 800
    groups = defaultdict(dict)
    event_keys = set(product(meshes,events))
    for row in load(src/'selection_bound/directions.csv'):
        if row['layout'] != layouts[1]:
            continue
        k = key(row)
        assert k[:2] in event_keys and k[2] in levels
        assert row['decision'] in ('witness','excluded')
        assert row['side'] not in groups[k]
        groups[k][row['side']] = int(row['decision']=='witness')
    assert len(groups) == 400 and all(set(x)=={'HH','HL','LH','LL'} for x in groups.values())
    d = decisions(groups)
    paired = pair_coverage(groups,d,groups)
    record = []
    for k, rows in groupby(load(src/'envelope/tiles.csv.gz'),key):
        panel = d[k]
        y = [q(panel[i]['signal']) for i in range(2)]
        u = [q(panel[i]['signal_margin']) for i in range(2)]
        t,v = q(panel[0]['target']), q(panel[0]['target_margin'])
        def rules(e):
            return Rules(e,h,y,u,t,v)
        values = [(int(r['start']),int(r['end']),
                   tuple(int(r[i]) for i in 's_lo s_hi d_lo d_hi t_lo t_hi'.split()))
                  for r in rows]
        assert all(0 < a[j] <= a[j+1] for _,_,a in values for j in (0,2,4))
        g0, g1 = rules(Fraction(0)), rules(outer_error)
        inner = rules(Fraction(477,10**6))
        point = any(contains(g0.tile(*x),g0) for x in values)
        if not point:
            test = [g1.tile(*x) for x in values if x[0] < x[1]]
            assert cover(g1,test)[0] < 0
        for pair,name in enumerate(layouts):
            row = expected[k+(name,)]
            why = paired[k][0] if pair else 'profile' if point else 'gap'
            ok = int(why == 'profile')
            assert ok == int(row['coverage']) and why == row['reason']
            rec = dict(mesh_m=k[0],event=k[1],station=row['station'],b_m=k[2],
                       layout=name,coverage=ok,reason=why)
            if ok:
                for prefix,g in [('zero',g0),('outer',g1)]:
                    flag,lower,upper,count,level,low_at_477 = classify(
                        k,values,g,pair,None if prefix == 'zero' else inner)
                    rec.update({prefix+'_'+x:z for x,z in zip(
                        ['precise','lo_pct','hi_pct','leaves','refinements'],
                        (flag,lower,upper,count,level))})
                rec['interior_lower_pct'] = low_at_477
                assert rec['zero_precise'] >= int(row['precision']) >= rec['outer_precise']
            record.append(rec)
        if len(record) % 100 == 0:
            print('Cases and layouts',len(record),flush=True)
    assert len(record) == 800 and {key(r)+(r['layout'],) for r in record} == expected.keys()
    grouped = defaultdict(list)
    for r in record:
        grouped[r['mesh_m'],r['event'],r['layout']].append(r)
    summary = []
    for m,ev,name in sorted(grouped):
        data = grouped[m,ev,name]
        assert {r['b_m'] for r in data} == set(levels) and len(data)==4
        score = lambda t: min(r['coverage'] and r[t+'_precise'] for r in data)
        changed = score('outer') < score('zero')
        if changed:
            assert max(r['interior_lower_pct'] for r in data) > 1.0
        summary.append(dict(mesh_m=m,event=ev,station=events[ev][0],group=events[ev][1],
                            layout=name,covered=min(r['coverage'] for r in data),
                            joint_lower=score('outer'),joint_upper=score('zero')))
    keys = list(max(record,key=len))
    save(dest/'branch_cases.csv',[{x:r.get(x,'') for x in keys} for r in record])
    save(dest/'branch_events.csv',summary)
    for mesh,name in product(meshes,layouts):
        part = [r for r in summary if r['mesh_m']==mesh and r['layout']==name]
        assert len(part)==50
        print(mesh,name,*(sum(r[z] for r in part) for z in ('joint_lower','joint_upper')),flush=True)
    for m in meshes:
        left = {r['event'] for r in summary if r['mesh_m']==m and r['layout']=='6' and r['joint_lower']}
        right = {r['event'] for r in summary if r['mesh_m']==m and r['layout']=='2.5+6' and r['joint_upper']}
        print('Common to all settings',m,len(left & right),'pair outside',len(right-left),flush=True)


def main():
    parser = argparse.ArgumentParser(description='Matched comparison over the common calibration range of instrument errors.\n\nThe stations, earthquakes, sensor depths and fitted allowances are held fixed.\nNumbers in the layout input files are percentages. Outputs use parts per million.\n')
    parser.add_argument('destination',type=Path)
    parser.add_argument('--analysis',type=Path,
                        help='Use recalculated Inference and Compatibility outputs')
    parser.add_argument('--grid-only',action='store_true')
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.is_relative_to(root.parent) or dest.exists() or not __debug__:
        parser.error('Choose a new directory outside the paper folder and enable assertions')
    dest.mkdir(parents=True)
    a,b = inf/'results',comp/'results'
    if args.analysis:
        a = args.analysis/'Inference/analysis'
        b = args.analysis/'Compatibility/analysis/results'
    events = finite(a,b,dest)
    if not args.grid_only:
        continuous(b,events,dest)


if __name__ == '__main__':
    main()
