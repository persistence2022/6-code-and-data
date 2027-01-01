from itertools import combinations
import sys
from inputs import data, read, save, source
from sensing import TOL, interval_states, local
from constrained import compare
import numpy as np
import pandas as pd
sys.path.insert(0, str(source('Inference')))
import rectangle

COLUMNS = ['d2p5', 'd6', 'd19p5', 'd20']
DEPTH = (2.5, 6., 19.5, 20.)
CHANNELS = [(j,) for j in range(4)] + list(combinations(range(4), 2))
EVENT = ['event', 'station', 'group']
COUNTS = ('single_precision', 'pair_precision', 'single_coverage', 'pair_coverage',
          'single_joint', 'pair_joint', 'single_all', 'pair_all', 'single_good',
          'pair_good', 'projected_good', 'contains')


def midpoint(a, b):
    return 2 * a * b / (a + b)


def unrestricted(t, marginal, target):
    low = t * (1 - marginal)
    high = t * (1 + marginal)
    left, right = low.min(), high.max()
    radius = (right - left) / (right + left)
    return dict(lower_MNm=left, upper_MNm=right, radius_pct=100 * radius,
                precision=int(radius <= TOL + 1.e-14), covered=int(((low <= target) & (target <= high)).any()),
                enclosed=int(left <= target <= right),
                minimax_pct=100 * abs(midpoint(left, right) / target - 1),
                midpoint_profile_pct=100 * abs(t[len(t) // 2] / target - 1))


def inputs(pilot):
    raw = data('Inference', 'fixed_floor')
    table = data('Inference', 'library')
    d = raw[raw.mesh_m == .5]
    library = table[table.mesh_m == .5].groupby(['event', 'b_m'])
    train = d[(d.group == 'development') & d.b_m.isin([5, 8])]
    assert train.event.nunique() == 9 and train.station.nunique() == 7
    cases = {}
    for key, rows in d.groupby(['event', 'b_m']):
        g = rows.sort_values('depth_m')
        s = g.iloc[0]
        assert tuple(g.depth_m) == DEPTH and g.target.nunique() == 1
        if s.group == 'development' and s.b_m not in (5, 8):
            continue
        if pilot and s.group != 'development' and s.event not in ('1874833', '2026p336037'):
            continue
        series = library.get_group(key).sort_values('interface_m')
        np.testing.assert_array_equal(series.interface_m, 5 + np.arange(769) / 256)
        x = series[COLUMNS].to_numpy()
        t = series.target.to_numpy()
        assert (x > 0).all() and min(t) > 0 and s.target > 0
        cases[key] = (s, g.signal.to_numpy(), x, t)
    assert len(cases) == 18 + (8 if pilot else 200)
    return train, cases


def calibrate(train, cases, omit):
    use = train[train.station != omit]
    fields = use.groupby('depth_m').bias_x.max().reindex(DEPTH).to_numpy()
    v = use.bias_t.max()
    scale = use.groupby(['event', 'b_m']).reference.first().median() / 10
    ceiling = {k: np.inf for k in CHANNELS}
    for key in use.groupby(['event', 'b_m']).groups:
        _, _, x, t = cases[key]
        lo, hi = rectangle.edges(x.T, fields[:, None])
        limits = rectangle.limits(lo, hi, t, v, np.full(4, scale), TOL)
        for k in ceiling:
            ceiling[k] = min(ceiling[k], limits[k][0])
    reference = max(CHANNELS[:4], key=ceiling.get)[0]
    pair = max(CHANNELS[4:], key=ceiling.get)
    eps = .5 * min(ceiling[reference,], 1.)
    assert 0 < eps < .5 and reference in pair and pair == (0, 1)
    return fields, v, eps, scale * eps, reference


def regimes(train, cases, pilot):
    names = [] if pilot else sorted(train.station.unique())
    spec = data('Inference', 'common_tolerance').iloc[0]
    primary = (spec.e, spec.floor_Nm * 1.e-6, 1)
    for omit in ['Full', *names]:
        fields, v, eps, floor, channel = calibrate(train, cases, omit)
        if omit == 'Full':
            np.testing.assert_allclose([eps, floor, channel], primary, rtol=1.e-9, atol=0)
            yield 'original', omit, fields, v, *primary
            steel = data('Pile', 'properties', 'input/reference').set_index('ID').loc[5]
            d = steel.OD_m
            w = np.pi * (d**4 - (d - 2 * steel.wall_m)**4) / (32 * d)
            for label, micro in [('zero', 0.), ('low', .01), ('high', .1)]:
                yield label, omit, fields, v, spec.e, (steel.E_Pa * 1.e-6) * w * micro * 1.e-6, 1
        else:
            yield 'fixed', omit, fields, v, *primary
            yield 'reselected', omit, fields, v, eps, floor, channel


def reading_sets(val, low, high):
    a, b = val
    return interval_states(low, high, a, b)


def bounds(t, idx, a, b, v):
    overlap = b[:, idx, None] >= a[:, idx]
    touch = overlap & overlap.T
    if idx == 1:
        combined = (b[:, 0, None] >= a[:, 0])
        touch &= combined & combined.T
    left, right = (1 - v) * t[touch.argmax(axis=1)], (1 + v) * t
    return 100 * ((right - left) / (right + left)).max()


def evaluate(sample, fields, v, e, floor, ref):
    s, signals, profiles, peaks = sample
    order = peaks.argsort(kind='stable')
    axes = [ref, 1 - ref]
    t = peaks[order]
    d = fields[axes]
    x = profiles[order][:, axes]
    y = signals[axes]
    a, b = x * ((1 - e) * (1 - d)) - floor, x * ((1 + e) * (1 + d)) + floor
    lo, hi = (1 - e) * y - floor, (1 + e) * y + floor
    single, other = [reading_sets((lo[k], hi[k]), a[:, k], b[:, k]) for k in (0, 1)]
    pair = {m & n for m in single for n in other}
    rec = dict(event=s.event, station=s.station, group=s.group, b_m=s.b_m,
               target_MNm=s.target)
    for idx, (tag, masks) in enumerate([('single', single), ('pair', pair)]):
        r = bounds(t, idx, a, b, v)
        q = local(masks, None, t, v, s.target)
        rec[tag + '_radius_pct'] = r
        rec[tag + '_precision'] = int(r <= 100 * TOL)
        rec[tag + '_coverage'] = q['coverage']
        rec[tag + '_joint'] = int(q['coverage'] and r <= 100 * TOL)
        rec[tag + '_all'] = q['every']
        rec[tag + '_good'] = q['all_accurate']
        rec[tag + '_error_pct'] = q['max_error_pct'] if q['every'] else np.nan
        assert rec[tag + '_joint'] <= q['all_accurate']
    out = compare(single, other, t, v, s.target, TOL, {})
    issued = out['available']
    assert issued == rec['single_all'] and rec['single_precision'] <= rec['pair_precision']
    assert rec['single_coverage'] >= rec['pair_coverage']
    err = out['projected_error_pct'] if issued else np.nan
    rec.update(contains=int(issued and out['single_contains']),
               projected_good=int(issued and err <= 100 * TOL + 1.e-10),
               projected_error_pct=err,
               projected_bound_pct=out['projected_bound_pct'] if issued else np.nan)
    if issued:
        assert abs(out['single_error_pct'] - rec['single_error_pct']) < 1.e-10
        assert rec['contains'] <= min(rec['single_good'], rec['projected_good'])
    return rec


def partition(low, high, a, b):
    pts = np.unique(np.clip(np.r_[a, b, low, high], low, high))
    edges = np.r_[pts, (pts[1:] + pts[:-1]) / 2]
    return edges, (a <= edges[:, None]) & (edges[:, None] <= b)


def witness(sample, fields, v, e, floor, ref):
    s, signals, profiles, t = sample
    axes = [ref, 1 - ref]
    d, x, y = fields[axes], profiles[:, axes], signals[axes]
    a, b = x * ((1 - e) * (1 - d)) - floor, x * ((1 + e) * (1 + d)) + floor
    lo, hi = (1 - e) * y - floor, (1 + e) * y + floor
    (r, first), (u, extra) = [partition(lo[j], hi[j], a[:, j], b[:, j]) for j in (0, 1)]
    best = None
    for read, keep in zip(r, first):
        if not keep.any():
            continue
        l = t[keep].min() * (1 - v)
        h = t[keep].max() * (1 + v)
        if (h - l) / (h + l) > TOL:
            continue
        valid = extra[:, keep]
        q = valid.any(axis=1)
        one = midpoint(l, h)
        raw = np.full(len(u), one)
        left = np.where(valid, t[keep], np.inf).min(axis=1) * (1 - v)
        right = np.where(valid, t[keep], 0.).max(axis=1) * (1 + v)
        raw[q] = midpoint(left[q], right[q])
        lower, upper = h * (1 - TOL), l * (1 + TOL)
        estimate = np.clip(raw, lower, upper)
        errors = 100 * np.abs(estimate / s.target - 1)
        index = np.argmax(errors)
        if best is not None and best['projected_error_pct'] >= errors[index]:
            continue
        best = dict(event=s.event, station=s.station, b_m=s.b_m, ref_m=DEPTH[ref],
                    input_ref_MNm=y[0], input_other_MNm=y[1],
                    reading_ref_MNm=read, reading_other_MNm=u[index],
                    n_single=keep.sum(), n_pair=valid[index].sum(),
                    target_MNm=s.target, interval_min_MNm=l, interval_max_MNm=h,
                    fit_min_MNm=lower, fit_max_MNm=upper,
                    single_MNm=one, unprojected_MNm=raw[index],
                    estimate_MNm=estimate[index], contained=int(l <= s.target <= h),
                    single_min_truth_MNm=one / (1 + TOL), single_max_truth_MNm=one / (1 - TOL),
                    projected_min_truth_MNm=estimate[index] / (1 + TOL),
                    projected_max_truth_MNm=estimate[index] / (1 - TOL),
                    single_at_reading_pct=100 * abs(one / s.target - 1),
                    projected_error_pct=errors[index], bound_pct=100 * max(
                        estimate[index] / l - 1, 1 - estimate[index] / h))
        assert best['bound_pct'] <= 1 + 1.e-10
    return best


def sensitivity(folder, pilot):
    train, all_cases = inputs(pilot)
    cases = {k: x for k, x in all_cases.items() if x[0].group != 'development'}
    scenarios, by_event, results, evidence = [], [], [], []
    cache = {}
    for label, omit, fields, v, e, floor, ref in regimes(train, all_cases, pilot):
        meta = dict(rule=label, omitted=omit, ref_m=DEPTH[ref], e_ppm=e * 1.e6,
                    floor_Nm=floor * 1.e6, allowance_2p5=fields[0],
                    allowance_6=fields[1], allowance_target=v)
        settings = (*fields, v, e, floor, ref)
        if settings not in cache:
            cache[settings] = pd.DataFrame([evaluate(x, fields, v, e, floor, ref)
                                            for x in cases.values()])
        frame = cache[settings]
        groups = frame.groupby(EVENT)
        assert groups.size().eq(4).all()
        events = groups[list(COUNTS)].min()
        for field in ('single_radius_pct', 'pair_radius_pct', 'single_error_pct',
                      'pair_error_pct', 'projected_error_pct', 'projected_bound_pct'):
            events[field] = groups[field].max()
            if 'radius' not in field:
                events.loc[events['pair_all' if field.startswith('pair') else 'single_all'] == 0, field] = np.nan
        events = events.reset_index()
        single = events[events.single_all == 1]
        delta = single.single_error_pct - single.projected_error_pct
        info = dict(meta, events=len(events), **events[list(COUNTS)].sum().to_dict(),
                    improved=(delta > 1.e-10).sum(), equal=(abs(delta) <= 1.e-10).sum(),
                    worse=(delta < -1.e-10).sum(), median_single_pct=single.single_error_pct.median(),
                    median_projected_pct=single.projected_error_pct.median())
        results.append(frame.assign(**meta))
        by_event.append(events.assign(**meta))
        scenarios.append(info)
        if label == 'original':
            baseline = events
            allowance = v
        if not pilot and (label == 'original' or (label == 'reselected' and omit == 'SYZ')):
            for key, x in cases.items():
                if x[0].station == 'APPS':
                    point = witness(x, fields, v, e, floor, ref)
                    match = frame[(frame.event == key[0]) & (frame.b_m == key[1])].iloc[0]
                    assert match.single_all and abs(point['projected_error_pct'] - match.projected_error_pct) < 1.e-9
                    evidence.append({**meta, **point})
    if evidence:
        save(folder, 'target_intervals', evidence)
    save(folder, 'calibration_cases', pd.concat(results, ignore_index=True))
    save(folder, 'calibration_events', pd.concat(by_event, ignore_index=True))
    save(folder, 'calibration_summary', scenarios)
    if not pilot:
        kept = {r['omitted']: r for r in scenarios if r['rule'] in ('original', 'fixed')}
        changes = []
        for r in scenarios:
            if r['rule'] not in ('original', 'reselected'):
                continue
            key = r['omitted']
            fixed = kept[key]
            assert r['single_all'] == r['single_good']
            changes.append(dict(omitted=key, ref_m=r['ref_m'], floor_Nm=r['floor_Nm'],
                                inside=r['contains'], single=r['single_good'],
                                pair=r['pair_good'], projected=r['projected_good'],
                                fixed=fixed['projected_good']))
        assert len(changes) == len(kept) == 8
        save(folder, 'calibration_layouts', changes)
    prior = []
    for (event, depth), (s, signals, profiles, t) in cases.items():
        prior.append(dict(event=event, b_m=depth, station=s.station, group=s.group, target_MNm=s.target,
                          **unrestricted(t, allowance, s.target)))
    p = save(folder, 'head_only', prior)
    z = p.groupby(EVENT).agg(dict(radius_pct='max', precision='min', covered='min', enclosed='min',
                                 minimax_pct='max', midpoint_profile_pct='max')).reset_index()
    matched = z.merge(baseline, on=EVENT, validate='1:1')
    assert len(matched) == (2 if pilot else 50)
    assert (matched.precision <= matched.single_precision).all()
    save(folder, 'information_by_event', matched)
    if not pilot:
        subsets = [('all', matched), ('single', matched[matched.single_all == 1]),
                   ('shared', matched[(matched.single_all == 1) & (matched.pair_all == 1)])]
        summary = []
        for name, s in subsets:
            vals = dict(subset=name, events=len(s), precision=s.precision.sum(),
                        coverage=s.covered.sum(), median_radius_pct=s.radius_pct.median(),
                        min_radius_pct=s.radius_pct.min(), max_radius_pct=s.radius_pct.max(),
                        median_minimax_pct=s.minimax_pct.median(),
                        minimax_pass=(s.minimax_pct <= 100 * TOL).sum(),
                        centre_pass=(s.midpoint_profile_pct <= 100 * TOL).sum(),
                        median_centre_pct=s.midpoint_profile_pct.median())
            for k in ('single', 'pair', 'projected'):
                if s[k + '_error_pct'].notna().all():
                    vals['median_' + k + '_pct'] = s[k + '_error_pct'].median()
            summary.append(vals)
        save(folder, 'information_summary', summary)


def shear_series(folder):
    sys.path.insert(0, str(source('Centrifuge')))
    import monopile as mp
    from collocation import boundary
    files = mp.midas_source.files()
    one, two = (mp.read(files[k]) for k in ('M1', 'M2'))
    pile = mp.Pile(one[0])
    z = one[2][2:]
    np.testing.assert_allclose(z[3:5], [.024, .030], rtol=0, atol=1.e-14)
    records = []
    for j, name in enumerate(mp.forces):
        raw = mp.surface(one[1], pile, 'section', j)
        for level in mp.levels:
            at, moments = mp.at(raw, one[3], raw[:, 6], level * pile.D / 100)
            force = at[4 + j]
            q = pile.datum(force, *at[6:8])
            params, _, _, _ = pile.fit(q, 'power')
            op, stiffness = pile.basis(params, 2 / 3, z / pile.L)
            model = op @ np.linalg.solve(stiffness, pile.force) * force * pile.L
            _, other = boundary(params, z, force, pile.EI, pile.GA, n=18)
            np.testing.assert_allclose(model, other, rtol=0., atol=2.e-9)
            _, comparison = mp.at(two[1], two[3], two[1][:, 4 + j], force)
            result = dict(force=name, level_pct=level, load_N=force)
            for label, m in [('M1', moments[2:]), ('M2', comparison[2:]), ('model', model)]:
                result.update({label + '_24_Nm': m[3], label + '_30_Nm': m[4],
                               label + '_N': (m[3] - m[4]) / (z[4] - z[3]),
                               label + '_tie_Nm': abs(m[3] - m[4]) / 2,
                               label + '_peak_Nm': abs(m).max(),
                               label + '_depth_mm': z[abs(m).argmax()] * 1000})
            result['peak_error_pct'] = 100 * (result['model_peak_Nm'] / result['M2_peak_Nm'] - 1)
            result['opposite'] = int(result['M2_N'] * result['model_N'] < 0)
            records.append(result)
    save(folder, 'shear_series', records)


def severity(folder):
    p = read(folder / 'pile_and_jacket.csv')
    d = p[p.group != 'development'].copy()
    assert len(d) == 50
    d['quartile'] = pd.qcut(d.pga_g, 4, labels=False) + 1
    groups = d.groupby('quartile')
    save(folder, 'amplitude_groups', groups.agg(
        events=('event', 'size'), stations=('station', 'nunique'), minimum_g=('pga_g', 'min'),
        maximum_g=('pga_g', 'max'), median_g=('pga_g', 'median'),
        median_change_pct=('pile_pct', 'median'), median_increment_MPa=('nominal_change_MPa', 'median')
    ).reset_index())
    save(folder, 'amplitude_events', d[['event', 'station', 'pga_g', 'quartile', 'pile_pct',
                                        'nominal_change_MPa']].sort_values('pga_g'))
    a = read(folder / 'screening_levels.csv')
    rows = []
    for title, indices in [('recorded', a.condition == 'recorded'),
                           ('scaled', a.condition == 'scaled'),
                           ('factor_le_5', (a.condition == 'scaled') & (a.factor <= 5))]:
        b = a[indices]
        h = b[b.crossing == 1]
        rows.append(dict(domain=title, cases=len(b), events=b.event.nunique(),
                         excluded=len(b) - b.retain.sum(), crossings=len(h),
                         events_with_crossing=h.event.nunique(), median_factor=h.factor.median()))
    save(folder, 'screening_counts', rows)


def test():
    simple = unrestricted(np.array([.99, 1., 1.01]), 0., 1.)
    assert simple['covered'] and simple['enclosed'] and abs(simple['radius_pct'] - 1.) < 1.e-12
    assert simple['minimax_pct'] < .02
    gap = unrestricted(np.array([1., 1.1, 1.3]), .001, 1.2)
    assert gap['enclosed'] and not gap['covered'] and not gap['precision']
    t = np.array([.99, 1., 1.08])
    a = np.array([[1., 2.], [1.1, 2.], [1.2, 2.2]])
    b = a + [.13, .04]
    assert abs(bounds(t, 0, a, b, 0.) - 100 * .08 / 2.08) < 1.e-12
    assert abs(bounds(t, 1, a, b, 0.) - 100 * .01 / 1.99) < 1.e-12
    r, states = partition(1.1, 1.3, a[:, 0], b[:, 0])
    assert r.min() == 1.1 and r.max() == 1.3 and np.max(states.sum(axis=1)) == 2
    assert abs(midpoint(1., 1.1) - 2.2 / 2.1) < 1.e-14


def run(folder, pilot):
    test()
    shear_series(folder)
    severity(folder)
    sensitivity(folder, pilot)
