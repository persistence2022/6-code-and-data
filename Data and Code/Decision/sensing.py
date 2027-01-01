import constrained
from inputs import data, source, save
import sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(source('Inference')))
from mechanics import operator, envelope

TOL = .01
CASES = ['event', 'mesh_m', 'b_m']


def interval_states(a, b, low, high):
    start, stop, active = {}, {}, 0
    for i, (left, right) in enumerate(zip(a, b)):
        if left > high or right < low:
            continue
        x, y = max(low, left), min(high, right)
        bit = 1 << i
        start[x] = start.get(x, 0) | bit
        stop[y] = stop.get(y, 0) | bit
    masks = set()
    for point in sorted(start.keys() | stop.keys() | {low, high}):
        active |= start.get(point, 0)
        masks.add(active)
        active &= ~stop.get(point, 0)
        if point < high:
            masks.add(active)
    return masks


def states(a, b, lo, hi, y):
    at, domains = [], []
    for j in (0, 1):
        m = interval_states(a[:, j], b[:, j], lo[j], hi[j])
        centre = sum(1 << int(i) for i in np.flatnonzero((a[:, j] <= y[j]) & (y[j] <= b[:, j])))
        assert centre in m
        at.append(centre)
        domains.append(m)
    shallow, deep = domains
    pair = {i & j for i in shallow for j in deep}
    switch = (pair - {0}) | {i for i in deep if any(i & j == 0 for j in shallow)}
    pm = at[0] & at[1]
    return {'6': (deep, at[1]), '2.5+6': (pair, pm),
            '2.5': (shallow, at[0]), 'fallback': (switch, pm or at[1])}


def local(masks, centre, t, margin, truth):
    left, right = t * (1 - margin), t * (1 + margin)
    support = sum(1 << int(i) for i in np.flatnonzero((left <= truth) & (truth <= right)))
    valid = 0 not in masks
    good = all(mask & support for mask in masks)
    sent = []
    radius = []
    centre_estimate = np.nan
    centre_radius = np.nan
    for mask in masks:
        if not mask:
            continue
        low = left[(mask & -mask).bit_length() - 1]
        high = right[mask.bit_length() - 1]
        r = (high - low) / (high + low)
        radius.append(r)
        if mask == centre:
            centre_radius = 100 * r
        if r <= TOL:
            estimate = 2 * low * high / (low + high)
            sent.append(estimate)
            if mask == centre:
                centre_estimate = estimate
    every = valid and len(sent) == len(masks)
    error = 100 * max(abs(min(sent) / truth - 1), abs(max(sent) / truth - 1)) if sent else np.nan
    good_issue = every and error <= 100 * TOL
    if every:
        lower = max(sent) / (1 + TOL)
        upper = min(sent) / (1 - TOL)
        assert good_issue == (lower <= truth <= upper)
    else:
        lower, upper = np.nan, np.nan
    return dict(coverage=int(good), empty=int(not valid), every=int(every),
                all_accurate=int(good_issue), max_error_pct=error,
                local_radius_pct=100 * max(radius) if radius else np.nan,
                allowable_truth_min_MNm=lower, allowable_truth_max_MNm=upper,
                centre_radius_pct=centre_radius, centre_estimate_MNm=centre_estimate,
                centre_error_pct=100 * abs(centre_estimate / truth - 1))


def extremes(t, order, overlap, a, b, lower, upper, axes, v):
    i = np.arange(len(t))
    j = np.argmax(overlap, axis=1)
    assert (j <= i).all()
    x, y = (1 + v) * t, (1 - v) * t[j]
    r = (x - y) / (x + y)
    n = np.argmax(r)
    left = np.maximum(a[n], a[j[n]])[axes]
    right = np.minimum(b[n], b[j[n]])[axes]
    assert (left <= right).all()
    inside = (np.maximum(left, lower[axes]) <= np.minimum(right, upper[axes])).all()
    return dict(precision=int(r[n] <= TOL), global_radius_pct=100 * r[n],
                profile_upper_m=5 + order[n] / 256, profile_lower_m=5 + order[j[n]] / 256,
                overlap_in_readings=int(inside),
                overlap_low_6_MNm=left[-1] if 1 in axes else np.nan,
                overlap_high_6_MNm=right[-1] if 1 in axes else np.nan)


def analyse(key, x, signals, t0, truth, step, e, f, margins, variants, optional):
    event, mesh, depth = key
    y = x.signal.to_numpy()[:2]
    order = np.argsort(t0, kind='stable')
    t = t0[order]
    a = (1 - e) * (1 - margins) * signals[order] - f
    b = (1 + e) * (1 + margins) * signals[order] + f
    low, high = (1 - e) * y - f, (1 + e) * y + f
    assert np.all(t > 0) and truth > 0 and len(order) == 769
    sets = states(a, b, low, high, y)
    cross = []
    for k in (0, 1):
        reaches = b[:, k, None] >= a[:, k]
        cross.append(reaches & reaches.T)
    axes = {'6': [1], '2.5+6': [0, 1], '2.5': [0]}
    overlaps = {'6': cross[1], '2.5': cross[0], '2.5+6': cross[0] & cross[1]}
    records = []
    for description, v in variants:
        meta = dict(event=event, station=x.station.iloc[0], group=x.group.iloc[0],
                    mesh_m=mesh, b_m=depth, step_m=step, allowance=description)
        use = constrained.compare(sets['6'][0], sets['2.5'][0], t, v, truth, TOL, meta)
        optional.append(use)
        evaluated = {}
        for layout, (masks, centre) in sets.items():
            values = local(masks, centre, t, v, truth)
            info = dict(event=event, station=x.station.iloc[0], group=x.group.iloc[0],
                        mesh_m=mesh, b_m=depth, step_m=step, layout=layout,
                        allowance=description, target_margin=v, target_MNm=truth,
                        lower_6_MNm=low[1], upper_6_MNm=high[1])
            if layout != 'fallback':
                values.update(extremes(t, order, overlaps[layout], a, b, low, high, axes[layout], v))
                values['joint'] = int(values['precision'] and values['coverage'])
                assert not values['joint'] or values['all_accurate']
            evaluated[layout] = values
            records.append({**info, **values})
        d = evaluated['6']
        p = evaluated['2.5+6']
        assert p['precision'] >= d['precision'] and p['coverage'] <= d['coverage']
        assert evaluated['fallback']['every'] >= d['every'] == use['available']
        if d['every']:
            np.testing.assert_allclose([use['single_error_pct'], use['switch_error_pct']],
                                       [d['max_error_pct'], evaluated['fallback']['max_error_pct']],
                                       rtol=0, atol=1e-10)
        u, w = d['centre_estimate_MNm'], p['centre_estimate_MNm']
        if np.isfinite(u) and np.isfinite(w):
            assert p['centre_radius_pct'] <= d['centre_radius_pct'] + 1e-11
            identity = (w - u) * (w + u - 2 * truth) / truth**2
            np.testing.assert_allclose(identity, (w / truth - 1)**2 - (u / truth - 1)**2,
                                       rtol=1e-7, atol=1e-16)
    return records


def fine_peaks(job):
    event, depths = job
    array, residual = operator(.25)
    assert residual < 1e-8 and array.shape == (769, 261, 2)
    by_depth = {}
    with np.load(source('Inference') / 'input' / 'peaks' / (event + '.npz'),
                 allow_pickle=False) as archive:
        for depth in depths:
            label = 'P25_' + str(int(depth))
            measured = archive[label + '_moment']
            assert measured.shape == (3, 261)
            recovered = np.zeros(array.shape[:2])
            for pile in (17, 18):
                history = archive[label + '_head_' + str(pile)]
                section = envelope(history, array)[0]
                at = [0, 51, 179, 350, 689, 768]
                matrix = array[at].reshape(-1, 2)
                direct = np.hypot(matrix @ history[:2], matrix @ history[2:]).max(axis=1)
                np.testing.assert_allclose(direct, section[at].ravel(), rtol=1e-9,
                                           atol=1e-12 * direct.max())
                np.maximum(recovered, section, out=recovered)
            by_depth[depth] = (measured[0, [10, 24]], measured[1:, ::2].max(),
                               measured[1:].max(), recovered[:, ::2].max(axis=1),
                               recovered.max(axis=1))
    return event, by_depth


def sensing(dest, pilot, workers):
    domain = data('Inference', 'fixed_floor')
    cal = domain.query("group == 'development' and mesh_m == .5 and b_m in [5, 8]")
    assert cal.event.nunique() == 9
    screen = data('Inference', 'common_tolerance').iloc[0]
    e, f = screen.e, screen.floor_Nm / 1e6
    v = cal.bias_t.max()
    margins = cal.groupby('depth_m').bias_x.max().reindex([2.5, 6.]).to_numpy()
    np.testing.assert_allclose(f, e * .1 * cal.reference.median(), atol=0, rtol=1e-12)
    if pilot:
        domain = domain[(domain.group == 'development') | domain.event.isin(['1874833', '2026p336037'])]
    cases = {key: val.sort_values('depth_m') for key, val in domain.groupby(CASES)}
    jobs = [(event, sorted(val.b_m.unique())) for event, val in
            domain[domain.mesh_m == .25].groupby('event')]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            fine = dict(pool.map(fine_peaks, jobs))
    else:
        fine = dict(map(fine_peaks, jobs))
    library = data('Inference', 'library').groupby(CASES)
    adjusted = []
    resolution = []
    for (event, mesh, b), group in cases.items():
        if mesh != .25:
            continue
        y, base, ref, common, dense = fine[event][b]
        sample = library.get_group((event, mesh, b)).sort_values('interface_m')
        np.testing.assert_allclose(common, sample.target, rtol=1e-8, atol=0)
        np.testing.assert_allclose(y, group.signal.to_numpy()[:2], rtol=1e-12, atol=0)
        np.testing.assert_allclose([base, ref], [group.target.iloc[0], group.finer_target.iloc[0]],
                                   atol=0, rtol=1e-12)
        generator = round((b - 5) * 256)
        ratio = ref / dense[generator] - 1
        if group.group.iloc[0] == 'development' and b in (5, 8):
            adjusted.append(abs(ratio))
        resolution.append(dict(event=event, b_m=b, group=group.group.iloc[0],
                               truth_increase_pct=100 * (ref / base - 1),
                               candidate_increase_pct=100 * max(dense / common - 1),
                               bias_at_generator_pct=100 * abs(ratio)))
    assert len(adjusted) == 18
    records = []
    optional = []
    for key, group in cases.items():
        if group.group.iloc[0] == 'development':
            continue
        event, mesh, b = key
        sample = library.get_group(key).sort_values('interface_m')
        np.testing.assert_array_equal(sample.interface_m, 5 + np.arange(769) / 256)
        signals = sample[['d2p5', 'd6']].to_numpy()
        common = sample.target.to_numpy()
        records.extend(analyse(key, group, signals, common, group.target.iloc[0],
                              .5, e, f, margins, [('fixed', v)], optional))
        if mesh == .25:
            _, _, ref, _, dense = fine[event][b]
            records.extend(analyse(key, group, signals, dense, ref, .25, e, f, margins,
                                  [('fixed', v), ('refit', max(adjusted))], optional))
    constrained.summarize(dest, optional)
    save(dest, 'sampling', resolution)
    cases = save(dest, 'readings', records)
    base = cases[(cases.step_m == .5) & (cases.layout != 'fallback')]
    keys = CASES + ['layout']
    prior = data('Inference', 'issued')
    joined = base.merge(prior[keys + ['every', 'every_good', 'any_empty', 'all_explained',
                                     'max_error_pct', 'max_radius_pct']],
                        on=keys, suffixes=('', '_direct'), validate='1:1')
    assert len(base) == len(joined) == (48 if pilot else 1200)
    for left, right in [('every', 'every_direct'), ('coverage', 'all_explained'),
                        ('all_accurate', 'every_good'), ('empty', 'any_empty'),
                        ('max_error_pct', 'max_error_pct_direct'), ('local_radius_pct', 'max_radius_pct')]:
        np.testing.assert_allclose(joined[left], joined[right], atol=1e-9, rtol=0, equal_nan=True)
    names = ['mesh_m', 'step_m', 'allowance', 'layout']
    event_keys = names + ['event', 'group', 'station']
    grouped = cases.groupby(event_keys)
    assert grouped.size().eq(4).all()
    events = grouped[['precision', 'coverage', 'joint', 'every', 'all_accurate']].min()
    events = events.join(grouped[['empty', 'max_error_pct']].max())
    events = events.join(grouped.centre_estimate_MNm.count().eq(4).astype(int).rename('centre_all'))
    events = events.join(grouped.centre_error_pct.max())
    events = save(dest, 'events', events.reset_index())
    totals = events.groupby(names)[['precision', 'coverage', 'joint', 'every',
                                    'all_accurate', 'centre_all']].sum(min_count=1)
    save(dest, 'layout_totals', totals.reset_index())


def test():
    constrained.test()
    assert interval_states(np.array([1., 2., 3.]), np.array([2., 3., 4.]), 2., 3.) == {2, 3, 6}
    assert interval_states(np.array([0., 2.]), np.array([1., 3.]), .9, 2.1) == {0, 1, 2}
    t = np.array([1., 1.1])
    assert not local({3}, 3, t, 0., 1.)['every']
    assert local({1, 2}, 1, t, 0., 1.)['every']
    assert not local({1, 2}, 1, t, 0., 1.)['all_accurate']
    assert local({1}, 1, t, .001, 1.)['all_accurate']
    assert not local({0}, 0, t, .001, 1.)['every']
    rng = np.random.default_rng(826)
    for _ in range(200):
        a = rng.integers(-2, 17, 9) * .125
        b = a + rng.integers(0, 8, len(a)) * .125
        points = np.arange(17) / 16
        directly = {sum(1 << i for i in range(len(a)) if a[i] <= p <= b[i]) for p in points}
        assert directly == interval_states(a, b, 0., 1.)


if __name__ == '__main__':
    test()
