from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.linalg import expm
from sensing import interval_states, operator, TOL
from inputs import data, parameters, source, save

SPACING = .25
EPSILON = 1.e-8


@lru_cache(maxsize=1)
def states():
    props = parameters()
    flex, shear = props['EI_MN_m2'], props['GA_s_MN']
    profiles = data('Inference', 'layers', 'input')
    from mechanics import propag
    k = profiles[['k1', 'k2', 'k3']].to_numpy()
    b = profiles.interface_m.to_numpy()
    n = len(k)
    count = round(65 / SPACING)
    mat = np.stack([[propag(v, SPACING) for v in p] for p in k])
    idx = np.arange(n)
    cut = (b / SPACING).astype(int)
    dz = b - cut * SPACING
    mixed = np.array([propag(k[i, 2], SPACING - dz[i]) @ propag(k[i, 1], dz[i])
                      for i in range(n)])
    operators = np.empty((n, count, 4, 4))
    stiffness = np.zeros((n, count + 1, 2, 2))
    for j in range(count - 1, -1, -1):
        region = (j >= 2 / SPACING) + (j >= cut).astype(int)
        step = mat[idx, region]
        step[j == cut] = mixed[j == cut]
        operators[:, j] = step
        part = step[:, 2:] + stiffness[:, j + 1] @ step[:, :2]
        stiffness[:, j] = np.linalg.solve(part[:, :, 2:], part[:, :, :2])
    nodes = np.empty((n, count + 1, 4, 2))
    nodes[:, 0, :2] = np.eye(2)
    for j in range(count + 1):
        nodes[:, j, 2:] = -stiffness[:, j] @ nodes[:, j, :2]
        if j < count:
            nodes[:, j + 1, :2] = operators[:, j, :2] @ nodes[:, j]
    np.testing.assert_allclose(nodes[:, :, 3], operator(SPACING)[0], rtol=0, atol=1e-8)
    majorant = np.array([[0., 1., 1 / shear, 0.], [0., 0., 0., 1 / flex],
                         [k.max(), 0., 0., 0.], [0., 0., 1., 0.]])
    magnitudes = np.max(np.abs(nodes), axis=1)
    multiplier = k.max() * (expm(majorant * SPACING)[0] @ magnitudes)
    return nodes, multiplier, b, k


@lru_cache(maxsize=16)
def halves(level):
    from mechanics import propag
    _, _, b, k = states()
    h = SPACING / (2 ** level)
    steps = np.array([[propag(v, h) for v in p] for p in k])
    ds = b % h
    crossing = np.array([propag(p[2], h - d) @ propag(p[1], d) for p, d in zip(k, ds)])
    return steps, crossing


def max_norm(row, actions):
    x = row @ actions[:2]
    y = row @ actions[2:]
    return np.sqrt(np.max(x * x + y * y, axis=1))


def axial_peak(actions):
    nodes, multiplier, boundary, _ = states()
    size = np.hypot(actions[:2], actions[2:]).max(axis=1)
    curvature = multiplier @ size
    matrix = nodes[:, :, 3].reshape(-1, 2)
    sampled = np.empty(len(matrix))
    for i in range(0, len(matrix), 24000):
        sampled[i:i + 24000] = max_norm(matrix[i:i + 24000], actions)
    samples = sampled.reshape(nodes.shape[:2])
    best = samples.max(axis=1)
    coarse = best.copy()
    assert (best > 0).all()
    limit = curvature * SPACING**2 / 8
    p, j = np.nonzero(np.maximum(samples[:, 1:], samples[:, :-1]) +
                      limit[:, None] > best[:, None] * (1 + EPSILON))
    first = nodes[p, j]
    low, high, left = samples[p, j], samples[p, j + 1], j * SPACING
    level = 0
    while len(p):
        level += 1
        assert level <= 16
        h = SPACING / (2 ** level)
        steps, crossing = halves(level)
        region = (left >= 2).astype(int) + (left >= boundary[p]).astype(int)
        full = steps[p, region]
        both = (left < boundary[p]) & (left + h > boundary[p])
        full[both] = crossing[p[both]]
        centre = full @ first
        value = max_norm(centre[:, 3], actions)
        np.maximum.at(best, p, value)
        floor = best[p] * (1 + EPSILON) - curvature[p] * h**2 / 8
        i = np.maximum(low, value) > floor
        j = np.maximum(value, high) > floor
        p = np.r_[p[i], p[j]]
        first = np.concatenate((first[i], centre[j]))
        left = np.r_[left[i], left[j] + h]
        low, high = np.r_[low[i], value[j]], np.r_[value[i], high[j]]
    return best, coarse, level


def bounds(t, matches, margin):
    order = np.argsort(t)
    eligible = matches[:, order]
    use = eligible.any(axis=1)
    if not use.any():
        return np.nan, np.nan
    smallest = t[order[eligible[use].argmax(axis=1)]]
    bottom, top = (1 - margin) * smallest, (1 + margin) * t[use]
    a = (top - (1 + EPSILON) * bottom) / (top + (1 + EPSILON) * bottom)
    b = ((1 + EPSILON) * top - bottom) / ((1 + EPSILON) * top + bottom)
    lo, hi = max(a), max(b)
    return lo, hi


def error_bounds(targets, eligible, margin, truth):
    i = [(x & -x).bit_length() - 1 for x in eligible]
    j = [x.bit_length() - 1 for x in eligible]
    low = (1 - margin) * targets[i]
    high = (1 + margin) * targets[j]
    assert np.all(high >= low)
    x = 2 * low * high / (low + high) / truth
    y = (1 + EPSILON) * x
    return 100 * max(0., 1 - y.min(), x.max() - 1), 100 * max(1 - x.min(), y.max() - 1)


def examine(job):
    event, rows, e, f, dy, v = job
    output = []
    with np.load(source('Inference') / 'input' / 'peaks' / (event + '.npz'),
                 allow_pickle=False) as archive:
        for depth, station, signals in rows:
            name = 'P25_' + str(depth)
            act = np.hstack([archive[name + '_head_' + str(pile)] for pile in (17, 18)])
            peaks, coarse, level = axial_peak(act)
            y = archive[name + '_moment'][0, [10, 24]]
            truth = archive[name + '_moment'][1:].max()
            order = np.argsort(peaks, kind='stable')
            low, high = y * (1 - e) - f, y * (1 + e) + f
            a = signals * (1 - dy) * (1 - e) - f
            b = signals * (1 + dy) * (1 + e) + f
            masks = [interval_states(a[:, j], b[:, j], low[j], high[j]) for j in range(2)]
            sorted_masks = [interval_states(a[order, j], b[order, j], low[j], high[j])
                            for j in range(2)]
            for layout, channels in [('6', [1]), ('2.5+6', [0, 1])]:
                shared = np.ones((len(peaks), len(peaks)), dtype=bool)
                inside = np.ones(len(peaks), dtype=bool)
                for j in channels:
                    feasible = b[:, j, None] >= a[:, j]
                    shared &= feasible & feasible.T
                    inside &= (a[:, j] <= high[j]) & (b[:, j] >= low[j])
                active = shared & inside[None, :] & inside[:, None]
                missing = 0 in masks[1] if len(channels) == 1 else any(
                    not i & j for i in masks[0] for j in masks[1])
                g1, g2 = bounds(peaks, shared, v)
                r1, r2 = bounds(peaks, active, v)
                check = int(g2 <= TOL) if g1 > TOL or g2 <= TOL else -1
                everywhere = 0 if missing or r1 > TOL else (1 if r2 <= TOL else -1)
                e0, e1 = np.nan, np.nan
                if everywhere == 1:
                    eligible = sorted_masks[1]
                    if len(channels) == 2:
                        eligible = {i & j for i in sorted_masks[0] for j in sorted_masks[1]}
                    assert 0 not in eligible
                    e0, e1 = error_bounds(peaks[order], eligible, v, truth)
                output.append(dict(event=event, station=station, b_m=depth, layout=layout,
                                   global_low_pct=100*g1, global_high_pct=100*g2,
                                   local_low_pct=100*r1, local_high_pct=100*r2,
                                   empty=int(missing), precision=check, every=everywhere,
                                   error_low_pct=e0, error_high_pct=e1, target_MNm=truth,
                                   levels=level, peak_increase_pct=100*max(peaks/coarse - 1)))
    return output


def refine(dest, pilot, workers):
    spec = data('Inference', 'common_tolerance').iloc[0]
    cal = data('Inference', 'allowances').set_index('depth_m')
    dy = cal.loc[[2.5, 6.], 'signal_margin'].to_numpy()
    v = cal.loc[6., 'target_margin']
    df = data('Inference', 'library')
    info = data('Inference', 'fixed_floor')
    events = info[info.group != 'development'].set_index('event').station.to_dict()
    jobs = []
    for event, g in df[df.mesh_m == .25].groupby('event'):
        if event not in events or (pilot and event not in ('1874833', '2026p336037')):
            continue
        rows = []
        for depth, vals in g.groupby('b_m'):
            signals = vals.sort_values('interface_m')[['d2p5', 'd6']].to_numpy()
            rows.append((int(depth), events[event], signals))
        jobs.append((event, rows, spec.e, spec.floor_Nm * 1e-6, dy, v))
    assert len(jobs) == (2 if pilot else 50)
    if workers == 1:
        result = list(map(examine, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            result = list(pool.map(examine, jobs))
    table = save(dest, 'axial_refinement', [row for group in result for row in group])
    assert len(table) == 8 * len(jobs)
    assert table.every.isin([0, 1]).all() and table.precision.isin([0, 1]).all()
    from paired import contrasts
    contrasts(dest, table, pilot)


if __name__ == '__main__':
    from pathlib import Path
    import sys
    refine(Path(sys.argv[1]), True, 1)
