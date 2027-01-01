from inputs import save
import numpy as np


def endpoints(mask):
    return ((mask & -mask).bit_length() - 1, mask.bit_length() - 1)


def estimates(lower, upper, sub_low, sub_high, tolerance):
    assert np.all((0 < lower) & (lower <= sub_low) & (sub_low <= sub_high) & (sub_high <= upper))
    single = 2 * lower * upper / (lower + upper)
    switch = 2 * sub_low * sub_high / (sub_low + sub_high)
    a = (1 - tolerance) * upper
    b = (1 + tolerance) * lower
    assert np.all(a <= b * (1 + 1e-14))
    projected = np.clip(switch, a, b)
    return single, switch, projected


def compare(deep, shallow, t, v, target, tolerance, meta):
    left, right = t * (1 - v), t * (1 + v)
    assert (np.diff(t) >= 0).all() and t[0] > 0 and 0 <= v < 1
    available = True
    domain = set()
    for mask in deep:
        if not mask:
            available = False
            continue
        i, j = endpoints(mask)
        if (right[j] - left[i]) / (right[j] + left[i]) > tolerance:
            available = False
            continue
        for pair in {mask & m for m in shallow}:
            k, h = endpoints(pair or mask)
            domain.add((i, j, k, h))
    rec = {**meta, 'available': int(available), 'any_output': int(bool(domain))}
    if not domain:
        return rec
    i, j, k, h = np.array(sorted(domain), dtype=int).T
    lo, hi, ll, hh = left[i], right[j], left[k], right[h]
    s, u, p = estimates(lo, hi, ll, hh, tolerance)
    paired_loss = lambda x: np.maximum(x / ll - 1, 1 - x / hh)
    assert np.all(paired_loss(p) <= paired_loss(s) + 2e-14)
    rec['adjusted'] = int(np.any(abs(u / p - 1) > 1e-12))
    rec['max_shift_pct'] = 100 * np.max(np.abs(p / u - 1))
    rec['single_contains'] = int(np.all((lo <= target) & (hi >= target)))
    for name, values in [('single', s), ('switch', u), ('projected', p)]:
        cert = np.max(np.maximum(values / lo - 1, 1 - values / hi))
        err = np.max(np.abs(values / target - 1))
        rec[name + '_bound_pct'] = 100 * cert
        rec[name + '_error_pct'] = 100 * err
        if name != 'switch':
            assert cert <= tolerance + 2e-14
            if rec['single_contains']:
                assert err <= tolerance + 2e-14
    return rec


def summarize(folder, records):
    cases = save(folder, 'constrained_cases', records)
    grouping = ['mesh_m', 'step_m', 'allowance', 'event', 'station', 'group']
    groups = cases.groupby(grouping)
    assert groups.size().eq(4).all()
    events = groups[['available']].min()
    detail = ['adjusted', 'max_shift_pct', 'single_bound_pct', 'switch_bound_pct',
              'projected_bound_pct', 'single_error_pct', 'switch_error_pct', 'projected_error_pct']
    worst = groups[detail].max()
    worst.loc[events.available == 0, :] = np.nan
    events = events.join(worst).reset_index()
    save(folder, 'constrained_events', events)
    summary = []
    for key, group in events.groupby(grouping[:3]):
        complete = group.loc[group.available == 1]
        for rule in ('single', 'switch', 'projected'):
            delta = complete.single_error_pct - complete[rule + '_error_pct']
            losses = complete[rule + '_bound_pct']
            summary.append(dict(zip(grouping[:3], key)) | dict(
                rule=rule, total_events=len(group), complete_events=len(complete),
                stations=complete.station.nunique(), improved=int((delta > 1e-10).sum()),
                equal=int((abs(delta) <= 1e-10).sum()), worse=int((delta < -1e-10).sum()),
                median_error_pct=complete[rule + '_error_pct'].median(),
                largest_error_pct=complete[rule + '_error_pct'].max(),
                median_reduction_pp=delta.median(), largest_bound_pct=losses.max(),
                over_limit=int((losses > 1 + 1e-10).sum())))
    save(folder, 'constrained_summary', summary)
    return events


def test():
    rng = np.random.default_rng(266)
    t = 10. ** rng.uniform(-4., 3., size=1000)
    u = t * rng.uniform(1, 1.01 / .99, size=len(t))
    sub = np.sort(rng.uniform(size=(2, len(t))), axis=0) * (u - t) + t
    _, q, z = estimates(t, u, sub[0], sub[1], .01)
    assert np.max(abs(z / t - 1)) <= .01 + 5e-15
    assert np.max(abs(z / u - 1)) <= .01 + 5e-15
    assert np.any(q > z) and np.any(q < z)
    d = compare({3}, {0, 2}, np.array([1., 1.018]), 0., 1., .01, {})
    assert d['available'] and d['adjusted'] and d['switch_bound_pct'] > 1.7
    assert np.isclose(d['projected_bound_pct'], 1.)
    d = compare({3}, {1}, np.array([1., 1.1]), 0., 1., .01, {})
    assert not d['available'] and not d['any_output']
    d = compare({0, 2}, {0}, np.array([1., 1.]), 0., 1.1, .01, {})
    assert not d['available'] and d['any_output'] and not d['adjusted']
    assert d['projected_error_pct'] > 1.
