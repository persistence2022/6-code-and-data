from pathlib import Path
import argparse
import csv
import numpy as np
from scipy.linalg import expm

base = Path(__file__).resolve().parent.parent / 'Pile' / 'Data and Code'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save(path, values):
    with path.open('w', encoding='utf-8', newline='') as stream:
        w = csv.DictWriter(stream, list(values[0]))
        w.writeheader()
        w.writerows(values)


def parameters():
    root = base / 'results' / 'certificate' / 'all'
    ref = {int(r['family']): r for r in read(root / 'constants.csv')}
    entries = read(root / 'inclusion.csv')
    assert len(entries) == 26
    for row in entries:
        family = int(row['family'])
        b = float(row['b_m'])
        k = np.array([(int(row[q + '_lo']) + int(row[q + '_hi'])) / (2 ** 305)
                      for q in ('k1', 'k2', 'k3')])
        v = ref[family]
        x, y, z = [float(v[key]) for key in ('K11', 'K12', 'K22')]
        yield family, b, k, float(v['EI_MNm2']), float(v['shear_MN']), np.array([[x, y], [y, z]])


def transfers(k, flex, shear):
    a = np.zeros((3, 4, 4))
    a[:, 0, 1] = 1.
    a[:, 0, 2] = 1000. / shear
    a[:, 1, 3] = 1000. / flex
    a[:, 2, 0] = k / 1000.
    a[:, 3, 2] = -1.
    return a


def states(b, a, n):
    assert n >= 8 and n & (n - 1) == 0
    block = n // 4
    mesh = np.arange(260) / 4
    level = np.searchsorted([2., b], mesh, side='right')
    back = np.stack([expm(-v * .25) for v in a])
    p = np.zeros((261, 2, 2))
    d = np.empty_like(p[:-1])
    for j in range(259, -1, -1):
        u = back[level[j]]
        d[j] = np.linalg.inv(u[:2, :2] + u[:2, 2:] @ p[j + 1])
        p[j] = (u[2:, :2] + u[2:, 2:] @ p[j + 1]) @ d[j]
    q = np.empty_like(p)
    q[0] = np.linalg.solve(p[0], -.001 * np.eye(2))
    for j in range(260):
        q[j + 1] = d[j] @ q[j]
    endpoints = np.concatenate([q, p @ q], axis=1)
    inside = np.empty((260, block, 4, 2))
    for mat, i in zip(a, range(3)):
        steps = np.eye(4)[None]
        while len(steps) < block:
            steps = np.concatenate([steps, expm(mat * len(steps) / n) @ steps])
        sel = np.flatnonzero(level == i)
        inside[sel] = steps[None] @ endpoints[sel, None]
        np.testing.assert_allclose(expm(mat * .25) @ endpoints[sel], endpoints[sel + 1],
                                   rtol=1.e-11, atol=5.e-15)
    x = np.concatenate([inside.reshape(-1, 4, 2), endpoints[-1:]])
    return x, -1000. * p[0], np.repeat(level, block)


def arm(v, c):
    return np.abs(v) / (1. - np.sign(v) * c)


def evaluate(entry, n):
    family, b, k, flex, shear, expected = entry
    a = transfers(k, flex, shear)
    x, stiffness, layer = states(b, a, n)
    err = np.max(np.abs(stiffness / expected - 1.))
    assert err < 1.e-9
    v, c = 1000. * x[:, 3].T
    np.testing.assert_allclose([v[0], c[0]], [0., -1.], atol=2.e-13, rtol=0.)
    v[0], c[0] = 0., -1.
    step = 1. / n
    head = n // 8
    norm = np.linalg.norm(a, np.inf, axis=(1, 2))
    q0 = x[0]
    change = np.expm1(norm[0] / 8) * np.max(np.abs(q0), axis=0)
    assert q0[0, 0] - change[0] > 0. and q0[0, 1] + change[1] < 0.
    max_u = np.abs(q0[0]) + change
    assert k[0] * max_u[0] / 8 < 1. and k[0] * max_u[1] / 128 < 1.
    h = np.max(np.abs(x[:-1]), axis=1)
    db = np.expm1(norm[layer, None] * step) * h
    delta = k[layer, None] * (np.abs(x[:-1, 0]) + db) * (step ** 2 / 8.)
    pad = np.maximum(np.r_[delta[:1], delta], np.r_[delta, delta[-1:]])
    e1, e2 = pad[head:].T
    V, C = v[head:], c[head:]
    assert np.all(np.abs(C) + e2 < 1.)
    r = arm(V, C)
    j = int(np.argmax(r))
    lower = r[j]
    upper = max(np.max((t * V + e1) / (1. - t * C - e2)) for t in (-1., 1.))
    positive = ((V[:-1] - e1[:-1] > 0.) & (V[1:] - e1[1:] > 0.) &
                (C[:-1] + e2[:-1] < 0.) & (C[1:] + e2[1:] < 0.))
    invalid = ~positive
    excluded = np.r_[invalid, False] | np.r_[False, invalid]
    other = max(.125, *(np.max(((t * V + e1) / (1. - t * C - e2))[excluded])
                        for t in (-1., 1.)))
    assert other < lower
    assert upper >= lower > .125
    section = v + 2. * c
    peak = np.max(np.abs(section))
    ceiling = max(2., np.max(np.abs(section[head:]) + e1 + 2. * e2))
    assert peak - 1.e-13 <= ceiling and (lower > 2. or upper < 2.)
    assert (peak > 2. + 1.e-12) == (lower > 2.)
    label = dict(family=family, b_m=b, steps_m_inv=n)
    result = dict(**label, head_error=err, arm_low_m=lower, arm_high_m=upper,
                  other_upper_m=other, critical_node_m=(head + j) * step, peak_low_MNm=peak, peak_high_MNm=ceiling,
                  peak_node_m=int(np.argmax(np.abs(section))) * step, head_controls=int(upper < 2.))
    z = np.arange(len(x), dtype=float) * step
    values = np.column_stack([z, v, c, section])[::n // 8]
    return result, values


def run(out, example=False):
    out.mkdir(parents=True, exist_ok=False)
    bounds, readings = [], []
    for spec in sorted(parameters(), key=lambda row: row[:2]):
        family, b = spec[:2]
        if example and b not in (5., 8.):
            continue
        earlier = None
        for n in [256, 1024]:
            d, grid = evaluate(spec, n)
            if earlier:
                for kind, unit in [('arm', 'm'), ('peak', 'MNm')]:
                    lo, hi = [kind + side + unit for side in ('_low_', '_high_')]
                    assert d[lo] >= earlier[lo] - 1.e-10 and d[hi] <= earlier[hi] + 1.e-10
                    assert d[hi] - d[lo] < 1.e-5
                np.testing.assert_allclose(grid, cold, atol=1.e-10, rtol=1.e-10)
            bounds.append(d)
            earlier, cold = d, grid
        for depth, v, c, signed in grid:
            readings.append(dict(family=family, b_m=b, z_m=depth, shear_factor_m=v,
                                 moment_factor=c, signed_MNm=signed))
    assert len(bounds) == (8 if example else 52)
    save(out / 'critical_arms.csv', bounds)
    save(out / 'sections.csv', readings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('destination', type=Path)
    parser.add_argument('--example', action='store_true')
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.exists() or destination.is_relative_to(base.parents[1]) or not __debug__:
        parser.error('Use a new folder outside the source tree and enable assertions')
    run(destination, args.example)
