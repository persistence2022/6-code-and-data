from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.optimize import brentq
import csv
import numpy as np
import pandas as pd
import boundary as bd


def equilibrate(b, k):
    dz = .125
    z = np.arange(521) * dz
    layers = np.searchsorted([2., b], z[:-1], side='right')
    steps = np.array([bd.forward(m, dz, 20) for m in k])
    a = steps[layers]
    left = np.arange(2080).reshape(520, 4)
    r = np.r_[np.repeat(left.ravel(), 4), np.arange(2080), 2080:2084]
    c = np.r_[np.repeat(left, 4, axis=0).ravel(), 4:2084, 2, 3, 2082, 2083]
    v = np.r_[-a.ravel(), np.ones(2084)]
    m = coo_matrix((v, (r, c)), shape=(2084, 2084)).tocsc()
    loads = np.zeros((2084, 2))
    loads[2080:2082] = -.001 * np.eye(2)
    x = spsolve(m, loads).reshape(521, 4, 2)
    error = np.max(np.abs(m @ x.reshape(-1, 2) - loads))
    assert error < 1.e-12
    return x, layers


def extrema(b, k, ref, section):
    x, layers = equilibrate(b, k)
    v, c = x[:, 3, :].T * 1000.
    delta = max(np.max(np.abs(val - section[col]) / np.max(np.abs(val))) for val, col in
                ((v, 'shear_factor_m'), (c, 'moment_factor')))
    assert delta < 1.e-8 and np.all(np.abs(c[1:]) < 1.)

    def at(z):
        i = min(519, int(8 * z))
        q = bd.forward(k[layers[i]], z - .125 * i, 20) @ x[i] * 1000.
        return q[3], -q[2]

    def ratio_gradient(z):
        (a, d), (du, dw) = at(z)
        return du * (np.sign(a) - d) + a * dw

    def moment_gradient(z):
        return at(z)[1] @ [1., 2.]

    def solve(index, fn):
        return brentq(fn, (index - 1) * .125, (index + 1) * .125,
                      xtol=2.e-14, rtol=2.e-14)

    prop = np.abs(v[1:]) / (1. - np.sign(v[1:]) * c[1:])
    depth = solve(1 + np.argmax(prop), ratio_gradient)
    a, d = at(depth)[0]
    critical = abs(a) / (1. - np.sign(a) * d)
    assert ref.arm_low_m - 1.e-8 <= critical <= ref.arm_high_m + 1.e-8
    assert abs(abs(a + critical * d) - critical) < 1.e-11
    assert np.max(np.abs(v + critical * c)) <= critical + 1.e-8
    z = solve(1 + np.argmax((v + 2. * c)[1:]), moment_gradient)
    local = abs(at(z)[0] @ [1., 2.])
    peak = max(2., local)
    assert ref.peak_low_MNm - 1.e-8 <= peak <= ref.peak_high_MNm + 1.e-8
    assert ref.head_controls == int(local <= 2.)
    assert np.max(abs(v + 2. * c)) <= peak + 1.e-9
    return critical, depth, peak, z if local > 2. else 0., local, z, delta


def solve_all(path, source):
    ref = bd.p.parent / 'production/results/main/profiles.csv'
    table = pd.read_csv(source / 'critical_arms.csv')
    bounds = table[table.steps_m_inv == 1024].set_index(['family', 'b_m'])
    assert len(bounds) == 26 and bounds.index.is_unique
    section = pd.read_csv(source / 'sections.csv').set_index(['family', 'b_m']).sort_index()
    rows = []
    for r in sorted(bd.readcsv(ref), key=lambda v: (int(v['family']), float(v['interface_m']))):
        fam, b = int(r['family']), float(r['interface_m'])
        side = section.loc[(fam, b)]
        assert np.array_equal(side.z_m, np.arange(521) / 8)
        k = [float(r[f]) for f in ['k1', 'k2', 'k3']]
        rows.append([fam, b, *extrema(b, k, bounds.loc[(fam, b)], side)])
    assert len(rows) == 26
    with path.open('w', encoding='utf-8', newline='') as fp:
        out = csv.writer(fp)
        out.writerow(['family', 'b_m', 'critical_arm_m', 'contact_m', 'peak_MNm',
                      'governing_m', 'positive_crest_MNm', 'positive_crest_m', 'relative_difference'])
        out.writerows(rows)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(bd.G) or not __debug__:
        p.error('Use a new destination outside the source tree and enable assertions')
    solve_all(a.out, a.source)
