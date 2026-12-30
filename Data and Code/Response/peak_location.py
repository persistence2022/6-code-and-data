from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares

data = Path(__file__).resolve().parents[1] / 'Centrifuge' / 'Data and Code'
sys.path.insert(0, str(data))
import monopile as mp


def values(pile, k, q, z):
    r = np.r_[q, -pile.force]
    for i in range(3):
        h = min(max(z - i / 3., 0.), 1. / 3.)
        if h > 0.:
            r = pile.layer(k[i], h) @ r
    return r


def maximum(pile, k, q, steps):
    h = 1. / (3 * steps)
    zmax = 0.
    state = np.r_[q, -pile.force]
    peak = abs(state[3])
    for j, kj in enumerate(k):
        mat = pile.matrix(kj)
        move = pile.layer(kj, h)
        bound = np.linalg.norm(mat, np.inf)
        for i in range(steps):
            z = j / 3. + i * h
            end = move @ state
            if abs(end[3]) > peak:
                peak, zmax = abs(end[3]), z + h
            e = np.linalg.norm(state, np.inf) * np.exp(bound * h)
            if max(abs(state[3]), abs(end[3])) + (kj * e * h**2 / 8.) >= peak:
                assert abs(state[0]) > (1. + pile.mu) * e * h
                if state[2] * end[2] < 0.:
                    def at(x):
                        return pile.layer(kj, x) @ state
                    root = brentq(lambda x: at(x)[2], 0., h, xtol=1.e-15)
                    if abs(at(root)[3]) > peak:
                        peak, zmax = abs(at(root)[3]), z + root
            state = end
    assert np.max(np.abs(state[2:])) < 1.e-8
    return zmax, peak


def fit(pile, q, force, target, kind):
    def err(vec):
        k = np.exp(vec[:3])
        pos = vec[3] if kind == 'continuous' else 1 / 3
        r = values(pile, k, q, pos)
        u = values(pile, k, q, 1.)[2:]
        z = np.r_[u, r[3] * force * pile.L / target - 1.]
        return np.r_[z, r[2]] if kind == 'continuous' else z
    models = []
    for k0 in ([2.,12.,17.], [1.,9.,23.]):
        x0 = np.log(k0)
        lo, hi = [-12.]*3, [14.]*3
        if kind == 'continuous':
            x0 = np.r_[x0, .33]
            lo.append(.21)
            hi.append(.55)
        f = least_squares(err, x0, bounds=(lo,hi), xtol=1.e-14, ftol=1.e-14, gtol=1.e-14)
        assert f.success and abs(f.fun).max() < 1.e-10
        k = np.exp(f.x[:3])
        assert np.all(np.diff(k) > 0)
        models.append(k)
    np.testing.assert_allclose(*models, rtol=1.e-9, atol=1.e-10)
    k = models[0]
    np.testing.assert_allclose(pile.head(k, 2/3) @ q, pile.force, rtol=1.e-10, atol=1.e-11)
    zmax, peak = maximum(pile, k, q, 256)
    np.testing.assert_allclose([zmax, peak], maximum(pile, k, q, 512), rtol=1.e-10, atol=1.e-11)
    if kind == 'continuous':
        np.testing.assert_allclose(peak * force * pile.L, target, rtol=1.e-10)
    return k, zmax, peak


def run(dest):
    dest.mkdir(parents=True, exist_ok=True)
    files = mp.midas_source.files()
    a, b = (mp.read(files[key]) for key in ('M1', 'M2'))
    p = mp.Pile(a[0])
    lengths = a[2][2:]
    assert np.allclose(lengths, b[2][2:]) and len(lengths) == 14
    rows, profiles = [], []
    for j, name in enumerate(('LoadCell','SG')):
        u = mp.surface(a[1], p, 'section', j)
        m, orig = mp.at(u, a[3], u[:,6], .06*p.D)
        force = m[4+j]
        r, y = mp.at(b[1], b[3], b[1][:,4+j], force)
        q = p.datum(force, *m[6:8])
        y = y[2:]
        yr = np.max(np.abs(y))
        for kind in ('sampled','continuous'):
            k, pos, peak = fit(p, q, force, yr, kind)
            op, _ = p.basis(k, 2./3., lengths / p.L)
            pred = (op @ q) * force * p.L
            if kind == 'sampled':
                np.testing.assert_allclose(max(abs(pred)), yr, rtol=1.e-10)
            def depth(vec):
                return lengths[np.argmax(abs(vec))]*1000.
            def V(vec):
                return (vec[3]-vec[4])/(lengths[4]-lengths[3])
            rows.append(dict(force=name, constraint=kind, load_N=force, target_Nm=yr,
                             measured_mm=depth(y), sampled_mm=depth(pred), continuous_mm=pos*p.L*1000,
                             sampled_Nm=max(abs(pred)), continuous_Nm=peak*p.L*force,
                             measured_shear_N=V(y), fitted_shear_N=V(pred),
                             k1_scaled=k[0], k2_scaled=k[1], k3_scaled=k[2]))
            for z, observed, value in zip(lengths, y, pred):
                profiles.append(dict(force=name, constraint=kind, depth_mm=z*1.e3,
                                     measured_Nm=observed, fitted_Nm=value))
    pd.DataFrame(rows).to_csv(dest / 'maxima.csv',index=False,float_format='%.17g')
    pd.DataFrame(profiles).to_csv(dest / 'profiles.csv',index=False,float_format='%.17g')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
