from inputs import data, save, source, parameters
from scipy.linalg import expm
from scipy.optimize import root, brentq
import numpy as np
import importlib.util
import tempfile
import shutil
import sys


def frame_model():
    directory = source('Mechanics') / 'input'
    with tempfile.TemporaryDirectory() as space:
        folder = type(directory)(space)
        (folder / 'reference').mkdir()
        for item in (directory / 'reference').glob('*.csv'):
            shutil.copyfile(item, folder / 'reference' / item.name)
        name = 'verify_frame.py'
        shutil.copyfile(directory / 'stage1' / name, folder / name)
        spec = importlib.util.spec_from_file_location('stiffness', folder / name)
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
    return model


def impedances(ks, b, step, flex, shear):
    n = round(65 / step)
    z = np.arange(n + 1) * step
    layer = np.searchsorted([2., b], z[:-1], side='right')
    mats = [np.array([[0., 1., 1 / shear, 0.], [0., 0., 0., 1 / flex],
                      [k, 0., 0., 0.], [0., 0., -1., 0.]]) for k in ks]
    transfer = np.array([expm(a * step) for a in mats])[layer]
    head = np.zeros((n + 1, 2, 2))
    for i in range(n - 1, -1, -1):
        mat = transfer[i]
        r = mat[2:] + head[i + 1] @ mat[:2]
        head[i] = np.linalg.solve(r[:, 2:], r[:, :2])
    return head, z, transfer, [mats[j] for j in layer]


def pure_shear(ks, b, step, flex, shear):
    head, z, transfer, generators = impedances(ks, b, step, flex, shear)
    p = np.linalg.solve(head[0], [1., 0.])
    candidates = [(0., 0.)]
    for i, (mat, op) in enumerate(zip(transfer, generators)):
        a = np.r_[p, -head[i] @ p]
        end = mat @ a
        if a[2] * end[2] < 0:
            x = brentq(lambda h: (expm(h * op) @ a)[2], 0., step, xtol=1e-13)
            candidates.append((abs((expm(x * op) @ a)[3]), z[i] + x))
        candidates.append((abs(end[3]), z[i + 1]))
        p = end[:2]
        assert np.max(abs(end[2:] + head[i + 1] @ p)) < 1e-9
    return max(candidates), head[0]


def coupling(dest, pilot):
    props = parameters()
    flex, shear = props['EI_MN_m2'], props['GA_s_MN']
    seeds = data('Pile', 'layer_profiles', 'input/seeds')
    model = frame_model()
    frame = model.assemble(model.geom(True))
    records = []
    pairs = []
    for j in ([75, 80] if pilot else range(75, 81)):
        eta = j / 100
        scale, residual, _ = model.match_all(frame, eta)
        target = model.bndry(eta, *scale)[np.ix_([1, 3], [1, 3])] * 1e-6
        assert np.linalg.eigvalsh(target)[0] > 0 and max(abs(residual)) < 1e-8
        peaks = []
        for b in (5, 8):
            sel = seeds[seeds.boundary_m == b].sort_values('eta')
            kn = sel[['k1_MN_m2', 'k2_MN_m2', 'k3_MN_m2']].to_numpy()
            x0 = np.log(kn[0]) + (j - 75) * np.log(kn[1] / kn[0]) / 5

            def equations(x):
                matrix = impedances(np.exp(x), b, 1., flex, shear)[0][0]
                return (matrix / target - 1)[np.triu_indices(2)]

            sol = root(equations, x0, tol=1e-11)
            ks = np.exp(sol.x)
            assert np.all(np.diff(ks) > 0) and max(abs(equations(sol.x))) < 1e-9
            first, _ = pure_shear(ks, b, .25, flex, shear)
            (moment, depth), head = pure_shear(ks, b, .125, flex, shear)
            np.testing.assert_allclose(first, [moment, depth], atol=2e-9, rtol=0)
            err = np.max(abs(head / target - 1))
            assert err < 1e-8
            records.append(dict(eta=eta, b_m=b, K11_MN_m=target[0, 0],
                                K12_MN=target[0, 1], K22_MNm=target[1, 1],
                                k1_MN_m2=ks[0], k2_MN_m2=ks[1], k3_MN_m2=ks[2],
                                transition_residual=max(abs(residual)), head_residual=err,
                                M_max_MNm=moment, depth_m=depth))
            peaks.append(moment)
        pairs.append(dict(eta=eta, M5_MNm=peaks[0], M8_MNm=peaks[1],
                          contrast_pct=100 * (peaks[0] / peaks[1] - 1)))
    save(dest, 'coupling_profiles', records)
    save(dest, 'coupling_effect', pairs)


def adjacent(dest, pilot):
    sys.path.insert(0, str(source('Centrifuge')))
    import monopile as mp
    from collocation import boundary
    archive = mp.midas_source.files()
    one, two = (mp.read(archive[k]) for k in ('M1', 'M2'))
    assert (len(one[1]), len(two[1])) == (404, 413)
    pile = mp.Pile(one[0])
    z = one[2][2:]
    np.testing.assert_allclose(z[[3, 4]], [.024, .030], rtol=0, atol=1e-14)
    seed = data('Centrifuge', 'interpretation/peak_constraints')
    records = []
    for index, label in enumerate(mp.forces):
        raw = mp.surface(one[1], pile, 'section', index)
        start, first = mp.at(raw, one[3], raw[:, 6], .06 * pile.D)
        force = start[4 + index]
        _, second = mp.at(two[1], two[3], two[1][:, 4 + index], force)
        q = pile.datum(force, *start[6:8])
        observed = second[2:]
        peak = observed.max()
        ks = seed[seed.force == label][['k1', 'k2', 'k3']].to_numpy().ravel()
        assert len(ks) == 3
        length = pile.L

        def solve(x):
            k = np.exp(x)
            row, head = pile.basis(k, 2 / 3, z / length)
            u = np.linalg.solve(head, pile.force)
            return u / q - 1, (row @ u) * force * length

        def record(mode, m, parameters=None, surface_error=None):
            record = dict(force=label, load_N=force, fit=mode, peak_Nm=m.max(),
                          shift_pct=100 * (m.max() / peak - 1),
                          M24_Nm=m[3], M30_Nm=m[4], mean_shear_N=(m[3] - m[4]) / .006,
                          peak_depth_mm=round(1000 * z[np.argmax(m)]) if mode != 'tie' else None,
                          surface_residual=surface_error)
            if parameters is not None:
                record.update(dict(zip(('k1', 'k2', 'k3'), parameters)))
            records.append(record)

        record('M1', first[2:])
        record('M2', observed)
        levels = [-1., 0., 1.] if pilot else np.arange(-20, 21) / 20
        for shift in [None, *levels]:

            def residual(x):
                diff, moment = solve(x)
                goal = (moment[3] - moment[4]) if shift is None else moment.max() - peak * (1 + shift / 100)
                return np.r_[diff, goal / peak]

            res = root(residual, np.log(ks), tol=1e-11)
            fitted = np.exp(res.x)
            assert max(abs(residual(res.x))) < 1e-8 and np.all(np.diff(fitted) > 0)
            err, moments = solve(res.x)
            if shift is None:
                np.testing.assert_allclose(moments[3:5], moments.max(), rtol=0, atol=1e-8)
            uv, independent = boundary(fitted, z, force, pile.EI, pile.GA, n=18)
            np.testing.assert_allclose(independent, moments, atol=2e-9, rtol=0)
            np.testing.assert_allclose(uv, q * np.array([1., -1.]) * force *
                                       np.array([length**3, length**2]) / pile.EI, rtol=1e-8, atol=0)
            record('tie' if shift is None else 'equality' if shift == 0 else 'offset',
                   moments, fitted, max(abs(err)))
    save(dest, 'adjacent_moments', records)


if __name__ == '__main__':
    from pathlib import Path
    folder = Path(sys.argv[1])
    coupling(folder, True)
    adjacent(folder, True)
