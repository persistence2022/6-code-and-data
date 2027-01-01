import numpy as np
from scipy.integrate import solve_bvp
from scipy.interpolate import PPoly
from inputs import parameters, save, data


def moments(profile, tolerance):
    p = parameters()
    b = profile.interface_m
    depth = np.array([0., 2., b, 65.])
    stiffness = (profile.k1, profile.k2, profile.k3)
    mat = np.zeros((24, 24))
    for j in range(6):
        layer = j % 3
        i = 4 * j
        mat[i:i + 4, i:i + 4] = np.diff(depth)[layer] * np.array([
            [0, 1, 1000 / p['GA_s_MN'], 0],
            [0, 0, 0, 1000 / p['EI_MN_m2']],
            [stiffness[layer] / 1000, 0, 0, 0],
            [0, 0, -1, 0]])

    def bc(a, b):
        first, last = a.reshape(2, 3, 4), b.reshape(2, 3, 4)
        head = first[:, 0, 2:] + np.eye(2)
        join = first[:, 1:] - last[:, :-1]
        return np.concatenate([head.ravel(), join.ravel(), last[:, -1, 2:].ravel()])

    grid = np.linspace(0, 1, 31)
    ans = solve_bvp(lambda x, y: mat @ y, bc, grid, np.zeros((24, len(grid))),
                    fun_jac=lambda x, y: np.repeat(mat[:, :, None], len(x), axis=2),
                    bc_tol=1.e-11, tol=tolerance, max_nodes=8000)
    assert ans.success and abs(bc(ans.y[:, 0], ans.y[:, -1])).max() <= 1.e-11
    return depth, ans.sol


def extrema(depth, state, arm):
    values = [(arm, 0.)]
    for j, (left, right) in enumerate(zip(depth, depth[1:])):
        i = 4 * j + 3
        polynomial = PPoly(state.c[:, :, i] + arm * state.c[:, :, i + 12],
                           state.x, extrapolate=False)
        zeros = polynomial.derivative().roots(extrapolate=False)
        t = np.r_[zeros[np.isfinite(zeros)], 0., 1.]
        values.extend(zip(abs(polynomial(t)), left + t * (right - left)))
    return max(values)


def run(folder, small):
    profiles = data('Pile', 'profiles', 'production/results/main')
    boxes = data('Response', 'critical_arms', 'results/head')
    bounds = boxes[boxes.steps_m_inv == 1024].set_index(['family', 'b_m'])
    if small:
        profiles = profiles[(profiles.family == 80) & profiles.interface_m.isin([5., 8.])]
    assert len(profiles) == (2 if small else 26)
    collection = []
    for item in profiles.sort_values(['family', 'interface_m']).itertuples():
        row = bounds.loc[item.family, item.interface_m]
        depth, state = moments(item, 2.e-8)
        detailed = item.interface_m in (5, 8)
        if detailed:
            _, check = moments(item, 1.e-9)
        for h in (1.95, 2., 2.05):
            p, z = extrema(depth, state, h)
            assert h < row.arm_low_m or h > row.arm_high_m
            if h > row.arm_high_m:
                assert p - h < 1.e-10 and z < 1.e-8
                p, z = h, 0.
            else:
                assert p > h and 0. < z < 65.
            if h == 2.:
                assert row.peak_low_MNm <= p <= row.peak_high_MNm
            if detailed:
                p2, z2 = extrema(depth, check, h)
                assert abs(p2 - p) < 1.e-9 and abs(z2 - z) < 1.e-6
            collection.append(dict(eta=item.family / 100, b_m=item.interface_m,
                                   shear_MN=1., moment_MNm=h, ratio_m=h,
                                   critical_low_m=row.arm_low_m, critical_high_m=row.arm_high_m,
                                   peak_MNm=p, depth_m=z, buried=int(h < row.arm_low_m)))
    table = save(folder, 'combined_loads', collection)
    top = table[(table.eta == .80) & table.b_m.isin([5, 8])]
    assert list(top.groupby('ratio_m').buried.sum()) == [2, 1, 0]
