import re
from base import *
import frame
from scipy.linalg import block_diag, solve
EXT=ROOT/'external'

def offsets():
    path = EXT / 'IEA-15-240-RWT_ElastoDyn_blade.dat'
    assert filehash(path) == json.loads((EXT / 'source.json').read_text())['sha256']
    t = np.loadtxt(io.StringIO('\n'.join(path.read_text().split('EdgStff')[-1].splitlines()[2:52])))
    assert t.shape == (50, 6) and t[0, 0] == 0.0 and (t[-1, 0] == 1.0)
    text = (REF / 'upstream/IEA-15-240-RWT-Jacket_ElastoDyn.dat').read_text()

    def get(n):
        return float(re.search('^\\s*(\\S+)\\s+' + re.escape(n) + '\\s', text, re.M).group(1))
    phi = np.deg2rad(get('ShftTilt'))
    cone = np.deg2rad(get('PreCone(1)'))
    axis = np.array([np.cos(phi), 0, np.sin(phi)])
    vertical = np.array([-np.sin(phi), 0.0, np.cos(phi)])
    hub = axis * get('OverHang') + np.array([0.0, 0.0, get('Twr2Shft')])
    R = get('HubRad')
    L = get('TipRad') - R

    def point(x):
        T = np.c_[np.eye(3), -frame.skew(x)]
        return T.T @ T
    A = get('YawBrMass') * point([0, 0, 0]) + get('HubMass') * point(hub)
    A += get('NacMass') * point([get(k) for k in ['NacCMxn', 'NacCMyn', 'NacCMzn']])
    A[3:, 3:] += np.outer(axis, axis) * get('HubIner')
    A[5, 5] += get('NacYIner')
    z, w = np.polynomial.legendre.leggauss(3)
    bm = 0.0
    for i in range(3):
        u = vertical * np.cos(2 * np.pi * i / 3) + np.array([0.0, 1.0, 0.0]) * np.sin(2 * np.pi * i / 3)
        for t0, t1 in zip(t[:-1], t[1:]):
            for s, ws in zip((z + 1) / 2, w / 2):
                station = t0 + s * (t1 - t0)
                mass = ws * station[3] * (t1[0] - t0[0]) * L
                x = station[0] * L
                y = hub + R * u + x * (np.cos(cone) * u + np.sin(cone) * axis)
                A += mass * point(y)
                bm += mass
    assert np.min(np.linalg.eigvalsh(A)) > 0
    return (A, bm / 3)

def inertial_extension(st):
    t, m = frame.topdata()
    n = len(t) - 1
    assert st.meta['nt'] == 1
    b = np.zeros((n + 1, n + 1))
    torsion = 0
    for i, (u, v) in enumerate(zip(t[:-1], t[1:])):
        L = HEIGHT * (v[0] - u[0])
        EI = (u[2] + v[2]) / 2
        b[i:i + 2, i:i + 2] += EI / L * np.array([[4, 2], [2, 4]])
        torsion += L / (2 * EI * 80.77 / 210.0)
    h = np.linalg.solve(b[1:, 1:], np.eye(n)[:, -1])
    k = np.diag([1 / h[-1], 1 / h[-1], 1 / torsion])
    Rt = st.R[frame.idx(st.top)]
    A, bmass = offsets()
    diff = A - np.diag([m, m, m, 0.0, 0.0, 0.0])
    q = np.c_[Rt, np.vstack((np.zeros((3, 3)), np.eye(3)))]
    ix = np.flatnonzero(np.max(abs(q), axis=0) > 0)
    st.K = block_diag(st.K, k)
    st.M = block_diag(st.M, np.zeros((3, 3)))
    st.M[np.ix_(ix, ix)] += q[:, ix].T @ diff @ q[:, ix]
    st.P = np.vstack([st.P, np.zeros((3, 3))]) + q.T @ diff[:, :3]
    check = abs(q[:3] @ np.r_[np.zeros((st.K.shape[0] - 3, 3)), np.eye(3)]).max()
    assert check < 1e-12
    R = np.zeros((st.R.shape[0], 3))
    for i in range(n):
        j = st.top - (n - 1) + i
        R[frame.idx(j)[3:6], :] = np.diag([h[i] / h[-1], h[i] / h[-1], sum((HEIGHT * (v[0] - u[0]) / ((u[2] + v[2]) * 80.77 / 210) for u, v in zip(t[:i + 1], t[1:i + 2]))) / torsion])
    st.R = np.c_[st.R, R]
    st.head = np.pad(st.head, [(0, 0), (0, 3)])
    st.meas = np.pad(st.meas, [(0, 0), (0, 0), (0, 3)])
    st.meta.update(blade_kg=bmass, top_kg=A[0, 0], active=len(st.K), zero_mass=st.meta['zero_mass'] - 3)
    st.meta['total_horiz_kg'] += A[0, 0] - m
    np.testing.assert_allclose(st.R[frame.idx(st.top)], q, atol=1e-12)
    return st

def wet(st):
    nf = st.meta['nf']
    d = 0
    growth = water = hydro = 0.0
    added = np.zeros(3)
    block = np.zeros((31 + len(frame.BAR) * (nf - 1), 3, 3))
    for nr, n1, n2, sec, _, _ in frame.BAR:
        D, t = frame.SECT[sec - 1, -2:]
        a = frame.POINT[n1 - 1]
        b = frame.POINT[n2 - 1]
        e = (b - a) / np.linalg.norm(b - a)
        unit = np.eye(3) - np.outer(e, e)
        shape = [n1 - 1] + list(range(31 + d, 31 + d + nf - 1)) + [n2 - 1]
        d += nf - 1
        for j in range(nf):
            x = a + (b - a) * j / nf
            dx = (b - a) / nf
            z = x[-1]
            de = dx[-1]
            cuts = sorted([0.0, 1.0] + [float((h - z) / de) for h in [-40.0, 0.0, 13.0] if de != 0 and 0 < (h - z) / de < 1])
            for xi, xj in zip(cuts, cuts[1:]):
                mid = (xi + xj) / 2
                z0 = z + mid * de
                dl = np.linalg.norm(dx) * (xj - xi)
                od = D + 0.1 if -40 <= z0 <= 13 else D
                mg = 1325 * dl * np.pi * (od ** 2 - D ** 2) / 4
                w = 1025 * dl * np.pi * (D - 2 * t) ** 2 / 4 if nr <= 15 and z0 < 0 else 0.0
                am = 0.2 * 1025 * dl * np.pi * od ** 2 / 4 if z0 < 0 else 0.0
                B = (mg + w) * np.eye(3) + am * unit
                block[shape[j]] += B * (1 - mid)
                block[shape[j + 1]] += B * mid
                water += w
                growth += mg
                hydro += am
                added += B.diagonal()
    for j, A in enumerate(block):
        q = st.R[frame.idx(j)[:3]]
        s = np.flatnonzero(np.max(abs(q), axis=0) > 0)
        if len(s):
            T = q[:, s]
            st.M[np.ix_(s, s)] += T.T @ A @ T
            st.P[s] += T.T @ A
    st.meta.update(growth_kg=growth, contained_kg=water, normal_coefficient_kg=hydro, added_x_kg=added[0], added_y_kg=added[1])
    st.meta['total_horiz_kg'] += added[1]
    return st

def create(model, level):
    st = frame.structure(model, nf=CFG['subframes'])
    if 'wet' in level:
        wet(st)
    if 'rotor' in level:
        inertial_extension(st)
    return st

def gravity_root(g0, vals):
    n, y, z = (vals[:, 0], vals[:, 1], vals[:, 2])
    xg, yg, zg = [g0[:, j, None] for j in range(3)]
    signed = abs(n) + np.hypot(y, z)
    ref = signed.max() / FY
    assert np.all(abs(xg) + np.hypot(yg, zg) < FY)
    c = n * n - y * y - z * z
    db = yg * y + zg * z
    best = 0.0
    loc = (-1, -1)
    for s in (-1, 1):
        B = FY - s * xg
        A = B ** 2 - yg ** 2 - zg ** 2
        p = B * s * n + db
        disc = p * p - A * c
        r = (p + np.sqrt(np.maximum(disc, 0))) / A
        r[(disc < 0) | (r * B - s * n < 0)] = 0.0
        k = np.unravel_index(np.argmax(r), r.shape)
        if r[k] > best:
            best = r[k]
            loc = k
    i, j = loc
    if best > 1e-12:
        v = g0[i] + vals[i, :, j] / best
        assert abs(abs(v[0]) + np.hypot(v[1], v[2]) - FY) < 1e-05
    return (best, loc, ref)
