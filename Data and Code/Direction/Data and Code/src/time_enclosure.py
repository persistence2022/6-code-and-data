import math
import numpy as np
from scipy import signal
import angular_envelope as ae
TOL = 1e-07

def phis(z):
    em = np.expm1(z)
    small = abs(z) < 0.1
    safe = np.where(small, 1.0 + 0j, z)
    a = em / safe
    b = (em - z) / safe ** 2
    if small.any():
        w = z[small]
        p = np.full_like(w, 1 / math.factorial(16))
        for j in range(15, 1, -1):
            p = w * p + 1 / math.factorial(j)
        b[small] = p
        a[small] = 1.0 + w * p
    return (a, b)

def harmonics(A, B):
    a = np.einsum('ict,ict->it', A, A)
    b = np.einsum('ict,ict->it', B, B)
    c = np.einsum('ict,ict->it', A, B)
    return ((a + b) * 0.5, (a - b) * 0.5, c)

def upper(a, b, c):
    return a + np.sqrt(b * b + c * c)

def knots(A, B, lo):
    a, b, c = harmonics(A, B)
    mask = upper(a, b, c) >= lo * (1.0 - 2e-12)
    return np.column_stack([x[mask] for x in (a, b, c)])

def values(E, ix):
    return np.column_stack([v[ix] for v in E])

def active(p, q, err, lower, env):
    assert lower > 0 and len(err) == len(p) == len(q)
    if not len(err):
        return np.zeros(0, dtype=bool)
    beta = np.maximum(0.0, 1.0 - err / lower) ** 2
    keep = beta <= 0.0
    for n in (12,):
        centre = (np.arange(n) + 0.5) * (ae.twopi / n)
        w = 2 * math.sin(math.pi / (2 * n))
        winners = ae.choose(env, centre)[:, :3]
        possible = np.zeros(len(p), bool)
        for theta, r in zip(centre, winners):
            c = math.cos(theta)
            s = math.sin(theta)
            for x in [p, q]:
                b = x[:, 1] - beta * r[1]
                z = x[:, 2] - beta * r[2]
                diff = x[:, 0] - beta * r[0] + b * c + z * s
                possible |= diff + w * np.sqrt(b * b + z * z) >= -2e-11 * lower ** 2
        keep |= possible
    return keep

class History:

    def __init__(self, omega, zeta, forces, dt, g):
        self.dt = dt
        self.G = g
        self.n = len(g) - 1
        self.s = omega * (-zeta + 1j * math.sqrt(1.0 - zeta * zeta))
        self.wd = self.s.imag
        self.F = forces
        assert g.shape == (self.n + 1, 2) and forces.shape == (len(omega), 2)
        h = self.s * dt
        A, B = phis(h)
        r = np.exp(h)
        a = dt * (A - B)
        b = dt * B
        self.X = np.empty((2, len(h), self.n + 1), complex)
        self.X[:, :, 0] = 0.0
        for j in range(2):
            for k, v in enumerate(r):
                self.X[j, k, 1:] = signal.lfilter([1.0], [1.0, -v], a[k] * g[:-1, j] + b[k] * g[1:, j])

    def mix(self, x):
        u = -x[0].imag / self.wd[:, None]
        v = -x[1].imag / self.wd[:, None]
        a, b = self.F.T
        return (a[:, None] * u + b[:, None] * v, b[:, None] * u - a[:, None] * v)

    def at(self, i, den):
        first = i // den
        h = i % den * (self.dt / den)
        assert first.min() >= 0 and first.max() < self.n
        s = self.s[:, None]
        z = s * h
        a, b = phis(z)
        c = np.exp(z)
        tmp = []
        for j in range(2):
            f = self.G[first, j]
            v = (self.G[first + 1, j] - f) / self.dt
            tmp.append(c * self.X[j][:, first] + a * (h * f) + b * (h * h * v))
        return self.mix(tmp)

    def acceleration(self, lo, hi):
        s = self.s[:, None]
        t = self.wd[:, None]
        acc = []
        for j in range(2):
            x = self.X[j, :, lo:hi]
            g = self.G[lo:hi + 1, j]
            r = np.diff(g) / self.dt
            d = s * (s * x + g[:-1]) + r
            acc.append(np.minimum(abs(d) / t, abs(d.imag) / t + np.minimum(1.0 / t, self.dt) * abs(d.real)))
        return np.linalg.norm(self.F, axis=1)[:, None] * np.sqrt(acc[0] ** 2 + acc[1] ** 2)

def projected(C, U, V):
    rows = C.reshape(-1, C.shape[-1])
    shape = (len(C), 2, U.shape[1])
    return ((rows @ U).reshape(shape), (rows @ V).reshape(shape))

def midpoints(C, h, rows, t, den):
    ans = np.empty((len(t), 3))
    idx = np.argsort(t, kind='stable')
    for j in range(0, len(t), 4096):
        sel = idx[j:j + 4096]
        it, pos = np.unique(t[sel], return_inverse=True)
        U, V = h.at(it, den)
        z = C[rows[sel]]
        A = np.einsum('rci,ri->rc', z, U.T[pos])
        B = np.einsum('rci,ri->rc', z, V.T[pos])
        ans[sel] = np.c_[0.5 * ((A * A).sum(1) + (B * B).sum(1)), 0.5 * ((A * A).sum(1) - (B * B).sum(1)), (A * B).sum(1)]
    return ans

def merge(x, y=()):
    q = np.vstack((x, y)) if len(y) else x
    keep, low = ae.lower_and_keep(q)
    return (ae.build(keep), math.sqrt(max(low, 0.0)))

def hint(C, h):
    U, V = h.mix(h.X[:, :, ::8])
    rows = C[::max(1, len(C) // 100)]
    A, B = projected(rows, U, V)
    a, b, c = harmonics(A, B)
    top = upper(a, b, c)
    ii = np.unravel_index(np.argmax(top), top.shape)
    maxlow = (a - np.sqrt(b * b + c * c)).max()
    mask = top >= max(0.8 * top[ii], maxlow * (1.0 - 1e-10))
    r = values((a, b, c), mask)
    env, low = merge(r)
    if not low > 0:
        raise ArithmeticError('Insufficient directional lower bound')
    return (env, low)

def coarse(C, h):
    first, low = hint(C, h)
    points = [first[1]]
    weights = np.linalg.norm(C, axis=1)
    candidate = []
    n = 0
    startlow = low
    emax = 0.0
    for i in range(0, h.n, 1024):
        stop = min(h.n, i + 1024)
        cnt = stop - i
        U, V = h.mix(h.X[:, :, i:stop + 1])
        a, b, c = harmonics(*projected(C, U, V))
        z = upper(a, b, c)
        pick = z >= low ** 2 * (1.0 - 1e-11)
        if pick.any():
            r, lb = ae.lower_and_keep(values((a, b, c), pick), low ** 2)
            if len(r):
                points.append(r)
            low = max(low, np.sqrt(lb))
        y = h.acceleration(i, stop)
        gmax = np.maximum.reduceat(y, np.arange(0, cnt, 32), axis=1)
        E = weights @ gmax * (h.dt * h.dt / 8) * (1 + 1e-11)
        emax = max(emax, np.max(E) / low)
        gap = np.maximum(0, low * (1.0 - 1e-11) - E)
        flag = np.maximum(z[:, :-1], z[:, 1:]) >= np.repeat(gap * gap, 32, axis=1)[:, :cnt]
        x, k = np.nonzero(flag)
        if not len(k):
            continue
        err = E[x, k // 32]
        ix = err > low * TOL
        x = x[ix]
        k = k[ix]
        err = err[ix]
        if not len(k):
            continue
        l = values((a, b, c), (x, k))
        r = values((a, b, c), (x, k + 1))
        best, _ = merge(np.vstack(points))
        keep = active(l, r, err, low, best)
        if keep.any():
            candidate.append((x[keep], k[keep] + i, err[keep], l[keep], r[keep]))
        n += len(k)
    env, low = merge(np.vstack(points))
    if candidate:
        pool = tuple((np.concatenate(t, axis=0) for t in zip(*candidate)))
    else:
        pool = (np.array([], int), np.array([], int), np.empty(0), np.empty((0, 3)), np.empty((0, 3)))
    return (env, low, pool, dict(initial=n, first_lower=startlow, max_initial_rel=emax, lower=low))

def bound(C, h):
    assert C.ndim == 3 and C.shape[1] == 2
    env, low, pool, diag = coarse(C, h)
    initial = env
    x, k, err, L, R = pool
    levels = []
    den = 1
    while len(k):
        test = (err > low * TOL) & active(L, R, err, low, env)
        if not test.any():
            break
        x, k, err, L, R = (s[test] for s in (x, k, err, L, R))
        levels.append(len(k))
        den *= 2
        if den > 2 ** 22:
            raise OverflowError('Interpolation tolerance')
        M = midpoints(C, h, x, 2 * k + 1, den)
        env, b = merge(env[1], M)
        low = max(b, low)
        x = np.tile(x, 2)
        k = np.r_[2 * k, 2 * k + 1]
        err = np.tile(err * 0.25, 2)
        L, R = (np.vstack([L, M]), np.vstack([M, R]))
    diag.update(added=sum(levels), levels=len(levels), max_div=den, arcs=len(env[1]), base_arcs=len(initial[1]))
    return (initial, env, diag)

def scale(p, mult):
    return (p[0], p[1] * mult ** 2)

def analyse(seq):
    a, c, b, d = seq
    mid, arcs = ae.analyse(a, b, c, d)
    low, _ = ae.analyse(a, scale(b, 1 + TOL), c, scale(d, 1 + TOL))
    high, _ = ae.analyse(scale(a, 1 + TOL), b, scale(c, 1 + TOL), d)
    assert low['M_min_pct'] > 0 and max(low['D_max_abs_pct'], high['D_max_abs_pct']) < 1
    assert low['success_fraction'] <= mid['success_fraction'] + 1e-10 and high['success_fraction'] >= mid['success_fraction'] - 1e-10
    r = dict(mid)
    for k in ('D_min_pct', 'D_max_pct', 'M_min_pct', 'M_max_pct', 'success_fraction'):
        r[k + '_lo'] = low[k]
        r[k + '_hi'] = high[k]
    r.update(D_abs_upper=max(abs(low['D_min_pct']), abs(high['D_max_pct'])), state='all' if low['M_min_pct'] > 5 else 'partial' if high['M_min_pct'] <= 5 else 'unresolved')
    if r['state'] == 'partial':
        assert low['M_max_pct'] > 5
    for k in ['success_fraction', 'success_fraction_lo', 'success_fraction_hi']:
        r[k] = np.clip(r[k], 0.0, 1.0)
    return (r, arcs)

def test():
    from scipy.linalg import expm
    rng = np.random.default_rng(20261222)
    worst = 0.0
    checks = 0
    for k in range(14):
        dt = [0.005, 0.015, 0.025, 0.15][k % 4]
        om = np.array([1.0, 2.5, 23.0, 58.0, 74.0])
        zeta = 0.02
        n = 19
        g = rng.normal(size=(n, 2))
        h = History(om, zeta, rng.normal(size=(len(om), 2)), dt, g)
        if k < 2:
            for i, w in enumerate(om):
                H = np.array([[0.0, 1.0, 0.0, 0.0], [-w ** 2, -2 * zeta * w, -1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
                K = expm(H * dt)
                y = np.zeros(4)
                for j in range(n - 1):
                    y[2:] = [g[j, 0], (g[j + 1, 0] - g[j, 0]) / dt]
                    y = K @ y
                    assert abs(y[0] + h.X[0, i, j + 1].imag / h.wd[i]) < 1e-12
        C = rng.normal(size=(3, 2, len(om)))
        init, env, diag = bound(C, h)
        u, v = h.at(np.arange(256 * (n - 1)), 256)
        a, b = projected(C, u, v)
        A, B = projected(C, *h.mix(h.X))
        t = np.linspace(0, np.pi, 103)
        for r in t:
            x = np.cos(r) * a + np.sin(r) * b
            y = np.cos(r) * A + np.sin(r) * B
            m = max(np.linalg.norm(x, axis=1).max(), np.linalg.norm(y, axis=1).max())
            upper = np.sqrt(ae.eval2(env, 2 * r)) * (1 + TOL)
            assert m <= upper + 1e-11
            assert abs(np.linalg.norm(y, axis=1).max() / np.sqrt(ae.eval2(init, 2 * r)) - 1) < 1e-10
            worst = max(worst, m / upper)
            checks += 1
    print('Temporal checks', checks, 'largest dense peak / upper', worst, flush=True)
