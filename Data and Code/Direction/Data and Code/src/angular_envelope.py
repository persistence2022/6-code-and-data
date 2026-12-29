import math
import numpy as np
twopi = 2.0 * math.pi

def values(q, t):
    return q[..., 0] + q[..., 1] * np.cos(t) + q[..., 2] * np.sin(t)

def lower_and_keep(m, prior=0.0):
    if len(m) == 0:
        return (m, prior)
    amp = np.hypot(m[:, 1], m[:, 2])
    scale = max(float((m[:, 0] + amp).max()), float(prior))
    tol = 512 * np.finfo(float).eps * scale
    low = max(prior, float((m[:, 0] - amp).max()) - tol, 0.0)
    m = m[m[:, 0] + amp >= low - tol]
    for divisions in [8, 32, 128, 512, 2048]:
        if len(m) < 5:
            break
        w = 2 * math.sin(math.pi / (2 * divisions))
        keep = np.zeros(len(m), dtype=bool)
        lower = np.inf
        for theta in (np.arange(divisions) + 0.5) * (twopi / divisions):
            c, s = (math.cos(theta), math.sin(theta))
            d = m[:, 0] + m[:, 1] * c + m[:, 2] * s
            j = d.argmax()
            lower = min(lower, d[j] - w * math.hypot(m[j, 1], m[j, 2]))
            gap = d[j] - d
            keep |= gap <= tol + w * np.hypot(m[:, 1] - m[j, 1], m[:, 2] - m[j, 2])
        low = max(low, float(lower) - tol)
        m = m[keep]
        if len(m) < 30:
            break
    return (m, low)

def coefs(p, q):
    aa = (p * p).sum(axis=-2)
    bb = (q * q).sum(axis=-2)
    return np.column_stack([((aa + bb) * 0.5).ravel(), ((aa - bb) * 0.5).ravel(), (p * q).sum(axis=-2).ravel()])

def zeros(q, l, r):
    a, b, c = q[:3]
    d = math.hypot(b, c)
    if d == 0 or abs(a) > d:
        return []
    p = math.atan2(c, b)
    w = math.acos(max(-1.0, min(1.0, -a / d)))
    return sorted({z for z in ((p + w) % twopi, (p - w) % twopi) if l < z < r})

def clean(knots):
    k = np.unique(np.r_[0.0, knots, twopi])
    keep = np.r_[True, np.diff(k) > 8e-14]
    keep[-1] = True
    k = k[keep]
    if k[-1] - k[-2] < 8e-14:
        k = np.r_[k[:-2], twopi]
    return k

def choose(p, t):
    return p[1][np.searchsorted(p[0][1:], t, side='right').clip(max=len(p[1]) - 1)]

def join(p, q):
    ab = clean(np.r_[p[0], q[0]])
    centres = (ab[1:] + ab[:-1]) * 0.5
    u = choose(p, centres)
    v = choose(q, centres)
    extra = []
    for i, d in enumerate(u - v):
        extra.extend(zeros(d, ab[i], ab[i + 1]))
    if extra:
        ab = clean(np.r_[ab, extra])
    centres = (ab[1:] + ab[:-1]) * 0.5
    u = choose(p, centres)
    v = choose(q, centres)
    best = np.where((values(u, centres) >= values(v, centres))[:, None], u, v)
    keep = np.r_[True, np.any(best[1:] != best[:-1], axis=1)]
    return (np.r_[ab[:-1][keep], twopi], best[keep])

def build(rows):
    assert len(rows) and np.isfinite(rows).all()
    n = len(rows)
    if n == 1:
        return (np.array([0.0, twopi]), rows)
    return join(build(rows[:n // 2]), build(rows[n // 2:]))

def eval2(env, t):
    return values(choose(env, np.asarray(t)), t)

def ratio(A, B, t):
    return 100 * (np.sqrt(eval2(A, t) / eval2(B, t)) - 1)

def arcs(A, B, limit):
    ab = clean(np.r_[A[0], B[0]])
    mid = (ab[:-1] + ab[1:]) * 0.5
    x = choose(A, mid)
    y = choose(B, mid)
    points = []
    th = []
    for lo, hi, u, v in zip(ab[:-1], ab[1:], x, y):
        a, b, c = u[:3]
        d, e, f = v[:3]
        points.extend(zeros([c * e - b * f, c * d - a * f, a * e - b * d], lo, hi))
        for k in [1 - limit, 1 + limit]:
            th.extend(zeros(u - k * k * v, lo, hi))
    t = clean(np.r_[ab, points])
    z = ratio(A, B, t)
    assert np.isfinite(z).all()
    res = dict(min_pct=z.min(), max_pct=z.max(), min_deg=np.rad2deg(t[z.argmin()]) / 2, max_deg=np.rad2deg(t[z.argmax()]) / 2, min_abs_pct=0.0 if z.min() <= 0 <= z.max() else abs(z).min(), max_abs_pct=abs(z).max(), n_extrema=len(t), n_crossing=len(th))
    return (res, clean(np.r_[ab, th]))

def analyse(a, b, c, d):
    dr, D = arcs(a, b, 0.01)
    mo, P = arcs(c, d, 0.05)
    ab = clean(np.r_[D, P])
    theta = 0.5 * (ab[1:] + ab[:-1])
    L = ratio(a, b, theta)
    M = ratio(c, d, theta)
    ok = (abs(L) <= 1.0) & (abs(M) > 5.0)
    width = np.diff(ab)
    frac = width[ok].sum() / twopi
    full = bool(dr['max_abs_pct'] <= 1 and mo['min_abs_pct'] > 5)
    if full:
        assert abs(frac - 1) < 1e-11
    marked = np.r_[True, ok[1:] != ok[:-1]]
    t = np.r_[ab[:-1][marked], ab[-1]]
    intervals = np.column_stack([np.rad2deg(t[:-1]) / 2, np.rad2deg(t[1:]) / 2, ok[marked]])
    out = {'D_' + k: v for k, v in dr.items()}
    out.update({'M_' + k: v for k, v in mo.items()})
    out.update(success_fraction=frac, all_angles=int(full), any_open_arc=int(frac > 1e-13), n_arcs=len(t) - 1)
    angle = np.arange(3600) * twopi / 3600
    u, v = (ratio(a, b, angle), ratio(c, d, angle))
    assert min(u) >= dr['min_pct'] - 1e-08 and max(u) <= dr['max_pct'] + 1e-08
    assert min(v) >= mo['min_pct'] - 1e-08 and max(v) <= mo['max_pct'] + 1e-08
    frac_grid = np.mean((abs(u) <= 1.0) & (abs(v) > 5.0))
    out.update(grid_fraction=frac_grid, grid_error=abs(frac_grid - frac), grid_extreme_gap_pp=max(abs(min(v) - mo['min_pct']), abs(max(v) - mo['max_pct']), abs(min(u) - dr['min_pct']), abs(max(u) - dr['max_pct'])))
    assert abs(frac_grid - frac) <= (len(ab) + 1) / len(angle)
    return (out, intervals)

def test():
    rng = np.random.default_rng(20261222)
    count = 0
    worst = 0.0
    for j in range(40):
        data = []
        for i in range(4):
            r = 30 + 5 * j
            p = rng.normal(size=(r, 2, 1))
            q = rng.normal(size=(r, 2, 1))
            mat = coefs(p, q)
            t = np.linspace(0, twopi, 501)
            x = values(mat[:, None, :], t)
            y = ((p * np.cos(0.5 * t) + q * np.sin(0.5 * t)) ** 2).sum(axis=1)
            np.testing.assert_allclose(x, y, rtol=1e-11, atol=1e-12)
            trimmed, low = lower_and_keep(np.c_[mat, np.arange(len(mat))])
            env = build(trimmed)
            ans = x.max(axis=0)
            diff = abs(eval2(env, t) - ans).max()
            assert diff < 1e-10 and min(ans) >= low - 1e-10
            count += len(t)
            worst = max(worst, diff)
            data.append(env)
        analyse(*data)
    m = build(np.array([[1.0, 0.2, 0.0]]))
    n = build(np.array([[1.0, 0.0, 0.0]]))
    result, steps = analyse(n, n, m, n)
    expected = 1 - (math.acos((0.95 ** 2 - 1) / 0.2) - math.acos((1.05 ** 2 - 1) / 0.2)) / math.pi
    assert abs(result['success_fraction'] - expected) < 1e-12
    a = np.array([[2.0, 0.0, 0.0], [1.0, 0.0, 1.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.2]])
    b = build(a)
    np.testing.assert_allclose(eval2(b, t), values(a[:, None], t).max(axis=0), atol=1e-12)
    print('Analytic fraction', expected, 'direct angle tests', count, 'maximum absolute discrepancy', worst)
