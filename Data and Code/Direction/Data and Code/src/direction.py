from base import *
import math, transient
import angular_envelope as ae
import time_enclosure as te
paths = [IN, ROOT / 'external/dates', ROOT / 'external/new']

def records(pilot=False):
    rows = []
    for folder in paths:
        a = table(folder / 'selection.csv')
        for x in a[a['filter'] == 'retained'].sort_values('date').itertuples():
            if not pilot or x.event in CFG['pilot']:
                rows.append((folder, x._asdict()))
    assert len(rows) == (4 if pilot else 59)
    return rows

def inputs(item):
    root, r = item
    from types import SimpleNamespace
    q = SimpleNamespace(**r)
    m, g = read_motion(q, root)
    raw = gzip.decompress((root / 'motions' / (q.event + '.csv.gz')).read_bytes())
    assert hashlib.sha256(raw).hexdigest() == m['sha256']
    header = raw[:1000].decode('utf8', 'ignore').splitlines()
    h1, h2 = header[5].split(',')[-2:]
    a, b = [float(c.split(':')[-1]) for c in (h1, h2)]
    sig = math.sin(math.radians(a - b))
    assert abs(abs(sig) - 1) < 1e-12
    sgn = 1 if sig > 0 else -1
    t = pd.read_csv(io.BytesIO(raw), comment='#', float_precision='round_trip')
    g2 = t['Horizontal 2'].to_numpy(float)
    assert np.isfinite(g2).all() and g2.shape == g.shape and np.any(g2)
    g2 = sgn * g2
    peak = max(np.hypot(g, g2))
    m.update(h1=h1, h2=h2, az1=a, az2=b, relative_sign=sgn, h2_peak_ms2=max(abs(g2)), vector_peak_ms2=peak)
    return (m, g, g2)

def reduce_block(u, v, best, i0, n, ns, all_direct):
    x = u[:, 0]
    y = u[:, 1]
    a = v[:, 0]
    b = v[:, 1]
    xx = x * x + y * y
    yy = a * a + b * b
    peak0 = xx.max()
    peak90 = yy.max()
    check = 0.0
    if all_direct:
        t = np.deg2rad(31.37)
        check = ((x * math.cos(t) + a * math.sin(t)) ** 2 + (y * math.cos(t) + b * math.sin(t)) ** 2).max()
    z = xx + yy
    rc = np.empty((0, 6))
    scale = max(best, z.max())
    if not scale > 0:
        return (rc, best, [peak0, peak90, check])
    if z.max() > best:
        ii = np.flatnonzero(z.ravel() >= z.max() * 0.9)
        sampling = ii[::max(1, len(ii) // 40)]
        p = xx.ravel()[sampling]
        q = yy.ravel()[sampling]
        cross = x.ravel()[sampling] * a.ravel()[sampling] + y.ravel()[sampling] * b.ravel()[sampling]
        mat = np.column_stack([0.5 * (p + q), 0.5 * (p - q), cross])
        _, best = ae.lower_and_keep(mat, best)
    keep = np.nonzero(z >= best - 1e-12 * scale)
    if len(keep[0]):
        xc, yc = (xx[keep], yy[keep])
        cov = x[keep] * a[keep] + y[keep] * b[keep]
        rc = np.column_stack([0.5 * (xc + yc), 0.5 * (xc - yc), cov, 16 + keep[0], keep[1] / ns, i0 + keep[2]])
        rc, best = ae.lower_and_keep(rc, best)
    return (rc, best, [peak0, peak90, check])

def direct(f, g, k, dt, theta):
    a = f['F']
    w = f['om']
    Q = transient.modal(g * math.cos(theta) - k * math.sin(theta), dt, w, a[:, 0], CFG['damping'])
    Q += transient.modal(g * math.sin(theta) + k * math.cos(theta), dt, w, a[:, 1], CFG['damping'])
    t = np.linalg.norm(f['meas'][0] @ Q, axis=0).max()
    p = 0.0
    for i in range(0, len(g), 2048):
        u = Q[:, i:i + 2048]
        b = (f['mom'] @ u).reshape(3, 2, -1, u.shape[1])
        p = max(p, (b[:, 0] ** 2 + b[:, 1] ** 2).max())
    return (t, math.sqrt(p))

def compute(f, data, ns, check):
    m, g1, g2 = data
    g, dt = transient.ground(g1, m['dt_s'], 1, CFG['tail_s'])
    k, _ = transient.ground(g2, m['dt_s'], 1, CFG['tail_s'])
    w = f['om']
    x, y = f['F'].T[:2]
    n = len(g)
    u = transient.modal(g, dt, w, np.ones_like(w), CFG['damping'])
    v = transient.modal(k, dt, w, np.ones_like(w), CFG['damping'])
    dn = []
    bn = []
    lower = lowerD = 0.0
    brute = np.zeros(3)
    t_mat = f['meas'][0]
    mom = f['mom']
    nd = 65 * ns + 1
    assert mom.shape == (3 * 2 * nd, len(w))
    step = 2048
    blocks = [(float(abs(u[:, i:i + step]).max() + abs(v[:, i:i + step]).max()), i) for i in range(0, n, step)]
    for _, i in sorted(blocks, reverse=True):
        sl = slice(i, i + step)
        U = x[:, None] * u[:, sl] + y[:, None] * v[:, sl]
        V = y[:, None] * u[:, sl] - x[:, None] * v[:, sl]
        nc = U.shape[1]
        d = ae.coefs(t_mat @ U, t_mat @ V)
        if np.any(d):
            mat = np.column_stack([d, np.full(nc, -1), np.zeros(nc), np.arange(i, i + nc)])
            d, lowerD = ae.lower_and_keep(mat, lowerD)
            if len(d):
                dn.append(d)
        pu = (mom @ U).reshape(3, 2, nd, nc)
        pv = (mom @ V).reshape(3, 2, nd, nc)
        b, lower, actual = reduce_block(pu, pv, lower, i, n, ns, check)
        np.maximum(brute, actual, out=brute)
        if len(b):
            bn.append(b)
    del u, v
    summaries = []
    res = []
    for name, seq, lb in [('drift', dn, lowerD), ('moment', bn, lower)]:
        q = np.vstack(seq)
        rows, _ = ae.lower_and_keep(q, lb)
        grid, win = ae.build(rows)
        res.append((grid, win))
        a = np.unique(np.r_[grid, np.arange(180) * np.pi / 90])
        err = 0.0
        for i in range(0, len(a), 90):
            ind = a[i:i + 90]
            s = ae.values(q[:, None, :3], ind).max(0)
            err = max(err, abs(s / ae.eval2((grid, win), ind) - 1).max())
        assert err < 1e-09
        summaries.append(dict(channel=name, rows=n if name == 'drift' else n * nd * 3, block_candidates=len(q), retained=len(rows), arcs=len(win), error=err))
    angle = np.deg2rad(31.37)
    pe = np.sqrt(ae.eval2(res[1], 2 * np.array([0.0, np.pi / 2, angle])))
    count = 3 if check else 2
    emax = abs(pe[:count] / np.sqrt(brute[:count]) - 1).max()
    assert emax < 1e-09, emax
    errs = None
    if check:
        td, bd = direct(f, g, k, dt, angle)
        errs = max(abs(math.sqrt(ae.eval2(res[0], 2 * angle)) / td - 1), abs(pe[2] / bd - 1))
        assert errs < 1e-08
    return dict(records=[(a.tolist(), b.tolist()) for a, b in res], audits=summaries, erp=emax, direct=errs, dt=dt, event=m['event'], station=m['station'], split=m['split'], ns=ns)

def solve(f, item, n):
    m, a, b = inputs(item)
    dt = m['dt_s']
    g = np.array([transient.ground(t, dt, 1, CFG['tail_s'])[0] for t in (a, b)]).T
    h = te.History(f['om'], CFG['damping'], f['F'], dt, g)
    t = f['meas'][0][None, :, :]
    p = f['mom'].reshape(3, 2, 65 * n + 1, -1).transpose(0, 2, 1, 3).reshape(-1, 2, len(f['om']))
    data = []
    for label, C in [('drift', t), ('moment', p)]:
        init, env, r = te.bound(C, h)
        data.append(dict(name=label, initial=[a.tolist() for a in init], envelope=[a.tolist() for a in env], details=dict(r, time_segments=h.n, channels=len(C), dt=dt)))
    return dict(event=m['event'], station=m['station'], split=m['split'], data=data)

def extract(u, v):
    seq = []
    meta = []
    h = []
    assert u['event'] == v['event'] and u['b'] == 5 and (v['b'] == 8)
    for item in (u, v):
        assert (item['nf'], item['ns'], item['cut']) == (u['nf'], u['ns'], u['cut'])
        for c in item['data']:
            tup = tuple(map(np.asarray, c['envelope']))
            seq.append(tup)
            meta.append(dict(b_m=item['b'], n_modes=item['meta']['nmode'], top_hz=item['meta']['fmax_Hz'], fraction_x=item['meta']['participation_X'], fraction_y=item['meta']['participation_Y'], eigen_error=item['meta']['eig_error'], channel=c['name'], real_rel=c.get('relerr', ''), direct_rel=c.get('direct', ''), **c['details']))
            if c['name'] == 'moment':
                r = tup[1]
                h.append(np.sqrt(np.max(r[:, 0] + np.hypot(r[:, 1], r[:, 2]))))
    ans, arcs = te.analyse(seq)
    separate = 100 * (h[0] / h[1] - 1)
    assert ans['M_min_pct_lo'] - 1e-08 <= separate <= ans['M_max_pct_hi'] + 1e-08
    ans.update(separate_pct=separate)
    return (ans, arcs, meta)

def union(segments):
    ans = 0.0
    last = 0.0
    for l, r in sorted(segments):
        if r > last:
            ans += r - max(l, last)
            last = r
    return ans / 180.0

def overlay(cases):
    x = np.unique(np.concatenate([c[0] for c in cases]))
    assert x[0] == 0.0 and x[-1] == 180.0
    good = []
    bad = []
    bits = []
    for edges, ok in cases:
        assert edges[0] == 0.0 and edges[-1] == 180.0 and (np.diff(edges) > 0).all()
        assert len(edges) == len(ok) + 1 and np.isin(ok, [0, 1]).all()
        k = np.searchsorted(edges, x[:-1], side='right') - 1
        bits.append(ok[k])
        for a, b, right in zip(edges[:-1], edges[1:], ok):
            (good if right else bad).append((a, b))
    z = np.stack(bits, axis=1)
    w = np.diff(x) / 180
    m = z.sum(axis=1)
    full = w[m == len(cases)].sum()
    fail = w[m == 0].sum()
    mix = w[(m > 0) & (m < len(cases))].sum()
    np.testing.assert_allclose([full, fail, mix], [1.0 - union(bad), 1.0 - union(good), union(bad) + union(good) - 1.0], atol=2e-13, rtol=0)
    assert abs(full + fail + mix - 1.0) < 3e-13
    return (x, z, w, (full, fail, mix))

def enclose(t, cen, lower, upper):
    assert np.all(lower <= cen + 2e-10) and np.all(cen <= upper + 2e-10)
    assert (lower >= 0).all() and (upper <= 1).all()
    delta = np.maximum(upper - lower, 0.0).sum()
    p, q, m = t
    a = max(0.0, p - delta, 1.0 - (1.0 - lower).sum())
    b = min(1.0, p + delta, upper.min())
    c = max(0.0, q - delta, 1.0 - upper.sum())
    d = min(1.0, q + delta, 1.0 - lower.max())
    e = max(0.0, m - delta, 1.0 - b - d, lower.max() - upper.min())
    f = min(1.0, m + delta, 1.0 - a - c)
    vals = dict(uncertainty_pp=100 * delta)
    for name, k, l, h in [('pass', p, a, b), ('fail', q, c, d), ('change', m, e, f)]:
        assert l <= k + 2e-12 and h >= k - 2e-12
        vals[name + '_pct'] = 100 * min(1.0, max(0.0, k))
        vals[name + '_lo'] = 100 * max(0.0, min(k, l))
        vals[name + '_hi'] = 100 * min(1.0, max(k, h))
    return vals
