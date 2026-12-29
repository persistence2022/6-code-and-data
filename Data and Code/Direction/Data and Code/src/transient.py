from scipy import signal, spatial
from base import *
import frame, pile

def weights(om, zeta, dt):
    wd = om * np.sqrt(1 - zeta * zeta)
    q = (-zeta * om + 1j * wd) * dt
    e = np.exp(q)
    a = dt * ((q - 1.0) * e + 1.0) / q ** 2
    b = dt * (np.expm1(q) - q) / q ** 2
    return (e, a, b, wd)

def modal(ag, dt, om, gamma, zeta):
    e, a, b, wd = weights(om, zeta, dt)
    q = np.empty((len(om), len(ag)))
    for j, (r, aa, bb, w, p) in enumerate(zip(e, a, b, wd, gamma)):
        b0 = bb.imag
        keep = (bb * r.conjugate()).imag
        const = -p / w
        q[j] = signal.lfilter([const * b0, const * (aa.imag - keep), -const * (aa * r.conjugate()).imag], [1.0, -2 * r.real, r.real ** 2 + r.imag ** 2], ag, zi=[-const * b0 * ag[0], const * keep * ag[0]])[0]
    return q

def ground(acc, dt, div, tail):
    g = np.pad(acc, (0, int(round(tail / dt)) + 1))
    if div > 1:
        g = np.interp(np.arange((len(g) - 1) * div + 1) / div, np.arange(len(g)), g)
    return (g, dt / div)

def hull(x):
    u, s, vt = np.linalg.svd(x.T, full_matrices=False)
    rank = sum(s > max(s) * 1e-13)
    if rank < x.shape[0]:
        return np.arange(x.shape[1])
    try:
        return spatial.ConvexHull(u[:, :rank]).vertices
    except spatial.QhullError:
        return np.arange(x.shape[1])

def recover_hist(head, fam, full=False):
    table = []
    depos = []
    ds = CFG['output_step_m']
    inds = []
    for ip in range(3):
        x = head[4 * ip:4 * ip + 4]
        ids = hull(x) if not full else np.arange(x.shape[1])
        inds.append(len(ids))
        v = x[:, ids]
        for b in (5, 6, 7, 8):
            mat = pile.operators(fam, b, ds)[:, 3, :]
            s = (mat @ v[:2]) ** 2 + (mat @ v[2:]) ** 2
            k = np.argmax(s, axis=1)
            pk = np.sqrt(s[np.arange(len(k)), k])
            j = int(pk.argmax())
            obidx = int(CFG['obs_depth_m'] / ds)
            table.append(dict(family=fam, b_m=b, head=16 + ip, peak_MNm=pk[j], depth_m=j * ds, peak_index=int(ids[k[j]]), obs_MNm=pk[obidx], vertices=len(ids)))
            depos.append(pk)
    return (table, np.vstack(depos))

def first(tvec, criterion, limit):
    z = np.flatnonzero(criterion >= limit)
    if not len(z):
        return (0, np.nan, -1, np.nan, np.nan)
    i = z[0]
    j = max(0, i - 1)
    return (1, tvec[i], i, criterion[j], criterion[i])

def member_tag(keys, s):
    i = int(s.argmax())
    m, e, sec, node = keys[i]
    return (i, int(m), int(e), int(node))

def transient(f, meta, acc, axis, zeta=0.02, div=1, tail=30, save=None, light=False, skiprecover=False):
    t0 = time.perf_counter()
    label = f['meta']['label']
    a = 'XY'.index(axis)
    name = meta['event']
    fam = 0 if label in ('Head', 'Fix') else int(label[1:3])
    ag, dt = ground(acc, meta['dt_s'], div, tail)
    pga = max(abs(acc)) / G
    n = len(ag)
    timevec = np.arange(n) * dt
    inc = CFG['block']
    nsec = len(f['keys'])
    nd = f['mom'].shape[0] // 6
    states = None
    resp = np.empty((7, n))
    head = np.empty((12, n))
    crit = np.empty(n)
    crit_id = np.empty(n, dtype=np.int32)
    secmax = np.zeros(nsec)
    sectime = np.zeros(nsec, dtype=int)
    secparts = np.zeros((nsec, 3))
    maxp = np.zeros((3, nd))
    tp = np.zeros((3, nd), int)
    mp_ts = np.zeros(n)
    critax = np.empty(n)
    critbend = np.empty(n)
    e, aa, bb, wd = weights(f['om'], zeta, dt)
    r0 = bb.imag
    r1 = (bb * np.conj(e)).imag
    scale = -f['F'][:, a] / wd
    B = np.c_[r0, aa.imag - r1, -(aa * np.conj(e)).imag] * scale[:, None]
    A = np.c_[np.ones(len(e)), -2 * e.real, e.real ** 2 + e.imag ** 2]
    states = np.c_[-r0, r1] * scale[:, None] * ag[0]
    Gmodal = np.vstack([f['meas'][:, a], f['head'], f['stress'], f['mom']])
    assert nd == 0 or nd == 65 * f['meta']['ns'] + 1
    assert len(f['keys']) == nsec
    jj = 19 + nsec * 3
    step = int(inc)
    if not (step > 0 and step == inc):
        raise ValueError('Positive integer chunk length required')
    for off in range(0, n, step):
        sl = slice(off, min(n, off + step))
        sig = ag[sl]
        ns = len(sig)
        idx = np.arange(ns)
        modalx = np.empty((len(e), ns))
        for j in range(len(e)):
            modalx[j], states[j] = signal.lfilter(B[j], A[j], sig, zi=states[j])
        res = Gmodal @ modalx
        resp[:, sl] = res[:7]
        head[:, sl] = res[7:19]
        r = res[19:jj].reshape(nsec, 3, ns)
        sq = np.sqrt(r[:, 1] ** 2 + r[:, 2] ** 2)
        stress = abs(r[:, 0]) + sq
        ks = stress.argmax(axis=1)
        v = stress[np.arange(nsec), ks]
        ids = np.nonzero(v > secmax)[0]
        secmax[ids] = v[ids]
        sectime[ids] = ks[ids] + off
        secparts[ids] = r[ids, :, ks[ids]]
        k = stress.argmax(axis=0)
        crit_id[sl] = k
        crit[sl] = stress[k, idx]
        critax[sl] = r[k, 0, idx]
        critbend[sl] = sq[k, idx]
        if nd:
            pp = res[jj:].reshape(3, 2, nd, ns)
            force = pp[:, 0] ** 2 + pp[:, 1] ** 2
            kt = force.argmax(axis=2)
            km = force.max(axis=2)
            tp[km > maxp] = off + kt[km > maxp]
            np.maximum(maxp, km, out=maxp)
            mp_ts[sl] = np.sqrt(force.max(axis=(0, 1)))
        del res, r, sq, stress, modalx
        if nd:
            del pp, force
    assert np.isfinite(crit).all() and np.isfinite(resp).all() and np.isfinite(head).all()
    piledata = []
    pilefields = None
    if nd:
        pilefields = np.sqrt(maxp)
        for i in range(3):
            j = maxp[i].argmax()
            job = int(f['meta']['ns'] * CFG['obs_depth_m'])
            piledata.append(dict(family=fam, b_m=int(label[-1]), head=16 + i, peak_MNm=np.sqrt(maxp[i, j]), depth_m=j / f['meta']['ns'], peak_index=int(tp[i, j]), obs_MNm=np.sqrt(maxp[i, job]), vertices=n))
    elif fam and (not skiprecover):
        piledata, pilefields = recover_hist(head, fam)
    im, mid, side, node = member_tag(f['keys'], secmax)
    out = dict(event=name, split=meta['split'], station=meta['station'], axis=axis, model=label)
    row = dict(out, pga_g=pga, zeta=zeta, dt_s=dt, n=n, nominal_MPa=FY, peak_MPa=crit.max(), peak_s=dt * int(crit.argmax()), critical_g=FY / crit.max() * pga, member=mid, end=side, node=node, signed_axial_MPa=secparts[im, 0], bending_MPa=np.linalg.norm(secparts[im, 1:]), mud_angle_rad=np.sqrt(head[1::4] ** 2 + head[3::4] ** 2).max(), bending_pile_MNm=max((x['peak_MNm'] for x in piledata), default=np.nan))
    for it, num in enumerate(['D', 'R', 'J', 'theta', 'flex', 'tower_top_m', 'slope']):
        row[num] = abs(resp[it]).max()
        row[num + '_s'] = abs(resp[it]).argmax() * dt
        if it < 3:
            row[num + '_static'] = f['pushover'][a, it]
    i = int(abs(resp[0]).argmax())
    row.update(tilt_at_D=resp[3, i], flex_at_D=resp[4, i], signed_D=resp[0, i], lag_stress_D_s=row['peak_s'] - row['D_s'])
    crossings = []
    for lvl in [0] + CFG['levels_g']:
        fac = lvl / pga if lvl else 1.0
        grade, ts, idt, before, after = first(timevec, crit, FY / fac)
        assert bool(grade) == (crit.max() >= FY / fac)
        xd = f['keys'][crit_id[idt]] if grade else [-1, -1, -1, -1]
        crossings.append(dict(out, level_g=lvl if lvl else pga, original=int(lvl == 0), scale=fac, above=grade, first_s=ts, first_sample=idt, before_MPa=before * fac, after_MPa=after * fac, member=int(xd[0]), end=int(xd[1]), node=int(xd[3]), peak_ratio=crit.max() * fac / FY, tail=int(grade and ts > meta['duration_s'])))
    members = []
    if not light:
        for j, (m, s, sec, jn) in enumerate(f['keys']):
            members.append(dict(out, member=m, end=s, section=sec, node=jn, peak_MPa=secmax[j], time_s=sectime[j] * dt, axial_MPa=secparts[j, 0], bend_y_MPa=secparts[j, 1], bend_z_MPa=secparts[j, 2]))
    ptab = [dict(out, **z, peak_s=z['peak_index'] * dt) for z in piledata]
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        fields = dict(kinematic=resp, head=head, jacket_MPa=crit, section=crit_id, axial_MPa=critax, bending_MPa=critbend, dt_s=dt, keys=f['keys'])
        if nd:
            fields['pile_MNm'] = mp_ts
        if pilefields is not None:
            fields['pile_depth_MNm'] = pilefields
        tmp = save.with_suffix('.partial.npz')
        np.savez_compressed(tmp, **fields)
        tmp.replace(save)
    stats = dict(out, seconds=time.perf_counter() - t0)
    return (row, crossings, members, ptab, stats)
