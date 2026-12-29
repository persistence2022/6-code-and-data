from base import *
import pile
from functools import lru_cache

def envelope(hist, op, nb=96):
    X = np.concatenate([hist[:2], hist[2:]], axis=1)
    eig, Q = np.linalg.eigh(X @ X.T)
    sig = np.maximum(eig, max(np.max(eig) * 1e-14, 1e-300)) ** 0.5
    B = Q * sig
    invB = Q.T / sig[:, None]
    tx, rx = invB @ hist[:2]
    ty, ry = invB @ hist[2:]
    d0 = tx ** 2 + ty ** 2
    d1 = rx ** 2 + ry ** 2
    c = 0.5 * (d0 + d1)
    u = 0.5 * (d0 - d1)
    v = tx * rx + ty * ry
    a = op.reshape(-1, 2) @ B
    keys = np.mod(np.arctan2(a[:, 1], a[:, 0]) / np.pi, 1)
    ind = np.minimum((keys * nb).astype(int), nb - 1)
    pad = np.hypot(u, v) * (np.pi / nb) + 64 * np.finfo(float).eps * max(1e-300, c.max())
    ix = np.argsort(ind)
    boundary = np.r_[0, np.cumsum(np.bincount(ind, minlength=nb))]
    h = np.stack([tx, rx, ty, ry])
    z = np.zeros(len(ind))
    seq = []
    for k in range(nb):
        r = ix[boundary[k]:boundary[k + 1]]
        if not len(r):
            continue
        ang = 2 * np.pi * (k + 0.5) / nb
        center = c + u * np.cos(ang) + v * np.sin(ang)
        keep = np.nonzero(center + pad >= (center - pad).max())[0]
        seq.append(len(keep))
        l = h[:, keep]
        for start in range(0, len(keep), 320):
            p = l[:, start:start + 320]
            x = a[r]
            now = (x @ p[:2]) ** 2 + (x @ p[2:]) ** 2
            z[r] = np.maximum(z[r], now.max(axis=1))
    return (np.sqrt(z).reshape(op.shape[:-1]), max(seq))

def scalar_check(h, a, z):
    scale = np.max(z)
    err = 0.0
    for i in range(0, len(a), 8):
        op = a[i:i + 8]
        v = np.hypot(op @ h[:2], op @ h[2:]).max(axis=1)
        err = max(err, np.max(abs(v - z[i:i + 8])))
    assert err / scale < 1e-09
    return err / scale

@lru_cache(maxsize=None)
def kernels(family, spacing):
    ans = np.stack([pile.operators(family, b, spacing)[:, 3, :] for b in [5, 8]])
    fine = np.stack([pile.operators(family, b, 0.125)[::round(spacing / 0.125), 3, :] for b in [5, 8]])
    np.testing.assert_allclose(ans, fine, rtol=1e-08, atol=2e-08)
    return ans

def recover(H, op, full=False):
    values = []
    check = 0.0
    assert H.shape[0] == 12 and np.isfinite(H).all()
    for h in np.split(H, 3):
        a, _ = envelope(h, op)
        values.append(a)
        if full:
            check = max(check, scalar_check(h, op.reshape(-1, 2), a.ravel()))
        else:
            for k, v in enumerate(a):
                ids = [v.argmax(), 0, round(len(v) / 5), len(v) - 1]
                check = max(check, scalar_check(h, op[k, ids], v[ids]))
    return (np.stack(values, axis=1), check)

def decompose(y, m):
    assert m.shape == (2, 2) and np.all(m > 0) and np.all(y > 0)
    l = np.log(m)
    t = np.log(y[0] / y[1])
    c5, c8 = l[0] - l[1]
    h5, h8 = l[:, 0] - l[:, 1]
    c, h = ((c5 + c8) / 2, (h5 + h8) / 2)
    d5, d8 = np.log(y / np.diag(m))
    d = d5 - d8
    error = float(max(abs(t - c - h - d), abs(t - c5 - h8 - d), abs(t - c8 - h5 - d)))
    assert error < 1e-13

    def dominant(a, b):
        return bool(a * t > 0 and abs(a) > abs(b) + abs(d))
    return dict(total=t, profile=c, trajectory=h, dynamic=d, d5=d5, d8=d8, c5=c5, c8=c8, h5=h5, h8=h8, interaction=c5 - c8, margin=abs(c) - abs(h) - abs(d), closes=error, same_sign=bool(t * c > 0), dominant=dominant(c, h), both_orders=dominant(c5, h8) and dominant(c8, h5), profile_sign_change=bool(c5 * c8 < 0), trajectory_sign_change=bool(h5 * h8 < 0))
