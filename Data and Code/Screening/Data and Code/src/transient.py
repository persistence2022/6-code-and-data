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
