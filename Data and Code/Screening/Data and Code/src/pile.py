import functools, itertools
from scipy.linalg import expm
from scipy.optimize import root
from base import *

@functools.lru_cache(None)
def materials():
    _, E, Gs, rho, D, t = np.loadtxt(REF / 'properties.csv', delimiter=',', skiprows=1)[4]
    r = (1 - 2 * t / D) ** 2
    nu = E / (2 * Gs) - 1
    A = np.pi * t * (D - t)
    I = np.pi * (D ** 4 - (D - 2 * t) ** 4) / 64
    kappa = 6 * (1 + nu) ** 2 / (7 + 14 * nu + 8 * nu ** 2 + 4 * r * (5 + 10 * nu + 4 * nu ** 2) / (1 + r) ** 2)
    return (E * I / 1000000.0, kappa * Gs * A / 1000000.0, A * rho)
EI, GA, MU = materials()
P = table(SOIL / 'layer_profiles.csv')
S = np.loadtxt(REF / 'pile_stiffness.csv', delimiter=',', skiprows=1)

def spec(family, bound):
    r = P.loc[np.isclose(P.eta, family / 100) & (P.boundary_m == bound)].iloc[0]
    return np.array([r.k1_MN_m2, r.k2_MN_m2, r.k3_MN_m2])

def target(family):
    r = P.loc[np.isclose(P.eta, family / 100)].iloc[0]
    K = S.copy()
    K[0, 0] *= r.scaleH
    K[1, 1] *= r.scaleH
    K[2, 2] *= r.scaleV
    K[3, 3] *= r.scaleR
    K[4, 4] *= r.scaleR
    for i, j in [(0, 4), (1, 3)]:
        K[i, j] = K[j, i] = S[i, j] * family / 100
    return K

def head(family):
    return target(family)[np.ix_([1, 3], [1, 3])] / 1000000.0

@functools.lru_cache(8000)
def propag(k, h):
    return expm(np.array([[0.0, 1, 1 / GA, 0], [0, 0, 0.0, 1 / EI], [k, 0.0, 0.0, 0], [0.0, 0.0, -1.0, 0.0]]) * h)

def element(k, h):
    p = propag(k, h)
    a = p[:2, :2]
    b = p[:2, 2:]
    c = p[2:, :2]
    d = p[2:, 2:]
    ib = np.linalg.inv(b)
    stiff = np.block([[ib @ a, -ib], [c - d @ ib @ a, d @ ib]])
    return (stiff + stiff.T) / 2

def impedance(ks, b, ds=0.25):
    counts = np.rint(np.diff([0.0, 2.0, b, 65.0]) / ds).astype(int)
    assert np.max(abs(counts * ds - np.diff([0.0, 2.0, b, 65.0]))) < 1e-09
    seq = np.repeat(ks, counts)
    T = np.zeros((len(seq) + 1, 2, 2))
    for j in range(len(seq) - 1, -1, -1):
        A = propag(float(seq[j]), ds)
        F = A[2:] + T[j + 1] @ A[:2]
        T[j] = np.linalg.solve(F[:, 2:], F[:, :2])
    return (seq, T)

def recovery(ks, b, ds=0.125):
    seq, T = impedance(ks, b, ds)
    R = np.zeros((len(seq) + 1, 4, 2))
    R[0, :2] = np.eye(2)
    for i, k in enumerate(seq):
        R[i, 2:] = -T[i] @ R[i, :2]
        R[i + 1] = propag(float(k), ds) @ R[i]
    assert abs(R[-1, 2:]).max() < 1e-07
    return R

@functools.lru_cache(None)
def operators(fam, b, ds=0.125):
    return recovery(spec(fam, b), b, ds)
