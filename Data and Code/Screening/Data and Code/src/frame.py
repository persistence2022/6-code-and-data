from types import SimpleNamespace
from scipy import sparse, linalg
from scipy.sparse.linalg import splu
from base import *
import pile
data = lambda f: np.loadtxt(REF / f, delimiter=',', skiprows=1)
POINT = data('joints.csv')[:, 1:]
BAR = data('members.csv').astype(int)
SECT = data('properties.csv')

def skew(x):
    a, b, c = x
    return np.array([[0.0, -c, b], [c, 0.0, -a], [-b, a, 0.0]])

def shell(r):
    nr, young, mod, rho, D, t = r
    d = D - 2 * t
    nu = young / (2 * mod) - 1
    rat = (d / D) ** 2
    k = 6 * (1 + nu) ** 2 / (7 + 14 * nu + 8 * nu ** 2 + 4 * rat * (5 + 10 * nu + 4 * nu ** 2) / (1 + rat) ** 2)
    A = np.pi * t * (D - t)
    I = np.pi * (D ** 4 - d ** 4) / 64
    return (A, 2 * I / D, young * A, young * I, mod * 2 * I, mod * k * A, rho * A)

def beam(v, EA, EI, GJ, GA):
    L = np.linalg.norm(v)
    x = v / L
    h = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.96 else np.array([0.0, 1.0, 0.0])
    y = np.cross(h, x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    R = linalg.block_diag(*[np.vstack([x, y, z])] * 4)
    k = np.zeros((12, 12))
    for ij, prop in [([0, 6], EA), ([3, 9], GJ)]:
        k[np.ix_(ij, ij)] = prop / L * np.array([[1, -1], [-1, 1]])
    phi = 12 * EI / (L * L * GA)
    D = EI / (L ** 3 * (1 + phi))
    a = 6 * L
    b = (4 + phi) * L ** 2
    c = (2 - phi) * L ** 2
    B = np.array([[12, a, -12, a], [a, b, -a, c], [-12, -a, 12, -a], [a, c, -a, b]]) * D
    for do, sg in [([1, 5, 7, 11], [1, 1, 1, 1]), ([2, 4, 8, 10], [1, -1, 1, -1])]:
        k[np.ix_(do, do)] = B * np.outer(sg, sg)
    return (R.T @ k @ R, k @ R)

def cut_stress(act, end, A, Z):
    assert end in (0, 1) and A > 0 and (Z > 0)
    face = 2 * end - 1
    return face * act[np.array([0, 4, 5]) + 6 * end] / np.array([[A], [Z], [Z]]) / 1000000.0

def topdata():
    path = REF / 'upstream'
    s = (path / 'IEA-15-240-RWT-Jacket_ElastoDyn.dat').read_text()
    import re

    def par(name):
        return float(re.search('^\\s*(\\S+)\\s+' + name + '\\b', s, re.M).group(1))
    H = par('TowerHt') - par('TowerBsHt')
    assert abs(H - HEIGHT) < 1e-08 and par('TowerBsHt') == ZREF
    mass = par('NacMass') + par('HubMass') + par('YawBrMass') + 3 * CFG['blade_kg']
    ts = (path / 'IEA-15-240-RWT-Jacket_ElastoDyn_tower.dat').read_text().split('TwSSStif')[-1]
    t = np.loadtxt(io.StringIO('\n'.join(ts.splitlines()[2:22])))
    assert t.shape == (20, 4) and np.allclose(t[:, 2], t[:, 3])
    assert np.isclose(t[0, 0], 0) and np.isclose(t[-1, 0], 1)
    return (t, mass)

class Blocks:

    def __init__(self):
        self.rows = []
        self.cols = []
        self.vals = []

    def add(self, dofs, block):
        assert len(dofs) == len(block)
        i, j = np.nonzero(block)
        self.rows.extend(np.asarray(dofs)[i])
        self.cols.extend(np.asarray(dofs)[j])
        self.vals.extend(block[i, j])

    def matrix(self, nd):
        return sparse.coo_matrix((self.vals, (self.rows, self.cols)), shape=(nd, nd)).tocsc()

def idx(n):
    return np.arange(6 * n, 6 * n + 6)

def symmetric_nodes():
    a = POINT.copy()
    phase = np.exp(-2j * np.pi * np.arange(3) / 3)
    for k in range(0, len(a), 3):
        z = a[k:k + 3, 0] + 1j * a[k:k + 3, 1]
        zz = np.mean(z / phase) * phase
        a[k:k + 3, :2] = np.c_[zz.real, zz.imag]
    return a

def structure(label, nf=2, nt=1, ns=2, tm=1.0, pm=1.0, project=False):
    K = Blocks()
    M = Blocks()
    fixed = label == 'Fix'
    explicit = label.startswith('P')
    fam = 0 if label in ('Fix', 'Head') else int(label[1:3])
    b = int(label[-1]) if explicit else None
    assert all((isinstance(v, (int, np.integer)) and v > 0 for v in (nf, nt, ns)))
    assert len(BAR) == 63 and len(POINT) == 30 and (len(np.unique(BAR[:, 0])) == len(BAR))
    assert np.all(data('joints.csv')[:, 0] == np.arange(1, len(POINT) + 1))
    assert np.array_equal(SECT[:, 0], np.arange(1, len(SECT) + 1))
    assert np.allclose(POINT[15:18, 2], ZREF - 90) and np.isclose(np.mean(POINT[15:18, 0]), 0)
    nodes = symmetric_nodes() if project else POINT.copy()
    xyz = list(nodes)
    tp = len(xyz)
    xyz.append(np.array([0.0, 0.0, ZREF]))

    def node(x):
        xyz.append(x)
        return len(xyz) - 1

    def lump(i, m):
        M.add(idx(i)[:3], m * np.eye(3))
    recovery = []
    keys = []
    len_j = 0.0
    m_j = 0.0
    for nr, n1, n2, sec, s2, typ in BAR:
        assert sec == s2
        n1 -= 1
        n2 -= 1
        x1, x2 = (xyz[n1], xyz[n2])
        A, Z, EA, EI, GJ, GA, mu = shell(SECT[sec - 1])
        v = (x2 - x1) / nf
        ke, act = beam(v, EA, EI, GJ, GA)
        m = np.linalg.norm(v) * mu
        m_j += m * nf
        len_j += np.linalg.norm(v) * nf
        prev = n1
        for j in range(nf):
            nxt = node(x1 + (j + 1) * v) if j < nf - 1 else n2
            do = np.r_[idx(prev), idx(nxt)]
            K.add(do, ke)
            lump(prev, m / 2)
            lump(nxt, m / 2)
            for active, end in ((j == 0, 0), (j == nf - 1, 1)):
                if active:
                    recovery.append((do, cut_stress(act, end, A, Z)))
                    keys.append((nr, end, sec, [n1 + 1, n2 + 1][end]))
            prev = nxt
    for i in range(3):
        lump(i, 150000.0)
    t, rna = topdata()
    prev = tp
    m_t = 0.0
    for left, right in zip(t[:-1], t[1:]):
        for j in range(nt):
            paras = left + (right - left) * (j + 0.5) / nt
            zf = left[0] + (right[0] - left[0]) * (j + 1) / nt
            nxt = node(np.array([0.0, 0.0, ZREF + HEIGHT * zf]))
            v = xyz[nxt] - xyz[prev]
            mu = paras[1]
            EI = paras[2]
            EA = 210000000000.0 * mu / 7850.0
            GJ = 2 * EI * 80.77 / 210.0
            ke, _ = beam(v, EA, EI, GJ, np.inf)
            K.add(np.r_[idx(prev), idx(nxt)], ke)
            m = mu * np.linalg.norm(v)
            m_t += m
            lump(prev, m / 2)
            lump(nxt, m / 2)
            prev = nxt
    top = prev
    lump(top, rna * tm)
    head_nodes = [15, 16, 17]
    frame_dim = 6 * len(xyz)
    nd = frame_dim
    moment = []
    head = []
    mass_s = 0.0
    for hn in head_nodes:
        d = idx(hn)
        head.extend([d[0], d[4], d[1], d[3]])
        if fixed:
            continue
        if label == 'Head':
            K.add(d, pile.S)
            lump(hn, 117000.0)
            mass_s += 117000.0
            continue
        S = pile.target(fam)
        if not explicit:
            K.add(d, S)
            continue
        K.add(d[[2, 5]], S[np.ix_([2, 5], [2, 5])])
        if pm == 0:
            raise ValueError('Use a K branch for zero distributed mass')
        kseq = pile.impedance(pile.spec(fam, b), b, 1 / ns)[0]
        mass_s += pile.MU * 65 * pm
        for direction in [0, 1]:
            d0 = d[[0, 4]] if direction == 0 else d[[1, 3]]
            for j, k in enumerate(kseq):
                d1 = nd + np.arange(2)
                nd += 2
                sign = np.array([1.0, -1.0, 1.0, 1.0]) if direction == 0 and j == 0 else np.ones(4)
                kel = pile.element(float(k), 1 / ns) * 1000000.0
                do = np.r_[d0, d1]
                K.add(do, kel * np.outer(sign, sign))
                M.add(do[[0, 2]], np.eye(2) * pile.MU * pm / (2 * ns))
                moment.append((do, -kel[1] * sign / 1000000.0))
                if j == len(kseq) - 1:
                    moment.append((do, kel[3] * sign / 1000000.0))
                d0 = d1
    E = np.zeros((nd, 3))
    E[:frame_dim] = np.tile(np.vstack((np.eye(3), np.zeros((3, 3)))), (len(xyz), 1))
    if explicit:
        for ip in range(6):
            i0 = frame_dim + ip * (2 * 65 * ns)
            E[i0:i0 + 2 * 65 * ns:2, ip % 2] = 1.0
    take = np.ones(nd, bool)
    take[:18] = False
    if fixed:
        take[90:108] = False
    T = sparse.eye(nd, format='csr')[:, take].tolil()
    pivot = np.where(take)[0]
    tp_red = np.searchsorted(pivot, idx(tp))
    for i in range(3):
        d = xyz[i] - xyz[tp]
        t = np.eye(6)
        t[:3, 3:] = -skew(d)
        T[np.ix_(idx(i), tp_red)] = t
    T = T.tocsc()
    rawmass = M.matrix(nd)
    K = T.T @ K.matrix(nd) @ T
    M = T.T @ rawmass @ T
    P = T.T @ (rawmass @ E)
    total = E.T @ (rawmass @ E)
    expected = m_j + 450000.0 + m_t + rna * tm + mass_s
    assert np.max(abs(total.diagonal()[:2] / expected - 1)) < 1e-10
    dyn = np.where(M.diagonal() > 0)[0]
    st = np.where(M.diagonal() == 0)[0]
    assert np.max(abs(P[st])) < 1e-14
    T2 = np.zeros((K.shape[0], len(dyn)))
    T2[dyn] = np.eye(len(dyn))
    T2[st] = -splu(K[st][:, st].tocsc()).solve(K[st][:, dyn].toarray())
    Mc = M[dyn][:, dyn].toarray()
    Kc = K[dyn] @ T2
    asym = np.linalg.norm(Kc - Kc.T) / np.linalg.norm(Kc)
    assert asym < 5e-11, asym
    Kc = (Kc + Kc.T) / 2
    P = P[dyn]
    R = T @ T2
    plane = np.linalg.inv(np.c_[np.ones(3), nodes[15:18, :2]])[1:] @ R[[92, 98, 104]]
    topR = R[idx(top)[:2]]
    tpR = R[idx(tp)[:2]]
    avg = R[[idx(i)[:2] for i in head_nodes]].mean(axis=0)
    tower = (topR - tpR) / HEIGHT
    rel = (tpR - avg) / 90
    distortion = rel + plane
    baseR = R[idx(tp)[[4, 3]]] * np.array([[1.0], [-1.0]])
    measures = np.stack([tower, rel, distortion, baseR, tower - baseR, topR, plane], axis=0)
    Rhead = R[head] * np.tile([1.0, -1.0, 1.0, 1.0], 3)[:, None]

    def mapped(blocks):
        vals = []
        ii = []
        jj = []
        off = 0
        for d, mat in blocks:
            mat = np.atleast_2d(mat)
            i, j = np.nonzero(mat)
            vals.extend(mat[i, j])
            ii.extend(i + off)
            jj.extend(d[j])
            off += len(mat)
        return sparse.coo_matrix((vals, (ii, jj)), shape=(off, nd)).tocsr()
    meta = dict(label=label, projected=project, nf=nf, nt=nt, ns=ns, active=len(dyn), zero_mass=len(st), nd=nd, tower_kg=m_t, top_kg=rna * tm, frame_kg=m_j, TP_kg=450000, foundation_horiz_kg=mass_s, total_horiz_kg=expected, skew_error=asym)
    return SimpleNamespace(name=label, K=Kc, M=Mc, P=P, R=R, meas=measures, head=Rhead, stress=mapped(recovery), mom=mapped(moment), keys=keys, fam=fam, b=b, ns=ns, meta=meta, top=top)

def modes(st, cut=110):
    kw = {} if cut is None else dict(subset_by_value=[-np.inf, (2 * np.pi * cut) ** 2])
    lam, V = linalg.eigh(st.K, st.M, driver='gvx', check_finite=False, **kw)
    assert lam.min() > 0
    om = np.sqrt(lam)
    participation = V.T @ st.P[:, :2]
    res = st.K @ V - st.M @ V * lam
    denom = np.linalg.norm(st.K, ord=np.inf) * np.linalg.norm(V, axis=0)
    mr = np.max(np.linalg.norm(res, axis=0) / denom)
    ortho = np.max(abs(V.T @ st.M @ V - np.eye(len(lam))))
    assert mr < 5e-10 and ortho < 5e-08
    data = dict(st.meta, nmode=len(lam), f1_Hz=om[0] / (2 * np.pi), fmax_Hz=om[-1] / (2 * np.pi), eig_error=mr, ortho_error=ortho)
    f = st.meas[5].T
    static = linalg.solve(st.K, f, assume_a='pos')
    ss = st.stress @ (st.R @ static)
    pushover = []
    for j in range(2):
        x = ss[:, j].reshape(-1, 3)
        S = (abs(x[:, 0]) + np.hypot(x[:, 1], x[:, 2])).max()
        y = st.meas[:, j] @ static[:, j]
        pushover.append(abs(y / S) * FY)
        data['participation_' + 'XY'[j]] = np.sum(participation[:, j] ** 2) / (st.P[:, j] @ linalg.solve(st.M, st.P[:, j], assume_a='pos'))
    Q = st.R @ V
    return dict(om=om, F=participation, meas=st.meas @ V, head=st.head @ V, stress=st.stress @ Q, mom=st.mom @ Q, keys=np.array(st.keys), pushover=np.array(pushover), meta=data)

def solve_structure(name, config, **change):
    opt = dict(nf=config['subframes'], nt=config['tower_split'], ns=config['pile_steps_m'], tm=config['top_mass_factor'], cut=config['cut_hz'])
    opt.update(change)
    cut = opt.pop('cut')
    st = structure(name, **opt)
    return modes(st, cut)
