import argparse
from functools import lru_cache
from pathlib import Path
import io
import sys
import zipfile
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'Mechanics/Data and Code/src'))
import pile

depth = 6.
edges = (0, 2, 5, 6)
names = ['z0_2', 'z2_5', 'z5_6']


@lru_cache(None)
def maps(family):
    step = .125
    R = {i: pile.operators(family, i, step) for i in (5, 8)}
    diff = R[5] - R[8]
    ends = [diff[int(z / step), 3] - (depth - z)*diff[int(z / step), 2] for z in edges]
    closed = np.diff(ends, axis=0)
    assert np.max(abs(ends[0])) < 1.e-7
    moment = np.array([R[i][int(depth / step), 3] for i in (5, 8)])
    def integrate(order):
        v, w = np.polynomial.legendre.leggauss(order)
        out = []
        for a, b in zip(edges, edges[1:]):
            total = np.zeros(2)
            for i, sign in ((5, -1.), (8, 1.)):
                k = pile.spec(family, i)[int(a >= 2) + int(a >= i)]
                state = R[i][int(a / step)]
                for x, weight in zip((v + 1)*(b - a)/2, w*(b - a)/2):
                    u = pile.propag(float(k), float(x))[0] @ state
                    total += weight * sign * (depth - a - x) * k * u
            out.append(total)
        return np.array(out)
    fine = integrate(12)
    check = integrate(8)
    np.testing.assert_allclose(fine, closed, rtol=0, atol=1.e-8)
    np.testing.assert_allclose(check, fine, rtol=0, atol=1.e-8)
    return moment, fine, closed, ends[0]


def resolve(head, event, station, family, axis, model, mesh, dt):
    assert head.shape[0] == 12 and np.isfinite(head).all()
    M, layer, closed, at_head = maps(family)
    h = head[:4].reshape(2, 2, -1)
    both = np.einsum('ij,kjt->ikt', M, h)
    mag = np.linalg.norm(both, axis=1)
    peaks = mag.max(axis=1)
    for j, src in enumerate((5, 8)):
        pos = int(mag[j].argmax())
        n5, n8 = mag[:, pos]
        assert min(n5, n8) > 0.
        u = both[:, :, pos].sum(axis=0) / (n5 + n8)
        scale = (u @ h[:, :, pos]) * (100. / n8)
        shares = layer @ scale
        check = closed @ scale
        head_term = at_head @ scale
        same = 100.*(n5/n8 - 1.)
        np.testing.assert_allclose(shares, check, rtol=0., atol=1.e-8)
        assert abs(same - shares.sum() - head_term) < 1.e-8 and abs(head_term) < 1.e-7
        yield dict(event=event, station=station, family=family, axis=axis,
                   trajectory=model, mesh_m=mesh, peak_profile_m=src, sample=pos,
                   time_s=pos*dt, M5_MNm=n5, M8_MNm=n8,
                   **{key+'_pct':val for key, val in zip(names, shares)},
                   **{key+'_end_pct':val for key, val in zip(names, check)},
                   head_pct=head_term, same_time_pct=same,
                   peak_ratio_change_pct=100.*(peaks[0]/peaks[1] - 1.))


@lru_cache(None)
def depth_maps():
    return np.array([pile.operators(80, i, .125)[::4, 3, :] for i in (5, 8)])


@lru_cache(None)
def partial_integral():
    ds = .03125
    A, B = (pile.operators(80, i, ds)[:193] for i in (5, 8))
    z = np.arange(193) * ds
    difference = (A[:, 3] - B[:, 3]) - (depth - z[:, None]) * (A[:, 2] - B[:, 2])
    return z, difference - difference[0]


def locate(head, row, reference, curve):
    sections = depth_maps().reshape(-1, 2)
    from scipy.spatial import ConvexHull
    peaks = np.zeros((2, 3))
    sites = np.zeros((2, 3), dtype=int)
    for j in range(3):
        motion = head[4*j:4*j+4]
        use = ConvexHull((motion/np.abs(motion).max(axis=1)[:, None]).T).vertices
        short = motion[:, use]
        norms = np.hypot(sections @ short[:2], sections @ short[2:]).reshape(2,-1,len(use))
        for i in range(2):
            index = int(norms[i].argmax())
            sites[i,j], sample = divmod(index, len(use))
            peaks[i,j] = norms[i,sites[i,j],sample]
    p = peaks.max(axis=1)
    assert np.all(peaks.argmax(axis=1) == 0)
    d = row['trajectory'][-1]
    for i, label in enumerate('58'):
        assert np.isclose(p[i], reference['M'+label+d+'_MNm'], rtol=1.e-8, atol=1.e-12)
    row.update(peak5_m=sites[0,0]/2, peak8_m=sites[1,0]/2, all_sections_pct=100.*(p[0]/p[1]-1.))
    h = head[:4, row['sample']].reshape(2, 2)
    pair = maps(80)[0] @ h.T
    v = h.T @ (pair.sum(axis=0)/np.linalg.norm(pair,axis=1).sum())
    z, integral = partial_integral()
    partial = integral @ v * (100./row['M8_MNm'])
    increments = np.diff(partial[[0,64,160,192]])
    np.testing.assert_allclose(increments, [row[t+'_pct'] for t in names], rtol=0., atol=1.e-7)
    for s,y in zip(z, partial):
        curve.append(dict(event=row['event'], station=row['station'], trajectory=row['trajectory'],
                          integration_limit_m=s, cumulative_pct=y))


def positions(folder, curve):
    data = pd.read_csv(root/'Inference/Data and Code/input/earthquakes.csv',
                       dtype={'event':str,'station':str})
    assert len(data) == data.event.nunique() == 59
    yield from dynamic(data, folder, curve)
    lookup = data.set_index('event').station.to_dict()
    subset = set(data.loc[data.group.isin(['development', 'evaluation']), 'event'])
    assert len(subset) == 25
    with zipfile.ZipFile(root/'Histories/Pile_recovery.zip') as arch:
        keys = {Path(v).stem:v for v in arch.namelist()}
        assert len(keys) == 100
        for e in sorted(subset):
            for family in (75, 80):
                for axis in ('X', 'Y'):
                    entry = keys[f'K{family}_{axis}_{e}']
                    with np.load(io.BytesIO(arch.read(entry)), allow_pickle=False) as h:
                        yield from resolve(h['head'], e, lookup[e], family, axis,
                                           'K', np.nan, float(h['dt_s']))


def dynamic(data, folder, curve):
    recorded = pd.read_csv(root/'Direction/Data and Code/results/single_axis.csv',
                           dtype={'event':str})
    reference = recorded.query("mesh_m==.5 and family==80 and axis=='Y'").set_index('event')
    assert reference.index.is_unique and set(reference.index)==set(data.event)
    with zipfile.ZipFile(root/'Histories/Inference.zip') as arch:
        for x in data.itertuples():
            source = (folder / (x.event+'.npz') if folder is not None else
                      io.BytesIO(arch.read('histories/'+x.event+'.npz')))
            with np.load(source, allow_pickle=False) as h:
                assert str(h['event']) == x.event
                for mesh in (50, 25):
                    for d in (5, 8):
                        head = h[f'P{mesh}_{d}_head']
                        rows = list(resolve(head, x.event, x.station, 80, 'Y', f'P{d}', mesh/100., x.dt_s))
                        if mesh == 50:
                            for row in rows:
                                if row['peak_profile_m'] == 8:
                                    locate(head, row, reference.loc[x.event], curve)
                        yield from rows


def solve(dest, folder=None):
    dest.mkdir(parents=True, exist_ok=False)
    curve = []
    result = pd.DataFrame(positions(folder, curve))
    assert len(curve) == 193*59*2
    assert len(result) == 2*(59*4 + 25*4)
    keys = ['family','axis','trajectory','mesh_m','peak_profile_m']
    groups = result.groupby(keys, sort=True, dropna=False)
    rows = []
    for key, part in groups:
        assert len(part) == part.event.nunique() == (25 if key[2]=='K' else 59)
        for col in [i+'_pct' for i in names]+['same_time_pct','peak_ratio_change_pct']:
            values = part[col]
            rows.append(dict(zip(keys,key), measure=col, n=len(part), positive=int((values>0.).sum()),
                             minimum=values.min(), median=values.median(), maximum=values.max()))
    for label,frame in [('layer_cases',result), ('layer_intervals',pd.DataFrame(rows)), ('layer_integrals',pd.DataFrame(curve))]:
        frame.to_csv(dest / (label+'.csv'), encoding='utf-8-sig', lineterminator='\n',
                     index=False, float_format='%.17g')
    print('Matched evaluations', len(result), 'earthquakes', result.event.nunique())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Resolve the equal-motion contrast at 6 m into contributions from depth intervals.')
    parser.add_argument('destination', type=Path)
    parser.add_argument('--histories', type=Path,
                        help='Head histories extracted from an explicit pile analysis')
    opt = parser.parse_args()
    dest = opt.destination.resolve()
    if dest.is_relative_to(root.parent) or dest.exists() or not __debug__:
        parser.error('Use a new folder outside the article with assertions enabled')
    solve(dest, opt.histories)
