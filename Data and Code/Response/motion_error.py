from pathlib import Path
from itertools import product
import argparse
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

source = Path(__file__).resolve().parent
sys.path.insert(0, str(source.parent / 'Inference' / 'Data and Code'))
import mechanics as me
import rectangle as rr
from margin import read

channels = {'6': [1], '2.5+6': [0, 1]}
metrics = ['precision', 'coverage', 'joint']
levels = (0., .05, .1, .2, .5)


def calibration(path):
    z = pd.read_csv(path / 'roles' / 'calibration.csv')
    c = z[(z.gauge == 16) & (z.target == 'other')].squeeze()
    assert 0 < c.target_margin < .01 and 0 < c.e < .001
    r = read('Inference', 'common_tolerance').iloc[0]
    fixed = read('Inference', 'allowances').sort_values('depth_m')
    u = fixed.signal_margin.to_numpy()[:2]
    v = fixed.target_margin.iloc[0]
    np.testing.assert_allclose([*u, v, r.e, r.h_MNm], [c.signal_2p5, c.signal_6, c.target_margin, c.e, c.h_MNm],
                               rtol=1.e-7, atol=1.e-12)
    return u, v, r.e, r.h_MNm * r.e


def conflict(a, b, t, v, e):
    low, high = rr.offending(t, v, .01)
    if len(low) == 0:
        return {k: np.inf for k in channels}
    l = np.maximum(a[:, low], a[:, high])
    u = np.minimum(b[:, low], b[:, high])
    gap = ((1. - e) * l - (1. + e) * u) * .5
    return {k: gap[ix].max(axis=0).min() for k, ix in channels.items()}


def contains(a, b, t, y, truth, v, e, f, ix, box, guard):
    gl, gu, hl, hu = box
    eligible = (hu * (1. - v) * t <= truth * (1. - guard)) & (hl * (1. + v) * t >= truth * (1. + guard))
    if not eligible.any():
        return False
    L = gu * a[ix][:, eligible] + guard * y[ix, None]
    U = gl * b[ix][:, eligible] - guard * y[ix, None]
    feasible = ((1. - e) * L - f <= (1. + e) * U + f).all(axis=0)
    if not feasible.any():
        return False
    return rr.direct(L[:, feasible], U[:, feasible], y[ix], np.full(len(ix), f / e), e)


def uniform(a, b, t, y, truth, v, e, f, ix, width, guard):
    low, high = 1. - width, 1. + width
    queue = [(low, high, low, high, 0)]
    checked = set()
    visits = 0
    while queue:
        gl, gu, hl, hu, depth = queue.pop()
        visits += 1
        test = (a, b, t, y, truth, v, e, f, ix)
        if contains(*test, (gl, gu, hl, hu), guard):
            continue
        for g, h in product((gl, gu), (hl, hu)):
            if (g, h) in checked:
                continue
            if not contains(*test, (g, g, h, h), -guard):
                return 0, visits, g, h
            checked.add((g, h))
        if depth >= 44 or max(gu - gl, hu - hl) < 1.e-14 or visits > 25000:
            raise ArithmeticError('Unresolved gain bounds')
        if gu - gl >= hu - hl:
            d = (gu + gl) / 2
            queue.extend([(gl, d, hl, hu, depth + 1), (d, gu, hl, hu, depth + 1)])
        else:
            d = (hu + hl) / 2
            queue.extend([(gl, gu, hl, d, depth + 1), (gl, gu, d, hu, depth + 1)])
    return 1, visits, np.nan, np.nan


def motions(f, key, op, spacing):
    d = f[key + '_moment'][:, ::int(.5 / spacing)]
    assert d.shape == (3, 131)
    y = d[0, [5, 12]]
    target = d[1:].max()
    x = me.envelope(f[key + '_head_16'], op[:, [5, 12]])[0].T
    t = np.maximum.reduce([me.envelope(f[key + '_head_' + str(j)], op)[0].max(axis=1) for j in (17, 18)])
    return x, t, y, target


def scenarios(f, conv):
    for q in (-1., -.5, -.2, -.1, -.05, 0., .05, .1, .2, .5, 1.):
        yield 'common', q, q, f
    for q in (-.1, .1):
        yield 'measured', q, 0., f
        yield 'target', 0., q, f
    for z in (.005, .01, .02, .05, .1, .2, 1.):
        yield 'floor', 0., 0., z / conv


def save(path, name, data, group):
    data = pd.DataFrame(data)
    indices = ['mesh_m', 'layout'] + group
    by_event = data.groupby(indices + ['event', 'station', 'group'], as_index=False)[metrics].min()
    totals = by_event.groupby(indices, as_index=False)[metrics].sum()
    assert len(data) == 4 * len(by_event)
    for suffix, table in [('cases', data), ('events', by_event), ('counts', totals)]:
        table.to_csv(path / (name + '_' + suffix + '.csv'), index=False, float_format='%.17g')
    return by_event


def evaluate(path, dest, example=False, guard=1.e-10):
    dest.mkdir(parents=True, exist_ok=True)
    u, v, e, f = calibration(path)
    conv = 1.5e6 / me.cfg['EI_MN_m2']
    q = me.read_table(me.data / 'earthquakes.csv').sort_values('event')
    train = q[q.group == 'development']
    events = q[q.group != 'development']
    assert len(train) == 9 and len(events) == 50 and q.event.nunique() == 59
    assert set(train.station) & set(events.station) == {'TBAS'}
    if example:
        events = events.iloc[:1]
    op, err = me.operator(.5)
    assert op.shape == (769, 131, 2) and err < 1.e-8
    fixed, bounded = [], []
    for row in events.itertuples():
        with np.load(me.data / 'peaks' / (row.event + '.npz'), allow_pickle=False) as data:
            for mesh, tag in [(.5, 'P50'), (.25, 'P25')]:
                for depth in (5, 6, 7, 8):
                    key = tag + '_' + str(depth)
                    x, t, y, target = motions(data, key, op, mesh)
                    a, b = rr.edges(x, u[:, None])
                    ceiling = conflict(a, b, t, v, e)
                    for name, ix in channels.items():
                        z = dict(event=row.event, station=row.station, group=row.group, mesh_m=mesh, b_m=depth, layout=name)
                        for kind, gs, gt, floor in scenarios(f, conv):
                            g, h = 1. + gs / 100., 1. + gt / 100.
                            prec = int(floor < g * ceiling[name])
                            cov = int(contains(a, b, t, y, target, v, e, floor, ix, (g, g, h, h), 0.))
                            fixed.append(dict(**z, kind=kind, bias16_pct=gs, bias17_18_pct=gt, floor_ue=floor * conv,
                                              precision=prec, coverage=cov, joint=prec * cov))
                        for level in levels:
                            width = level / 100.
                            margin = (1. - width) * ceiling[name] - f
                            if abs(margin) <= guard * y.max():
                                raise ArithmeticError('Unresolved precision margin')
                            prec = int(margin > 0.)
                            cov, boxes, g, h = uniform(a, b, t, y, target, v, e, f, ix, width, guard)
                            bounded.append(dict(**z, band_pct=level, precision=prec, coverage=cov, joint=prec * cov,
                                                boxes=boxes, uncovered_gain16=g, uncovered_gain17_18=h))
    a = save(dest, 'specified', fixed, ['kind','bias16_pct','bias17_18_pct','floor_ue'])
    b = save(dest, 'uniform', bounded, ['band_pct'])
    index = ['event','mesh_m','layout']
    t0 = a[(a.kind == 'common') & (a.bias16_pct == 0.)].set_index(index)[metrics].sort_index()
    pd.testing.assert_frame_equal(t0, b[b.band_pct == 0.].set_index(index)[metrics].sort_index())
    assert (b.sort_values('band_pct').groupby(index)[metrics].diff().fillna(0) <= 0).all().all()
    z = pd.read_csv(path / 'roles' / 'events.csv', dtype={'event': str, 'layout': str})
    ref = z[(z.gauge == 16) & (z.target == 'other') & (z.allowances == 'frozen') & z.selected].set_index(index)[metrics]
    pd.testing.assert_frame_equal(t0, ref.loc[t0.index])
    if not example:
        source_cases = pd.DataFrame(fixed)
        keys = ['event','b_m']
        records = []
        for gs, gt in ((0., 0.), (-.1, -.1), (.1, .1), (-.1, 0.), (.1, 0.), (0., -.1), (0., .1)):
            row = dict(bias16_pct=gs, bias17_18_pct=gt)
            for layout, tag in zip(channels, ['single', 'pair']):
                mask = (source_cases.layout == layout) & (source_cases.mesh_m == .5) & (source_cases.kind != 'floor')
                cases = source_cases.loc[mask]
                def selected(s, t):
                    z = cases[(cases.bias16_pct == s) & (cases.bias17_18_pct == t)].set_index(keys)[metrics].sort_index()
                    assert len(z) == 200 and z.index.is_unique
                    return z
                base, active = selected(0., 0.), selected(gs, gt)
                counts = active.groupby(level='event').min().sum()
                row.update({tag + '_' + name: int(counts[name]) for name in ('coverage','joint')})
                row[tag + '_changed'] = int((base.joint != active.joint).sum())
            records.append(row)
        pd.DataFrame(records).to_csv(dest / 'TableS30.csv', index=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('path', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('--example', action='store_true')
    args = cli.parse_args()
    with threadpool_limits(1):
        evaluate(args.path, args.destination, args.example)
