from pathlib import Path
from itertools import combinations
import sys
import numpy as np
import pandas as pd

inputs = Path(__file__).resolve().parents[1] / 'Inference' / 'Data and Code' / 'input'


def write(path, name, rows):
    pd.DataFrame(rows).to_csv(path / (name + '.csv'), index=False, float_format='%.17g')


def positions(dest, example):
    q = pd.read_csv(inputs / 'earthquakes.csv', dtype={'event': str})
    assert len(q) == q.event.nunique() == 59
    ks = pd.read_csv(inputs / 'layers.csv').set_index('interface_m')
    rows = []
    if example:
        q = q.iloc[:2]
    for event in q.itertuples():
        with np.load(inputs / 'peaks' / (event.event + '.npz'), allow_pickle=False) as data:
            for mesh, tag in [(.5, 'P50'), (.25, 'P25')]:
                for step in ([.5] if mesh == .5 else [.25, .5]):
                    peaks = {}
                    for depth in range(5, 9):
                        moments = data[tag + '_' + str(depth) + '_moment'][:, ::int(step / mesh)]
                        assert moments.shape == (3, int(65 / step) + 1)
                        assert np.isfinite(moments).all() and moments.min() >= 0.
                        assert moments.max() == moments[0].max()
                        peaks[depth] = moments.max(), moments[1:].max()
                    for b, ref in combinations(peaks, 2):
                        rec = dict(mesh_m=mesh, step_m=step, event=event.event, station=event.station, group=event.group,
                                   b_m=b, reference_m=ref)
                        for i, name in enumerate(['overall','other']):
                            end, start = peaks[b][i], peaks[ref][i]
                            rec[name + '_end_MNm'] = end
                            rec[name + '_start_MNm'] = start
                            rec[name + '_pct'] = 100 * (end / start - 1.)
                        rows.append(rec)
    write(dest, 'paired_positions', rows)
    tab = pd.DataFrame(rows)
    summary = []
    for (mesh, step, b, ref), df in tab.groupby(['mesh_m','step_m','b_m','reference_m']):
        assert df.event.nunique() == len(df) == len(q)
        item = dict(mesh_m=mesh, step_m=step, b_m=b, reference_m=ref, n=len(df))
        for col in ('k1','k2','k3'):
            item[col + '_pct'] = 100 * (ks.loc[b,col] / ks.loc[ref,col] - 1.)
        for name in ('overall','other'):
            z = df[name + '_pct']
            item.update({name + '_min_pct': z.min(), name + '_median_pct': z.median(), name + '_max_pct': z.max(),
                         name + '_above5': (z > 5.).sum(), name + '_negative': (z < 0.).sum()})
        summary.append(item)
    write(dest, 'positions', summary)
    return tab


def thresholds(src, dest, tab):
    m = pd.concat([pd.read_csv(src / 'mass' / ('response_' + tag + '.csv'), dtype={'event':str})
                   for tag in ('point','rotor','wet')], ignore_index=True)
    assert len(m) == 354 and (m.groupby('event').size() == 6).all()
    assert not m.duplicated(['event','mass','zeta']).any()
    for k, output in [('D','D'),('P_MNm','P'),('other_MNm','other')]:
        m[output] = (m[k+'5'] / m[k+'8'] - 1.) * 100
    base = m[(m.mass == 'point') & (m.zeta == .02)].set_index('event').sort_index()
    ref = tab.query('mesh_m == .5 and step_m == .5 and reference_m == 8 and b_m == 5').set_index('event').sort_index()
    assert ref.index.equals(base.index)
    for a, b in [('P','overall_pct'),('other','other_pct')]:
        np.testing.assert_allclose(base[a], ref[b], rtol=1.e-7, atol=2.e-6)
    tests = []
    for cutoff in (4.,4.5,5.,5.25,5.5,5.75,6.):
        passes = (m.D.abs() <= 1.) & (m.P > cutoff)
        tests.append(dict(threshold_pct=cutoff, baseline=((base.D.abs() <= 1.) & (base.P > cutoff)).sum(),
                          all_six=passes.groupby(m.event).all().sum(), other_baseline=(base.other > cutoff).sum(),
                          other_all_six=(m.other > cutoff).groupby(m.event).all().sum()))
    write(dest, 'thresholds', tests)
    return base


def stations(src, dest, base):
    c = pd.read_csv(src / 'roles' / 'events.csv', dtype={'event':str,'layout':str})
    mask = (c.mesh_m == .5) & (c.gauge == 16) & (c.target == 'other') & (c.allowances == 'frozen') & c.selected
    t = c.loc[mask].pivot(index=['event','station'], columns='layout', values='joint')
    z = (100. * (t['6'] - t['2.5+6'])).groupby(level='station').mean().to_numpy()
    p = base.groupby('station').P.mean().to_numpy()
    assert len(t) == 50 and len(p) == 51 and len(z) == 45
    rng = np.random.default_rng(426190)
    result = []
    for name, values, stat in [('overall_pct',p,np.median),('single_minus_pair_pp',z,np.mean)]:
        boot = stat(rng.choice(values, size=(50000,len(values))), axis=1)
        lo, hi = np.quantile(boot, [.025,.975])
        result.append(dict(contrast=name, stations=len(values), estimate=stat(values), lower=lo, upper=hi))
    write(dest, 'station_ranges', result)


def evaluate(src, dest, example=False):
    dest.mkdir(parents=True, exist_ok=True)
    tab = positions(dest, example)
    if not example:
        stations(src, dest, thresholds(src, dest, tab))


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]), '--example' in sys.argv)
