import numpy as np
import pandas as pd
from inputs import save, read


def contrasts(dest, depth, pilot):
    def summary(values, cols, keys):
        sub = values.groupby(keys, as_index=False)
        assert sub.size()['size'].eq(4).all()
        maxima = sub[cols].max()
        maxima['available'] = sub.every.min().every
        return maxima

    events = read(dest / 'events.csv')
    base = events[(events.allowance == 'fixed') & events.layout.isin(['6', '2.5+6'])]
    keys = ['event', 'station', 'layout']
    group = summary(depth, ['error_low_pct', 'error_high_pct'], keys)
    group['setting'] = 'adaptive'
    others = base[keys].copy()
    others['error_low_pct'] = others['error_high_pct'] = base.max_error_pct
    others['setting'] = np.where(base.mesh_m == .5, 'primary', np.where(
        base.step_m == .25, 'dense', 'common'))
    others['available'] = base.every
    all_cases = pd.concat([group, others], ignore_index=True)
    keys = ['event', 'station', 'setting']
    joint = all_cases[all_cases.available == 1]
    deep = joint[joint.layout == '6']
    pair = joint[joint.layout == '2.5+6']
    both = deep.merge(pair, on=keys, suffixes=('_deep', '_pair'), validate='1:1')
    if pilot:
        return
    assert len(both) > 0
    both['gain_min_pp'] = both.error_low_pct_deep - both.error_high_pct_pair
    both['gain_max_pp'] = both.error_high_pct_deep - both.error_low_pct_pair
    assert (both.gain_min_pp <= both.gain_max_pp).all()
    save(dest, 'paired_errors', both[keys + ['error_low_pct_deep', 'error_high_pct_deep',
                                              'error_low_pct_pair', 'error_high_pct_pair',
                                              'gain_min_pp', 'gain_max_pp']])
    sensitivity = []
    for name, runs in both.groupby('setting'):
        for station in sorted(runs.station.unique()):
            sample = runs[runs.station != station]
            sensitivity.append(dict(setting=name, omitted=station, n_events=len(sample),
                                    gain_low_pp=sample.gain_min_pp.median(),
                                    gain_high_pp=sample.gain_max_pp.median()))
    save(dest, 'station_deletions', sensitivity)
