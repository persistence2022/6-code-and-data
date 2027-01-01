from inputs import data, save
import numpy as np
import pandas as pd


def response_tables(dest):
    records = data('Direction', 'single_axis')
    main = records.query("axis == 'Y' and family == 80 and mesh_m == .5 and depth_grid_m == .5").copy()
    assert len(main) == main.event.nunique() == 59 and main.station.nunique() == 51
    main['peak_change_MNm'] = main.dynamic5_MNm - main.dynamic8_MNm
    main['pile_pct'] = 100 * main.peak_change_MNm / main.dynamic8_MNm
    main['drift_pct'] = 100 * (main.D5 / main.D8 - 1)
    section = data('Pile', 'properties', 'input/reference').set_index('ID').loc[5]
    outer = section.OD_m
    inner = outer - 2 * section.wall_m
    modulus = np.pi * (outer**4 - inner**4) / (32 * outer)
    assert np.isclose(outer, 3.) and np.isclose(inner, 2.9)
    main['modulus_m3'] = modulus
    main['nominal_change_MPa'] = main.peak_change_MNm / modulus
    contrasts = pd.concat([data('Response', 'mass/response_' + key)
                           for key in ('point', 'rotor', 'wet')])
    assert (contrasts.groupby('event').size() == 6).all()
    reference = contrasts.query("mass == 'point' and zeta == .02")
    assert (reference.pile5 == 16).all() and (reference.pile8 == 16).all()
    aligned = main.set_index('event').loc[reference.event]
    for depth in ('5', '8'):
        np.testing.assert_allclose(aligned['dynamic' + depth + '_MNm'],
                                   reference['P_MNm' + depth], atol=0, rtol=1e-6)
    main['min_six_pct'] = main.event.map(contrasts.groupby('event').P_pct.min())
    main['max_six_pct'] = main.event.map(contrasts.groupby('event').P_pct.max())
    assert contrasts.D_pct.abs().max() <= 1 and main.drift_pct.abs().max() <= 1
    bearings = data('Direction', 'directional_peaks')
    assert bearings.D_abs_upper.max() <= 1 and (bearings.groupby('event').size() == 4).all()
    main['angle_lower_pct'] = main.event.map(bearings.groupby('event').M_min_pct_lo.min())
    demands = data('Screening', 'response/demands')
    models = ['Fix', 'Head', 'K80', 'P80d5', 'P80d8']
    demands = demands[demands.model.isin(models)].copy()
    assert len(demands) == 295 and (demands.axis == 'Y').all() and (demands.zeta == .02).all()
    assert (demands.groupby('event').model.nunique() == 5).all()
    assert (demands.sum_MPa >= demands.peak_MPa).all()
    np.testing.assert_allclose(demands.peak_MPa, demands.signed_axial_MPa.abs() +
                               demands.bending_MPa, rtol=1e-11, atol=0)
    np.testing.assert_allclose(demands.critical_g, 355 * demands.pga_g /
                               demands.peak_MPa, rtol=1e-11, atol=0)
    keep = ['event', 'station', 'group', 'dynamic5_MNm', 'dynamic8_MNm',
            'peak_change_MNm', 'pile_pct', 'modulus_m3', 'nominal_change_MPa',
            'drift_pct', 'min_six_pct', 'max_six_pct', 'angle_lower_pct']
    paired = main[keep].copy()
    for depth in ('5', '8'):
        support = demands[demands.model == 'P80d' + depth].set_index(['event', 'station'])
        values = support.loc[paired.set_index(['event', 'station']).index]
        paired['jacket' + depth + '_MPa'] = values.peak_MPa.to_numpy()
        if depth == '5':
            paired['pga_g'] = values.pga_g.to_numpy()
        else:
            np.testing.assert_allclose(paired.pga_g, values.pga_g, rtol=0, atol=0)
    paired['jacket_pct'] = 100 * (paired.jacket5_MPa / paired.jacket8_MPa - 1)
    assert not paired.isna().any().any()
    save(dest, 'pile_and_jacket', paired)
    grid = [.1, .25, .5, .75, 1., 1.5]
    comparisons = []
    cases = []
    evaluation = demands[demands.split != 'development'].copy()
    assert len(evaluation) == 250 and evaluation.station.nunique() == 45
    for amplitude in [None, *grid]:
        case = paired[['event', 'station', 'group']].copy()
        subset = evaluation[['event', 'station', 'model', 'split', 'pga_g']].copy()
        for table, original in ((case, paired), (subset, evaluation)):
            table['condition'] = 'recorded' if amplitude is None else 'scaled'
            table['applied_g'] = original.pga_g if amplitude is None else amplitude
            table['factor'] = table.applied_g / original.pga_g
        for depth in ('5', '8'):
            case['hit' + depth] = (paired['jacket' + depth + '_MPa'] * case.factor >= 355).astype(int)
        case['changed'] = (case.hit5 != case.hit8).astype(int)
        comparisons.append(case)
        subset['peak_MPa'] = evaluation.peak_MPa * subset.factor
        subset['bound_MPa'] = evaluation.sum_MPa * subset.factor
        subset['crossing'] = (subset.peak_MPa >= 355).astype(int)
        subset['retain'] = (subset.bound_MPa >= 355).astype(int)
        assert (subset.crossing <= subset.retain).all()
        cases.append(subset)
    save(dest, 'paired_classification', pd.concat(comparisons))
    save(dest, 'screening_levels', pd.concat(cases))
    counts = []
    for threshold in (4.5, 5, 5.25, 5.5, 5.75, 6):
        passes = paired.pile_pct > threshold
        six = paired.min_six_pct > threshold
        angles = paired.angle_lower_pct > threshold
        counts.append(dict(cutoff_pct=threshold, n_events=len(paired), reference=passes.sum(),
                           six_settings=six.sum(), four_truncations=angles.sum(),
                           intersection=(six & angles).sum(),
                           nominal_below_1_MPa=(passes & (paired.nominal_change_MPa < 1)).sum()))
    save(dest, 'thresholds', counts)
