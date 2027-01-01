from artwork import *
source = Path(sys.argv[1]).resolve()


def values(file):
    return pd.read_csv(source / (file + '.csv'), dtype={'station': str, 'event': str, 'layout': str})


def demands():
    p = Plate('S44', h=337, rows=2)
    a = p.panel(0, 0, left=34, top=21)
    b = p.panel(0, 1, left=38, top=21)
    static = p.data('profiles', values('coupling_profiles'))
    delta = p.data('contrast', values('coupling_effect'))
    ticks = np.arange(75, 81)
    L(a, delta.eta * 100, delta.contrast_pct, 2, '1 MN shear', True,
      ms=4.8, ls=solid, mfc=teal)
    ref(a, 5, label='5% change')
    axes(a, 'Coupling fraction (%)', 'Change in peak moment (%)', xt=ticks,
         yt=range(7), xl=(74.7, 80.3), yl=(-.28, 6))
    p.legend(a, 2)
    for z, j in [(5, 1), (8, 0)]:
        sample = static[static.b_m == z]
        L(b, sample.eta * 100, sample.depth_m, j, str(z) + ' m interface', True,
          ms=4.5 if z == 5 else 3.8, mfc='white' if z == 5 else blue)
    axes(b, 'Coupling fraction (%)', 'Peak depth (m)', xt=ticks, yt=[5.4, 5.6, 5.8, 6],
         xl=(74.7, 80.3), yl=(6.14, 5.29))
    p.legend(b, 2)
    rec = values('pile_and_jacket').sort_values('nominal_change_MPa')
    rec['rank'] = np.arange(1, len(rec) + 1)
    p.data('events', rec)
    c = p.panel(1, 0, left=45, top=21, right=13)
    d = p.panel(1, 1, left=35, top=21)
    low = rec.nominal_change_MPa < 1
    logaxis(c, 'x', [.0001, .001, .01, .1, 1, 10])
    c.minorticks_off()
    ref(c, 1, True, ls=dots)
    ref(c, 5)
    for i, within, tag in [(0, low, 'Below 1 MPa'), (1, ~low, 'At least 1 MPa')]:
        dot(c, rec.nominal_change_MPa[within], rec.pile_pct[within], i, tag,
            ms=4.1, mew=.83, mfc='white' if i == 0 else rust)
    axes(c, 'Nominal bending stress increase (MPa)', 'Pile moment increase (%)',
         yt=[5, 5.25, 5.5, 5.75, 6], xl=(.000052, 19), yl=(4.82, 6.23))
    p.legend(c, 2)
    ref(d, 0, ls=solid, lw=.65)
    dot(d, rec['rank'], rec.pile_pct, 2, 'Pile bending', ms=3.15, mfc='white')
    dot(d, rec['rank'], rec.jacket_pct, 3, 'Jacket stress', ms=2.5, mfc=purple)
    axes(d, 'Rank by pile stress increase', 'Change in peak (%)',
         xt=[1, 10, 20, 30, 40, 50, 59], yt=range(-1, 7),
         xl=(-.8, 60.8), yl=(-1.45, 6.55))
    p.legend(d, 2)
    p.done()


def adjacent():
    p = Plate('S45', h=354, rows=2)
    a = p.panel(0, 0, left=39, top=23, right=8)
    b = p.panel(0, 1, left=38, top=23, right=12)
    rec = p.data('shear', values('adjacent_moments'))
    x = np.arange(2)
    ref(a, 0, ls=solid, lw=.65)
    for k, (tag, text, colour) in enumerate([('M2', 'From M2 moments', teal),
                                             ('equality', 'Peak fit', purple)]):
        sub = rec[rec.fit == tag].set_index('force').loc[['LoadCell', 'SG']]
        a.bar(x + (k - .5) * .315, sub.mean_shear_N, width=.3, color=colour,
              edgecolor='white', lw=.45, hatch='' if k == 0 else '///', label=text)
    a.set_xticks(x, ['Load cell', 'Strain gauges'])
    axes(a, 'Force used to match tests', 'Mean shear (N)',
         yt=range(-30, 51, 10), xl=(-.56, 1.56), yl=(-34, 55))
    p.legend(a, 2, handlelength=1.5)
    ref(b, 0, ls=solid, lw=.68)
    ref(b, 0, True, ls=dots, lw=.76)
    for group, j, lab in [('LoadCell', 0, 'Load cell'), ('SG', 1, 'Strain gauges')]:
        sel = rec[(rec.force == group) & rec.fit.isin(['equality', 'offset', 'tie'])]
        sel = sel[sel.shift_pct > -1.01].sort_values('shift_pct')
        L(b, sel.shift_pct, sel.mean_shear_N, j, lab, False)
        at = sel[sel.fit == 'equality']
        dot(b, at.shift_pct, at.mean_shear_N, j, ms=4.4, mfc='white')
    tie = rec[(rec.force == 'LoadCell') & (rec.fit == 'tie')]
    dot(b, tie.shift_pct, tie.mean_shear_N, 2, 'Tie', ms=5.4, mfc=teal)
    axes(b, 'Offset from the M2 peak (%)', 'Fitted mean shear (N)',
         xt=[-1, -.5, 0, .5, 1], yt=[-35, -25, -15, -5, 0, 5],
         xl=(-1.035, 1.035), yl=(-37, 6.7))
    p.legend(b, 3, handlelength=1.52, columnspacing=.79, handletextpad=.4)
    more = p.data('series', values('shear_series'))
    for col, name in enumerate(['LoadCell', 'SG']):
        ax = p.panel(1, col, left=39 if not col else 38, top=22, right=12)
        w = more[more.force == name].sort_values('level_pct')
        ref(ax, 0, ls=dashes, color=grey, lw=.72)
        for feature, j, label, mark, stroke in [('M1_N', 0, 'M1', 's', dots),
                                                ('M2_N', 2, 'M2', '^', solid),
                                                ('model_N', 1, 'Surface fit', 'o', dashes)]:
            L(ax, w.level_pct, w[feature], j, label, True, ms=4.4,
              ls=stroke, mfc=teal if j == 2 else 'white', marker=mark)
        instrument = 'load cell' if col == 0 else 'strain gauges'
        axes(ax, 'M1 displacement (% of diameter)', 'Mean shear (N), ' + instrument,
             xl=(.02, 10.5), yl=(-88, 90), xt=[1, 2, 4, 6, 8, 10], yt=[-80, -40, 0, 40, 80])
        p.legend(ax, 3, handlelength=1.8)
    p.done()


def paired(df, keys, layout):
    one = df[df.layout == '6']
    two = df[df.layout == layout]
    return one.merge(two, on=keys, validate='1:1', suffixes=('_one', '_two'))


def errors():
    p = Plate('S46', h=354, rows=2)
    a = p.panel(0, 0, left=36, top=22)
    b = p.panel(0, 1, left=36, top=22, right=13)
    c = p.panel(1, 0, left=36, top=22, right=13)
    d = p.panel(1, 1, left=36, top=22, right=13)
    events = values('events').query('mesh_m == 0.5')
    cases = values('readings').query('mesh_m == 0.5')
    levels = ['joint', 'every', 'centre_all']
    counts = events.groupby('layout', as_index=False)[levels].sum()
    p.data('counts', counts)
    for j, (layout, tag, colour) in enumerate([('6', '6 m', teal), ('2.5+6', '2.5 and 6 m', purple)]):
        heights = counts[counts.layout == layout][levels].to_numpy().ravel()
        pos = np.arange(3) + (j - .5) * .34
        a.bar(pos, heights, width=.327, color=colour, edgecolor='white', lw=.5,
              hatch='' if j == 0 else '///', label=tag)
        for left, height in zip(pos, heights):
            a.text(left, height + 1, str(int(height)), color=colour, ha='center', va='bottom',
                   fontsize=8.7, fontweight='bold')
    a.set_xticks(np.arange(3), ['Joint', 'All readings', 'Centre'])
    axes(a, 'Criterion at all four interfaces', 'Events out of 50',
         yt=range(0, 51, 10), xl=(-.55, 2.55), yl=(0, 50))
    p.legend(a, 2, handlelength=1.4)
    for panel, code, frame, keys, layout, col, maximum, ticks, label, tag in [
        (b, 'all_readings', events, ['event'], '2.5+6', 'max_error_pct', .55,
         np.arange(6) / 10, 'Worst error with both gauges (%)', '20 events'),
        (c, 'centre', cases, ['event', 'b_m'], '2.5+6', 'centre_error_pct', 1.,
         np.arange(6) / 5, 'Centre error with both gauges (%)', '164 cases'),
        (d, 'fallback', events, ['event'], 'fallback', 'max_error_pct', .8,
         np.arange(5) / 5, 'Worst error with fallback (%)', '38 events')]:
        comp = paired(frame, keys, layout)
        if col == 'max_error_pct':
            comp = comp[(comp.every_one == 1) & (comp.every_two == 1)]
        comp = comp.dropna(subset=[col + '_one', col + '_two'])
        assert len(comp) == int(tag.split()[0])
        x, y = comp[col + '_one'], comp[col + '_two']
        p.data(code, comp[keys + ['station_one', col + '_one', col + '_two']])
        if code == 'centre':
            delta = np.sort((y - x).to_numpy())
            positions = np.arange(1, len(delta) + 1)
            ref(panel, 0, color=grey, ls=solid, lw=.7)
            for cond, colour, text in [(delta < -1e-9, teal, 'Lower'), (delta > 1e-9, rust, 'Higher')]:
                panel.vlines(positions[cond], 0, delta[cond], color=colour, lw=1.12,
                             label=text + ' (' + str(cond.sum()) + ')')
            axes(panel, 'Rank by change in absolute error', 'Change at centre (pp)',
                 xt=[1, 40, 80, 120, 164], xl=(-2, 167))
            p.legend(panel, 2, handlelength=1.9)
            continue
        panel.plot([0, maximum], [0, maximum], color=grey, lw=.82, ls=dashes, label='Equal errors')
        for mask, marker, colour, caption in [(y < x - 1e-9, 'o', teal, 'Lower'),
                                                (y > x + 1e-9, 's', rust, 'Higher'),
                                                ((y - x).abs() <= 1e-9, 'D', navy, 'Equal')]:
            if mask.any():
                text = caption + ' (' + str(mask.sum()) + ')'
                panel.plot(x[mask], y[mask], ls='none', marker=marker, color=colour, ms=4.1,
                           mfc='white' if marker == 'o' else colour, mew=.82, label=text)
        axes(panel, ('Centre' if col == 'centre_error_pct' else 'Worst') + ' error at 6 m (%)',
             label, xt=ticks, yt=ticks, xl=(-.025 * maximum, maximum), yl=(-.03 * maximum, maximum))
        p.legend(panel, 4, handlelength=1.17, columnspacing=.65, handletextpad=.32, fontsize=8.65)
    p.done()


def radius():
    pilot = '--trial' in sys.argv
    p = Plate('S47', h=189 if pilot else 364, rows=1 if pilot else 2)
    df = values('readings').query("mesh_m == .25 and b_m == 5 and allowance == 'fixed' and layout == '6'")
    bounds = values('axial_refinement').query("b_m == 5 and layout == '6'")
    for j, name in enumerate(['URZ', 'GRZ']):
        a = p.panel(0, j, left=39, top=23, right=10)
        case = df[df.station == name].sort_values('step_m', ascending=False)
        tail = bounds[bounds.station == name].iloc[0]
        ref(a, 1, color=rust, label='1% limit', ls=dashes, lw=.9)
        data_rows = []
        for k, idx, lab in [('global', 3, 'Global'), ('local', 2, 'In range')]:
            lo, hi = tail[k + '_low_pct'], tail[k + '_high_pct']
            assert hi - lo < 2.e-6
            y = [*case[k + '_radius_pct'], (lo + hi) / 2]
            data_rows.append(dict(scope=k, step_050_pct=y[0], step_025_pct=y[1],
                                  axial_min_pct=lo, axial_max_pct=hi))
            L(a, np.arange(3), y, idx, lab, True, ms=5., ls=solid if idx == 3 else cross,
              mfc=purple if idx == 3 else 'white')
        p.data(name, data_rows)
        a.set_xticks([0, 1, 2], ['0.50 m', '0.25 m', 'Adaptive'])
        axes(a, 'Section sampling at ' + name, 'Worst radius (%)', yt=[.85, .90, .95, 1, 1.05, 1.10],
             xl=(-.16, 2.16), yl=(.825, 1.135))
        p.legend(a, 3, handlelength=1.66, columnspacing=.83, handletextpad=.35)
    if not pilot:
        d = values('paired_errors').query("setting != 'primary'").copy()
        d['change'] = (d.gain_min_pp + d.gain_max_pp) * .5
        rank = d[d.setting == 'common'].sort_values('change')
        assert len(rank) == 20 and d.groupby('event').size().eq(3).all()
        ranks = dict(zip(rank.event, range(1, len(rank) + 1)))
        d['rank'] = d.event.map(ranks)
        c = p.panel(1, 0, left=39, top=23, right=10)
        ref(c, 0, color=grey, ls=solid, lw=.7)
        u = p.data('sampling', d.sort_values(['rank', 'setting']))
        seq = ['common', 'dense', 'adaptive']
        for k, (code, marker, tag, colour) in enumerate(zip(seq, ['o', 's', '^'],
                                                            ['0.50 m', '0.25 m', 'Adaptive'],
                                                            [navy, teal, rust])):
            df = u[u.setting == code]
            c.scatter(df['rank'] + .31 * (k-1), df.change, marker=marker, s=10.4, linewidths=.68,
                      edgecolors=colour, facecolors='white' if k < 2 else colour, label=tag)
        axes(c, 'Event rank at 0.50 m', 'Error reduction (pp)', xt=[1, 5, 10, 15, 20],
             yt=[0, .1, .2, .3], xl=(.13, 20.87), yl=(-.047, .34))
        p.legend(c, 3, handlelength=1.05, columnspacing=.78, handletextpad=.33)
        h = d[d.event == '2019p882948'].set_index('setting').loc[seq].reset_index()
        p.data('HBHS', h)
        a = p.panel(1, 1, left=39, top=23, right=10)
        for code, label, j in [('deep', '6 m', 2), ('pair', '2.5 and 6 m', 3)]:
            y = .5 * (h['error_low_pct_' + code] + h['error_high_pct_' + code])
            L(a, np.arange(3), y, j, label, True, ms=4.9, mfc='white' if j == 2 else purple,
              ls=solid if j == 2 else dashes)
        a.set_xticks([0, 1, 2], ['0.50 m', '0.25 m', 'Adaptive'])
        axes(a, 'Section sampling at HBHS', 'Worst error (%)', yt=[.10, .13, .16, .19, .22],
             xl=(-.16, 2.16), yl=(.092, .232))
        p.legend(a, 2, handlelength=1.66)
    p.done()



def constrained():
    p = Plate('S48', h=188, rows=1)
    a = p.panel(0, 0, left=38, top=23, right=9)
    b = p.panel(0, 1, left=39, top=23, right=10)
    d = values('constrained_events')
    d = d[(d.available == 1) & (d.allowance == 'fixed') & (d.mesh_m == d.step_m)].copy()
    d['gain_pp'] = d.single_error_pct - d.projected_error_pct
    v = d.query('mesh_m == 0.5').sort_values('switch_bound_pct').copy()
    assert len(v) == 38 and len(d) == 75
    v['rank'] = np.arange(1, len(v) + 1)
    p.data('bounds', v)
    ref(a, 1, ls=dashes, color=grey)
    selected = v[v.adjusted == 1]
    a.vlines(selected['rank'], selected.projected_bound_pct, selected.switch_bound_pct,
             colors=grey, linewidth=.72, zorder=1)
    for k, key, shape, colour, tag in [(0, 'switch', 's', rust, 'Before'),
                                       (1, 'projected', 'o', teal, 'After projection')]:
        chart = selected if k else v
        a.scatter(chart['rank'], chart[key + '_bound_pct'], s=11.2 if k else 10.3,
                  marker=shape, facecolors=teal if k else 'white',
                  edgecolors=colour, linewidths=.72, label=tag)
    axes(a, 'Event rank before projection', 'Worst admissible error (%)',
         xl=(-.15, 39.15), yl=(.65, 1.62), xt=[1, 10, 20, 30, 38],
         yt=[.7, .85, 1, 1.15, 1.3, 1.45, 1.6])
    p.legend(a, 2, handlelength=1.2)
    order = v.sort_values('gain_pp')
    d['rank'] = d.event.map(dict(zip(order.event, range(1, 39))))
    assert d['rank'].notna().all()
    p.data('simulated', d.sort_values(['rank', 'mesh_m']))
    ref(b, 0, ls=solid, color=grey, lw=.78)
    for k, step, shape, colour, tag in [(0, .5, 'o', navy, '0.50 m'),
                                       (1, .25, 's', teal, '0.25 m')]:
        sel = d[d.mesh_m == step]
        b.scatter(sel['rank'] + .45 * (k - .5), sel.gain_pp, marker=shape,
                  edgecolors=colour, linewidths=.72, facecolors=colour if k else 'white',
                  s=8.1 if k else 10.6, label=tag)
    axes(b, 'Event rank at 0.50 m', 'Error reduction (pp)', xt=[1, 10, 20, 30, 38],
         yt=[0, .05, .1, .15, .2, .25], xl=(-.15, 39.15), yl=(-.048, .285))
    p.legend(b, 2, handlelength=1.2)
    p.done()



def information():
    p = Plate('S49', h=365, rows=2)
    a = p.panel(0, 0, left=36, right=10, top=23)
    base = values('information_by_event').sort_values(['single_radius_pct', 'event']).copy()
    base['order'] = np.arange(1, len(base) + 1)
    p.data('radii', base)
    ref(a, 1, ls=dashes, lw=.85, color=grey)
    for tag, j, desc in [('radius_pct', 1, 'Head motions only'), ('single_radius_pct', 2, 'With 6 m gauge')]:
        dot(a, base.order, base[tag], j, desc, ms=3.6, mfc='white' if j == 1 else teal)
    axes(a, 'Event rank by radius at 6 m', 'Global radius (%)', xl=(-.6, 51.5),
         yl=(.40, 3.46), xt=[1, 10, 20, 30, 40, 50], yt=[.5, 1, 1.5, 2, 2.5, 3, 3.5])
    p.legend(a, 2, handlelength=1.25)
    b = p.panel(0, 1, left=36, right=10, top=23)
    sample = base[base.single_all == 1].sort_values(['single_error_pct', 'event']).copy()
    sample['order'] = np.arange(1, len(sample) + 1)
    assert len(sample) == 38
    p.data('errors', sample)
    ref(b, 1, ls=dashes, lw=.85, color=grey)
    for k, (field, j, desc) in enumerate([('minimax_pct', 1, 'All profiles'),
                                         ('single_error_pct', 2, '6 m'),
                                         ('projected_error_pct', 0, 'Projected')]):
        dot(b, sample.order + (.22 if k == 2 else -.22 if k == 1 else 0),
            sample[field], j, desc, ms=3.6, mfc='white' if k != 1 else teal)
    axes(b, 'Event rank by error at 6 m', 'Worst error (%)', xl=(-.4, 39.4),
         yl=(-.04, 3.09), xt=[1, 10, 20, 30, 38], yt=[0, .5, 1, 1.5, 2, 2.5, 3])
    p.legend(b, 3, handlelength=1.18)
    c = p.panel(1, 0, left=37, right=10, top=23)
    table = values('calibration_summary').set_index('rule')
    floors = table.loc[['zero', 'original', 'low', 'high']].reset_index()
    p.data('floors', floors)
    u = np.arange(4)
    for k, (col, clr, title) in enumerate([('single_good', teal, '6 m'),
                                            ('pair_good', purple, '2.5 and 6 m')]):
        at = u + (k - .5) * .34
        c.bar(at, floors[col], width=.31, color=clr, hatch='' if k == 0 else '///',
              edgecolor='white', lw=.42, label=title)
        for x, y in zip(at, floors[col]):
            c.text(x, y + 1.1, str(int(y)), color=clr, fontsize=8.65, ha='center', va='bottom')
    c.set_xticks(u, ['0', '0.0021', '0.01', '0.1'])
    axes(c, 'Equivalent strain floor (microstrain)', 'Events meeting 1% throughout',
         xl=(-.54, 3.54), yl=(0, 50), yt=[0, 10, 20, 30, 40, 50])
    p.legend(c, 2, handlelength=1.5)
    d = p.panel(1, 1, left=58, right=9, top=23, ygrid=False)
    w = values('target_intervals')
    w = w[(w.omitted == 'SYZ') & (w.b_m == 6)].iloc[0]
    truth, deep, extra = w.target_MNm * 1000, w.single_MNm * 1000, w.estimate_MNm * 1000
    bands = [('6 m targets', 2, w.interval_min_MNm * 1000, w.interval_max_MNm * 1000, teal),
             ('Admissible', 1, w.fit_min_MNm * 1000, w.fit_max_MNm * 1000, blue),
             ('Within 1%', 0, truth * .99, truth * 1.01, rust)]
    p.data('intervals', pd.DataFrame(
        [dict(range=k, lower_kNm=x0, upper_kNm=x1, target_kNm=truth, single_kNm=deep,
              projected_kNm=extra) for k, i, x0, x1, clr in bands]))
    ref(d, truth * 1.01, True, ls=dashes, color=rust, lw=.84)
    for k, y, x0, x1, clr in bands:
        d.plot([x0, x1], [y, y], color=clr, lw=1.45, marker='|', ms=9., mew=1.15)
    dot(d, [truth], [2], 1, 'Target', marker='s', ms=5.3, mfc=rust)
    dot(d, [deep, deep], [1, 0], 2, '6 m', mfc='white', ms=5.3, mew=1.25)
    dot(d, [extra, extra], [1, 0], 0, 'Projected', ms=4.8, mfc=blue)
    d.set_yticks([0, 1, 2], [v[0] for v in bands[::-1]])
    axes(d, 'Peak bending moment (kN m)', '', xl=(229, 235.7), yl=(-.42, 2.42),
         xt=[229, 230, 231, 232, 233, 234, 235])
    p.legend(d, 3, handlelength=1.2)
    p.done()


if __name__ == '__main__':
    demands()
    adjacent()
    if '--trial' not in sys.argv:
        errors()
        constrained()
        information()
    radius()
