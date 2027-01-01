from pathlib import Path
import argparse
import csv
import json
import numpy as np

base = Path(__file__).resolve().parents[1] / 'Inference' / 'Data and Code' / 'input'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, records):
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(records[0]))
        w.writeheader()
        w.writerows(records)


def load_coefficients(source, example):
    profiles = {}
    z = np.arange(521) / 8.
    for row in read(source / 'sections.csv'):
        if int(row['family']) == 80:
            profiles.setdefault(float(row['b_m']), []).append(
                [float(row[k]) for k in ('z_m', 'shear_factor_m', 'moment_factor')])
    assert len(profiles) == (2 if example else 13)
    result = {}
    for b, v in sorted(profiles.items()):
        a = np.array(v)
        np.testing.assert_array_equal(a[:, 0], z)
        np.testing.assert_allclose(a[0, 1:], [0., -1.], rtol=0., atol=1.e-12)
        result[b] = a[:, 1:]
    return result


def scan(inp, coeff, example):
    with (inp / 'mechanics.json').open(encoding='utf-8-sig') as f:
        k = np.array(json.load(f)['K80'])
    events = read(inp / 'earthquakes.csv')
    assert len({e['event'] for e in events}) == len(events) == 59
    depth = np.arange(521) / 8.
    dual = np.abs(np.stack(list(coeff.values())))
    cases, curves = [], []
    for meta in events[:2] if example else events:
        event = meta['event']
        with np.load(inp / 'peaks' / (event + '.npz'), allow_pickle=False) as f:
            for tag, mesh in [('P50', .5), ('P25', .25)]:
                for b in ((5, 8) if example else (5, 6, 7, 8)):
                    name = tag + '_' + str(b)
                    dynamic = f[name + '_moment']
                    for j, pile in enumerate((16, 17, 18)):
                        key = name + '_head_' + str(pile)
                        head = f[key]
                        index = f[key + '_index']
                        x, y = k @ head[:2], k @ head[2:]
                        q, m = np.hypot(x, y)
                        iq, im = int(np.argmax(q)), int(np.argmax(m))
                        assert q[iq] > 0. and m[im] > 0.
                        ratio = m[im] / q[iq]
                        lower = np.max(dual[:, :, 0] / ratio - dual[:, :, 1], axis=1)
                        r = np.hypot(coeff[b] @ x, coeff[b] @ y)
                        p = r.max(axis=1)
                        snap = r[:, im].max() / m[im]
                        static_ratio = p.max() / m[im]
                        own = lower[list(coeff).index(b)]
                        assert np.isfinite(r).all() and own <= static_ratio + 1.e-9
                        assert abs(p[0] / m[im] - 1.) < 1.e-11
                        cases.append(dict(event=event, station=meta['station'], pile=pile,
                                          mesh_m=mesh, b_m=b, shear_MN=q[iq],
                                          moment_MNm=m[im], ratio_m=ratio, lower_all=lower.min(),
                                          lower_own=own, at_head_max=snap,
                                          static_ratio=static_ratio, z_static_m=depth[np.argmax(p)],
                                          dynamic_ratio=dynamic[j].max() / dynamic[j, 0],
                                          z_dynamic_m=mesh * int(np.argmax(dynamic[j])),
                                          shear_index=int(index[iq]), moment_index=int(index[im])))
                        if event == '1612426' and b == 5 and mesh == .5 and pile == 16:
                            for i, z in enumerate(depth):
                                curves.append(dict(z_m=z, at_head_max=r[i, im] / m[im],
                                                   at_shear_max=r[i, iq] / m[im],
                                                   envelope=p[i] / m[im]))
    return cases, curves


def run(out, example):
    coeff = load_coefficients(out, example)
    cases, curves = scan(base, coeff, example)
    assert len(cases) == (24 if example else 1416)
    write(out / 'head_envelopes.csv', cases)
    if not example:
        assert len(curves) == 521
        write(out / 'head_example.csv', curves)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('results', type=Path)
    p.add_argument('--example', action='store_true')
    args = p.parse_args()
    folder = args.results.resolve()
    if folder.is_relative_to(base.parents[2]) or not __debug__:
        p.error('Use an output folder outside the source tree and enable assertions')
    run(folder, args.example)
