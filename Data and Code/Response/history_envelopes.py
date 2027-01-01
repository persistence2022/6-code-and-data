from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import sys
import numpy as np
import pandas as pd

data = Path(__file__).resolve().parents[1]
inputs = data / 'Inference' / 'Data and Code' / 'input'
sys.path.insert(0, str(inputs.parent))
import mechanics


def prepare():
    props = pd.read_csv(data / 'Pile/Data and Code/production/results/main/profiles.csv')
    group = props[props.family == 80].sort_values('interface_m')
    depths = group.interface_m.to_numpy()
    np.testing.assert_array_equal(depths, 5. + np.arange(13) / 4.)
    op, h = mechanics.transfer(depths, group[['k1', 'k2', 'k3']].to_numpy(), .125)
    k = np.array(json.loads((inputs / 'mechanics.json').read_text(encoding='utf-8-sig'))['K80'])
    assert np.max(abs(h / k - 1.)) < 1.e-8
    return op, k, op @ np.linalg.inv(k)


operators, stiffness, coefficients = prepare()


def recover(args):
    source, event, records = args
    rows = []
    with np.load(source / (event + '.npz'), allow_pickle=False) as file:
        for r in records:
            name = ('P50_' if r.mesh_m == .5 else 'P25_') + str(r.b_m)
            first = 4 * (r.pile - 16)
            u = file[name + '_head'][first:first + 4]
            qx, qy = stiffness @ u[:2], stiffness @ u[2:]
            q, m = np.sqrt(qx ** 2 + qy ** 2)
            idx = int(np.argmax(m))
            assert idx == r.moment_index and int(q.argmax()) == r.shear_index
            assert np.max(abs(np.array([m.max() / r.moment_MNm, q.max() / r.shear_MN]) - 1)) <= 1.e-10
            i = (r.b_m - 5) * 4
            bounds = np.max(abs(coefficients[:, :, 0]) * q.max() -
                            abs(coefficients[:, :, 1]) * m.max(), axis=1) / m.max()
            op = operators[i]
            val = np.empty(len(op))
            for j in range(0, len(op), 52):
                v = op[j:j + 52]
                val[j:j + 52] = np.sqrt(np.max((v @ u[:2]) ** 2 + (v @ u[2:]) ** 2, axis=1))
            cur = np.linalg.norm(op @ np.stack([u[:2, idx], u[2:, idx]]).T, axis=1)
            dy = file[name + '_moment'][r.pile - 16]
            values = np.array([bounds.min(), bounds[i], val.max() / m.max(),
                               cur.max() / m.max(), dy.max() / dy[0]])
            denominator_gap = abs(val[0] / m.max() - 1.)
            assert bounds.min() <= bounds[i] <= values[2] + 2.e-10
            assert denominator_gap < 1.e-8 and abs(cur[0] / m.max() - 1.) < 1.e-8
            target = np.array([r.lower_all, r.lower_own, r.static_ratio, r.at_head_max, r.dynamic_ratio])
            err = np.max(abs(values / target - 1.))
            assert err < 1.e-8 and abs(val[0] / r.moment_MNm - 1.) < 1.e-8
            assert int(np.argmax(val)) == int(r.z_static_m * 8)
            assert int(np.argmax(dy)) * r.mesh_m == r.z_dynamic_m
            rows.append([event, r.pile, r.mesh_m, r.b_m, len(q), err, *values, denominator_gap])
    return rows


def run(source, results, output, workers):
    from types import SimpleNamespace
    cases = pd.read_csv(results / 'head_envelopes.csv', dtype={'event': str})
    tasks = [(source, e, [SimpleNamespace(**v) for v in subset.to_dict('records')])
             for e, subset in cases.groupby('event', sort=False)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for group in pool.map(recover, tasks) for r in group]
    assert len(tasks) == 59 and len(rows) == 1416
    cols = ['event', 'pile', 'mesh_m', 'b_m', 'samples', 'max_relative_error',
            'lower_all', 'lower_own', 'static_ratio', 'at_head_max', 'dynamic_ratio', 'head_closure']
    pd.DataFrame(rows, columns=cols).to_csv(output, index=False, float_format='%.17g', mode='x')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(data) or not (1 <= args.workers <= 8) or not __debug__:
        parser.error('Use a new output file outside the source tree and enable assertions')
    run(args.source, args.results, args.output, args.workers)
