import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
MODELS = ('P80d5', 'P80d8')
HEADER = ['event', 'model', 'primary_MNm', 'fine_common_MNm', 'fine_all_MNm',
          'change_common_pct', 'missed_fine_peak_pct', 'change_all_pct']


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def source_data(root):
    primary, fine = {}, {}
    series = [('production/results/main', primary, 2),
              ('results/dates', primary, 2),
              ('results/new', primary, 2),
              ('results/fine', fine, 4)]
    for folder, store, per_metre in series:
        base = root / folder
        support = {s['label']: s for s in rows(base / 'model.csv')}
        for model in MODELS:
            cfg = support[model]
            if tuple(int(cfg[k]) for k in ('nf', 'nt', 'ns')) != (8, 1, per_metre):
                raise ValueError('Unexpected mesh for ' + model)
        digests = {a['stem']: a['digest'] for a in rows(base / 'histories.csv')}
        for r in rows(base / 'demands.csv'):
            ev, model = r['event'], r['model']
            if r['axis'] != 'Y' or model not in MODELS:
                continue
            if (ev, model) in store:
                raise ValueError('Repeated event and model')
            stem = model + '_Y_' + ev
            src = base / 'histories' / (stem + '.npz')
            with src.open('rb') as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != digests[stem]:
                    raise ValueError('The response file differs from its index')
            with np.load(src, allow_pickle=False) as archive:
                m = archive['pile_depth_MNm']
            if m.shape != (3, 65 * per_metre + 1) or not np.isclose(
                    m.max(), float(r['bending_pile_MNm']), rtol=5e-12, atol=0):
                raise ValueError('Inconsistent section envelope')
            store[ev, model] = m
    if primary.keys() != fine.keys():
        raise ValueError('Unpaired response files')
    keys = sorted(primary)
    return dict(event=np.array([e for e, _ in keys]), model=np.array([m for _, m in keys]),
                heads=np.array([16, 17, 18]), z_primary_m=np.arange(131) / 2,
                z_fine_m=np.arange(261) / 4,
                primary_MNm=np.stack([primary[k] for k in keys]),
                fine_MNm=np.stack([fine[k] for k in keys]))


def compare(data):
    event, model = data['event'], data['model']
    keys = list(zip(event, model, strict=True))
    expected = {(e, m) for e in set(event) for m in MODELS}
    if len(set(event)) != 59 or len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Each earthquake must have two distinct support models')
    if not (np.array_equal(data['heads'], [16, 17, 18])
            and np.array_equal(data['z_primary_m'], np.arange(131) / 2)
            and np.array_equal(data['z_fine_m'], np.arange(261) / 4)):
        raise ValueError('Unexpected pile or depth coordinate')
    low, high = data['primary_MNm'], data['fine_MNm']
    for a, n in ((low, 131), (high, 261)):
        if a.shape != (len(keys), 3, n) or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError('Invalid resultant moment')
    primary = low.max(axis=(1, 2))
    common = high[:, :, ::2].max(axis=(1, 2))
    full = high.max(axis=(1, 2))
    if (common <= 0).any() or (primary <= 0).any():
        raise ValueError('All peak moments must be positive')
    return list(zip(event, model, primary, common, full, 100 * abs(primary / common - 1),
                    100 * (1 - common / full), 100 * abs(primary / full - 1), strict=True))


def main():
    parser = argparse.ArgumentParser(description='Separate pile discretization from section sampling under single-axis excitation.')
    parser.add_argument('--source', type=Path, help='Root of the complete response archive')
    parser.add_argument('--save', type=Path, help='New file for extracted section envelopes')
    args = parser.parse_args()
    if args.source is not None:
        data = source_data(args.source)
    else:
        if args.save is not None:
            parser.error('--save requires --source')
        with np.load(ROOT / 'Depth_envelopes.npz', allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files}
    comparisons = compare(data)
    if args.save is not None:
        with args.save.open('xb') as fh:
            np.savez_compressed(fh, **data)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(HEADER)
    writer.writerows(comparisons)


if __name__ == '__main__':
    main()
