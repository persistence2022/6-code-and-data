from pathlib import Path
from collections import Counter
from argparse import ArgumentParser
import csv
import gzip
import hashlib

here = Path(__file__).resolve().parent
mechanics = here / 'Mechanics' / 'Data and Code'
inference = here / 'Inference' / 'Data and Code' / 'input'
screening = here / 'Screening' / 'Data and Code'
compatibility = here / 'Compatibility' / 'Data and Code' / 'input'


def content(path):
    reader = gzip.open if path.suffix == '.gz' else open
    with reader(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_table(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def compare(source, other):
    if content(source) != content(other):
        raise ValueError(f'Different contents in {source} and {other}')


def compare_records(base):
    seen = {}
    for folder, result, n in [('input', 'production/results/main', 25),
                              ('external/dates', 'results/dates', 15),
                              ('external/new', 'results/new', 19)]:
        keep = [r for r in read_table(base / folder / 'selection.csv') if r['filter'] == 'retained']
        obs = {r['event']: r for r in read_table(base / result / 'motions.csv')}
        assert len(keep) == len(obs) == n
        assert keep == read_table(screening / folder / 'selection.csv')
        for row in keep:
            e = row['event']
            assert e not in seen
            record = obs[e]
            assert record['station'] == row['station'] and record['event_date'] == row['date']
            name = Path(folder) / 'motions' / (e + '.csv.gz')
            compare(base / name, screening / name)
            seen[e] = record
    earthquakes = read_table(inference / 'earthquakes.csv')
    assert len(earthquakes) == len(seen) == 59
    assert {r['event'] for r in earthquakes} == set(seen)
    for r in earthquakes:
        m = seen[r['event']]
        assert all(r[k] == m[k] for k in r if k != 'group')
        group = 'dates' if m['split'] in ('earlier', 'later') else m['split']
        assert r['group'] == group
    counts = Counter(r['group'] for r in earthquakes)
    assert counts == dict(development=9, evaluation=16, dates=15, new=19)
    calibration = {r['station'] for r in earthquakes if r['group'] == 'development'}
    evaluation = {r['station'] for r in earthquakes if r['group'] != 'development'}
    assert len(calibration) == 7 and len(evaluation) == 45
    assert calibration & evaluation == {'TBAS'}
    print('Events', len(seen), 'calibration and evaluation stations', len(calibration), len(evaluation),
          'shared', *sorted(calibration & evaluation))


def compare_models(base):
    for file in (screening / 'input' / 'reference').rglob('*'):
        if file.is_file():
            compare(file, base / file.relative_to(screening))
    compare(screening / 'input/soil/layer_profiles.csv', base / 'input/stage1/layer_profiles.csv')
    targets = read_table(inference / 'layers.csv')
    raw = read_table(base / 'results/density/all/profiles.csv')
    assert len(raw) == len(targets) == 769
    for i, (a, b) in enumerate(zip(raw, targets, strict=True)):
        assert all(a[k] == b[k] for k in b), i
        assert float(a['interface_m']) == 5 + i / 256
    files = [f for f in inference.rglob('*') if f.is_file() and f.suffix in ('.json', '.csv', '.npz')]
    assert len(files) == 62
    for path in files:
        compare(path, compatibility / 'mechanics' / path.relative_to(inference))
    print('Interface depths', len(targets), 'shared inputs', len(files))


def compare_response_tables(base):
    paths = [p.relative_to(compatibility) for p in compatibility.rglob('*')
             if p.is_file() and p.suffix in ('.csv', '.gz') and
             p.relative_to(compatibility).parts[0] != 'mechanics']
    assert len(paths) == 52
    for name in sorted(paths):
        compare(base / 'results' / name, compatibility / name)
    spans = Path('results/paired_sensors/spans')
    for name in ('derivatives.csv.gz', 'operators.csv.gz'):
        compare(base / spans / name, mechanics / spans / name)
    print('Response and interval tables', len(paths), 'compressed span tables', 2)


def main():
    p = ArgumentParser(description='Compare shared earthquake, soil and response inputs across the numerical studies.')
    p.add_argument('--mechanics', type=Path,
                   help='Data and Code directory from a complete Mechanics calculation')
    args = p.parse_args()
    if not __debug__:
        p.error('Keep Python assertions enabled')
    base = args.mechanics.resolve() if args.mechanics else mechanics
    compare_records(base)
    compare_models(base)
    if args.mechanics:
        compare_response_tables(base)


if __name__ == '__main__':
    main()
