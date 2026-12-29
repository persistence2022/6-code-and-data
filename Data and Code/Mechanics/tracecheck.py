from pathlib import Path
import csv
import math


def check(folder, fresh):
    path = Path(folder)/'results/matlab/crosscheck.csv'
    if not path.exists() and not fresh:
        path = Path(folder)/'reference_checks/crosscheck.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        traces = list(csv.DictReader(f))
    keys = {(name, channel) for name in ('K80', 'P80d5')
            for channel in ('D', 'R', 'J', 'normal_MPa')}
    keys.add(('P80d5', 'pile_MNm'))
    seen = {(row['model'], row['response']) for row in traces}
    assert seen == keys and len(traces) == len(keys)
    errors = [float(row['traceRel']) for row in traces]
    assert all(math.isfinite(x) and 0.0 <= x <= 1.0e-6 for x in errors)
    print('MATLAB trace table', 'recalculated' if fresh else 'supplied',
          len(traces), 'largest normalized error', max(errors), flush=True)
    return max(errors)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Check each normalized time-trace error against the criterion for Fig. S5.')
    p.add_argument('folder', type=Path)
    p.add_argument('--recalculated', action='store_true')
    args = p.parse_args()
    if not __debug__:
        p.error('Keep Python assertions enabled')
    check(args.folder, args.recalculated)
