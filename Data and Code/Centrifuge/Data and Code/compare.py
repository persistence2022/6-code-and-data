import csv
import math
from pathlib import Path
import sys


def agrees(actual, expected, rtol=1e-9, atol=1e-10):
    if actual == expected:
        return True
    try:
        x = float(actual)
        y = float(expected)
    except ValueError:
        return False
    return (math.isfinite(x) and math.isfinite(y)
            and abs(x - y) <= atol + rtol * abs(y))


def compare_table(reference, result):
    with reference.open(encoding='utf-8-sig', newline='') as ref_file, \
            result.open(encoding='utf-8-sig', newline='') as new_file:
        ref = csv.reader(ref_file, strict=True)
        new = csv.reader(new_file, strict=True)
        names = next(ref)
        if len(names) != len(set(names)) or next(new, None) != names:
            raise ValueError(f'Column mismatch in {result}')
        count = 0
        for count, expected in enumerate(ref, 1):
            actual = next(new, None)
            if actual is None or len(actual) != len(names) or len(expected) != len(names):
                raise ValueError(f'Unexpected shape in {result} at data row {count}')
            for name, x, y in zip(names, actual, expected, strict=True):
                if not agrees(x, y):
                    raise ValueError(f'{result}, row {count}, {name} expected {y} and found {x}')
        if next(new, None) is not None:
            raise ValueError(f'Additional data rows in {result}')
    return count


def compare(reference, computed):
    if reference.resolve() == computed.resolve() or not computed.is_dir():
        raise ValueError('Supply a separate directory containing the calculated results')
    files = sorted(reference.rglob('*.csv'))
    if not files:
        raise FileNotFoundError(reference)
    entries = 0
    for ref in files:
        result = computed / ref.relative_to(reference)
        if ref.samefile(result):
            raise ValueError(f'The two paths refer to the same file for {ref}')
        entries += compare_table(ref, result)
    print(len(files), 'files and', entries, 'rows agree')


if __name__ == '__main__':
    compare(Path(__file__).resolve().parent / 'results', Path(sys.argv[1]))
