from pathlib import Path
import argparse
import os
import subprocess
import sys

home = Path(__file__).resolve().parent
topics = ('Mechanics', 'Centrifuge', 'Inference', 'Screening', 'Compatibility')


def run(name, dest, workers, emf, mode, matlab):
    source = home / name / 'Data and Code'
    target = dest / name
    if name != 'Mechanics' or mode == 'test':
        target.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, MPLCONFIGDIR=str(target/'fonts'), PYTHONDONTWRITEBYTECODE='1')
    for flag in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[flag] = '1'

    def call(file, *args):
        cmd = [sys.executable, '-B', '-X', 'utf8', '-u', str(source/file), *map(str, args)]
        print(name, file, *args, flush=True)
        subprocess.run(cmd, cwd=source, env=env, check=True)

    switch = ['--emf'] if emf else []
    if name == 'Mechanics':
        if mode == 'test':
            call('check_inputs.py')
            call('cache_guard.py')
            return
        flags = ['--raw'] if mode == 'full' else []
        if matlab:
            flags.append('--matlab')
        call(Path('..')/'recover.py', target, *flags, *switch)
        return
    compute = target/'analysis'
    if mode == 'plots':
        call('rebuild.py', target/'art', *switch)
        return
    if name == 'Centrifuge':
        call('analyse.py', 'test')
        call('analyse.py', 'example', target/'example')
        if mode == 'test':
            return
        call('analyse.py', 'complete', compute)
        call('compare.py', compute)
        call('collocation.py', target/'collocation.csv')
        call('rebuild.py', target/'art', '--from-analysis', compute, *switch)
    elif name == 'Inference':
        call('analyse.py', '--test')
        call('analyse.py', '--example', '--workers', workers, '--output', target/'example')
        if mode == 'test':
            return
        call('analyse.py', '--workers', workers, '--output', compute)
        call('rebuild.py', target/'art', '--from-analysis', compute, *switch)
    else:
        jobs = ['--jobs', workers] if name == 'Screening' else []
        call('study.py', '--test')
        call('study.py', '--example', *jobs, '--output', target/'example')
        if mode == 'test':
            return
        if name == 'Compatibility' and not emf:
            switch = ['--figures']
        call('study.py', *jobs, '--output', compute, *switch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rebuild jacket and centrifuge calculations in independent output folders.')
    parser.add_argument('destination', type=Path)
    parser.add_argument('--study', choices=topics, nargs='+', default=topics)
    parser.add_argument('--mode', choices=('full', 'test', 'plots'), default='full')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--emf', action='store_true')
    parser.add_argument('--matlab', action='store_true', help='Run the MATLAB checks in a complete Mechanics calculation')
    args = parser.parse_args()
    if args.matlab and ('Mechanics' not in args.study or args.mode != 'full'):
        parser.error('The MATLAB step requires Mechanics and full mode')
    if len(set(args.study)) != len(args.study):
        parser.error('Select a study once per destination')
    if 'Screening' in args.study and args.workers > 8:
        parser.error('Use at most eight workers for Screening')
    dest = args.destination.resolve()
    if dest.is_relative_to(home.parent) or not __debug__ or args.workers <= 0:
        parser.error('Use a separate destination, a positive worker count and Python assertions')
    if args.emf and sys.platform != 'win32':
        parser.error('EMF output uses Windows GDI')
    if any((dest/q).exists() for q in args.study):
        parser.error('Each requested study needs an unused output folder')
    for topic in args.study:
        run(topic, dest, args.workers, args.emf, args.mode, args.matlab)
