from pathlib import Path
import argparse
import json
from fetch_histories import valid
import os
import re
import shutil
import subprocess
import sys
import zipfile

root = Path(__file__).resolve().parent


def run(dest, mode, workers, emf, matlab, source=None):
    if mode in ('matched','histories','full'):
        archives=json.loads((root/'history_files.json').read_text(encoding='utf-8-sig'))
        expected={'Inference.zip','Pile_recovery.zip'}
        if len(archives)!=2 or {r['name'] for r in archives}!=expected:
            raise ValueError('Expected the two motion archives in history_files.json')
        for spec in archives:
            if not valid(root/'Histories'/spec['name'],spec):
                raise FileNotFoundError('Missing or inconsistent motion archive '+spec['name']+
                                        '. Check Histories and run python fetch_histories.py before '+mode+' mode.')
    dest.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, MPLCONFIGDIR=str(dest / 'fonts'), PYTHONDONTWRITEBYTECODE='1')
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'

    def call(area, script, *args, out=None):
        cwd = root / area / 'Data and Code' if area else root
        cmd = [sys.executable, '-B', '-X', 'utf8', '-u', script, *map(str, args)]
        print(area or 'Article', script, *args, flush=True)
        if out is None:
            subprocess.run(cmd, cwd=cwd, env=env, check=True)
        else:
            with (dest / out).open('xb') as file:
                subprocess.run(cmd, cwd=cwd, env=env, check=True, stdout=file)

    flags = ['--emf'] if emf else []

    def contrasts(which):
        call('', 'Response/analyse.py', dest / 'Response', which, '--workers', workers, *flags)

    def decision(action):
        call('', 'Decision/run.py', dest / 'Decision', action, '--workers', workers, *flags)

    if mode in ('trial', 'evidence'):
        decision(mode)
        return
    if mode == 'bounds':
        call('', 'Response/boundary.py', dest / 'Response/results/boundary')
        call('', 'Response/section_equilibrium.py', root / 'Response/results/head',
             dest / 'Response/results/boundary/section_extrema.csv')
        return
    if mode in ('integration','pilot'):
        call('', 'Response/integration.py', dest / 'Response/results/integration', '--workers', workers,
             *(['--pilot'] if mode=='pilot' else []))
        return
    if mode in ('response','example'):
        contrasts(mode)
        return

    def paired(analysis):
        call('', 'compare_studies.py', '--mechanics', analysis / 'Mechanics' / 'Data and Code')
        call('Inference', 'extract_histories.py', analysis / 'Mechanics' / 'Data and Code',
             dest / 'Responses')
        call('', 'layer_moments.py', dest / 'Layers', '--histories', dest / 'Responses/histories')
        call('Direction', 'rebuild.py', dest / 'Direction', '--layers', dest / 'Layers', *flags)
        call('', 'tolerance.py', dest / 'Tolerance' / 'analysis', '--analysis', analysis)
        call('', 'tolerance_plot.py', dest / 'Tolerance/art', '--results', dest / 'Tolerance/analysis', *flags)
        call('', 'compare_pairs.py', dest)

    if mode == 'matched':
        paired(source)
        print('Completed', mode, flush=True)
        return
    if mode == 'histories':
        series = dest / 'pile_series'
        series.mkdir()
        with zipfile.ZipFile(root / 'Histories' / 'Pile_recovery.zip') as archive:
            if len(archive.namelist()) != 100:
                raise ValueError('Expect 100 case histories')
            for item in archive.infolist():
                key = Path(item.filename).name
                if not re.fullmatch(r'K(75|80)_[XY]_[0-9p]+\.npz', key):
                    raise ValueError(key)
                with archive.open(item) as a, (series / key).open('xb') as b:
                    shutil.copyfileobj(a, b)
        call('Pile', 'recover_peaks.py', '--series', series, '--output', dest / 'pile')
        call('Inference', 'extract_histories.py', root / 'Histories' / 'Inference.zip', dest / 'inference')
        call('', 'layer_moments.py', dest / 'Layers', '--histories', dest / 'inference/histories')
        call('', 'compare_pairs.py', dest, '--layers-only')
        call('', 'Response/history_envelopes.py', dest / 'inference/histories', root / 'Response/results/head',
             dest / 'history_peaks.csv', '--workers', workers)
        print('Completed', mode, flush=True)
        return
    call('Overview', 'moment_ranges.py', out='moment_ranges.csv')
    call('Model', 'make_table.py', out='Table1.csv')
    call('Model', 'compare_depths.py', out='Depth_comparisons.csv')
    call('', 'compare_studies.py')
    call('', 'comparisons.py', dest / 'comparisons.csv')
    call('Pile', 'recover_peaks.py', '--output', dest / 'recovered')
    if mode == 'test':
        decision('test')
        contrasts('example')
        call('', 'tolerance.py', dest / 'Tolerance/grid', '--grid-only')
        call('Direction', 'earthquakes.py', 'test', dest / 'direction_tests')
    if mode in ('plots', 'full'):
        call('Pile', 'rebuild.py', 'all' if mode == 'full' else 'figures', '--output', dest / 'Pile', *flags)
    if mode == 'plots':
        decision('plots')
        contrasts('plots')
        call('Direction', 'rebuild.py', dest / 'Direction', *flags)
        call('', 'tolerance_plot.py', dest / 'Tolerance/art', *flags)
    if mode == 'full':
        for case in ('single', 'mesh', 'sensitivity', 'critical', 'resolution', 'rotations'):
            folder = dest / 'DirectionalResponses' / case
            call('Direction', 'earthquakes.py', case, folder, '--workers', workers)
            call('Direction', 'compare.py', case, folder)
        folder = dest / 'DirectionalResponses' / 'sections'
        call('Direction', 'sections.py', folder)
        call('Direction', 'compare.py', 'sections', folder)
    call('', 'study_all.py', dest, '--mode', mode, '--workers', workers, *flags, *(['--matlab'] if matlab else []))
    if mode == 'full':
        contrasts('response')
        call('', 'Response/integration.py', dest / 'Response/results/integration',
             '--results', dest / 'Response/results', '--workers', workers)
        call('', 'Response/boundary.py', dest / 'Response/results/boundary', '--results', dest / 'Response/results')
        call('', 'Response/section_equilibrium.py', dest / 'Response/results/head',
             dest / 'Response/results/boundary/section_extrema.csv')
        src = dest / 'Mechanics' / 'Data and Code'
        paired(dest)
        call('', 'Response/history_envelopes.py', dest / 'Responses/histories', dest / 'Response/results/head',
             dest / 'history_peaks.csv', '--workers', workers)
        call('Model', 'compare_depths.py', '--source', src, out='Depth_from_histories.csv')
        decision('evidence')
    print('Completed', mode, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description='Reproduce the numerical comparisons in the article and supplement.')
    cli.add_argument('destination', type=Path)
    cli.add_argument('--mode', choices=('test', 'plots', 'histories', 'full', 'matched', 'response', 'example', 'integration', 'pilot', 'bounds', 'trial', 'evidence'), default='test')
    cli.add_argument('--analysis', type=Path, help='Existing numerical studies for matched mode')
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--emf', action='store_true')
    cli.add_argument('--matlab', action='store_true')
    a = cli.parse_args()
    destination = a.destination.resolve()
    if destination.is_relative_to(root.parent) or destination.exists() or not __debug__:
        cli.error('Use a new destination outside the paper folder with assertions enabled')
    if not 1 <= a.workers <= 8:
        cli.error('Select one to eight workers')
    if a.emf and sys.platform != 'win32':
        cli.error('EMF output needs Windows GDI')
    if a.matlab and a.mode != 'full':
        cli.error('The MATLAB calculation needs full mode')
    if (a.mode == 'matched') != (a.analysis is not None):
        cli.error('Supply --analysis only with matched mode and always for that mode')
    run(destination, a.mode, a.workers, a.emf, a.matlab, a.analysis.resolve() if a.analysis else None)
