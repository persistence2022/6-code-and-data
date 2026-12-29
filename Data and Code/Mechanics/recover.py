from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys
from tracecheck import check

source = Path(__file__).resolve().parent
data = source / 'Data and Code'
section_inputs = (
    'production/results/main/profiles.csv',
    'production/results/main/recovery.csv',
    'results/certificate/all/constants.csv',
    'results/certificate/all/inclusion.csv',
    'results/certificate/all/errors.csv',
)
section_tables = ('profiles', 'minima', 'selected', 'optima')


def environment_for(scratch):
    env = dict(os.environ, TMP=str(scratch), TEMP=str(scratch), TMPDIR=str(scratch),
               PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(scratch/'fonts'))
    for flag in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[flag] = '2'
    return env


def call(work, env, script, *params):
    print(script, *params, flush=True)
    command = [sys.executable, '-B', '-X', 'utf8', '-u', str(work/script), *map(str, params)]
    subprocess.run(command, env=env, cwd=work, check=True)


def section_bounds(work, env):
    assert __debug__ and not work.resolve().is_relative_to(source.parent.parent)
    assert all((work/name).is_file() for name in section_inputs)
    results = work/'results/section_check'
    if results.exists() or (work/'plot_data/Fig5').exists():
        raise FileExistsError('Use a fresh section analysis directory')
    call(work, env, 'section_check.py', '--test')
    sources = work.parent/'Figures/Sources'
    os.environ['MPLCONFIGDIR'] = env['MPLCONFIGDIR']
    sys.path.insert(0, str(sources))
    from bounds import section_envelopes
    from artwork import Plate, plt
    sheet = Plate(5, h=540, rows=3)
    try:
        section_envelopes(sheet)
    finally:
        plt.close(sheet.f)
    expected = {'direction_minima': 156, 'section_choices': 135460,
                'selected_sections': 1716, 'section_envelopes': 1040}
    assert {Path(r['file']).stem: r['rows'] for r in sheet.files} == expected
    for mode in ('--pilot', '--all'):
        call(work, env, 'section_check.py', mode, '--out', results)
    for name in section_tables:
        ref = Path('results/section_check/all')/(name+'.csv')
        if (work/ref).read_bytes() != (data/ref).read_bytes():
            raise ValueError('Different integer bounds in '+name+'.csv')
    print('Section bounds agree for both stiffness families.', flush=True)


def run(args):
    destination = args.destination.resolve()
    work = destination/'Data and Code'
    if args.sections_only:
        for name in (*section_inputs, 'section_check.py', 'certificate.py', 'enclosures.py'):
            (work/name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(data/name, work/name)
    else:
        ignore = ('__pycache__', 'plot_data', 'table_data', 'section_check')
        if args.raw:
            ignore += ('production', 'results')
        shutil.copytree(data, work, ignore=shutil.ignore_patterns(*ignore))
    shutil.copytree(source/'Figures/Sources', destination/'Figures/Sources',
                    ignore=shutil.ignore_patterns('__pycache__'))
    scratch = destination/'scratch'
    scratch.mkdir()
    env = environment_for(scratch)
    if args.sections_only:
        section_bounds(work, env)
        return
    for kind in ('PDF', 'EMF', 'SVG'):
        (destination/'Figures'/kind).mkdir()
    call(work, env, 'check_inputs.py')
    if args.raw:
        call(work, env, 'reproduce.py', 'numeric', '--work', scratch)
        if args.matlab:
            call(work, env, 'reproduce.py', 'matlab', '--work', scratch)
    check(work, args.matlab)
    call(work, env, 'make_tables.py')
    call(work, env, 'plot.py')
    if args.emf:
        call(work, env, 'vector_emf.py', *('S'+str(i) for i in range(1, 10)))
    for n in range(1, 9):
        table = 'TableS'+str(n)+'.csv'
        assert (work/'table_data'/table).read_bytes() == (data/'table_data'/table).read_bytes(), table
    for n in range(1, 10):
        folder = 'FigS'+str(n)
        tables = sorted((data/'plot_data'/folder).glob('*.csv'))
        assert tables
        for table in tables:
            assert table.read_bytes() == (work/'plot_data'/folder/table.name).read_bytes(), table.name
    print('Numerical figure data and table values agree.', flush=True)
    if args.raw:
        section_bounds(work, env)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Rebuild the supplementary mechanics figures, tables and section bounds in an isolated copy.')
    parser.add_argument('destination', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--raw', action='store_true')
    mode.add_argument('--sections-only', action='store_true',
                      help='Calculate the section bounds from the supplied recovery rows and stiffness boxes')
    parser.add_argument('--emf', action='store_true')
    parser.add_argument('--matlab', action='store_true')
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.is_relative_to(source.parent.parent) or dest.exists() or not __debug__:
        parser.error('Use an unused location outside the package and leave assertions on')
    if args.emf and (sys.platform != 'win32' or args.sections_only):
        parser.error('EMF export requires Windows GDI and a graphics run')
    if args.matlab and not args.raw:
        parser.error('Use --matlab together with --raw')
    run(args)
