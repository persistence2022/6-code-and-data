from pathlib import Path
import os,sys,subprocess,argparse,time,datetime,tempfile,json,hashlib
home=Path(__file__).resolve().parent
numeric=['cache_guard.py','threshold_grid.py','run.py analysis','run.py validate','mesh_extension.py','passage.py','study.py study',
         'sensitivity.py','rotor_check.py --test','rotor_check.py','extend.py','date_check.py --qc','date_check.py','cohorts.py qc','cohorts.py pilot','cohorts.py new','cohorts.py fine',
         'archive_audit.py --test','archive_audit.py --pilot','archive_audit.py',
         'swap.py --test','swap.py --pilot','swap.py','angular_envelope.py','directional.py --qc','directional.py --pilot','directional.py','directional.py --fine','angle_refine.py --pilot','angle_refine.py','time_enclosure.py','temporal.py --pilot','temporal.py','frame_time.py --pilot','frame_time.py','rotation_report.py','bandstudy.py pilot','bandstudy.py screen','bandstudy.py probe','sectors.py --test','sectors.py --pilot','sectors.py','band_range.py --test','band_range.py --pilot','band_range.py','band_overlap.py --test','band_overlap.py --pilot','band_overlap.py',
         'local_observation.py','measurement.py','mode_contrast.py --test','mode_contrast.py --pilot','mode_contrast.py','recalibration.py --test','recalibration.py --pilot','recalibration.py','operating.py','stress_recovery.py','positive_record.py',
         'density.py --test','density.py --pilot','density.py','interior_run.py --pilot','interior_run.py','interior_run.py --fine',
         'precision.py --test','precision.py --pilot','precision.py','peak_geometry.py --test','peak_geometry.py --pilot','peak_geometry.py',
         'certificate.py --test','certificate.py --pilot','certificate.py',
         'continuation.py --test','continuation.py --pilot','continuation.py',
         'compensation.py --test','compensation.py --pilot','compensation.py',
         'path_radius.py --test','path_radius.py --pilot','path_radius.py',
         'station_check.py','dynamic_budget.py','transfer_study.py --pilot','transfer_study.py',
         'reading_limit.py --test','reading_limit.py --pilot','reading_limit.py','joint_limits.py --test','joint_limits.py --pilot','joint_limits.py','interior.py --pilot','interior.py','turning.py --test','turning.py --pilot','turning.py','rectangle.py','fixed_readings.py --pilot','fixed_readings.py','reading_rule.py --test','reading_rule.py --pilot','reading_rule.py','sensor_influence.py --test','sensor_influence.py --pilot','sensor_influence.py','midas_source.py','monopile.py --test','monopile.py --pilot','monopile.py','one_load.py --test','one_load.py --pilot','one_load.py','figure_inputs.py','make_tables.py',
         'corner_support.py --test','corner_support.py --pilot','corner_support.py',
         'branch_signs.py --test','branch_signs.py --pilot','branch_signs.py',
         'branch_targets.py --test','branch_targets.py --pilot','branch_targets.py',
         'spatial_cover.py --test','spatial_cover.py --pilot','spatial_cover.py',
         'precision_cover.py --test','precision_cover.py --pilot','precision_cover.py',
         'parametric_rows.py --test','parametric_rows.py --pilot','parametric_rows.py',
         'all_pairs.py --test','all_pairs.py --pilot','all_pairs.py',
         'attainment.py --test','attainment.py --pilot','attainment.py',
         'subsets.py --test','subsets.py --pilot','subsets.py',
         'pair_certificate.py --test','pair_certificate.py --pilot','pair_certificate.py']
jobs={'numeric':numeric,'matlab':['replay.py','matlab_compare.py','threshold_grid.py']}
def cli():
    if not __debug__:raise RuntimeError('Python assertions must be enabled')
    ap=argparse.ArgumentParser(description='Offline driver. Run in a working copy of the self-contained distribution.')
    ap.add_argument('task',choices=jobs,default='numeric',nargs='?')
    ap.add_argument('--start',help='Resume at a specific step such as date_check.py, using this copy only')
    ap.add_argument('--work',type=Path,help='Writable temporary/cache directory on a local disk')
    ap.add_argument('--stop',help='Last step to execute, inclusive')
    a=ap.parse_args()
    scratch=(a.work or Path(tempfile.gettempdir())/'jacket_study').resolve()
    if scratch==home or home/'input' in [scratch,*scratch.parents]:raise ValueError('Separate input and scratch directories')
    scratch.mkdir(exist_ok=True,parents=True)
    out=home/'results/logs';out.mkdir(exist_ok=True,parents=True)
    stamp=datetime.datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')
    target=out/(stamp+'_'+a.task+'.jsonl')
    env=os.environ.copy()
    for v in ('TEMP','TMP','TMPDIR'):env[v]=str(scratch)
    for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[v]='2'
    env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(scratch/'mpl'),PYTHONIOENCODING='utf-8')
    for p in ('PDF','SVG','EMF'):(home.parent/'Figures'/p).mkdir(exist_ok=True,parents=True)
    tasks=jobs[a.task]
    if a.start:tasks=tasks[tasks.index(a.start):]
    if a.stop:tasks=tasks[:tasks.index(a.stop)+1]
    def emit(**kw):
        d={'time':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),**kw}
        with target.open('a',encoding='utf8') as f:print(json.dumps(d,ensure_ascii=False),file=f)
        print('DRIVER',d,flush=True)
    emit(action='open',task=a.task,steps=tasks,driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for cmd in tasks:
        args=cmd.split()
        emit(action='begin',step=cmd,entry=hashlib.sha256((home/args[0]).read_bytes()).hexdigest())
        start=time.perf_counter()
        with target.with_suffix('.txt').open('ab') as stream:
            code=subprocess.run([sys.executable,'-B','-X','utf8','-u',*args],cwd=home,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
        emit(action='end',step=cmd,seconds=round(time.perf_counter()-start,3),status=code)
        if code:
            print(target.with_suffix('.txt').read_bytes()[-1800:].decode('utf8',errors='replace'))
            raise SystemExit(code)
    emit(action='complete',task=a.task)
if __name__=='__main__':cli()
