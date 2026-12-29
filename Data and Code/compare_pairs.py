from pathlib import Path
import argparse
import csv
import math

root = Path(__file__).resolve().parent


def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def compare(ref, calc, keys, discrete):
    def index(p):
        rows = read(p)
        entries = {tuple(r[q] for q in keys):r for r in rows}
        assert rows and len(rows)==len(entries)
        return entries
    a,b = index(ref),index(calc)
    assert a.keys()==b.keys(), ref.name
    for ix,row in a.items():
        assert row.keys()==b[ix].keys()
        for k,x in row.items():
            y=b[ix][k]
            if x==y:
                continue
            assert k not in discrete and x and y, (ref.name,ix,k,x,y)
            assert math.isclose(float(x),float(y),rel_tol=2.e-9,abs_tol=2.e-8), (ref.name,ix,k,x,y)
    print(ref.name,len(a),'rows')


def paired(dest, layers_only):
    rules = {
        'layer_cases': 'family event trajectory axis mesh_m peak_profile_m',
        'layer_integrals': 'event trajectory integration_limit_m',
        'layer_intervals': 'family axis trajectory mesh_m peak_profile_m measure',
        'at_setting': 'mesh_m metric event',
        'groups': 'mesh_m metric by unit',
        'intervals': 'mesh_m metric from_ppm_inclusive',
        'omit_evaluation_station': 'mesh_m metric omitted_station',
        'branch_cases': 'mesh_m event b_m layout',
        'branch_events': 'mesh_m event layout'}
    fixed = set(('group station sample peak5_m peak8_m n positive single pair lost gained '
                 'difference both only_pair only_single neither coverage reason zero_precise '
                 'outer_precise covered joint_lower joint_upper').split())
    for name,keys in rules.items():
        layer = name.startswith('layer_')
        if layers_only and not layer:
            continue
        ref = root / ('Direction/Data and Code/results' if layer else 'Tolerance/results')
        calc = dest / ('Layers' if layer else 'Tolerance/analysis')
        compare(ref/(name+'.csv'),calc/(name+'.csv'),keys.split(),fixed)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Check the matched contributions, radius bounds, event decisions and station groups.')
    p.add_argument('destination',type=Path)
    p.add_argument('--layers-only',action='store_true')
    a = p.parse_args()
    if not __debug__:
        p.error('Enable assertions')
    paired(a.destination.resolve(),a.layers_only)
