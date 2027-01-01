from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent.parent


def source(area):
    return root / area if area == 'Response' else root / area / 'Data and Code'


def read(path):
    return pd.read_csv(path, encoding='utf-8-sig', float_precision='round_trip',
                       dtype={'event': str, 'station': str, 'layout': str})


def data(area, name, branch='results'):
    return read(source(area) / branch / (name + '.csv'))


def save(dest, name, records):
    dest.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(records)
    assert len(table) and table.columns.is_unique
    table.to_csv(dest / (name + '.csv'), index=False, lineterminator='\n',
                 float_format='%.17g')
    return table


def parameters():
    path = source('Inference') / 'input' / 'mechanics.json'
    return json.loads(path.read_text(encoding='utf-8-sig'))
