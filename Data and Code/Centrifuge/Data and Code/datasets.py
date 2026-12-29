from pathlib import Path
import pandas as pd
def table(p):return pd.read_csv(p,encoding='utf-8-sig',keep_default_na=False,float_precision='round_trip',dtype={'event':str,'station':str,'location':str})

def output(path,items):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    frame=items if isinstance(items,pd.DataFrame) else pd.DataFrame(items)
    assert not frame.columns.duplicated().any()
    tmp=path.with_suffix('.part')
    frame.to_csv(tmp,index=False,encoding='utf-8-sig',lineterminator='\n',float_format='%.17g')
    tmp.replace(path)
    return frame
