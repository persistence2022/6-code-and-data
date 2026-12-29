from pathlib import Path
import sys
import numpy as np
import pandas as pd
def bounds(base):
    folder=Path(base)
    z=pd.read_csv(folder/'response/ends.csv',dtype={'event':str})
    assert len(z)==37170 and (z.sum_MPa>=z.peak_MPa-1e-10).all()
    x=z.groupby(['event','model'],as_index=False).agg(bound_MPa=('sum_MPa','max'),direct_MPa=('peak_MPa','max'))
    f=pd.read_csv(folder/'resampling/forecasts.csv',dtype={'event':str})
    p=f[(f.group!='without_KUZ')&(f.method=='Sum')]
    m=p[['event','station','group','model','pga_g','peak_MPa','pred_MPa']].merge(x,on=['event','model'],validate='one_to_one')
    np.testing.assert_allclose(m.pred_MPa,m.bound_MPa,rtol=1e-11)
    np.testing.assert_allclose(m.peak_MPa,m.direct_MPa,rtol=1e-11)
    a=pd.read_csv(folder/'response/passages.csv',dtype={'event':str})
    v=a.merge(m.drop(columns=['peak_MPa','pred_MPa']),on=['event','model'],validate='many_to_one')
    assert len(v)==1750
    np.testing.assert_allclose(v.scale*v.direct_MPa,v.peak_MPa,rtol=1e-11)
    v['upper_MPa']=v.bound_MPa*v.scale
    v['scope']=np.where(v.original==1,'recorded','grid')
    v['cleared']=v.upper_MPa<355.
    assert (v.upper_MPa>=v.peak_MPa-1e-10).all() and not (v.cleared&(v.hit==1)).any()
    v['additional']=(~v.cleared)&(v.hit==0)
    res=v.groupby(['scope','group'],as_index=False).agg(cases=('event','size'),events=('event','nunique'),
          cleared=('cleared','sum'),crossings=('hit','sum'),other_referred=('additional','sum'))
    res['referred']=res.cases-res.cleared
    assert (res.referred==res.crossings+res.other_referred).all()
    cols=['scope','group','event','station','model','level_g','scale','peak_MPa','upper_MPa','hit','cleared']
    out=folder/'operating'
    v[cols].to_csv(out/'modal_bound_cases.csv',index=False,encoding='utf-8-sig',lineterminator='\n',float_format='%.17g')
    res.to_csv(out/'modal_bound_summary.csv',index=False,encoding='utf-8-sig',lineterminator='\n')
    print(res.to_string(index=False))

if __name__=='__main__':bounds(Path(sys.argv[1]))
