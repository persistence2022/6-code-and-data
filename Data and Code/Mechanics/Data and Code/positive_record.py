from study import *
import transient,rotor_check,base,gc
from scipy.linalg import solve
out=home/'results'/'positive_record'
dates=home/'external/dates'
def extremes(f,g,h,zeta=.02,gravity=None):

    w=f['om'];x=transient.modal(g,.005,w,f['F'][:,1],zeta)
    y=transient.modal(h,.005,w,f['F'][:,0],zeta)
    hist={name:np.zeros(len(g))for name in ('H1','H2','both','H1_preload')}
    hid={name:np.zeros(len(g),int)for name in hist}
    for i in range(0,len(g),4096):
        s=slice(i,min(i+4096,len(g)))
        a=(f['stress']@x[:,s]).reshape(-1,3,x[:,s].shape[-1])
        b=(f['stress']@y[:,s]).reshape(a.shape)
        for name,t in [('H1',a),('H2',b),('both',a+b),('H1_preload',a+gravity[:,:,None])]:
            r=abs(t[:,0])+np.hypot(t[:,1],t[:,2])
            hist[name][s]=r.max(axis=0);hid[name][s]=r.argmax(axis=0)
    return hist,hid
def get_result(v,ids,keys,dt=.005):
    k=int(v.argmax());m,e,sec,n=keys[ids[k]]
    y,t,i,l,r=transient.first(np.arange(len(v))*dt,v,FY)
    return dict(peak_MPa=v[k],peak_s=dt*k,member=m,end=e,node=n,hit=y,first_s=t,prior=l,after=r,
      first_member=keys[ids[i]][0]if y else -1,first_end=keys[ids[i]][1]if y else -1)
def run():
    ctx=configure();out.mkdir(exist_ok=True,parents=True)
    sel=table(dates/'selection.csv');record=next(sel[sel.event=='3528839'].itertuples(index=False))
    assert record.station=='GODS'
    tmp=base.IN;base.IN=dates
    try:m,ag=base.read_motion(record)
    finally:base.IN=tmp
    data=gzip.decompress((dates/'motions/3528839.csv.gz').read_bytes())
    assert b'HN1: 240,HN2: 330' in data[:1200]
    bh=pd.read_csv(io.BytesIO(data),comment='#')['Horizontal 2'].values
    cats=list(csv.reader(q for q in (dates/'geonet/3528839.csv').read_text().splitlines() if not q.startswith('#')))
    val=float(next(q for q in cats if q[6]=='GODS'and q[7]=='20')[14])
    assert len(bh)==len(ag) and np.isfinite(bh).all() and abs(max(abs(bh))*1000/val-1)<.001
    g,dt=transient.ground(ag,m['dt_s'],1,30);h,td=transient.ground(bh,m['dt_s'],1,30)
    assert dt==td==.005
    p=home/'results/dates/demands.csv'
    orig=pd.read_csv(p,dtype={'event':str});orig=orig[orig.event=='3528839'].set_index('model')
    z=pd.read_csv(home/'results/dates/first_passage.csv',dtype={'event':str})
    z=z[(z.event=='3528839')&(z.original==1)].set_index('model')
    key=hashlib.sha256((' '.join([ctx['key'],record.sha256,filehash(__file__),filehash(p),
           filehash(home/'rotor_check.py'),filehash(home/'external/source.json')])).encode()).hexdigest()
    dump_json(out/'completed.json',dict(key=key,complete=False))
    rows=[];check=[];hist={'t_s':np.arange(len(g))*dt,'H1_ms2':g,'H2_ms2':h}
    for model in CFG['primary']:
        st=frame.structure(model,nf=8,ns=2,nt=1)
        grav=(st.stress@(st.R@solve(st.K,-G*st.P[:,2],assume_a='pos'))).reshape(-1,3)
        f=frame.modes(st,110);del st
        vs,ids=extremes(f,g,h,gravity=grav)
        for name in vs:
            r=get_result(vs[name],ids[name],f['keys'])
            rows.append(dict(model=model,case=name,**r));hist[model+'_'+name]=vs[name]
            if name=='H1':
                assert abs(r['peak_MPa']/orig.loc[model,'peak_MPa']-1)<1.e-8
                assert r['hit']==z.loc[model,'above']
                if r['hit']:assert abs(r['first_s']-z.loc[model,'first_s'])<1.e-8
        variants=[('damping1',1,.01),('damping5',1,.05),('half',2,.02),('quarter',4,.02)]
        for tag,div,zeta in variants+[('mesh',1,.02),('rotor_wet',1,.02)]:
            if tag=='mesh':
                del f;gc.collect()
                f=frame.solve_structure(model,CFG,nf=12,ns=4,nt=2,cut=200)
            elif tag=='rotor_wet':
                del f;gc.collect();f=frame.modes(rotor_check.create(model,tag),110)
            v,c,_,_,_=transient.transient(f,m,ag,'Y',zeta,div,30,light=True,skiprecover=True)
            b=c[0]
            rows.append(dict(model=model,case=tag,peak_MPa=v['peak_MPa'],peak_s=v['peak_s'],member=v['member'],
                 end=v['end'],node=v['node'],hit=b['above'],first_s=b['first_s'],prior=b['before_MPa'],after=b['after_MPa'],
                 first_member=b['member'],first_end=b['end']))
        print(model,[(k['case'],round(k['peak_MPa'],3))for k in rows if k['model']==model],flush=True)
        del f;gc.collect()
    ans=output(out/'peak.csv',rows)
    for model,d in ans.groupby('model'):
        u=d.set_index('case')
        for x,y,dt in [('H1','mesh',.005),('H1','half',.0025),('half','quarter',.00125)]:
            a=u.loc[x];b=u.loc[y];same=a.hit==b.hit
            change=100*(a.peak_MPa/b.peak_MPa-1);delta=abs(a.first_s-b.first_s)
            site=bool(a.first_member==b.first_member and a.first_end==b.first_end)
            check.append(dict(model=model,coarse=x,fine=y,difference_pct=change,changed=not same,delta_s=delta,
                same_end=site,ok=bool(same and site and abs(change)<=1 and (not b.hit or delta<=dt*2+1.e-10))))
    output(out/'convergence.csv',check)
    with gzip.GzipFile(filename=str(out/'history.csv.gz'),mode='wb',mtime=0)as fp:
        fp.write(pd.DataFrame(hist).to_csv(index=False,float_format='%.17g').encode())
    dump_json(out/'completed.json',dict(key=key,complete=True,finished=stamp(),h1_pga=m['pga_g'],
          h2_pga=float(abs(h).max()/G),all_checks=all(c['ok']for c in check)))
if __name__=='__main__':run()
