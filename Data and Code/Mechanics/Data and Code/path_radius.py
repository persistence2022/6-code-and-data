from certificate import *
src=base/'results/density/all'
dest=base/'results/path_radius'
def bound(Y,V,T,U,f,e=Rat(1,100)):
    assert T>0 and U>0 and f>=0 and e>0 and e<1
    a,b=sorted((Y+f/e,V+f/e))
    assert a>0
    c=(1+e)/(1-e)
    m=max(1,math.ceil(math.log(float(b/a))/math.log(float(c))))
    while m>1 and a*c**(m-1)>=b:m-=1
    while a*c**m<b:m+=1
    assert a*c**m>=b and (m==1 or a*c**(m-1)<b)
    L,H=sorted((T,U))

    n=10**13
    k=math.floor(n*math.tanh(math.log(float(H/L))/(2*m)))
    def ok(i):return (n+i)**m*L<=(n-i)**m*H
    while k>0 and not ok(k):k-=1
    while ok(k+1):k+=1
    assert ok(k) and not ok(k+1)
    return m,Rat(k,n),Rat(k+1,n)
def check_bounds():
    for m in range(1,15):
        c=Rat(101,99)**m
        n,l,h=bound(Rat(1),c,Rat(1),c,0)
        assert n==m and l==Rat(1,100)<h
        assert bound(c+Rat(1,10**25),Rat(1),c,Rat(1),0)[0]==m+1
    assert bound(Rat(3),Rat(3),Rat(2),Rat(4),Rat(0))[1]<=Rat(1,3)
    assert bound(Rat(1),Rat(2),Rat(2),Rat(2),0)[1]==0
    print('Touching, coincidence and endpoint tests passed',flush=True)
def run(pilot=False):
    import statistics
    start=time.perf_counter()
    where=dest/('pilot'if pilot else 'all');where.mkdir(parents=True,exist_ok=True)
    status=base/'results/continuation/all/completed.json'
    data=json.loads(status.read_text(encoding='utf8'))
    assert data['complete'] and data['n_nodes']==769 and data['n_junction']==191
    cfg=json.loads((base/'config.json').read_text(encoding='utf8'))
    paths=[status,src/'pairs.csv',src/'envelopes.csv',Path(__file__),base/'config.json',base/'certificate.py']
    deps={p.relative_to(base).as_posix():digest(p)for p in paths}
    spec=dict(deps=deps,versions=[np.__version__,sys.version])
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    flag=where/'completed.json';flag.write_text(json.dumps(dict(key=key,complete=False)),encoding='utf8')
    limbs={(q['event'],int(q['interface_m'])):q for q in read(src/'envelopes.csv') if q['interface_m']in ('5','8')}
    summary=[];d=[]
    for r in read(src/'pairs.csv'):
        event=r['event']
        if pilot and event not in cfg['pilot']:continue
        if r['profiles']!='769' or r['depth_m']not in ['2.5','6','19.5','20']:continue
        depth=Rat(r['depth_m']);ref=Rat(r['reference'])
        k='signal_z%02d'%int(depth*2)
        g,h=limbs[event,5],limbs[event,8]
        a,b,c,u=map(Rat,[g[k],h[k],g['target_MNm'],h['target_MNm']])
        f=ref*Rat(r['floor_pct'])/100
        m,L,H=bound(a,b,c,u,f)
        assert L>0 and min(a,b)>0
        d.append(dict(event=event,split=r['split'],depth_m=r['depth_m'],floor_pct=r['floor_pct'],
                 signal_5=g[k],signal_8=h[k],target_5=g['target_MNm'],target_8=h['target_MNm'],
                 reference_MNm=r['reference'],links=m,
                 lower_pct=outward(100*L,True,11),lower_ceil_pct=outward(100*H,False,11),
                 finite_radius_pct=r['radius_pct'],before_pct=r['before_pct']))
    assert len(d)==(32 if pilot else 320)
    for g in (['development']if pilot else ['development','evaluation','added']):
        for z,f in product(['2.5','6','19.5','20'],[0.,.1]):
            v=[r for r in d if ('added' if r['split'] in ('earlier','later')else r['split'])==g and float(r['floor_pct'])==f and r['depth_m']==z]
            lower=[float(r['lower_pct'])for r in v];finite=[float(r['finite_radius_pct'])for r in v]
            summary.append(dict(split=g,depth_m=z,floor_pct=f,n=len(v),min_links=min(r['links']for r in v),
                   max_links=max(r['links']for r in v),min_lower=min(lower),median_lower=statistics.median(lower),
                   max_lower=max(lower),median_finite=statistics.median(finite),higher_than_finite=sum(x>y+1.e-10 for x,y in zip(lower,finite))))
    write(where/'endpoints.csv',d);write(where/'summary.csv',summary)
    flag.write_text(json.dumps(dict(key=key,complete=True,cfg=spec,n=len(d),date=datetime.now().astimezone().isoformat(),
                    seconds=time.perf_counter()-start),indent=2),encoding='utf8')
    print(len(d),'positive path bounds',sum(r['higher_than_finite']for r in summary),'above discrete value')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    check_bounds()
    if '--test'not in sys.argv:run('--pilot'in sys.argv)

