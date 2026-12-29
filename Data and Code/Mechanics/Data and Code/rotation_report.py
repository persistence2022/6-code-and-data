from study import *
import angular_envelope as ae
from time_enclosure import TOL
root=home/'results/temporal/all/eighth'
def envelope(a):
    z=a.sort_values('from_deg')
    np.testing.assert_allclose(z.from_deg.to_numpy()[1:],z.to_deg.to_numpy()[:-1],rtol=0,atol=1e-11)
    assert abs(z.from_deg.iloc[0])<1e-12 and abs(z.to_deg.iloc[-1]-180.)<1e-12
    return np.deg2rad(2*np.r_[z.from_deg.to_numpy(),180]),z[['a','b','c']].to_numpy()
def maximum(env):
    g,q=env
    y=q[:,0]+np.hypot(q[:,1],q[:,2]);i=np.argmax(y)
    theta=np.arctan2(q[i,2],q[i,1])%(2*np.pi)
    np.testing.assert_allclose(y[i],ae.eval2(env,theta),rtol=1e-10,atol=1e-15)
    return np.sqrt(y[i]),theta*90/np.pi
def check():

    a=ae.build(np.array([[1.,.2,0.]]));b=ae.build(np.array([[1.,-.2,0.]]))
    u,_=ae.arcs(a,b,.05);assert maximum(a)[0]==maximum(b)[0]
    np.testing.assert_allclose([u['min_pct'],u['max_pct']],100*(np.sqrt([2/3,1.5])-1),rtol=1e-13)
def report():
    check()
    ref=table(root/'extrema.csv').set_index('event')
    rows=table(root/'harmonics.csv');out=[];draw=[]
    for e,v in rows[rows.channel=='moment'].groupby('event'):
        a,b=[envelope(v[v.b_m==i])for i in (5,8)]
        x,ax=maximum(a);y,bx=maximum(b)
        d,t=ae.arcs(a,b,.05);z=ref.loc[e]
        np.testing.assert_allclose([d['min_pct'],d['max_pct']],[z.M_min_pct,z.M_max_pct],atol=1e-8,rtol=1e-9)
        angle=100*(x/y-1)
        diff=abs(ax-bx)
        assert d['min_pct']<=angle+1e-10 and angle<=d['max_pct']+1e-10
        out.append(dict(event=e,station=z.station,group=z.group,max5=x,max8=y,angle5_deg=ax,angle8_deg=bx,
             separation_deg=min(diff,180-diff),separate_pct=angle,min_pct=d['min_pct'],max_pct=d['max_pct'],
             separate_low=100*(x/(y*(1+TOL))-1),separate_high=100*(x*(1+TOL)/y-1),
             excess_pp=angle-d['min_pct'],shortfall_pp=d['max_pct']-angle,
             within_one_pct_drift=int(z.D_abs_upper<=1),all_angles=z.state))
        if e in ['2023p707798','1612426','2020p391429','2026p336037']:
            r=np.unique(np.r_[t,np.arange(3601)*np.pi/1800,np.deg2rad([2*d['min_deg'],2*d['max_deg']])])
            f=ae.ratio(a,b,r)
            draw.append(pd.DataFrame(dict(event=e,station=z.station,angle_deg=r*90/np.pi,ratio_pct=f,
                 low_pct=100*((1+f/100)/(1+TOL)-1),high_pct=100*((1+f/100)*(1+TOL)-1),
                 M5=np.sqrt(ae.eval2(a,r)),M8=np.sqrt(ae.eval2(b,r)))))
    a=output(root/'separate.csv',out)
    assert len(a)==59 and len(draw)==4
    output(root/'profiles.csv',pd.concat(draw,ignore_index=True))
    print(a.groupby('all_angles')[['separate_pct','excess_pp','shortfall_pp','separation_deg']].agg(['min','median','max']).to_string())
if __name__=='__main__':report()
