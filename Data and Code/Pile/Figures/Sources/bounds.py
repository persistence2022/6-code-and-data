from artwork import *
geo=out/'geometry/all'
def f5():
    p=Plate('5',h=465,rows=3)
    a=p.panel(0,0,left=40)
    W=rd('witness',geo)
    w=W[(W.family==80)&(W.b1==5)&(W.b2==8)&(W.metric=='absolute')].iloc[0]
    vertices=rd('vertices',geo)
    contact=p.data('peak_sections',rd('peak_sections',geo)).iloc[0]
    assert contact.family==80 and contact.grid_step_m==.125
    critical={5:[contact.b5_m],8:[contact.b8_first_m,contact.b8_second_m]}
    p.data('attainment',W)
    pts=[]
    for b,idx in [(5,0),(8,1)]:
        v=vertices[(vertices.family==80)&(vertices.b_m==b)].copy()
        v['horizontal']=v.trans*w.x2-v.rotation*w.x1
        v['support']=v.trans*w.x1+v.rotation*w.x2
        pts.append(v)

        s=v[['horizontal','support']].values
        im=s[:,0].argmin();it=s[:,0].argmax()
        x=np.roll(s,-im,axis=0);hi=np.vstack([x[0],x[:0:-1]]);hi=hi[:1+(im-it)%len(s)]
        assert abs(hi[:,1].max()-s[:,1].max())<1.e-9 and np.all(np.diff(hi[:,0])>=0)
        xx=np.r_[18.,hi[(hi[:,0]>18.)&(hi[:,0]<74.),0],74.]
        yy=np.interp(xx,hi[:,0],hi[:,1])
        L(a,xx,yy,idx,'$b='+str(b)+'$ m',True,markevery=3,ms=3.1)
        m=yy.argmax()

        active=np.where(abs(yy-yy[m])<1.e-8)[0]
        assert len(active)==len(critical[b])
        dot(a,xx[active],yy[active],idx,ms=4.4 if b==5 else 3.6,mfc=cols[idx])
        a.plot([xx[m],73.],[yy[m],yy[m]],lw=.73,ls=dots,c=cols[idx])
    p.data('rotated_vertices',pd.concat(pts,ignore_index=True))
    a.plot([70,70],[w.peak2,w.peak1],color=navy,linewidth=.91,marker='_',ms=4)
    a.text(68.7,(w.peak2+w.peak1)/2,fmt(w.gap_MNm,4),ha='right',va='center',fontsize=8.55)
    axes(a,'Orthogonal projection (MN m)','Support projection (MN m)',[20,30,40,50,60,70],yt=[52,56,60,64,68],xl=(17,75),yl=(49,68))
    p.legend(a)
    a=p.panel(0,1,left=39)
    t=rd('traces',geo)
    u=t[(t.family==80)&(t.metric=='absolute')&(t.depth_m<=16)]
    p.data('moments',u)
    for b,idx in [(5,0),(8,1)]:
        m=u['m'+str(b)]
        marks=[j for j in range(0 if not idx else 5,len(u),12)
               if min(abs(u.depth_m.iloc[j]-z)for z in critical[b])>.91]
        L(a,u.depth_m,m,idx,'$b='+str(b)+'$ m',True,ms=3.2,markevery=marks)
        zz=np.asarray(critical[b])
        yy=np.asarray([m.loc[u.depth_m==z].item() for z in zz])
        assert np.max(abs(yy-m.max()))<1.e-8 and (abs(m-m.max())<1.e-8).sum()==len(zz)
        if b==5:
            dot(a,zz,yy,idx,ms=4.45,mfc=cols[idx])
            a.plot([3.85,5.40,6.25],[68.45,68.45,66.95],c=cols[idx],lw=.66)
            a.text(3.63,68.45,f'{zz[0]:.3f} m',color=cols[idx],ha='right',va='center',fontsize=8.5)
        else:

            a.vlines(zz,yy-1.7,yy+1.7,lw=.77,color=cols[idx],zorder=5)
            a.plot([zz.mean(),zz.mean()],[yy[1]-2.2,46.35],c=cols[idx],lw=.68,zorder=5)
            a.text(zz.mean(),42.0,f'{zz[0]:.3f}, {zz[1]:.3f} m',color=cols[idx],ha='center',va='center',fontsize=8.5)
    axes(a,'Depth below mudline (m)','Absolute moment (MN m)',[0,4,8,12,16],yt=[0,15,30,45,60],xl=(-.3,16.3),yl=(-2,73))
    p.legend(a)
    a=p.panel(1,0,left=39)
    u=rd('bounds',geo);p.data('bound_ratio',u)
    for fam,idx in [(75,3),(80,2)]:
        s=u[u.family==fam]
        dot(a,(s.b1+s.b2)/2,100*s.peak_fraction,idx,r'$\eta=0.'+str(fam)+'$',ms=3.3)
    axes(a,'Mean second-interface depth (m)','Peak gap / section bound (%)',[5,5.5,6,6.5,7,7.5,8],
         [60,70,80,90,100],(4.95,8.05),(56,101))
    p.legend(a)
    a=p.panel(1,1,left=39)
    v=rd('histories',geo)
    t=p.data('motion_limits',v[v.scope=='assembly'])
    for fam,idx in [(75,3),(80,2)]:
        s=t[t.family==fam]
        dot(a,s.upper_radius_pct,100*s.max_radius_pct/s.upper_radius_pct,idx,r'$\eta=0.'+str(fam)+'$',ms=3.18)
    logaxis(a,ticks=[.002,.01,.05,.2,1,4])
    ref(a,100)
    axes(a,'All-direction radius (%)','Largest fraction reached (%)',yt=[0,25,50,75,100],xl=(.0015,5.3),yl=(-2,106))
    p.legend(a)
    section_envelopes(p)
    p.done()
def section_envelopes(p):
    from scipy.spatial import ConvexHull
    from itertools import combinations
    rec=rd('recovery')
    inputs=rd('constants',out/'certificate/all')
    depth=np.arange(521)/8
    left,right=np.triu_indices(len(depth),1)
    assert len(left)==135460
    groups=[];case=[];fields=[]
    def floor(A,i,j):
        u,v=A[i].T;x,y=A[j].T

        length=np.maximum(np.hypot(u-x,v-y),np.hypot(u+x,v+y))
        return np.divide(abs(u*y-v*x),length,out=np.zeros_like(length),where=length!=0)
    for t in inputs.sort_values('family').itertuples():
        H=np.array([[t.K11,t.K12],[t.K12,t.K22]])
        L0=np.linalg.cholesky(H)
        M={}
        for b,g in rec[rec.family==t.family].groupby('b_m',sort=True):
            assert np.array_equal(g.z_m.values,depth)
            M[b]=np.linalg.solve(L0,g[['M1','M2']].values.T).T
            assert np.max(abs(M[b][0]+L0[1]))<2e-8 and np.max(abs(M[b][-1]))<2e-8
            M[b][0]=-L0[1]
            M[b][-1]=0.
            assert abs(M[b][0,1])>np.max(abs(M[b][1:,1]))
        assert list(M)==list(np.arange(5,8.01,.25))
        worst=np.full((2,len(left)),np.inf)
        for b1,b2 in combinations(M,2):
            A=M[b1]-M[b2]
            hull=ConvexHull(np.vstack((A,-A)))
            r=-hull.equations[:,2].max()
            R=np.hypot(*A.T).max()
            val=floor(A,left,right)
            k=val.argmax()
            assert 0<val[k]<=r+2.e-9 and r<=R
            np.minimum(worst[0],val,out=worst[0])
            np.minimum(worst[1],val/r,out=worst[1])
            case.append(dict(family=t.family,b1_m=b1,b2_m=b2,all_min_MNm=r,all_max_MNm=R,
                         couple_MNm=abs(A[:,1]).max(),couple_z_m=depth[abs(A[:,1]).argmax()],
                         best_min_MNm=val[k],best_shallow_m=depth[left[k]],best_deep_m=depth[right[k]]))
            fields.append(A)
        groups.append(worst)
    assert len(case)==156
    p.data('direction_minima',case)
    joint=np.minimum(*groups)
    p.data('section_choices',dict(shallow_m=depth[left],deep_m=depth[right],
           min75_MNm=groups[0][0],min80_MNm=groups[1][0],min_MNm=joint[0],
           fraction75=groups[0][1],fraction80=groups[1][1],fraction=joint[1]))
    subset=[tuple(np.flatnonzero(np.isin(depth,pair))) for pair in combinations((2.5,6,19.5,20),2)]
    for w in (*groups,joint):
        for row in w:
            k=row.argmax();subset.append((left[k],right[k]))
    subset=sorted(set(subset))
    chosen=[];a,b=np.array(subset).T
    for t,A in zip(case,fields):
        for (i,j),m in zip(subset,floor(A,a,b)):
            chosen.append(dict(family=t['family'],b1_m=t['b1_m'],b2_m=t['b2_m'],
                         shallow_m=depth[i],deep_m=depth[j],min_MNm=m,fraction=m/t['all_min_MNm']))
    p.data('selected_sections',chosen)
    ref_pair=np.flatnonzero((left==20)&(right==48)).item()
    traces=[]
    for col,values in enumerate(joint):
        a=p.panel(2,col,left=39)
        factor=[1000,100][col]
        v=factor*values

        line=np.zeros(len(depth));np.maximum.at(line,right,v)
        winner=v.argmax()
        assert len(np.flatnonzero(v==v.max()))==1
        for j in range(1,len(depth)):
            ix=np.flatnonzero((right==j)&(v==line[j]))[0]
            traces.append(dict(objective=['absolute','fraction'][col],deep_m=depth[j],
                          shallow_m=depth[left[ix]],min_MNm=joint[0,ix],fraction=joint[1,ix]))
        use=(depth>0)&(depth<=25)
        assert max(line[depth>25])<.30*line.max()
        L(a,depth[use],line[use],0,'Best shallower section',True,markevery=(3,15),ms=3.1,color=navy)
        dot(a,depth[right[winner]],v[winner],0,ms=4.9,color=navy,mfc=navy,zorder=5)
        dot(a,6.,v[ref_pair],3,'2.5 and 6 m',ms=4.8,zorder=5)
        axes(a,'Deeper section (m)',['Minimum difference (kN m)','Minimum fraction retained (%)'][col],
             [0,5,10,15,20,25],[[0,.5,1,1.5,2],[0,20,40,60]][col],(-.3,25.3),[(-.045,2),(-1.6,73)][col])
        p.legend(a)
    p.data('section_envelopes',traces)
