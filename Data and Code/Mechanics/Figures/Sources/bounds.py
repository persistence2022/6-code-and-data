from artwork import *
geo=out/'geometry/all'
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

def fS6():
    p=Plate('S6',h=360)
    g=p.data('derivatives',rd('derivative',out/'compensation/all'))
    d=p.data('balance',rd('balance',out/'compensation/all'))
    for i,ids in enumerate([[1],[2,3]]):
        a=p.panel(0,i,left=43 if not i else 40)
        x=np.r_[g.lower_b_m,g.upper_b_m.iloc[-1]]
        for k in ids:
            pre='k'+str(k)
            bot=g[pre+'_lower'];top=g[pre+'_upper']
            band(a,x,np.r_[bot,bot.iloc[-1]],np.r_[top,top.iloc[-1]],c=shade(cols[k-1],.18),step='post')
            L(a,d.interface_m,d['g'+str(k)],k-1,r'$\mathrm{d}k_'+str(k)+r'/\mathrm{d}b$',True,
                  ls=[solid,dashes,cross][k-1],ms=3.35)
        ref(a)
        axes(a,'Second interface depth (m)','Modulus gradient (MN/m³)',[5,5.5,6,6.5,7,7.5,8],
                [-20,-15,-10,-5,0] if not i else [0,100,200,300,400,500],(4.95,8.05),(-24,1)if not i else(-20,555))
        if not i:p.legend(a,2,handles=[a.lines[0],Patch(fc=shade(blue,.18),label='Enclosure')])
        else:p.legend(a)
    a=p.panel(1,0,left=42)
    for k,idx in enumerate([0,1,2,5]):
        col='term'+str(k+1)if k<3 else 'interface_term'
        L(a,d.interface_m,d[col],idx,'Layer '+str(k+1)if k<3 else 'Interface',True,ms=3.0,
              ls=[solid,dashes,cross,dots][k],lw=1.28)
    ref(a)
    axes(a,'Second interface depth (m)','Stiffness derivative (MN/m²)',[5,5.5,6,6.5,7,7.5,8],
         [-100,-50,0,50,100],xl=(4.95,8.05),yl=(-119,127))
    p.legend(a,4,handlelength=1.3,columnspacing=.58,handletextpad=.31)
    a=p.panel(1,1,left=40)
    t=p.data('path_check',rd('intervals',out/'continuation/all'))
    x=(t.start_m+t.end_m)/2
    for m,idx,col in [('Slope',0,t.contraction_upper),('Offset',1,t.offset_upper),('Sum',2,t.contraction_upper+t.offset_upper)]:
        L(a,x,col,idx,m,True,markevery=(7*idx,25),ms=3.2,ls=[solid,dashes,cross][idx])
    ref(a,1.)
    axes(a,'Second interface depth (m)','Scaled upper bound',[5,5.5,6,6.5,7,7.5,8],[0,.2,.4,.6,.8,1],
         (4.95,8.05),(-.04,1.05))
    p.legend(a,3);p.done()
