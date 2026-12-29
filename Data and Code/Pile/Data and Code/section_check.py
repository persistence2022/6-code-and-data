from pathlib import Path
from itertools import combinations
from fractions import Fraction as F
import argparse,math,csv,time
import numpy as np
import certificate as C
base=Path(__file__).resolve().parent
source=base/'production/results/main'
cert=base/'results/certificate/all'
plate=base/'plot_data/Fig5'
unit=10**12
scale=C.scale
nrow=521
nchoice=nrow*(nrow-1)//2
def output(n):
    n=int(n)
    return f'{n//unit}.{n%unit:012d}'
def norm(x):return x[0]*x[0]+x[1]*x[1]
def root(n,d):
    return math.isqrt((n*unit**2)//(d*scale**2))
def full_depth(X):
    H=C.polygon(X)
    q=min(F(C.cross(u,v)**2,norm(C.minus(u,v)))for u,v in zip(H,H[1:]+H[:1]))
    return root(q.numerator,q.denominator),root(max(map(norm,X)),1)
def pair2(u,v):
    s=norm(u)+norm(v)+2*abs(C.dot(u,v))
    return F(C.cross(u,v)**2,s) if s else F(0)
def known():
    a,b=(3,0),(0,4)
    assert pair2(a,b)==F(144,25)
    assert pair2(a,(6,0))==pair2((0,0),(0,0))==0

    seq=[(i,j)for i in range(-3,4)for j in range(-3,4)]
    for u,v in combinations(seq,2):
        h=pair2(u,v)
        if C.cross(u,v)==0:assert h==0
        else:
            p=C.polygon([u,v])
            assert h==min(F(C.cross(x,y)**2,norm(C.minus(x,y)))for x,y in zip(p,p[1:]+p[:1]))
        assert pair2(v,u)==pair2((-u[0],-u[1]),v)==h
    assert full_depth([(3*scale,0),(0,4*scale)])==(unit*12//5,unit*4)
    assert full_depth([(scale,scale),(-scale,scale)])==(unit,math.isqrt(2*unit**2))
    assert slot(0,1)==0 and slot(519,520)==nchoice-1
    print('Analytic distances, rank loss, symmetry and 1176 facet checks passed')
def recover(B,ks,m):
    a,c,d=B.H
    root_a=C.sqrtbox(a);w=C.sqrtbox(d-c*c/a)
    inv_t=C.boxes([[1/root_a,-c/(a*w)],[0,1/w]])
    H=C.boxes([[a,c],[c,d]])
    for v in (inv_t.T@H@inv_t-C.eye(2)).flat:assert v.l<=0<=v.u
    W=np.vstack([inv_t,-H@inv_t])*C.boxes([1,6,C.one/500,C.one/3000])[:,None]
    fact=C.D//scale
    points=[];width=0
    for n,k in zip([16,m-16,520-m],ks):
        assert n>0
        T=C.exponential(B.direct(k)/8)
        for _ in range(n):
            assert len(points)<520
            row=tuple(W[3]*3000)
            y=tuple((q.l+q.u+fact)//(2*fact)for q in row)
            width=max(width,sum(max(abs(q.l-j*fact),abs(q.u-j*fact))for q,j in zip(row,y)))
            points.append(y)
            W=T@W
    for v in W[2:].flat:assert v.l<=0<=v.u

    points.append((0,0));assert len(points)==521
    e=F(width,C.D)
    margin=F(abs(points[0][1])-max(abs(q[1])for q in points[1:]),scale)-2*e
    assert margin>0
    return points,e,margin
def prove_couple(B,ks,m):
    a,c,d=B.H
    w=C.sqrtbox(d-c*c/a)
    W=C.boxes([(-c)/(a*w),6/w,C.zero,-w/3000])[:,None]
    D=C.D;steps=32
    j=0;nearu=nearm=deep=rem=0
    for n,k in zip([16,m-16,520-m],ks):
        A=B.direct(k)
        T=C.exponential(A/steps)
        den=D*steps-C.bound(A)
        assert den>0
        a1=C.bound(A[:1])
        for _ in range(4*n):
            inc=-((-a1*C.bound(W))//den)
            translation=W[0,0]
            u=translation.upper()+inc
            e=-((-k.upper()*u)//(D*8*steps**2))
            rem=max(rem,e)
            p=W[3,0]*3000
            W=T@W
            q=W[3,0]*3000
            if j<4:
                nearu=translation.u+inc if j==0 else max(nearu,translation.u+inc)
                neg=max(p.u,q.u)+e
                nearm=neg if j==0 else max(nearm,neg)
            else:deep=max(deep,max(p.upper(),q.upper())+e)
            j+=1
    assert j==65*steps and nearu<0 and nearm<0 and w.l>deep
    assert all(x.l<=0<=x.u for x in W[2:].flat)
    lower=lambda num:C.outward(F(num,D),True,12)
    return dict(couple_head_lower_MNm=lower(w.l),couple_head_upper_MNm=C.outward(F(w.u,D),False,12),
             near_head_minus_u_lower_m=lower(-nearu),near_head_minus_M_lower_MNm=lower(-nearm),
             deep_aggregate_margin_lower_MNm=lower(w.l-deep),max_chord_remainder_MNm=C.outward(F(rem,D),False,12))
def slot(i,j):
    assert 0<=i<j<nrow
    return i*(2*nrow-i-1)//2+j-i-1
def pairs(P,err,r):
    lo,up=r-err,r+err+1
    assert lo>0
    mul=unit*unit
    for i,(a,b) in enumerate(P):
        s=a*a+b*b
        for c,d in P[i+1:]:
            den=s+c*c+d*d+2*abs(a*c+b*d)
            value=math.isqrt(((a*d-b*c)**2*mul)//(den<<(2*C.shift))) if den else 0
            x=max(0,value-err);y=value+err+1
            yield x,y,(x*unit)//up,-((-y*unit)//lo)
def compare(v,l,u,tol):
    v=float(v)
    assert math.isfinite(v)and int(l)/unit-tol<=v<=int(u)/unit+tol,(v,l,u,tol)
    return max(0.,int(l)/unit-v,v-int(u)/unit)
def edges(val,err):
    return max(0,val-err),val+1+err
def stamp(r):
    return tuple(F(r[k])for k in ('family','b1_m','b2_m'))
def grid(pilot,where):
    started=time.perf_counter()
    constants=C.read(cert/'constants.csv')
    data=C.read(source/'profiles.csv')
    roots={(int(r['family']),F(r['b_m'])):r for r in C.read(cert/'inclusion.csv')}
    errors={(int(r['family']),F(r['b_m'])):r for r in C.read(cert/'errors.csv')if F(r['step_m'])==F(1,8)}
    printed={stamp(r):r for r in C.read(plate/'direction_minima.csv')}
    chosen=C.read(plate/'selected_sections.csv')
    details={k:[]for k in printed}
    for t in chosen:details[stamp(t)].append(t)
    assert len(printed)==156 and len(chosen)==1716 and all(len(v)==11 for v in details.values())
    profiles=[];checked=[];groups=[];specific=[]
    i,j=np.triu_indices(nrow,1)
    assert len(i)==nchoice and all(slot(int(a),int(b))==k for k,(a,b)in enumerate(zip(i,j)))
    peak_error=0.;fraction_error=0.
    for t in constants:
        fam=int(t['family'])
        if pilot and fam!=80:continue
        B=C.Branch(t['EI_MNm2'],t['shear_MN'],[t[k] for k in ('K11','K12','K22')])
        fields={}
        for z in data:
            if int(z['family'])!=fam:continue
            b=z['interface_m'];f=F(b);m=f*8
            if pilot and f not in (5,8):continue
            assert m.denominator==1
            X,inc=B.root(b,[z['k'+str(k)]for k in range(1,4)])
            for k in ('k1_lo','k1_hi','k2_lo','k2_hi','k3_lo','k3_hi','contraction_num','step_num'):
                assert inc[k]==int(roots[fam,f][k])
            P,w,h=recover(B,X,int(m))
            if f in (5,8):
                row=errors[fam,f]
                assert w<=F(int(row['point_error_num']),int(row['point_error_den']))
            fields[f]=P,w
            profiles.append(dict(family=fam,interface_m=b,grid_rows=len(P),
                error_num=w.numerator,error_den=w.denominator,max_error_MNm=C.outward(w,False,18),
                couple_head_margin_lower_MNm=C.outward(h,True,12),**prove_couple(B,X,int(m))))
        assert len(fields)==(2 if pilot else 13)
        worst=np.full((nchoice,4),np.iinfo(np.int64).max,dtype=np.int64)
        for b1,b2 in combinations(sorted(fields),2):
            (A,wa),(B2,wb)=fields[b1],fields[b2]
            P=[C.minus(x,y)for x,y in zip(A,B2)]
            assert P[0]==P[-1]==(0,0)
            err=math.ceil((wa+wb)*unit)
            r,R=full_depth(P)
            mn,mx=edges(r,err);lo,hi=edges(R,err)
            assert 0<mn<=mx<=lo<=hi

            couple=[abs(v) for u,v in P]
            n=max(couple);d=couple.index(n)
            cl,cu=edges(n*unit//scale,err)
            assert cl>0 and F(n-max(couple[:d]+couple[d+1:]),scale)>2*(wa+wb)
            entry=printed[fam,b1,b2]
            for k,x,y in [('all_min_MNm',mn,mx),('all_max_MNm',lo,hi),('couple_MNm',cl,cu)]:
                peak_error=max(peak_error,compare(entry[k],x,y,2.e-8))
            assert F(entry['couple_z_m'])*8==d
            mm=np.fromiter(pairs(P,err,r),dtype=np.dtype((np.int64,(4,))),count=nchoice)
            assert (mm[:,0]<=mm[:,1]).all() and (mm[:,2]<=mm[:,3]).all()and mm[:,2].max()<=unit
            np.minimum(worst,mm,out=worst)
            k=int(mm[:,0].argmax());val=int(mm[k,0]);next_up=int(np.max(np.delete(mm[:,1],k)))
            assert val>next_up,('case optimum',fam,b1,b2,val,next_up)
            assert i[k]==F(entry['best_shallow_m'])*8 and j[k]==F(entry['best_deep_m'])*8
            peak_error=max(peak_error,compare(entry['best_min_MNm'],val,mm[k,1],2.e-8))
            for t0 in details[fam,b1,b2]:
                x,y=F(t0['shallow_m'])*8,F(t0['deep_m'])*8
                assert x.denominator==y.denominator==1
                w0=mm[slot(int(x),int(y))]
                peak_error=max(peak_error,compare(t0['min_MNm'],*w0[:2],2.e-8))
                fraction_error=max(fraction_error,compare(t0['fraction'],*w0[2:],3.e-6))
                specific.append(dict(family=fam,b1_m=float(b1),b2_m=float(b2),shallow_m=t0['shallow_m'],
                  deep_m=t0['deep_m'],min_lower_MNm=output(w0[0]),min_upper_MNm=output(w0[1]),
                  fraction_lower=output(w0[2]),fraction_upper=output(w0[3])))
            checked.append(dict(family=fam,b1_m=float(b1),b2_m=float(b2),comparisons=nchoice,
                signed_lower_MNm=output(mn),signed_upper_MNm=output(mx),max_lower_MNm=output(lo),max_upper_MNm=output(hi),
                couple_continuous_peak_gap_MNm=0,couple_z_m=d/8,couple_lower_MNm=output(cl),couple_upper_MNm=output(cu),
                best_shallow_m=i[k]/8,best_deep_m=j[k]/8,best_lower_MNm=output(val),
                best_upper_MNm=output(mm[k,1]),other_upper_MNm=output(next_up)))
            if len(checked)%13==0:print('Compared',len(checked),'elapsed',round(time.perf_counter()-started,2),flush=True)
        groups.append(worst)
    C.write(where/'profiles.csv',profiles);C.write(where/'minima.csv',checked);C.write(where/'selected.csv',specific)
    assert len(checked)==(1 if pilot else 156)
    if not pilot:
        groups.append(np.minimum(*groups))
        dx,dy=review(i,j,groups,where)
        peak_error=max(peak_error,dx);fraction_error=max(fraction_error,dy)
    C.write(where/'agreement.csv',[dict(profiles=len(profiles),cases=len(checked),grid_pairs=nchoice,
            evaluations=len(checked)*nchoice,max_excursion_MNm=peak_error,max_excursion_fraction=fraction_error,
            limit_MNm=2.e-8,limit_fraction=3.e-6)])
    deps=[Path(__file__),base/'certificate.py',base/'enclosures.py',source/'profiles.csv',source/'recovery.csv',
          base.parent/'Figures/Sources/bounds.py',*[cert/(z+'.csv')for z in ('constants','inclusion','errors')],
          *[plate/(z+'.csv')for z in ('direction_minima','section_choices','section_envelopes','selected_sections')]]
    C.write(where/'inputs.csv',[dict(path=p.relative_to(base.parent).as_posix(),sha256=C.digest(p))for p in deps])
    print('Verified',len(checked),'comparisons',len(checked)*nchoice,'depth pairs with repeats',
          'discrepancies',peak_error,fraction_error,'elapsed',round(time.perf_counter()-started,2))
def review(i,j,groups,where):
    results=[];curves=[];dx=dy=0.
    names=['absolute','fraction'];labels=['75','80','both']
    for label,G in zip(labels,groups):
        for o,name in enumerate(names):
            a=2*o
            k=int(G[:,a].argmax());val=int(G[k,a]);others=int(np.max(np.delete(G[:,a+1],k)))
            assert val>others,('common optimum',label,name,val,others)
            results.append(dict(family=label,objective=name,shallow_m=i[k]/8,deep_m=j[k]/8,
                lower=output(val),upper=output(G[k,a+1]),other_upper=output(others),
                unit='MN m'if o==0 else 'one',min_lower_MNm=output(G[k,0]),min_upper_MNm=output(G[k,1]),
                fraction_lower=output(G[k,2]),fraction_upper=output(G[k,3])))
    C.write(where/'optima.csv',results)
    with (plate/'section_choices.csv').open(encoding='utf-8-sig',newline='')as fp:
        count=0
        for k,t in enumerate(csv.DictReader(fp)):
            assert t and float(t['shallow_m'])*8==i[k] and float(t['deep_m'])*8==j[k]
            for suffix,G in zip(['75','80',''],groups):
                dx=max(dx,compare(t['min'+suffix+'_MNm'],*G[k,:2],2.e-8))
                dy=max(dy,compare(t['fraction'+suffix],*G[k,2:],3.e-6))
            count+=1
        assert count==nchoice
    trace=C.read(plate/'section_envelopes.csv')
    assert len(trace)==1040
    G=groups[-1]
    for o,name in enumerate(names):
        a=o*2
        low=np.zeros(nrow,dtype=np.int64);up=low.copy()
        np.maximum.at(low,j,G[:,a]);np.maximum.at(up,j,G[:,a+1])
        assert int(up[201:].max())*10<int(low.max())*3
        for d in range(1,nrow):
            t=trace[o*520+d-1]
            assert t['objective']==name and F(t['deep_m'])*8==d
            z=F(t['shallow_m'])*8
            assert z.denominator==1
            k=slot(int(z),d)
            dx=max(dx,compare(t['min_MNm'],*G[k,:2],2.e-8))
            dy=max(dy,compare(t['fraction'],*G[k,2:],3.e-6))
            tol,field=[(2.e-8,'min_MNm'),(3.e-6,'fraction')][o]
            compare(t[field],low[d],up[d],tol)
            curves.append(dict(objective=name,deep_m=d/8,lower=output(low[d]),upper=output(up[d]),
                displayed=int(d<=200),unit='MN m'if o==0 else 'one'))
    C.write(where/'envelopes.csv',curves)
    return dx,dy
def main():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    for key in ('test','pilot','all'):mode.add_argument('--'+key,action='store_true')
    p.add_argument('--out',type=Path,help='Separate writable directory for the interval comparisons')
    args=p.parse_args()
    if args.test:known();return
    if not args.out:p.error('Provide a separate output folder with --out')
    where=args.out.resolve()/('pilot'if args.pilot else 'all')
    assert all(not where.is_relative_to(p)for p in (base/'input',base/'external',base/'plot_data',base/'production'))
    where.mkdir(exist_ok=True,parents=True)
    grid(args.pilot,where)
if __name__=='__main__':main()
