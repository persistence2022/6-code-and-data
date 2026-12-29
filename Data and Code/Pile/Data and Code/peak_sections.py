from pathlib import Path
from fractions import Fraction as F
import math,csv,sys
import certificate as C
from section_check import recover
home=Path(__file__).resolve().parent
scale=C.scale

def negative(p):return -p[0],-p[1]
def signed(P):return list(P)+[negative(p) for p in P]

def disk(f,b):
    const=next(r for r in C.read(home/'results/certificate/all/constants.csv') if int(r['family'])==f)
    row=next(r for r in C.read(home/'production/results/main/profiles.csv') if int(r['family'])==f and F(r['interface_m'])==b)
    B=C.Branch(const['EI_MNm2'],const['shear_MN'],[const[i] for i in ['K11','K12','K22']])
    X,_=B.root(str(b),[row['k'+str(i)] for i in range(1,4)])
    P,w,_=recover(B,X,b*8)

    return P,math.ceil(w*scale)

def perturb(u,v,du,dv):
    return (abs(u[0])+abs(u[1]))*dv+(abs(v[0])+abs(v[1]))*du+du*dv

def farthest(P,Q,skip=None):



    hull=C.polygon(Q);edges=[(a,C.minus(b,a))for a,b in zip(hull,hull[1:]+hull[:1])]
    worst=F(0)
    for j,p in enumerate(P):
        if j==skip:continue
        inside=True; best=None
        for a,v in edges:
            u=C.minus(p,a)
            if C.cross(v,u)<0:inside=False
            den=C.normsq(v);n=min(den,max(0,C.dot(u,v)))
            num=C.normsq(u)*den+n*n-2*n*C.dot(u,v)
            if best is None or num*best[1]<best[0]*den:best=(num,den)
        if not inside:worst=max(worst,F(*best))
    j=math.isqrt(worst.numerator//worst.denominator)
    return j+1

def projection():
    A,da=disk(80,5);B,db=disk(80,8)

    up=lambda v:v if v[1]>0 else negative(v)
    y=up(A[52]);u=up(B[53]);v=up(B[54])
    e=C.minus(v,u);n=up((e[1],-e[0]))
    dn=2*db


    def lower(a,b,dp):
        vec=C.minus(a,b)
        return C.dot(vec,n)-perturb(vec,n,dp,dn)
    g5=min(lower(y,w,2*da)for w in signed(A)if w!=y)
    g8=min(lower(u,w,2*db)for w in signed(B)if w!=u and w!=v)
    assert g5>0 and g8>0 and n[1]>dn


    proj=C.minus(y,u);err=perturb(proj,e,da+db,dn)
    su=C.dot(proj,e)
    n2=C.normsq(e);en=perturb(e,e,dn,dn)
    assert 0<su-err<=su+err<n2-en
    lt=F(su-err,n2+en);ht=F(su+err,n2-en)
    nlo=math.isqrt(n2-en);nhi=1+math.isqrt(n2+en)
    assert nlo>0
    dot=C.dot(proj,n)
    gaplo=F(dot-err,nhi*scale);gaphi=F(dot+err,nlo*scale)



    other=F(max(farthest(A,B,52),farthest(B,A))+da+db,scale)
    assert other<gaplo and gaphi-gaplo<F(1,10**9)
    def hp(r,dr):
        a=C.dot(r,n);ex=perturb(r,n,dr,dn)
        return F(a-ex,nhi*scale),F(a+ex,nlo*scale)
    l5,h5=hp(y,da);l8,h8=hp(u,db)
    assert round(float(l5),4)==round(float(h5),4)==65.9075
    assert round(float(l8),4)==round(float(h8),4)==61.2931
    assert round(float(gaplo),4)==round(float(gaphi),4)==4.6144

    angle=math.degrees(math.atan2(n[1],n[0]))
    assert round(angle,4)==140.7958
    return dict(family=80,grid_step_m=.125,b5_m=6.5,b8_first_m=6.625,b8_second_m=6.75,
                projection_lower=C.outward(lt,True),projection_upper=C.outward(ht,False),
                peak5_lower_MNm=C.outward(l5,True),peak5_upper_MNm=C.outward(h5,False),
                peak8_lower_MNm=C.outward(l8,True),peak8_upper_MNm=C.outward(h8,False),
                gap_lower_MNm=C.outward(gaplo,True),gap_upper_MNm=C.outward(gaphi,False),
                other_upper_MNm=C.outward(other,False),angle_deg=angle,
                next5_margin_MNm=C.outward(F(g5,nhi*scale),True),
                next8_margin_MNm=C.outward(F(g8,nhi*scale),True))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions.')
    data=projection()
    for key,val in data.items():print(key,val)
    if len(sys.argv)>1:
        with Path(sys.argv[1]).open('x',encoding='utf-8-sig',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(data));w.writeheader();w.writerow(data)
