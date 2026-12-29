from typing import NamedTuple
from fractions import Fraction as Rat
import bisect,itertools
import numpy as np
MOM=1<<64
TICK=1<<24
class Tile(NamedTuple):
    l:int
    r:int
    raw:tuple

    outer:tuple
    inner:tuple
    actual:tuple
class Rules:
    def __init__(self,e,h,y,u,t,v):
        self.y=y;self.t=t
        self.bt=[((1-e)*(1-z)).as_integer_ratio() for z in u]
        self.tt=[((1+e)*(1+z)).as_integer_ratio() for z in u]
        self.shift=(e*h)*MOM
        self.lowshift=self.shift.__floor__();self.highshift=self.shift.__ceil__()
        self.left=(1-v).as_integer_ratio();self.right=(1+v).as_integer_ratio()
        self.true=(y[1]*(1-e)-e*h)*MOM,(y[1]*(1+e)+e*h)*MOM
        self.ratio=((101*(1-v))/(99*(1+v))).as_integer_ratio()
        self.mul=(1-v),(1+v)
    def tile(self,l,r,x):
        box=[];inside=[]
        for j in range(2):
            p,q=self.bt[j];m,n=self.tt[j];a,b=x[2*j:2*j+2]
            box.extend([a*p//q-self.highshift,-((-b*m)//n)+self.highshift])
            inside.extend([-((-b*p)//q)-self.lowshift,a*m//n+self.lowshift])
        a,b=x[4:];assert 0<a<=b
        c,d=self.left;g,h=self.right


        good=(b*c<=self.t*d*MOM and a*g>=self.t*h*MOM)
        maybe=(a*c<=self.t*d*MOM and b*g>=self.t*h*MOM)
        return Tile(l,r,x,tuple(box),tuple(inside),(good,maybe))
    def precise(self,a,b):
        u,v=self.ratio
        return b*v<=a*u
def reverse_mask(ids):
    return sum(1<<j for j in ids)
def intersect_masks(boxes,k):



    n=len(boxes)
    left=sorted(range(n),key=lambda j:boxes[j][k])
    right=sorted(range(n),key=lambda j:boxes[j][k+1])
    start=[0]*n;v=0;j=0
    for i in right:
        while j<n and boxes[left[j]][k]<=boxes[i][k+1]:
            v|=1<<left[j];j+=1
        start[i]=v
    end=0;j=0
    for i in left:
        while j<n and boxes[right[j]][k+1]<boxes[i][k]:
            end|=1<<right[j];j+=1
        start[i]&=~end
    return start
def overlap(z,pair,inner):
    boxes=[x.inner if inner else x.outer for x in z]
    use=[j for j,b in enumerate(boxes)if b[2]<=b[3]and(not pair or b[0]<=b[1])]
    clear=reverse_mask(use)
    single=intersect_masks(boxes,2)
    if pair:single=[v&w for v,w in zip(single,intersect_masks(boxes,0))]
    return [s&clear if (clear>>j)&1 else 0 for j,s in enumerate(single)]
def scan(rules,cells,pair,inner=False):


    a,b=(5,4)if inner else (4,5)
    z=sorted(cells,key=lambda u:u.raw[a])
    nbr=overlap(z,pair,inner)


    low=[w.raw[a]for w in z]
    u,v=rules.ratio
    touched=0;maxgap=(1,1);best=None
    for j,t in enumerate(z):
        bits=nbr[j]
        if not bits:continue
        m=(bits&-bits).bit_length()-1
        if t.raw[b]*maxgap[0]>maxgap[1]*low[m]:
            maxgap=(low[m],t.raw[b]);best=(z[m],t)
        if t.raw[b]*v<=low[m]*u:continue
        stop=bisect.bisect_right(low,(t.raw[b]*v-1)//u)
        touched|=(bits&((1<<stop)-1))|(1<<j)
    addr={q.l for j,q in enumerate(z)if touched&1<<j}
    assert rules.precise(*maxgap)==(not addr)
    return addr,maxgap,best
def cover(rules,cells):


    def advance(bands):
        left,right=rules.true
        hi=left
        for a,b in sorted(bands):
            if a>hi:break
            hi=max(hi,b)
            if hi>=right:return None
        return hi
    u=advance((q.inner[2],q.inner[3])for q in cells if q.actual[0])
    if u is None:return 1,None
    v=advance((q.outer[2],q.outer[3])for q in cells if q.actual[1])
    if v is not None:


        right=min([rules.true[1]]+[q.outer[2]for q in cells if q.actual[1]and q.outer[2]>v])
        return -1,Rat(v+right)/2
    return 0,u
def check_masks():
    rng=np.random.default_rng(20261223)
    ns=0
    one=Rat(1);g=Rules(Rat(1,50),one,[one,one],[Rat(1,20),Rat(1,100)],one,Rat(3,1000))
    for _ in range(200):
        z=[]
        for j in range(rng.integers(1,25)):
            rows=[]
            for k in range(3):
                x=int(rng.integers(90,105));dx=int(rng.integers(0,9))
                rows.extend([MOM*x//100,MOM*(x+dx)//100])
            z.append(g.tile(j,j+1,rows))
        for inner,pair in itertools.product([False,True],repeat=2):
            bands=[x.inner if inner else x.outer for x in z];allow=overlap(z,pair,inner)
            active=set();valid=0.
            i,j=(5,4)if inner else (4,5)
            for a,b in itertools.product(range(len(z)),repeat=2):
                l,r=bands[a],bands[b]
                hit=all(max(l[k],r[k])<=min(l[k+1],r[k+1])for k in ((0,2)if pair else (2,)))
                ns+=1
                assert hit==bool(allow[a]&(1<<b))
                if hit:
                    valid=max(valid,z[b].raw[j]/z[a].raw[i])
                    if not g.precise(z[a].raw[i],z[b].raw[j]):active.update((a,b))
            who,m,pr=scan(g,z,pair,inner)
            assert who==active and m[1]/m[0]==max(1.,valid)
    assert g.precise(*g.ratio[::-1])and not g.precise(g.ratio[1],g.ratio[0]+1)
    print('Intersection comparisons',ns,'including empty and closed intervals',flush=True)
def contains(tile,gm):
    return tile.actual[0]and tile.inner[2]<=gm.true[0] and tile.inner[3]>=gm.true[1]
def radius(g,t):
    lo=g.mul[0]*t[0];hi=g.mul[1]*t[1]
    return (hi-lo)/(hi+lo)
