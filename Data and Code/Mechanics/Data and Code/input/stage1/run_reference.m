function run_reference(mode)
if nargin==0,mode="all";end
mode=string(mode);
assert(ismember(mode,["test","small","all"]))
root=fileparts(mfilename('fullpath')); f=fullfile(root,'reference');
nd=readmatrix(fullfile(f,'joints.csv'));conn=readmatrix(fullfile(f,'members.csv'));
props=readmatrix(fullfile(f,'properties.csv')); k0=readmatrix(fullfile(f,'pile_stiffness.csv'));
tab=readtable(fullfile(f,'reference_checks.csv'),'TextType','string');
z0=tab.value(tab.quantity=="tower_base_elevation");
zt=tab.value(tab.quantity=="tower_top_elevation");
assert(isequal(size(nd),[30 4]) && isequal(size(conn),[63 6]))
assert(all(eig(k0)>0))
assert(max(abs(nd(1:3,4)-14.1))<1e-10)
[ke,~,A,I,J,k]=element([0;0;0],[3;0;0],props(1,:),true);
F=eye(6); C=ke(7:12,7:12)\F;
E=props(1,2);G=props(1,3); L=3;
ref=[L/(E*A),L^3/(3*E*I)+L/(k*G*A),L^3/(3*E*I)+L/(k*G*A),L/(G*J),L/(E*I),L/(E*I)];
assert(max(abs(diag(C)'./ref-1))<2e-12)
assert(abs(C(2,6)*2*E*I/L^2-1)<1e-12 && abs(C(3,5)*2*E*I/L^2+1)<1e-12)
fprintf('Static beam tests passed. Axial/shear/bending/torsion and cross terms verified.\n')
if mode=="test",return,end
divs=[1 2 4]; models=[1 2 3]; choices=[1 0];lev=[0 zt-z0];
if mode=="small",divs=1;models=2;choices=1;lev=zt-z0;end
rows=zeros(numel(divs)*numel(models)*numel(choices)*numel(lev)*2,20);
index=0;
for shear=choices
    for div=divs
        [kk,pts,mass]=assemble(nd,conn,props,div,shear);
        n=size(kk,1);z=[0;0;z0];
        Ttop=zeros(18,6);
        for j=1:3
            Ttop((j-1)*6+(1:6),:)=[eye(3),-skew(pts(j,:)'-z);zeros(3),eye(3)];
        end
        T=blkdiag(sparse(Ttop),speye(n-18));
        assert(abs(mass/1000-tab.value(tab.quantity=="frame_section_mass_all"))<1e-7)
        for model=models
            K=kk;S=T;
            if model==1
                S=T(:,[1:78,97:size(T,2)]);
            else
                kp=k0;
                if model==3,kp=diag(diag(k0));end
                K=K+blkdiag(sparse(90,90),sparse(kp),sparse(kp),sparse(kp),sparse(n-108,n-108));
            end
            A=S'*K*S;
            assert(norm(A-A',1)/norm(A,1)<1e-12)
            [~,flag]=chol((A+A')/2);assert(flag==0)
            for height=lev
                for axis=1:2
                    h=[0;0;height]; force=zeros(3,1); force(axis)=1e6;
                    M=cross(h,force);
                    b=zeros(size(A,1),1);b(1:6)=[force;M];
                    x=A\b; U=S*x;
                    relres=norm(A*x-b,inf)/norm(b,inf);
                    work=x'*b;
                    energy=U'*kk*U;
                    energyErr=abs(work-U'*K*U)/abs(work);
                    assert(relres<1e-7 && energyErr<1e-7 && work>0)
                    D=reshape(U,6,[])';
                    tbRotation=(3-2*axis)*x(6-axis);
                    local=(3-2*axis)*D(16:18,6-axis);
                    c=[ones(3,1),pts(16:18,1:2)]\D(16:18,3); plane=-c(axis+1);
                    tip=x(axis)+height*tbRotation;
                    assert(abs(work-1e6*tip)/work<1e-10)
                    R=reshape(kk*U,6,[])';V=R(16:18,:);
                    rb=norm(sum(V(:,1:3),1)'+force)/norm(force);
                    mc=sum(V(:,4:6)+cross(pts(16:18,:)-z',V(:,1:3),2),1)';
                    mb=norm(mc+M)/(1e6*(z0+60+height));
                    assert(rb<1e-7 && mb<1e-7)
                    index=index+1;
                    rows(index,:)=[axis,model,div,shear,height,mass/1000,x(axis),tbRotation,...
                        mean(local),max(abs(local)),plane,local',tip,(work-energy)/work,relres,energyErr,rb,mb];
                end
            end
        end
    end
end
assert(index==size(rows,1))
keys={'axisID','supportID','divisions','shear','arm_m','tubeMass_t','uBase_m','thetaBase_rad',...
    'meanHead_rad','maxAbsHead_rad','thetaPlane_rad','head16_rad','head17_rad','head18_rad',...
    'rigidTip_m','soilEnergyFraction','residual','energyError','forceError','momentError'};
out=array2table(rows,'VariableNames',keys);
if mode=="all"
    for a=1:2
        for s=1:3
            for d=choices
                for l=lev
                    sel=out.axisID==a & out.supportID==s & out.shear==d & out.arm_m==l;
                    y=out{sel,7:16};
                    assert(max(abs(y-y(1,:)),[],'all')<1e-7)
                end
            end
        end
    end
    writetable(out,fullfile(root,'frame_static.csv'))
    match_support(nd,conn,props,k0,z0,zt,root)
end
disp(out(out.divisions==divs(1)&out.shear==1&out.arm_m>0,[1 2 6:11 15 16]))
fprintf('%d linear static cases. Peak scaled residual, work, force and moment errors:\n',size(out,1))
disp(max(rows(:,17:20),[],1))
end
function S=skew(r)
S=[0,-r(3),r(2);r(3),0,-r(1);-r(2),r(1),0];
end
function [K,pts,mass]=assemble(nd,c,p,nDiv,shear)
pts=nd(:,2:4);
m=size(pts,1); N=m+size(c,1)*(nDiv-1);
if N>m,pts(N,3)=0;end
triplets=zeros(144*size(c,1)*nDiv,3);mass=0;ctr=0;
for j=1:size(c,1)
    ids=[c(j,2),m+(1:nDiv-1),c(j,3)];
    a=pts(ids(1),:); b=pts(ids(end),:);
    for r=1:nDiv-1
        pts(m+r,:)=a+(b-a)*r/nDiv;
    end
    m=m+nDiv-1;
    for r=1:nDiv
        t=ids(r:r+1);
        [k,dm]=element(pts(t(1),:)',pts(t(2),:)',p(c(j,4),:),shear);
        ind=[(t(1)-1)*6+(1:6),(t(2)-1)*6+(1:6)];
        [q,w]=ndgrid(ind,ind);
        triplets(ctr+(1:144),:)=[q(:),w(:),k(:)];
        ctr=ctr+144;
        mass=mass+dm;
    end
end
K=sparse(triplets(:,1),triplets(:,2),triplets(:,3),6*N,6*N);
end
function [kg,dm,A,I,J,kap]=element(a,b,p,shear)
E=p(2);G=p(3);rho=p(4);od=p(5);di=od-2*p(6);
A=pi*(od^2-di^2)/4;I=pi*(od^4-di^4)/64;J=2*I;
nu=E/(2*G)-1;q=(di/od)^2;
kap=6*(1+nu)^2*(1+q)^2/((1+q)^2*(7+14*nu+8*nu^2)+4*q*(5+10*nu+4*nu^2));
L=norm(b-a);dm=rho*A*L;e=(b-a)/L;
v=[0;0;1];if abs(e(3))>0.95,v=[0;1;0];end
ey=cross(v,e);ey=ey/norm(ey);Q=[e,ey,cross(e,ey)]';
Z=blkdiag(Q,Q,Q,Q);
phi=double(shear)*12*E*I/(kap*A*G*L^2);
B=E*I/((1+phi)*L^3)*[12,6*L,-12,6*L;6*L,(4+phi)*L^2,-6*L,(2-phi)*L^2;...
    -12,-6*L,12,-6*L;6*L,(2-phi)*L^2,-6*L,(4+phi)*L^2];
R=diag([1,-1,1,-1]);K=zeros(12);
K([1 7],[1 7])=E*A/L*[1 -1;-1 1];
K([4 10],[4 10])=G*J/L*[1 -1;-1 1];
K([2 6 8 12],[2 6 8 12])=B;
K([3 5 9 11],[3 5 9 11])=R*B*R;
kg=Z'*K*Z;
end
function match_support(nd,conn,props,k0,z0,zt,root)
lm=zt-z0;
theta=(0:0.5:359.5)'*pi/180; vec=[cos(theta),sin(theta)]';
coefs=[1 .9 .5 0]; designs=zeros(32,16); ii=0;
rot=[cos(2*pi/3),-sin(2*pi/3),0;sin(2*pi/3),cos(2*pi/3),0;0,0,1];
x=nd(:,2:4); target=x*rot'; j=zeros(size(x,1),1);
for i=1:size(x,1)
    [d,j(i)]=min(vecnorm(x-target(i,:),2,2));assert(d<.001)
end
assert(numel(unique(j))==size(x,1))
assert(all(j(j(j))==(1:30)'))
same=[sort([j(conn(:,2)),j(conn(:,3))],2),conn(:,4)];
assert(isequal(sortrows(same),sortrows([sort(conn(:,2:3),2),conn(:,4)])))
xs=(x+x(j,:)*rot+x(j(j),:)*rot^2)/3;
fprintf('Largest symmetry projection adjustment (m) %.8g.\n',max(vecnorm(x-xs,2,2)))
matFull=zeros(14,18); obs=zeros(126,14);
for sym=0:1
    pts=x;
    if sym,pts=xs;end
    k=assemble([nd(:,1),pts],conn,props,1,true);
    mat=zeros(18,6);
    for h=1:3
        mat((h-1)*6+(1:6),:)=[eye(3),-skew(pts(h,:)'-[0;0;z0]);zeros(3),eye(3)];
    end
    T=blkdiag(sparse(mat),speye(162)); kk=full(T'*k*T);
    keep=[1:6,79:96]; internal=setdiff(1:168,keep);
    a=kk(keep,keep)-kk(keep,internal)*(kk(internal,internal)\kk(internal,keep));
    a=(a+a')/2;
    matFull(sym*7+(1:7),:)=fullmatch(a,k0,lm,sym,[1 .99 .9 .75 .5 .25 0]);
    if sym
        run_layers(a,k0,lm,props(5,:),fullmatch(a,k0,lm,sym,[.75 .8]),root)
    end
    obs(sym*63+(1:63),:)=observe_path(a,k0,lm,matFull(sym*7+(1:7),:));
    F0=load_at(lm);
    [ref,~,~,~]=solve_head(a,k0,1,1,F0);
    for eta=coefs
        s=1;
        if eta~=1
            lower=(eta*k0(1,5))^2/(k0(5,5)*k0(1,1))+.00001;
            s=fzero(@(w) solve_head(a,k0,eta,w,F0)-ref,[lower 4]);
        end
        for h=[lm 0]
            F=load_at(h);
            [ux,tip,base,hd]=solve_head(a,k0,eta,s,F);
            if h==lm,assert(abs(ux-ref)/ref<1e-9),end
            if sym
                assert(abs(tip(1,1)/tip(2,2)-1)<1e-8)
                assert(abs(tip(1,2))/tip(1,1)<1e-8)
            end
            mag=zeros(3,numel(theta));proj=mag;
            for q=1:3
                rotvec=hd(:,:,q)*vec;
                mag(q,:)=vecnorm(rotvec,2,1);
                proj(q,:)=abs(sum(rotvec.*vec,1));
            end
            if sym
                ar=hd(2,2,1); bt=hd(1,1,1);
                xangle=theta-pi/2;
                assert(max(abs(mag(1,:)'-sqrt((ar*cos(xangle)).^2+(bt*sin(xangle)).^2)))<1e-12)
                assert(max(abs(proj(1,:)'-abs(ar*cos(xangle).^2+bt*sin(xangle).^2)))<1e-12)
            end
            for d=1:2
                ii=ii+1;idx=1+(d-1)*180;
                designs(ii,:)=[sym,eta,s,h,d,tip(d,d),base(d,d),max(proj(:,idx)),max(mag(:,idx)),...
                    diag(hd(:,:,1))',min(max(proj)),max(max(proj)),min(max(mag)),max(max(mag)),...
                    s*k0(1,1)-(eta*k0(1,5))^2/k0(5,5)];
            end
        end
    end
end
names={'symmetric','couplingFraction','horizontalScale','arm_m','axisID','rigidTip_m','thetaBase_rad',...
    'maxProjected_rad','maxNorm_rad','tangent16_rad','radial16_rad','minProjSweep_rad','maxProjSweep_rad',...
    'minNormSweep_rad','maxNormSweep_rad','headSchur_N_m'};
out=array2table(designs,'VariableNames',names);
assert(all(out.headSchur_N_m>0))
writetable(out,fullfile(root,'matched_support.csv'))
headers={'symmetric','couplingFraction','horizontalScale','verticalScale','rotationalScale','XmatchRelInf',...
    'YmatchRelInf','rigidTip_m','rigidTipRelError','thetaBase_rad','tangent16_rad','radial16_rad',...
    'maxNormX_rad','sminThree','sminFour','tangentLogRadial','newtonSteps','headSchur_N_m'};
writetable(array2table(matFull,'VariableNames',headers),fullfile(root,'matched_flexibility.csv'))
ohn={'symmetric','couplingFraction','observableID','ref','value','relChange','absDiff',...
    'bandHalfBreak','tangentScaled','sminFour','smaxFour','dlogX','dlogZ','dlogR'};
writetable(array2table(obs,'VariableNames',ohn),fullfile(root,'observation_value.csv'))
disp(out(out.symmetric==0&out.arm_m>0&out.axisID==1,[2 3 6:9]))
end
function Z=observe_path(a,k,arm,matches)
V=zeros(24,2);V(1,1)=1e6;V(5,2)=1e8;
F=[V,load_at(arm),load_at(0),load_at(50),zeros(24,2)];
F(3,9)=1e6;F(6,10)=1e8;
P=zeros(6,6,4);
P(1:2,1:2,1)=k(1:2,1:2);P(3,3,2)=k(3,3);
P(4:5,4:5,3)=k(4:5,4:5);P(:,:,4)=k-diag(diag(k));
K=a+blkdiag(zeros(6),k,k,k);
g=V'*(K\V);target=g([1 3 4])';
Z=zeros(7*9,14);
for b=1:7
    sym=matches(b,1);eta=matches(b,2);s=matches(b,3:5)';
    [A,J]=state(a,k,P,s,eta,V,target);
    U=A\F;
    rho0=abs(k(1,5))/sqrt(k(1,1)*k(5,5));
    rho=rho0*eta/sqrt(s(1)*s(3));
    vals=watch(U,rho);
    if b==1,origin=vals;end
    assert(all(abs(origin)>1e-12))
    deriv=zeros(9,4);
    for j=1:4
        dp=P(:,:,j);
        if j<=3,dp=dp*s(j);end
        du=-A\(blkdiag(zeros(6),dp,dp,dp)*U);
        r=[-rho/2,0,-rho/2,rho0/sqrt(s(1)*s(3))];
        deriv(:,j)=watch(du,r(j));
    end
    assert(all(abs(vals(1:2)./origin(1:2)-1)<2e-10))
    v=[-J(:,1:3)\J(:,4);1];
    for h=1:9
        scale=vals(h);
        if abs(scale)<1e-15,scale=origin(h);end
        aug=deriv(h,:)/scale; sig=svd([J;aug]);
        delta=abs(vals(h)-origin(h));
        Z((b-1)*9+h,:)=[sym,eta,h,origin(h),vals(h),...
            vals(h)/origin(h)-1,delta,delta/(abs(vals(h))+abs(origin(h))),...
            aug*v,sig(end),sig(1),aug(1:3)];
        if h<=2,assert(abs(aug*v)<1e-9),end
    end
end
end
function vals=watch(u,r)
vals=[u(1,5);u(1,7)+50*u(5,7);u(3,9);u(6,10);u(11,3);...
    -u(10,4);u(7,3);u(8,4);r];
end
function F=load_at(h)
F=zeros(24,2);F(1:2,:)=eye(2);F(4:5,:)=[0,-h;h,0];F=1e6*F;
end
function [ux,tip,base,H]=solve_head(a,k,eta,s,F)
km=eta*k+(1-eta)*diag(diag(k)); km(1:2,1:2)=s*k(1:2,1:2);
[~,flag]=chol(km);assert(flag==0)
A=a+blkdiag(zeros(6),km,km,km);
U=A\F; tip=F'*U/1e6;
ux=tip(1,1);
if nargout>1
    B=[0,1;-1,0]; base=B*U(4:5,:); H=zeros(2,2,3);
    for j=1:3
        H(:,:,j)=B*U(j*6+[4 5],:);
    end
end
end
function Z=fullmatch(a,k,arm,sym,pathValues)
V=zeros(24,2);V(1,1)=1e6;V(5,2)=1e8;
m=V(:,1)+V(:,2)*(arm/100);
N=zeros(24,2);N(2,1)=1e6;N(4,2)=-1e8;
base=a+blkdiag(zeros(6),k,k,k);
X=base\V;Y=base\N;gx=V'*X;gy=N'*Y;
goal=gx([1 3 4])'; ref=m'*(base\m)/1e6;
D=diag(diag(k));
components=zeros(6,6,4);
components(1:2,1:2,1)=k(1:2,1:2);components(3,3,2)=k(3,3);
components(4:5,4:5,3)=k(4:5,4:5);components(:,:,4)=k-D;
Z=zeros(numel(pathValues),18);ii=0;
for eta=pathValues
    t=[.39+.61*eta;1;.038+.962*eta];
    for it=1:80
        [A,J]=state(a,k,components,t,eta,V,goal);
        c=V'*(A\V);res=c([1 3 4])'./goal-1;
        if norm(res,inf)<2e-12,break,end
        dt=-J(:,1:3)\res;
        step=1;
        for sub=1:60
            tt=t.*exp(step*dt);
            if all(isfinite(tt)) && all(tt>1e-5) && all(tt<10) && tt(1)*tt(3)*k(1,1)*k(5,5)>(eta*k(1,5))^2
                aa=state(a,k,components,tt,eta,V,goal);
                yy=V'*(aa\V);
                if norm(yy([1 3 4])'./goal-1)<norm(res),break,end
            end
            step=step/2;
        end
        assert(sub<60,'No descent step for eta %.4f in iteration %d.',eta,it)
        t=tt;
    end
    assert(norm(res,inf)<3e-11)
    u=A\m;R=reshape(u(7:end),6,3);
    normMax=max(vecnorm(R(4:5,:),2,1));
    yy=N'*(A\N);
    ee=max(abs(yy(:)./gy(:)-1));
    if sym,assert(ee<1e-9),end
    v=load_at(arm);v=v(:,2);sol=A\v;
    detRow=zeros(1,4);
    for j=1:4
        baseK=components(:,:,j);
        if j<=3,baseK=baseK*t(j);end
        dA=blkdiag(zeros(6),baseK,baseK,baseK);
        dsol=-A\(dA*sol);
        detRow(j)=dsol(10)/sol(10);
    end
    tangent=[-J(:,1:3)\J(:,4);1];
    sigma3=svd(J(:,1:3));sigma4=svd([J;detRow]);
    ii=ii+1;
    Z(ii,:)=[sym,eta,t',norm(res,inf),ee,m'*u/1e6,abs(m'*u/1e6/ref-1),...
        u(5),R(5,1),-sol(10),normMax,sigma3(end),sigma4(end),detRow*tangent,it,...
        t(1)*k(1,1)-(eta*k(1,5))^2/(t(3)*k(5,5))];
end
end
function [A,J]=state(a,k,comp,t,eta,V,goal)
kp=diag([0 0 0 0 0 k(6,6)]);
for i=1:3,kp=kp+t(i)*comp(:,:,i);end
kp=kp+eta*comp(:,:,4);
[~,flag]=chol(kp);assert(flag==0)
A=a+blkdiag(zeros(6),kp,kp,kp);
if nargout>1
    r=A\V;J=zeros(3,4);
    for j=1:4
        p=comp(:,:,j);
        if j<=3,p=p*t(j);end
        d=-r'*blkdiag(zeros(6),p,p,p)*r;
        J(:,j)=d([1 3 4])'./goal;
    end
end
end
