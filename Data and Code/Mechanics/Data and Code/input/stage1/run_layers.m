function run_layers(a,k0,arm,sec,fit,folder)
if nargin==0
    [Q,H]=stepmat(0,2,4e4,2e4);
    x=[0;0;-1;-2]; y=Q*x;
    assert(abs(y(3)+1)<1e-12 && abs(y(4))<1e-12);
    assert(abs(y(2)+2/4e4)<1e-12);
    assert(abs(y(1)+2/2e4+8/(3*4e4))<1e-12);
    assert(norm(H*Q-eye(4),inf)<1e-12)
    u=impedance([60 60 60],[2 3 60],1e5,2e4);
    v=impedance([60 60 60],[2 6 57],1e5,2e4);
    assert(norm(u-v,inf)<1e-8 && all(eig(u)>0))
    fprintf('Layer test passed. Signs, uniform profile and work reciprocity.\n')
    return
end
assert(abs(sec(5)-3)<1e-10 && abs(sec(6)-.05)<1e-10)
E=sec(2)/1e6;G=sec(3)/1e6;D=sec(5);d=D-2*sec(6);
nu=E/(2*G)-1;q=(d/D)^2;
kap=6*(1+nu)^2*(1+q)^2/((1+q)^2*(7+14*nu+8*nu^2)+4*q*(5+10*nu+4*nu^2));
EI=E*pi*(D^4-d^4)/64; GA=G*kap*pi*(D^2-d^2)/4;
B=zeros(24,4);B(1,1)=1e6;B(5,2)=1e8;B(2,3)=1e6;B(4,4)=-1e8;
F=B(:,[1 3])+B(:,[2 4])*(arm/100);
base=a+blkdiag(zeros(6),k0,k0,k0);
ref=B'*(base\B);idx=[1 5 6 11 15 16];
profiles=zeros(8,20); runs=zeros(144,14);check=zeros(24,13);
nl=65*32+1;fields=zeros(nl*8,10); m=0;r=0;rc=0;
for j=1:2
    eta=fit(j,2);s=fit(j,3:5);
    target=[k0(1,1)*s(1),-k0(1,5)*eta;-k0(1,5)*eta,k0(5,5)*s(3)]/1e6;
    for bound=5:8
        m=m+1;
        L=[2 bound-2 65-bound];
        [k,T,steps,sv]=match(target,L,EI,GA);
        assert(all(k>0) && all(diff(k)>0));
        ee=norm(T(:)./target(:)-1,inf);
        assert(ee<1e-8 && all(eig(T)>0))
        p=k0;p([1 5],[1 5])=1e6*diag([1 -1])*T*diag([1 -1]);
        p([2 4],[2 4])=1e6*T;p(3,3)=k0(3,3)*s(2);
        K=a+blkdiag(zeros(6),p,p,p);
        h=B'*(K\B);err=max(abs(h(idx)./ref(idx)-1));assert(err<1e-8)
        U=K\F;
        tip=F'*U/1e6;
        pf=p;pf(3,3)=k0(3,3);kf=a+blkdiag(zeros(6),pf,pf,pf);
        hf=B'*(kf\B);
        ef=max(abs(hf(idx)./ref(idx)-1));
        X=zeros(2,12);phi=zeros(3,2);
        for axis=1:2
            for b=1:3
                id=b*6;
                pair=6*(axis-1)+2*(b-1)+(1:2);
                X(:,pair)=[U(id+1,axis),U(id+2,axis);-U(id+5,axis),U(id+4,axis)];
                phi(b,axis)=norm(X(2,pair));
            end
        end
        profiles(m,:)=[m,eta,bound,k(:)',s,steps,sv,ee,err,ef,tip(1,1),tip(2,2),max(phi),EI,GA];
        for nd=[8 16 32]
            [z,J,bottom,drift,be]=pathmoment(k,L,EI,GA,nd,[T\eye(2),X],T);
            assert(max([bottom,drift,be])<1e-7)
            M=hypot(J(:,3:2:13),J(:,4:2:14));
            [pk,id]=max(M,[],1);
            for qj=1:6
                r=r+1;axis=1+(qj>3);node=16+mod(qj-1,3);
                runs(r,:)=[m,eta,bound,nd,axis,node,phi(node-15,axis),M(1,qj),pk(qj),...
                   z(id(qj)),M(5*nd+1,qj),M(6*nd+1,qj),M(8*nd+1,qj),M(10*nd+1,qj)];
            end
            rc=rc+1;
            [up,iu]=max(abs(J(:,1)));
            check(rc,:)=[m,eta,bound,nd,bottom,drift,be,up,z(iu),max(abs(J(:,2))),...
                max(pk(1:3)),max(pk(4:6)),norm(T-T',inf)];
            if nd==32
                ii=(m-1)*nl+(1:nl);
                fields(ii,:)=[m*ones(nl,1),z,J(:,1:2),M];
            end
        end
    end
end
assert(m==8 && r==144 && rc==24)
assert(all(abs(check(2:3:end,11:12)./check(3:3:end,11:12)-1)<1e-3,'all'))
cn={'profile','eta','boundary_m','k1_MN_m2','k2_MN_m2','k3_MN_m2','scaleH','scaleV','scaleR','newton','smin','headRelErr','flexRelErr','unadjustedAxialErr','tipX_m','tipY_m','maxTiltX_rad','maxTiltY_rad','EI_MN_m2','shear_MN'};
rn={'profile','eta','boundary_m','per_m','axisID','pile','tilt_rad','head_MNm','max_MNm','depth_m','at5_MNm','at6_MNm','at8_MNm','at10_MNm'};
vn={'profile','eta','boundary_m','per_m','endForce','nodeMismatch','headErr','shearTestMax_MNm','shearTestDepth_m','momentTestMax_MNm','Xmax_MNm','Ymax_MNm','symmetryErr'};
fn={'profile','depth_m','shearTest_MNm','momentTest_MNm','X16_MNm','X17_MNm','X18_MNm','Y16_MNm','Y17_MNm','Y18_MNm'};
writetable(array2table(profiles,'VariableNames',cn),fullfile(folder,'layer_profiles.csv'))
writetable(array2table(runs,'VariableNames',rn),fullfile(folder,'layer_response.csv'))
writetable(array2table(check,'VariableNames',vn),fullfile(folder,'layer_checks.csv'))
writetable(array2table(fields,'VariableNames',fn),fullfile(folder,'layer_depth.csv'))
disp(array2table([profiles(:,[1:6,13,18]),check(3:3:end,12)],'VariableNames',[cn([1:6,13,18]),vn(12)]))
end

function [T,N]=stepmat(k,dx,EI,GA)
A=[0 1 1/GA 0;0 0 0 1/EI;k 0 0 0;0 0 -1 0];
T=expm(A*dx);
if nargout==2,N=expm(-A*dx);end
end

function [K,seq,A]=impedance(k,L,EI,GA)
n=sum(L);
seq=zeros(2,2,n+1);A=zeros(4,4,3);K=zeros(2);
for j=1:3,A(:,:,j)=stepmat(k(j),1,EI,GA);end
j=repelem(1:3,L);
for i=n:-1:1
    T=A(:,:,j(i));
    P=T(3:4,:)+K*T(1:2,:);
    K=P(:,3:4)\P(:,1:2);seq(:,:,i)=K;
end
assert(norm(K-K',inf)<1e-8)
K=(K+K')/2;
end

function g=resid(p,t,L,EI,GA)
u=impedance(exp(p),L,EI,GA);
g=u([1 3 4])'./t([1 3 4])'-1;
end

function [k,K,it,smin]=match(target,L,EI,GA)
p=log([60;200;400]);
for it=1:60
    g=resid(p,target,L,EI,GA);
    J=zeros(3);h=1e-5;
    for m=1:3
        dp=zeros(3,1);dp(m)=h;
        J(:,m)=(resid(p+dp,target,L,EI,GA)-resid(p-dp,target,L,EI,GA))/(2*h);
    end
    if norm(g,inf)<1e-11,break,end
    du=-J\g;
    for b=0:24
        pp=p+du/2^b;
        if all(abs(pp)<12) && norm(resid(pp,target,L,EI,GA),inf)<norm(g,inf)
            p=pp;break
        end
    end
    assert(b<24)
end
assert(norm(g,inf)<1e-10)
s=svd(J);smin=s(end);k=exp(p);K=impedance(k,L,EI,GA);
end

function [z,J,tip,gap,he]=pathmoment(k,L,EI,GA,nd,X,T)
[K,seq,A]=impedance(k,L,EI,GA);
he=max(abs(K(:)./T(:)-1));
n=sum(L);z=(0:nd*n)'/nd;J=zeros(numel(z),size(X,2));gap=0;
ids=repelem(1:3,L);small=zeros(4,4,3);
for i=1:3,small(:,:,i)=stepmat(k(i),1/nd,EI,GA);end
for i=1:n
    r=ids(i);Y=[X;-seq(:,:,i)*X];Ye=A(:,:,r)*Y;
    for m=1:nd
        J((i-1)*nd+m,:)=Y(4,:);Y=small(:,:,r)*Y;
    end
    X=Ye(1:2,:);
    gap=max([gap,norm(Ye-Y,inf),norm(Ye(3:4,:)+seq(:,:,i+1)*X,inf)]);
end
J(end,:)=Ye(4,:);tip=norm(Ye(3:4,:),inf);
end
