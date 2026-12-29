function independent_modal()
fprintf("MATLAB %s, platform %s, licensed %d\n",version,computer,license('test','MATLAB'));
names=["K80","P80d5"]; channels=["D","R","J","normal_MPa","pile_MNm"];
T=table();
for name=names
 a=load(name+".mat");
 [V,w2]=eig(full(a.stiff),full(a.mass),'chol','vector');
 [w2,ii]=sort(w2);n=nnz(w2<=(2*pi*a.cutoff)^2);
 w=sqrt(w2(1:n));V=V(:,ii(1:n));
 V=V./sqrt(sum(V.*(a.mass*V),1));
 assert(numel(w)==numel(a.refom));
 terr=max(abs(w./a.refom(:)-1));
 fprintf("%s, %s, %d active DOF, %d modes, max frequency difference %.4g\n", ...
              name,a.event,size(V,1),n,terr);
 F=V'*a.inertia(:);
 g=a.ag(:)';dt=a.dt;q=zeros(n,numel(g));
 aa=zeros(2,2,n);bb=zeros(2,2,n);
 for i=1:n
     H=expm(dt*[0 1 0 0;-w(i)^2 -2*a.zeta*w(i) -F(i) 0;0 0 0 1;0 0 0 0]);
     aa(:,:,i)=H(1:2,1:2);
     bb(:,:,i)=[H(1:2,3)-H(1:2,4)/dt, H(1:2,4)/dt];
 end
 v=zeros(n,1);
 a11=reshape(aa(1,1,:),[],1);a12=reshape(aa(1,2,:),[],1);
 a21=reshape(aa(2,1,:),[],1);a22=reshape(aa(2,2,:),[],1);
 b11=reshape(bb(1,1,:),[],1);b12=reshape(bb(1,2,:),[],1);
 b21=reshape(bb(2,1,:),[],1);b22=reshape(bb(2,2,:),[],1);
 for it=1:numel(g)-1
     q(:,it+1)=a11.*q(:,it)+a12.*v+b11*g(it)+b12*g(it+1);
     v=a21.*q(:,it)+a22.*v+b21*g(it)+b22*g(it+1);
 end
 S=a.strain*V*q;
 N=abs(S(1:3:end,:))+hypot(S(2:3:end,:),S(3:3:end,:));
 X=[a.motion*V*q;max(N,[],1)];
 if ~isempty(a.pile)
     P=a.pile*V*q;nd=size(P,1)/6;
     P=reshape(P,[nd,2,3,numel(g)]);
     val=hypot(P(:,1,:,:),P(:,2,:,:));
     X=[X;reshape(max(val,[],[1,3]),1,[])];
 end
 assert(all(size(X)==size(a.ref)));
 for i=1:size(X,1)
    relative=max(abs(X(i,:)-a.ref(i,:)))/max(abs(a.ref(i,:)));
    fprintf("  %s  %.12g   %.4g\n",channels(i),max(abs(X(i,:))),relative)
    row=table(name,channels(i),n,max(abs(X(i,:))),max(abs(a.ref(i,:))),terr,relative, ...
       'VariableNames',{'model','response','modes','MATLABpeak','PythonPeak','freqRel','traceRel'});
    T=[T;row];
 end
 clear a q V aa bb S N X P val
end
writetable(T,"crosscheck.csv");assert(max(T.traceRel)<1e-5&&max(T.freqRel)<1e-6)
end
