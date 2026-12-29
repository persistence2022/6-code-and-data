function results = run_pilot(mode)
if nargin == 0, mode="all"; end
mode=string(mode);
assert(ismember(mode,["test","small","all"]));
base=fileparts(mfilename('fullpath'));
scale=1e8; epsD=10000; rounding=500000; N=50;
selftest();
results=table;
if mode=="test", return, end
p=readtable(fullfile(base,'points.csv'),'TextType','string','VariableNamingRule','preserve');
t=readtable(fullfile(base,'thresholds.csv'),'TextType','string','VariableNamingRule','preserve');
assert(height(p)==11009 && height(t)==9)
assert(all(abs(p.drift_pct*scale-round(p.drift_pct*scale))<1e-5))
assert(all(isfinite(p.drift_pct)) && all(p.drift_pct>=0))
mnames=["FB","LSSI","NPS"]; directions=["X","Y"]; measures=["PGA","Sa(4.5s)","AvgSa","SMV"];
numLevels=[15,10,10,10];
target=zeros(2,3,3);
for a=1:2
    for s=1:3
        for m=1:3
            ind=t.model==mnames(m) & t.state==("DS"+string(s));
            assert(nnz(ind)==1)
            target(a,s,m)=round(scale*t.(directions(a)+"_pct")(ind));
        end
    end
end
assert(all(target(:,2,3)<target(:,3,3)))
rows=[]; summaryRows=[];
for a=1:2
    for s=1:3
        if mode=="small" && (a~=2 || s~=2), continue, end
        v=reshape(target(a,s,:),1,3);
        r=rounding*(s~=1);
        axisData={}; apr=[];
        for im=1:4
            for li=1:numLevels(im)
                if mode=="small" && ~(im==4 && ismember(li,[8,9])),continue,end
                keep=p.axis==directions(a) & p.IM==measures(im) & p.levelIndex==li;
                level=unique(p.level(keep)); assert(isscalar(level));
                d=cell(1,3);
                for m=1:3
                    d{m}=sort(round(p.drift_pct(keep & p.model==mnames(m))*scale));
                end
                n=cellfun(@numel,d); assert(all(n>=1 & n<=N))
                [k,L,U,loBlock,hiBlock]=optim(d,v,r,epsD,0);
                [k0,~,~,~,~]=optim(d,v,0,0,0);
                [kt,~,~,~,~]=optim(d,v,r,10*epsD,0);
                [kd,~,~,~,~]=optim(cellfun(@unique,d,'UniformOutput',false),v,r,epsD,0);
                [q0,~,U0]=optim(d,v,r,epsD,1);
                [kw,tw,zw]=worst(d,v,r,epsD,N);
                assert(kt<=k && kd<=k && k<=k0 && k0<=kw && kw<=N && q0>=k && zw>=kw)
                pairs=nchoosek(1:3,2);
                kp=zeros(1,3);
                for b=1:3
                    id=pairs(b,:);
                    kp(b)=optim(d(id),v(id),r,epsD,0);
                end
                assert(max(kp)==k)
                bench=[v(1),v(2),v(3),mean(v([1 3]))];
                fixed=zeros(size(bench));
                for j=1:numel(bench)
                    fixed(j)=loss(d,v,r,epsD,bench(j));
                end
                assert(all(fixed>=k))
                kl=NaN;
                if s==2
                    vx=v; vx(3)=target(a,3,3);
                    kl=optim(d,vx,r,epsD,0);
                    assert(kl>=k)
                end
                row=[a,s,im,li,level,n,all(n==N),k0,k,L/scale,U/scale,loBlock,hiBlock,kw,tw/scale,q0,U0/scale,zw,kp,fixed,kt,kd,max(0,k-2),kl];
                rows=[rows;row];
                axisData=[axisData,d];
                apr=[apr,v];
            end
        end
        if mode=="all"
            [ka,la,ua,lo,hi]=optim(axisData,apr,r,epsD,0);
            [qa,~,uq]=optim(axisData,apr,r,epsD,1);
            assert(ka>=max(rows(rows(:,1)==a & rows(:,2)==s,11)))
            summaryRows=[summaryRows;a,s,ka,la/scale,ua/scale,lo,hi,qa,uq/scale];
        end
    end
end
names={'axisID','stateID','imID','levelIndex','level','nFB','nLSSI','nNPS','full','Knom','K','L_excl','U_incl','lowModel','highModel','Kworst','tWorst','minExtraNoMiss','Uzero','worstExtraNoMiss','FB_LSSI','FB_NPS','LSSI_NPS','fixFB','fixLSSI','fixNPS','fixMid','KtenEps','Kunique','KtwoFloor','KlateFloor'};
assert(size(rows,2)==numel(names))
results=array2table(rows,'VariableNames',names);
if mode=="all"
    assert(height(results)==270)
    writetable(results,fullfile(base,'pilot_grid.csv'));
    sNames={'axisID','stateID','Kaxis','L_excl','U_incl','lowBlock','highBlock','minExtraNoMiss','Uzero'};
    writetable(array2table(summaryRows,'VariableNames',sNames),fullfile(base,'pilot_axis.csv'));
    disp(summaryRows)
    for state=1:3
        subset=results(results.stateID==state,:);
        fprintf('DS%d, incompatible=%d/90, complete=%d/%d, over2=%d, maximum=%d\n',state,nnz(subset.K),nnz(subset.K.*subset.full),nnz(subset.full),nnz(subset.K>2),max(subset.K))
    end
else
    assert(height(results)==2)
    disp(results(:,[1:11 16 18]))
end
end

function [k,L,U,iL,iU]=optim(d,v,r,e,noMiss)
num=numel(d);
neg=cell(1,num);pos=cell(1,num);
for m=1:num
    neg{m}=sort(d{m}(d{m}+e < v(m)-r)-e,'descend');
    pos{m}=sort(d{m}(d{m}-e >= v(m)+r)+e,'ascend');
end
for k=0:max(cellfun(@numel,d))
    lb=-inf(1,num); ub=inf(1,num);
    b=k*(1-noMiss);
    for m=1:num
        if numel(neg{m})>k, lb(m)=neg{m}(k+1); end
        if numel(pos{m})>b, ub(m)=pos{m}(b+1); end
    end
    [L,iL]=max(lb); [U,iU]=min(ub);
    if L<U
        if ~isfinite(L),iL=0;end
        if ~isfinite(U),iU=0;end
        return
    end
end
error('No feasible value')
end

function out=loss(d,v,r,e,t)
out=0;
for m=1:numel(d)
    extra=sum(d{m}-e>=t & d{m}+e<v(m)-r);
    miss=sum(d{m}+e<t & d{m}-e>=v(m)+r);
    out=max([out,extra,miss]);
end
end

function [k,tBest,z]=worst(d,v,r,e,N)
x=vertcat(d{:});
br=unique([0;v(:)-r;v(:)+r;x-e;x+e;max([v(:);x])+r+e+2]);
br=br(br>=0); cand=sort([br;(br(1:end-1)+br(2:end))/2]);
bad=zeros(size(cand)); badMiss=bad;
for m=1:numel(d)
    un=N-numel(d{m});
    hi=v(m)+r;lo=v(m)-r;
    above=(cand<hi).*(un+sum((d{m}'+e>=cand)&(d{m}'-e<hi),2));
    below=(cand>lo).*(un+sum((d{m}'-e<cand)&(d{m}'+e>=lo),2));
    bad=max(bad,max(above,below));badMiss=max(badMiss,below);
end
[k,i]=min(bad);tBest=cand(i);
z=min(bad(badMiss==0));
end

function selftest()
[k,L,U]=optim({[3;5;7],[3;5;7]},[5,5],0,0,0);
assert(k==0 && L==3 && U==5)
assert(optim({5,5},[5,6],0,0,0)==1)
assert(optim({[5;5],[5;5]},[5,6],0,0,0)==2)
assert(optim({[5;5],[5;5]},[5,6],1,0,0)==0)
assert(optim({[5;5],[5;5]},[5,6],0,1,0)==0)
assert(optim({[],[]},[5,6],0,0,0)==0)
assert(optim({[5;6],[4;7]},[5,7],0,0,0)==0)
[k,t,z]=worst({[5;6],[5;6]},[5,7],0,0,3);
assert(k==2 && t>5 && t<=6 && z==3)
[k,~,z]=worst({[5;6],[5;6]},[5,5],0,0,3);
assert(k==0 && z==0)
assert(optim({[5;6],[5;6]},[5,7],0,0,1)==2)
fprintf('All analytic and edge-case tests passed.\n')
end
