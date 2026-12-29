function run_bands
root=fileparts(mfilename('fullpath'));
p=readtable(fullfile(root,'points.csv'),'TextType','string','VariableNamingRule','preserve');
t=readtable(fullfile(root,'thresholds.csv'),'TextType','string','VariableNamingRule','preserve');
assert(height(p)==11009)
names=["FB","LSSI","NPS"];ax=["X","Y"];im=["PGA","Sa(4.5s)","AvgSa","SMV"];
sc=1e8;e=1e4;rs=[0,5e5,1e6,2e6];qs=[1,1e6];
g=[1,1,1;1,1,2;1,2,1;1,2,2;1,2,3];
[lo,hi]=edges([123,127,202],1,1,1);assert(lo==121&&hi==204)
[lo,hi]=edges([123,127,202],1,1,10);assert(lo==120&&hi==210)
[lo,hi]=edges(123,0,0,1);assert(lo==123&&hi==123)
rows=zeros(240,13);n=0; sub=zeros(1350,11);u=0;
for a=1:2
    v=zeros(1,3);
    for m=1:3
        v(m)=round(sc*t.(ax(a)+"_pct")(t.model==names(m)&t.state=="DS2"));
    end
    for j=1:5
        for r=rs
            for q=qs
                for m=1:3
                    group=v(g(j,:)==g(j,m));
                    [lo,hi]=edges(group,r,e,q);
                    keep=p.axis==ax(a)&p.model==names(m);
                    z=round(sc*p.drift_pct(keep));
                    neg=z<lo; pos=z>=hi; rev=~(neg|pos);
                    assert(~any(neg&pos))
                    assert(all(z(neg)+e<v(m)-r) && all(z(pos)-e>=v(m)+r))
                    n=n+1;
                    rows(n,:)=[a,j,m,g(j,m),r/sc,q/sc,lo/sc,hi/sc,numel(z),...
                        nnz(neg),nnz(rev),nnz(pos),2250-numel(z)];
                    if r==5e5 && q==1
                        cut=p(keep,:);
                        for b=1:4
                            for k=1:(10+5*(b==1))
                                where=cut.IM==im(b)&cut.levelIndex==k;
                                level=unique(cut.level(where));assert(isscalar(level))
                                u=u+1;
                                sub(u,:)=[a,j,m,b,k,level,nnz(where),nnz(neg&where),...
                                    nnz(rev&where),nnz(pos&where),50-nnz(where)];
                            end
                        end
                    end
                end
            end
        end
    end
end
assert(n==240&&u==1350)
pair_bounds(rows,root);
col={'axisID','scheme','modelID','groupID','radius_pp','grid_pp','lower_pp','upper_pp',...
    'visible','below','review','above','missing'};
col2={'axisID','scheme','modelID','imID','levelIndex','level','visible','below','review','above','missing'};
writetable(array2table(rows,'VariableNames',col),fullfile(root,'bands.csv'))
writetable(array2table(sub,'VariableNames',col2),fullfile(root,'bands_by_level.csv'))
for j=1:5
    idx=rows(:,2)==j & rows(:,5)==.005 & rows(:,6)==1e-8;
    assert(sum(rows(idx,9))==11009)
    fprintf('Scheme %d. Review %d of %d visible, %d slots unresolved.\n',j,...
        sum(rows(idx,11)),sum(rows(idx,9)),sum(rows(idx,13)))
end
end
function pair_bounds(z,root)
out=zeros(240,10);n=0;
for r=unique(z(:,5))'
    for q=unique(z(:,6))'
        for a=0:2
            t=z(z(:,5)==r & z(:,6)==q & (z(:,1)==a|a==0),:);
            for i=1:4
                for j=i+1:5
                    x=sortrows(t(t(:,2)==i,:),[1 3]);
                    y=sortrows(t(t(:,2)==j,:),[1 3]);
                    assert(isequal(x(:,[1 3 13]),y(:,[1 3 13])))
                    assert(all(x(:,7)>0 & y(:,7)>0 & x(:,7)<x(:,8) & y(:,7)<y(:,8)))
                    delta=sum(y(:,11)-x(:,11));
                    down=sum(x(:,13).*(x(:,7)<y(:,7)|x(:,8)>y(:,8)));
                    up=sum(x(:,13).*(y(:,7)<x(:,7)|y(:,8)>x(:,8)));
                    n=n+1;
                    out(n,:)=[a,r,q,i,j,delta,down,up,delta-down,delta+up];
                end
            end
        end
    end
end
assert(n==240)
col={'axisID','radius_pp','grid_pp','schemeI','schemeJ','deltaVisible',...
    'maxLossFromMissing','maxGainFromMissing','deltaMin','deltaMax'};
writetable(array2table(out,'VariableNames',col),fullfile(root,'bands_joint.csv'))
cost_review(out,root)
end
function cost_review(p,root)
m=[1;2;2;2;3];sl=m-m';
res=[];v=[];
for r=unique(p(:,2))'
    for q=unique(p(:,3))'
        t=p(p(:,1)==0 & p(:,2)==r & p(:,3)==q,:);
        for notion=[1,2]
            U=zeros(5);
            for row=t'
                i=row(4);j=row(5);
                if notion==1
                    U(j,i)=row(6);U(i,j)=-row(6);
                else
                    U(j,i)=row(10);U(i,j)=-row(9);
                end
            end
            aa=U(:)-U(:)'; bb=sl(:)'-sl(:);
            cross=aa(bb~=0)./bb(bb~=0);
            knots=unique([0;cross(cross>0);max(U(:))+10]);
            cuts=[knots;inf]; last=0;
            for k=1:numel(knots)
                a=cuts(k);b=cuts(k+1);
                probe=(a+b)/2;if isinf(b),probe=a+1;end
                rx=max(U+probe*sl,[],2);
                [~,win]=min(rx); assert(nnz(abs(rx-min(rx))<1e-8)==1)
                if win~=last
                    s=max(U+a*sl,[],2);
                    if last>0,assert(abs(s(last)-min(s))<1e-8),end
                    res=[res;r,q,notion,a,b,win,min(s)];
                    last=win;
                else
                    res(end,5)=b;
                end
            end
            if r==.005 && q==1e-8
                for i=1:5
                    v=[v;notion,i,m(i),U(i,:)];
                end
            end
        end
    end
end
header={'radius_pp','grid_pp','criterion','costFrom','costTo','scheme','regretAtLeft'};
writetable(array2table(res,'VariableNames',header),fullfile(root,'policy_cost.csv'))
header={'criterion','scheme','families','vs1','vs2','vs3','vs4','vs5'};
writetable(array2table(v,'VariableNames',header),fullfile(root,'policy_intercepts.csv'))
end
function [lo,hi]=edges(v,r,e,q)
lo=q*floor((min(v)-r-e)/q);
hi=q*ceil((max(v)+r+e)/q);
end
