function run_mechanism
root=fileparts(mfilename('fullpath'));
p=readtable(fullfile(root,'points.csv'),'TextType','string','VariableNamingRule','preserve');
t=readtable(fullfile(root,'thresholds.csv'),'TextType','string','VariableNamingRule','preserve');
g=readtable(fullfile(root,'pilot_grid.csv'));
g=g(g.stateID==2,:);
assert(height(g)==90)
mnames=["FB","LSSI","NPS"]; ax=["X","Y"]; im=["PGA","Sa(4.5s)","AvgSa","SMV"];
sc=1e8; r=500000; e=10000; N=50;
rows=zeros(270,15); rot=zeros(2,9); b=0;
[e1,w1,s1,y1,v1]=boundNoMiss({[11;14],[11;17],[15;22]},[10,12,20,24],0,0,2,0);
assert(e1==11 && w1==1 && s1==2 && y1==1 && v1==1)
[~,~,~,~,v2]=boundNoMiss({[8;14],[12;16],[18;22]},[10,12,20,24],0,0,2,1);
assert(v2==0)
for a=1:2
    v=zeros(1,4);
    for m=1:3
        v(m)=round(sc*t.(ax(a)+"_pct")(t.model==mnames(m) & t.state=="DS2"));
    end
    v(4)=round(sc*t.(ax(a)+"_pct")(t.model=="NPS" & t.state=="DS3"));
    assert(all(diff(v)>2*r))
    dr=(v(4)-v(3))/sc; tr=0.2*pi/180*100;
    rot(a,:)=[a,dr,tr,dr-tr,dr/tr,(dr-2*r/sc)/tr,(dr+2*r/sc)/tr,...
        dr*180/(100*pi),max(0,dr-2*r/sc-tr)*180/(100*pi)];
    for j=find(g.axisID==a)'
        keep=p.axis==ax(a) & p.IM==im(g.imID(j)) & p.levelIndex==g.levelIndex(j);
        d=cell(1,3);
        for m=1:3
            d{m}=round(sc*p.drift_pct(keep & p.model==mnames(m)));
        end
        for lost=0:2
            [U,w,n,h,relief]=boundNoMiss(d,v,r,e,N,lost);
            b=b+1;
            rows(b,:)=[a,g.imID(j),g.levelIndex(j),g.level(j),g.full(j),lost,...
                U/sc,(v(3)-r)/sc,w,n,h,relief,g.K(j),g.KlateFloor(j),g.Kworst(j)];
        end
    end
end
assert(b==270)
keys={'axisID','imID','levelIndex','level','full','replacements','posCap','Bmin',...
    'NPSbandMin','NPSbelowDmin','LSSIextraMax','noMissCostReductionMin','K','KlateFloor','Kworst'};
out=array2table(rows,'VariableNames',keys);
rotTab=array2table(rot,'VariableNames',{'axisID','driftIncr_pp','rigid_pp','residual_pp',...
    'secantRatio','secantMin','secantMax','implied_deg','minOvershootDifference_deg'});
writetable(out,fullfile(root,'event_control.csv'));
writetable(rotTab,fullfile(root,'rotation_secant.csv'));
for z=0:2
    u=out(out.replacements==z,:);
    fprintf('No-miss cost. %d replacements/model, positive bound in %d cells, largest %d, complete %d.\n',...
        z,nnz(u.noMissCostReductionMin),max(u.noMissCostReductionMin),nnz(u.noMissCostReductionMin.*u.full))
end
disp(rotTab)
end

function [U,w,n,h,relief]=boundNoMiss(d,v,r,e,N,k)
U=inf;
for m=1:2
    z=sort(d{m}(d{m}-e>=v(m)+r)+e);
    if numel(z)>k, U=min(U,z(k+1));end
end
w=max(0,nnz(d{3}-e>=v(3)+r & d{3}+e<v(4)-r)-k);
n=max(0,nnz(d{3}-e>=min(U,v(2)+r) & d{3}+e<v(4)-r)-k);
h=min(N,N-numel(d{2})+nnz(d{2}+e>=v(1)-r & d{2}-e<v(2)+r)+k);
relief=0;
if U<v(3)-r
    relief=max(0,min(w,n-h));
end
end
