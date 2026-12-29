function run_stage1(mode)
if nargin==0,mode="all";end
mode=string(mode);
assert(isscalar(mode)&&ismember(mode,["test","small","all"]))
root=fileparts(mfilename('fullpath'));
fprintf('Drift and foundation calculations | MATLAB %s | %s | %s\n',version,computer,mode)
run_pilot("test");
run_reference("test");
run_layers;
if mode=="test",return,end
p=run_pilot("small");assert(height(p)==2);
run_reference("small");
if mode=="small",return,end
p=run_pilot("all");assert(height(p)==270)
run_mechanism;
run_bands;
run_reference("all");
f=readtable(fullfile(root,'observation_value.csv'));
assert(height(f)==126 && all(isfinite(f.value)) && all(isfinite(f.sminFour)))
disp(f(f.symmetric==1 & f.couplingFraction==.9, [3 4 5 6 8 9 10]))
end
