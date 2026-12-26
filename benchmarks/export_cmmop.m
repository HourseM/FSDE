function export_cmmop(platemo, classes, destination)
% Provide the PlatEMO root and the directory containing CMMOP1.m etc.
addpath(platemo, fullfile(platemo,'Algorithms'), fullfile(platemo,'Problems'));
addpath(fullfile(platemo,'Algorithms','Utility functions'),'-begin');
addpath(classes,'-begin');
if ~exist(destination,'dir'), mkdir(destination); end
for i = [1:10,13,14]
    name = sprintf('CMMOP%d',i);
    assert(strcmp(which(name),fullfile(classes,[name,'.m'])));
    problem = feval(name);
    PS = problem.GetOptimum(2000);
    PF = problem.CalObj(PS);
    target = fullfile(destination,[name,'.mat']);
    assert(~isfile(target),'Reference already exists.');
    save(target,'PS','PF','-v7');
end
end
