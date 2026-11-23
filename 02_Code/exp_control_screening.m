function exp_control_screening(root)
%EXP_CONTROL_SCREENING Screen many non-switching gains on a medium MJLS.

fprintf('Running medium-dimensional control screening experiment...\n');
data = make_medium_control_problem(20, 314);
nCand = size(data.K, 1);

costEuler = zeros(nCand, 1);
costMidpoint = zeros(nCand, 1);
costRef = zeros(nCand, 1);
mineigs = zeros(nCand, 1);
cpuEuler = zeros(nCand, 1);
cpuMidpoint = zeros(nCand, 1);

for ell = 1:nCand
    prob = closed_loop_problem(data, data.K(ell, :));
    timerVal = tic;
    solEuler = solve_proposed(prob, data.T, data.h);
    cpuEuler(ell) = toc(timerVal);
    timerVal = tic;
    solMidpoint = solve_proposed_midpoint(prob, data.T, data.h);
    cpuMidpoint(ell) = toc(timerVal);
    solRef = solve_proposed_midpoint(prob, data.T, 0.5 * data.h);

    costEuler(ell) = control_cost(solEuler, data.p0, data.x0);
    costMidpoint(ell) = control_cost(solMidpoint, data.p0, data.x0);
    costRef(ell) = control_cost(solRef, data.p0, data.x0);
    mineigs(ell) = min_cell_eig(solMidpoint.P);
end

[sortedCosts, order] = sort(costMidpoint, 'ascend');
rankOf = zeros(nCand, 1);
rankOf(order) = 1:nCand;
selected = [order(1:min(5, nCand)); order(max(1, nCand - 2):nCand)];
selected = unique(selected, 'stable');
errEuler = abs(costEuler - costRef);
errMidpoint = abs(costMidpoint - costRef);

fid = fopen(fullfile(root, '03_Data', 'control_screening_table.tex'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '\\begin{tabular}{llrrrrr}\\toprule\n');
fprintf(fid, 'Candidate & Family & Rank & Midpoint $J(K)$ & $|E-R|$ & $|M-R|$ & CPU E/M (s)\\\\\\midrule\n');
for q = 1:numel(selected)
    ell = selected(q);
    fprintf(fid, '%s & %s & %d & %.4e & %.2e & %.2e & %.3g/%.3g\\\\\n', ...
        data.names{ell}, data.families{ell}, rankOf(ell), ...
        costMidpoint(ell), errEuler(ell), errMidpoint(ell), ...
        cpuEuler(ell), cpuMidpoint(ell));
end
fprintf(fid, '\\midrule\n');
fprintf(fid, '\\multicolumn{3}{l}{Total / average over %d candidates} & -- & %.2e & %.2e & %.3g/%.3g\\\\\n', ...
    nCand, mean(errEuler), mean(errMidpoint), sum(cpuEuler), sum(cpuMidpoint));
fprintf(fid, '\\bottomrule\\end{tabular}\n');

fid2 = fopen(fullfile(root, '03_Data', 'control_screening_raw.csv'), 'w');
cleanup2 = onCleanup(@() fclose(fid2));
fprintf(fid2, ['candidate,family,rank,cost_euler,cost_midpoint,cost_ref,' ...
    'error_euler,error_midpoint,min_eig_midpoint,cpu_euler,cpu_midpoint\n']);
for ell = 1:nCand
    fprintf(fid2, '%s,%s,%d,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g\n', ...
        data.names{ell}, data.families{ell}, rankOf(ell), ...
        costEuler(ell), costMidpoint(ell), costRef(ell), ...
        errEuler(ell), errMidpoint(ell), mineigs(ell), ...
        cpuEuler(ell), cpuMidpoint(ell));
end

clear cleanup2;
plot_control_screening(root);
end

function J = control_cost(sol, p0, x0)
L0avg = zeros(size(sol.P{1}));
for i = 1:numel(sol.P)
    L0avg = L0avg + p0(i) * sol.P{i};
end
J = 0.5 * x0' * L0avg * x0;
end

function prob = closed_loop_problem(data, K)
prob.m = data.m;
prob.N = data.N;
prob.Pi = data.Pi;
prob.A = cell(data.N, 1);
prob.Q = cell(data.N, 1);
prob.P0 = cell(data.N, 1);
S = data.Qx + K' * data.Ru * K;
for i = 1:data.N
    prob.A{i} = data.A{i} + data.B{i} * K;
    prob.Q{i} = symm(S);
    prob.P0{i} = zeros(data.m);
end
end
