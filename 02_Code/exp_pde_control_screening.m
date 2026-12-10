function summary = exp_pde_control_screening(root)
%EXP_PDE_CONTROL_SCREENING Screen feedback gains on a 2D switched PDE plant.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
fprintf('Running 2D PDE low-rank feedback gain screening experiment...\n');

data = make_pde_control_problem(25, 314);
nCand = numel(data.F);

optsEuler = struct('relTol', 1e-4, 'quadOrder', 2, ...
    'action', struct('tol', 1e-5, 'krylovDim', 20, ...
    'initialSteps', 1, 'maxReject', 100));
optsMid = struct('relTol', 1e-7, 'relTolHalf', 1e-5, 'quadOrder', 3, ...
    'action', struct('tol', 1e-8, 'krylovDim', 22, ...
    'initialSteps', 1, 'maxReject', 100));
optsRef = struct('relTol', 1e-9, 'relTolHalf', 1e-7, 'quadOrder', 3, ...
    'action', struct('tol', 1e-10, 'krylovDim', 25, ...
    'initialSteps', 1, 'maxReject', 100));

% Untimed warm-up on the first candidate so JIT compilation is excluded.
probWarm = build_closed_loop_factor_prob(data, data.F{1});
solve_sparse_lowrank_euler(probWarm, data.T, data.h, optsEuler);
solve_sparse_lowrank_midpoint(probWarm, data.T, data.h, optsMid);

costEuler = zeros(nCand, 1);
costMidpoint = zeros(nCand, 1);
costRef = zeros(nCand, 1);
rankEuler = zeros(nCand, 1);
rankMidpoint = zeros(nCand, 1);
minEigMidpoint = zeros(nCand, 1);
cpuEuler = zeros(nCand, 1);
cpuMidpoint = zeros(nCand, 1);
certRows = cell(nCand * data.N, 1);
certIdx = 0;

for ell = 1:nCand
    prob = build_closed_loop_factor_prob(data, data.F{ell});
    for i = 1:data.N
        Atilde = full(data.A{i} + data.B{i} * data.F{ell}) + 0.5 * data.Pi(i, i) * eye(data.m);
        Hsym = 0.5 * (Atilde + Atilde');
        Jherm = -0.5i * (Atilde - Atilde');
        lamMaxH = max(real(eig(Hsym)));
        assert(lamMaxH < 0, 'Closed-loop operator (%s, mode %d) is not strictly dissipative (lamMax=%.3e).', ...
            data.names{ell}, i, lamMaxH);
        Rchol = chol(-Hsym);
        Knorm = Rchol' \ (Jherm / Rchol);
        tanTheta = max(abs(real(eig(0.5 * (Knorm + Knorm')))));
        thetaDeg = atand(tanTheta);
        certIdx = certIdx + 1;
        certRows{certIdx} = struct( ...
            'candidate', string(data.names{ell}), ...
            'family', string(data.families{ell}), ...
            'mode', i, ...
            'lambda_max_sym', lamMaxH, ...
            'tan_theta', tanTheta, ...
            'theta_deg', thetaDeg);
    end
    t0 = tic;
    solEuler = solve_sparse_lowrank_euler(prob, data.T, data.h, optsEuler);
    cpuEuler(ell) = toc(t0);

    t0 = tic;
    solMid = solve_sparse_lowrank_midpoint(prob, data.T, data.h, optsMid);
    cpuMidpoint(ell) = toc(t0);

    solRef = solve_sparse_lowrank_midpoint(prob, data.T, 0.5 * data.h, optsRef);

    costEuler(ell) = factor_cost(solEuler.Z, data.p0, data.x0);
    costMidpoint(ell) = factor_cost(solMid.Z, data.p0, data.x0);
    costRef(ell) = factor_cost(solRef.Z, data.p0, data.x0);
    rankEuler(ell) = solEuler.maxRank;
    rankMidpoint(ell) = solMid.maxAllRank;
    % ZZ' is algebraically PSD; compute smallest factor Gram eigenvalue summary.
    minEigMidpoint(ell) = min(cellfun(@(Z) min(eig(Z' * Z)), solMid.Z));
end

[sortedCosts, order] = sort(costMidpoint, 'ascend'); %#ok<ASGLU>
rankOf = zeros(nCand, 1);
rankOf(order) = 1:nCand;
errEuler = abs(costEuler - costRef);
errMidpoint = abs(costMidpoint - costRef);

[~, orderEuler] = sort(costEuler, 'ascend');
rankOrderMatch = isequal(order, orderEuler);
top1Match = (order(1) == orderEuler(1));

% Validate the best gain against matrix-free global Arnoldi and time one solve.
bestIdx = order(1);
probBestFull = build_closed_loop_dense_prob(data, data.F{bestIdx});
globRef = solve_matrixfree_expm_action(probBestFull, data.T, ...
    struct('tol', 1e-8, 'krylovDim', 30, 'initialSteps', 1, 'maxReject', 100));
costGlobalRefBest = dense_cost(globRef.P, data.p0, data.x0);
[tGlobBest, globStd] = time_call_samples(@() solve_matrixfree_expm_action( ...
    probBestFull, data.T, struct('tol', 1e-4, 'krylovDim', 30, ...
    'initialSteps', 1, 'maxReject', 100)), 3);
costGlobalStdBest = dense_cost(globStd.P, data.p0, data.x0);

Traw = table(string(data.names), string(data.families), rankOf, ...
    costEuler, costMidpoint, costRef, errEuler, errMidpoint, ...
    rankEuler, rankMidpoint, minEigMidpoint, cpuEuler, cpuMidpoint, ...
    'VariableNames', {'candidate', 'family', 'rank', 'cost_euler', ...
    'cost_midpoint', 'cost_ref', 'error_euler', 'error_midpoint', ...
    'max_rank_euler', 'max_rank_midpoint', 'min_gram_eig_midpoint', ...
    'cpu_euler', 'cpu_midpoint'});
writetable(Traw, fullfile(root, '03_Data', 'pde_control_screening_raw.csv'));

Tcert = struct2table(vertcat(certRows{:}));
writetable(Tcert, fullfile(root, '03_Data', 'pde_control_sector_certificate.csv'));

summary = table(data.nx, data.m, data.N, nCand, data.T, data.h, ...
    sum(cpuEuler), sum(cpuMidpoint), mean(errEuler), mean(errMidpoint), ...
    max(rankEuler), max(rankMidpoint), sortedCosts(1), costMidpoint(order(end)), ...
    string(data.names{bestIdx}), string(data.names{orderEuler(1)}), ...
    rankOrderMatch, top1Match, costGlobalRefBest, ...
    abs(costMidpoint(bestIdx) - costGlobalRefBest), ...
    tGlobBest.median, abs(costGlobalStdBest - costGlobalRefBest), ...
    min(Tcert.lambda_max_sym), max(Tcert.lambda_max_sym), max(Tcert.theta_deg), ...
    'VariableNames', {'nx', 'm', 'N', 'n_candidates', 'T', 'h', ...
    'total_cpu_euler', 'total_cpu_midpoint', 'mean_err_euler', ...
    'mean_err_midpoint', 'max_rank_euler', 'max_rank_midpoint', ...
    'best_cost', 'worst_cost', 'best_midpoint', 'best_euler', ...
    'rank_order_exact_match', 'top1_match', 'best_global_ref_cost', ...
    'best_midpoint_vs_global_ref_diff', 'single_global_time_tol1e4', ...
    'single_global_tol1e4_diff', 'min_sym_eig_max', 'max_sym_eig_max', ...
    'max_sector_angle_deg'});
writetable(summary, fullfile(root, '03_Data', 'pde_control_screening_summary.csv'));

selected = unique([order(1:min(5, nCand)); order(max(1, nCand - 2):nCand)], 'stable');
fid = fopen(fullfile(root, '03_Data', 'pde_control_screening_table.tex'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '\\begin{tabular}{llrrrrrr}\\toprule\n');
fprintf(fid, 'Candidate & Family & Rank & Midpoint $J(F)$ & $|E-R|$ & $|M-R|$ & $r_{\\max}$ & CPU E/M (s)\\\\\\midrule\n');
for q = 1:numel(selected)
    ell = selected(q);
    fprintf(fid, '%s & %s & %d & %.4f & %.2e & %.2e & %d & %.2f/%.2f\\\\\n', ...
        data.names{ell}, data.families{ell}, rankOf(ell), ...
        costMidpoint(ell), errEuler(ell), errMidpoint(ell), ...
        rankMidpoint(ell), cpuEuler(ell), cpuMidpoint(ell));
end
fprintf(fid, '\\midrule\n');
fprintf(fid, '\\multicolumn{3}{l}{Total / average over %d candidates} & -- & %.2e & %.2e & %d & %.2f/%.2f\\\\\n', ...
    nCand, mean(errEuler), mean(errMidpoint), max(rankMidpoint), ...
    sum(cpuEuler), sum(cpuMidpoint));
fprintf(fid, '\\bottomrule\\end{tabular}\n');

plot_pde_control_screening(root);
fprintf('2D PDE screening done: total LR Euler=%.2fs, LR Mid=%.2fs, single global=%.2fs\n', ...
    sum(cpuEuler), sum(cpuMidpoint), tGlobBest.median);
end

function prob = build_closed_loop_factor_prob(data, F)
prob.m = data.m;
prob.N = data.N;
prob.Pi = data.Pi;
prob.A = data.A;
prob.Bu = data.B;
prob.F = F;
G = [data.C0', F' * sqrt(data.Ru)];
prob.Qfac = cell(data.N, 1);
prob.P0fac = cell(data.N, 1);
for i = 1:data.N
    prob.Qfac{i} = G;
    prob.P0fac{i} = zeros(data.m, 0);
end
end

function prob = build_closed_loop_dense_prob(data, F)
prob.m = data.m;
prob.N = data.N;
prob.Pi = data.Pi;
prob.A = cell(data.N, 1);
prob.Q = cell(data.N, 1);
prob.P0 = cell(data.N, 1);
G = [data.C0', F' * sqrt(data.Ru)];
Qmat = symm(G * G');
for i = 1:data.N
    prob.A{i} = data.A{i} + sparse(data.B{i} * F);
    prob.Q{i} = Qmat;
    prob.P0{i} = zeros(data.m);
end
end

function J = factor_cost(Z, p0, x0)
J = 0;
for i = 1:numel(Z)
    v = Z{i}' * x0;
    J = J + 0.5 * p0(i) * (v' * v);
end
end

function J = dense_cost(P, p0, x0)
J = 0;
for i = 1:numel(P)
    J = J + 0.5 * p0(i) * real(x0' * P{i} * x0);
end
end
