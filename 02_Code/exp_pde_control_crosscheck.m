function Tbl = exp_pde_control_crosscheck(root)
%EXP_PDE_CONTROL_CROSSCHECK Validate screening costs against global Arnoldi.
%   Computes independent tol=1e-8 global Arnoldi solutions for one
%   representative candidate from each gain family without modifying the
%   archived screening timings.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
fprintf('Running 2D PDE control global Arnoldi cross-check...\n');

data = make_pde_control_problem(25, 314);
raw = readtable(fullfile(root, '03_Data', 'pde_control_screening_raw.csv'), ...
    'TextType', 'string');

candidates = ["aggressive-04", "rand-01", "balanced-03", "mild-01"];
nCheck = numel(candidates);
candCol = strings(nCheck, 1);
famCol = strings(nCheck, 1);
rankCol = zeros(nCheck, 1);
costEulerCol = zeros(nCheck, 1);
costMidCol = zeros(nCheck, 1);
costRefCol = zeros(nCheck, 1);
costGlobalCol = zeros(nCheck, 1);
errMidVsGlobal = zeros(nCheck, 1);
errEulerVsGlobal = zeros(nCheck, 1);
errRefVsGlobal = zeros(nCheck, 1);
globalStepsCol = zeros(nCheck, 1);
globalMatvecsCol = zeros(nCheck, 1);

gOpts = struct('tol', 1e-8, 'krylovDim', 30, ...
    'initialSteps', 1, 'maxReject', 100);

for k = 1:nCheck
    name = candidates(k);
    rowIdx = find(raw.candidate == name, 1);
    assert(~isempty(rowIdx), 'Candidate %s not found in screening CSV.', name);
    candIdx = find(strcmp(data.names, char(name)), 1);
    assert(~isempty(candIdx), 'Candidate %s not found in problem struct.', name);

    probFull = build_closed_loop_dense_prob(data, data.F{candIdx});
    glob = solve_matrixfree_expm_action(probFull, data.T, gOpts);
    jGlobal = dense_cost(glob.P, data.p0, data.x0);

    candCol(k) = name;
    famCol(k) = raw.family(rowIdx);
    rankCol(k) = raw.rank(rowIdx);
    costEulerCol(k) = raw.cost_euler(rowIdx);
    costMidCol(k) = raw.cost_midpoint(rowIdx);
    costRefCol(k) = raw.cost_ref(rowIdx);
    costGlobalCol(k) = jGlobal;
    errMidVsGlobal(k) = abs(costMidCol(k) - jGlobal);
    errEulerVsGlobal(k) = abs(costEulerCol(k) - jGlobal);
    errRefVsGlobal(k) = abs(costRefCol(k) - jGlobal);
    globalStepsCol(k) = glob.stats.acceptedSteps;
    globalMatvecsCol(k) = glob.stats.matvecs;

    fprintf('  %s (%s, rank %d): J_mid=%.8f, J_glob=%.8f, |diff|=%.2e\n', ...
        name, famCol(k), rankCol(k), costMidCol(k), jGlobal, errMidVsGlobal(k));
end

Tbl = table(candCol, famCol, rankCol, costEulerCol, costMidCol, ...
    costRefCol, costGlobalCol, errEulerVsGlobal, errMidVsGlobal, ...
    errRefVsGlobal, globalStepsCol, globalMatvecsCol, ...
    'VariableNames', {'candidate', 'family', 'rank', 'cost_euler', ...
    'cost_midpoint', 'cost_refined_midpoint', 'cost_global_tol1e8', ...
    'abs_err_euler_vs_global', 'abs_err_midpoint_vs_global', ...
    'abs_err_refined_vs_global', 'global_accepted_steps', 'global_matvecs'});
writetable(Tbl, fullfile(root, '03_Data', 'pde_control_global_crosscheck.csv'));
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

function J = dense_cost(P, p0, x0)
J = 0;
for i = 1:numel(P)
    J = J + 0.5 * p0(i) * real(x0' * P{i} * x0);
end
end
