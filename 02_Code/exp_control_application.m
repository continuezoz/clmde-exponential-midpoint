function exp_control_application(root)
%EXP_CONTROL_APPLICATION Evaluate candidate non-switching gains.

fprintf('Running control application experiment...\n');

T = 2.0;
h = 0.01;
x0 = [1; -0.5];
p0 = [0.55; 0.30; 0.15];

A = cell(3, 1);
B = cell(3, 1);
A{1} = [0 1; -2.0 -0.7];
A{2} = [0 1; -1.0  0.2];
A{3} = [0 1;  0.4  0.1];
B{1} = [0; 1.0];
B{2} = [0; 0.8];
B{3} = [0; 0.6];

Pi = [ -0.35  0.25  0.10;
        0.20 -0.45  0.25;
        0.15  0.30 -0.45 ];
Qx = eye(2);
Ru = 0.1;

Klist = {
    [-1.0 -1.2], 'mild';
    [-2.0 -2.0], 'balanced';
    [-3.5 -2.8], 'aggressive'
};

costEuler = zeros(size(Klist, 1), 1);
costMidpoint = zeros(size(Klist, 1), 1);
mineigMidpoint = zeros(size(Klist, 1), 1);
for ell = 1:size(Klist, 1)
    K = Klist{ell, 1};
    prob = build_control_problem(A, B, Pi, Qx, Ru, K);
    solEuler = solve_proposed(prob, T, h);
    solMidpoint = solve_proposed_midpoint(prob, T, h);
    costEuler(ell) = control_cost(solEuler, p0, x0);
    costMidpoint(ell) = control_cost(solMidpoint, p0, x0);
    mineigMidpoint(ell) = min_cell_eig(solMidpoint.P);
end

fid = fopen(fullfile(root, '03_Data', 'control_table.tex'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '\\begin{tabular}{lrrrr}\\toprule\n');
fprintf(fid, 'Gain & Euler $J(K)$ & Midpoint $J(K)$ & $|\\Delta J|$ & Mid. min. eig.\\\\\\midrule\n');
for ell = 1:size(Klist, 1)
    fprintf(fid, '%s & %.4f & %.4f & %.2e & %.3e\\\\\n', ...
        Klist{ell, 2}, costEuler(ell), costMidpoint(ell), ...
        abs(costEuler(ell) - costMidpoint(ell)), mineigMidpoint(ell));
end
fprintf(fid, '\\bottomrule\\end{tabular}\n');

alphas = [0.5 1.0 2.0];
scenarioEuler = zeros(numel(alphas), size(Klist, 1));
scenarioMidpoint = zeros(numel(alphas), size(Klist, 1));
scenarioMinEigs = zeros(numel(alphas), size(Klist, 1));
for a = 1:numel(alphas)
    PiScaled = scale_generator(Pi, alphas(a));
    for ell = 1:size(Klist, 1)
        K = Klist{ell, 1};
        prob = build_control_problem(A, B, PiScaled, Qx, Ru, K);
        solEuler = solve_proposed(prob, T, h);
        solMidpoint = solve_proposed_midpoint(prob, T, h);
        scenarioEuler(a, ell) = control_cost(solEuler, p0, x0);
        scenarioMidpoint(a, ell) = control_cost(solMidpoint, p0, x0);
        scenarioMinEigs(a, ell) = min_cell_eig(solMidpoint.P);
    end
end

fid2 = fopen(fullfile(root, '03_Data', 'control_transition_table.tex'), 'w');
cleanup2 = onCleanup(@() fclose(fid2));
fprintf(fid2, '\\begin{tabular}{rrrrl}\\toprule\n');
fprintf(fid2, 'Rate scale & Mild & Balanced & Aggressive & Best gain\\\\\\midrule\n');
for a = 1:numel(alphas)
    [~, bestIdx] = min(scenarioMidpoint(a, :));
    fprintf(fid2, '%.1f & %.4f & %.4f & %.4f & %s\\\\\n', ...
        alphas(a), scenarioMidpoint(a, 1), scenarioMidpoint(a, 2), ...
        scenarioMidpoint(a, 3), Klist{bestIdx, 2});
end
fprintf(fid2, '\\bottomrule\\end{tabular}\n');

fid3 = fopen(fullfile(root, '03_Data', 'control_transition_raw.csv'), 'w');
cleanup3 = onCleanup(@() fclose(fid3));
fprintf(fid3, 'rate_scale,gain,cost_euler,cost_midpoint,min_eig_midpoint\n');
for a = 1:numel(alphas)
    for ell = 1:size(Klist, 1)
        fprintf(fid3, '%.16g,%s,%.16g,%.16g,%.16g\n', ...
            alphas(a), Klist{ell, 2}, scenarioEuler(a, ell), ...
            scenarioMidpoint(a, ell), ...
            scenarioMinEigs(a, ell));
    end
end
end

function prob = build_control_problem(A, B, Pi, Qx, Ru, K)
prob.m = size(A{1}, 1);
prob.N = numel(A);
prob.Pi = Pi;
prob.A = cell(prob.N, 1);
prob.Q = cell(prob.N, 1);
prob.P0 = cell(prob.N, 1);
S = Qx + K' * Ru * K;
for i = 1:prob.N
    prob.A{i} = A{i} + B{i} * K;
    prob.Q{i} = S;
    prob.P0{i} = zeros(prob.m);
end
end

function J = control_cost(sol, p0, x0)
L0avg = zeros(size(sol.P{1}));
for i = 1:numel(sol.P)
    L0avg = L0avg + p0(i) * sol.P{i};
end
J = 0.5 * x0' * L0avg * x0;
end
