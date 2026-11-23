function exp_lowrank_diffusion_scaling(root)
%EXP_LOWRANK_DIFFUSION_SCALING Large low-rank test from a diffusion model.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
if ~exist(fullfile(root, '03_Data'), 'dir'), mkdir(fullfile(root, '03_Data')); end
if ~exist(fullfile(root, '01_Paper', 'figures'), 'dir'), mkdir(fullfile(root, '01_Paper', 'figures')); end

fprintf('Running diffusion low-rank scaling experiment...\n');
sizes = [100 200 500 1000];
N = 3;
T = 0.2;
h = 0.02;
tol = 1e-9;
quadOrder = 3;
arnoldiDimension = 30;

accM = 100;
accH = [0.04 0.02 0.01 0.005];
accProb = make_diffusion_lowrank_problem(accM, N);
accRefProb = diffusion_to_dense_problem(accProb);
accRef = solve_proposed_midpoint(accRefProb, T, min(accH) / 2);
accRows = struct([]);
for k = 1:numel(accH)
    lowEulerAcc = solve_diffusion_lowrank(accProb, T, accH(k), tol, quadOrder);
    lowMidAcc = solve_diffusion_lowrank_midpoint(accProb, T, accH(k), tol, quadOrder);
    accRows(k).h = lowEulerAcc.h;
    accRows(k).errEuler = cell_error(lowEulerAcc.P, accRef.P);
    accRows(k).errMidpoint = cell_error(lowMidAcc.P, accRef.P);
    accRows(k).maxRankEuler = lowEulerAcc.maxRank;
    accRows(k).maxRankMidpoint = lowMidAcc.maxRank;
    accRows(k).minEigEuler = min(lowEulerAcc.minEig);
    accRows(k).minEigMidpoint = min(lowMidAcc.minEig);
end

rows = struct([]);
for k = 1:numel(sizes)
    m = sizes(k);
    prob = make_diffusion_lowrank_problem(m, N);

    tLowEuler = time_call(@() solve_diffusion_lowrank(prob, T, h, tol, quadOrder));
    lowEuler = solve_diffusion_lowrank(prob, T, h, tol, quadOrder);
    relresEuler = coupled_residual_norm(lowEuler.Z, lowEuler.Zprev, prob, lowEuler.h);

    tLowMidpoint = time_call(@() solve_diffusion_lowrank_midpoint(prob, T, h, tol, quadOrder));
    lowMidpoint = solve_diffusion_lowrank_midpoint(prob, T, h, tol, quadOrder);
    relresMidpoint = diffusion_midpoint_residual(lowMidpoint.Z, lowMidpoint.Zprev, ...
        lowMidpoint.ZmidLast, prob, lowMidpoint.h, quadOrder);

    rows(k).m = m;
    rows(k).tLowEuler = tLowEuler;
    rows(k).tLowMidpoint = tLowMidpoint;
    rows(k).relresEuler = relresEuler;
    rows(k).relresMidpoint = relresMidpoint;
    rows(k).maxRankEuler = lowEuler.maxRank;
    rows(k).maxRankMidpoint = lowMidpoint.maxRank;
    rows(k).storageRatioEuler = lowEuler.maxRank / m;
    rows(k).storageRatioMidpoint = lowMidpoint.maxRank / m;
    globalDimension = N * m^2;
    rows(k).lowEulerStorageMB = 8 * N * m * lowEuler.maxRank / 1024^2;
    rows(k).lowMidpointStorageMB = 8 * N * m * lowMidpoint.maxRank / 1024^2;
    rows(k).arnoldiBasisStorageMB = 8 * (globalDimension + 1) * ...
        (arnoldiDimension + 1) / 1024^2;
    rows(k).denseGlobalOperatorTiB = 8 * (globalDimension + 1)^2 / 1024^4;
    rows(k).minEigEuler = min(lowEuler.minEig);
    rows(k).minEigMidpoint = min(lowMidpoint.minEig);
end

fid = fopen(fullfile(root, '03_Data', 'lowrank_diffusion_table.tex'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '\\begin{tabular}{rrrrrrrr}\\toprule\n');
fprintf(fid, '$m$ & LR-Euler (s) & LR-mid. (s) & Euler res. & Mid. res. & Rank E/M & Storage E & Storage M\\\\\\midrule\n');
for k = 1:numel(rows)
    fprintf(fid, '%d & %.3g & %.3g & %.2e & %.2e & %d/%d & %.2e & %.2e\\\\\n', ...
        rows(k).m, rows(k).tLowEuler, rows(k).tLowMidpoint, ...
        rows(k).relresEuler, rows(k).relresMidpoint, ...
        rows(k).maxRankEuler, rows(k).maxRankMidpoint, ...
        rows(k).storageRatioEuler, rows(k).storageRatioMidpoint);
end
fprintf(fid, '\\bottomrule\\end{tabular}\n');

fid2 = fopen(fullfile(root, '03_Data', 'lowrank_diffusion_raw.csv'), 'w');
cleanup2 = onCleanup(@() fclose(fid2));
fprintf(fid2, ['m,t_low_euler,t_low_midpoint,final_step_residual_euler,' ...
    'final_step_residual_midpoint,max_rank_euler,max_rank_midpoint,' ...
    'factor_to_full_ratio_euler,factor_to_full_ratio_midpoint,' ...
    'low_euler_factor_entry_proxy_MiB,' ...
    'low_midpoint_factor_entry_proxy_MiB,' ...
    'arnoldi_basis_projected_entry_proxy_MiB,' ...
    'dense_global_operator_TiB,min_eig_euler,min_eig_midpoint\n']);
for k = 1:numel(rows)
    fprintf(fid2, ['%d,%.16g,%.16g,%.16g,%.16g,%d,%d,%.16g,%.16g,' ...
        '%.16g,%.16g,%.16g,%.16g,%.16g,%.16g\n'], ...
        rows(k).m, rows(k).tLowEuler, rows(k).tLowMidpoint, ...
        rows(k).relresEuler, rows(k).relresMidpoint, ...
        rows(k).maxRankEuler, rows(k).maxRankMidpoint, ...
        rows(k).storageRatioEuler, rows(k).storageRatioMidpoint, ...
        rows(k).lowEulerStorageMB, rows(k).lowMidpointStorageMB, ...
        rows(k).arnoldiBasisStorageMB, rows(k).denseGlobalOperatorTiB, ...
        rows(k).minEigEuler, rows(k).minEigMidpoint);
end
fid3 = fopen(fullfile(root, '03_Data', 'lowrank_diffusion_accuracy.csv'), 'w');
cleanup3 = onCleanup(@() fclose(fid3));
fprintf(fid3, ['h,relative_error_euler,relative_error_midpoint,' ...
    'max_rank_euler,max_rank_midpoint,min_eig_euler,min_eig_midpoint\n']);
for k = 1:numel(accRows)
    fprintf(fid3, '%.16g,%.16g,%.16g,%d,%d,%.16g,%.16g\n', ...
        accRows(k).h, accRows(k).errEuler, accRows(k).errMidpoint, ...
        accRows(k).maxRankEuler, accRows(k).maxRankMidpoint, ...
        accRows(k).minEigEuler, accRows(k).minEigMidpoint);
end

mvals = [rows.m];
lowEulerTimes = [rows.tLowEuler];
lowMidpointTimes = [rows.tLowMidpoint];
maxRanksEuler = [rows.maxRankEuler];
maxRanksMidpoint = [rows.maxRankMidpoint];
accHVals = [accRows.h];
accErrEuler = [accRows.errEuler];
accErrMidpoint = [accRows.errMidpoint];

fig = figure('Visible', 'off');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
nexttile;
loglog(accHVals, accErrEuler, '-o', 'LineWidth', 1.5, 'MarkerSize', 6);
hold on;
loglog(accHVals, accErrMidpoint, '-s', 'LineWidth', 1.5, 'MarkerSize', 6);
xlim([min(accHVals) / 1.3, max(accHVals) * 1.3]);
grid on;
xlabel('step size \tau');
ylabel('relative error');
legend({'LR Euler', 'LR midpoint'}, 'Location', 'northwest', 'FontSize', 7);

nexttile;
yyaxis left;
loglog(mvals, lowEulerTimes, '-o', 'LineWidth', 1.5, 'MarkerSize', 6);
hold on;
loglog(mvals, lowMidpointTimes, '-s', 'LineWidth', 1.5, 'MarkerSize', 6);
ylabel('CPU time (s)');
yyaxis right;
semilogx(mvals, maxRanksEuler, '--o', 'LineWidth', 1.3, 'MarkerSize', 6);
hold on;
semilogx(mvals, maxRanksMidpoint, '--s', 'LineWidth', 1.3, 'MarkerSize', 6);
ylabel('maximum rank');
grid on;
xlabel('matrix size m');
legend({'Euler time', 'midpoint time', 'Euler rank', 'midpoint rank'}, ...
    'Location', 'northwest', 'FontSize', 7);
apply_figure_style(fig, 'two-square');
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'lowrank_diffusion_scaling.pdf'), ...
    'ContentType', 'vector');
close(fig);
end

function prob = make_diffusion_lowrank_problem(m, N)
prob.m = m;
prob.N = N;
prob.Pi = [-0.30 0.20 0.10; 0.15 -0.40 0.25; 0.12 0.18 -0.30];
prob.diffusion = [0.55 0.75 1.00];
prob.damping = [0.20 0.25 0.30];
prob.U = sine_basis(m);
prob.lambda = laplacian_eigs(m);
prob.G = cell(N, 1);
prob.Z0 = cell(N, 1);

x = linspace(0, 1, m).';
centers = [0.25 0.50 0.75];
width = 0.06;
for i = 1:N
    G = zeros(m, numel(centers));
    for q = 1:numel(centers)
        G(:, q) = exp(-((x - centers(q)).^2) / (2 * width^2));
    end
    G = G / sqrt(m);
    prob.G{i} = G;
    prob.Z0{i} = zeros(m, 0);
end
end

function out = solve_diffusion_lowrank(prob, T, h, tol, quadOrder)
N = prob.N;
M = max(1, round(T / h));
h = T / M;
[nodes, weights] = positive_quadrature_local(h, quadOrder);
Z = prob.Z0(:);
ranks = zeros(M + 1, N);
minEig = zeros(M + 1, 1);
minEig(1) = 0;
Zprev = Z;
for n = 1:M
    Zold = Z;
    Znew = cell(N, 1);
    for i = 1:N
        source = prob.G{i};
        for j = 1:N
            if j ~= i && prob.Pi(i, j) > 0
                source = [source, sqrt(prob.Pi(i, j)) * Zold{j}]; %#ok<AGROW>
            end
        end
        blocks = cell(1 + numel(nodes), 1);
        blocks{1} = diffusion_action(prob, i, h, Zold{i});
        for q = 1:numel(nodes)
            blocks{q + 1} = sqrt(weights(q)) * diffusion_action(prob, i, nodes(q), source);
        end
        Zhat = [blocks{:}];
        [Znew{i}, ranks(n + 1, i)] = compress_factor(Zhat, 0, tol);
    end
    Z = Znew;
    Zprev = Zold;
    minEig(n + 1) = min_cell_eig(factors_to_cells(Z));
end
out.Z = Z;
out.Zprev = Zprev;
out.P = factors_to_cells(Z);
out.h = h;
out.ranks = ranks;
out.maxRank = max(ranks, [], 'all');
out.minEig = minEig;
end

function out = solve_diffusion_lowrank_midpoint(prob, T, h, tol, quadOrder)
N = prob.N;
M = max(1, round(T / h));
h = T / M;
[nodes, weights] = positive_quadrature_local(h, quadOrder);
[nodesHalf, weightsHalf] = positive_quadrature_local(0.5 * h, quadOrder);
Z = prob.Z0(:);
ranks = zeros(M + 1, N);
midRanks = zeros(M, N);
minEig = zeros(M + 1, 1);
minEig(1) = 0;
Zprev = Z;
ZmidLast = Z;
for n = 1:M
    Zold = Z;
    Zmid = cell(N, 1);
    for i = 1:N
        sourceLeft = diffusion_source_factor(prob, Zold, i);
        blocksHalf = cell(1 + numel(nodesHalf), 1);
        blocksHalf{1} = diffusion_action(prob, i, 0.5 * h, Zold{i});
        for q = 1:numel(nodesHalf)
            blocksHalf{q + 1} = sqrt(weightsHalf(q)) * ...
                diffusion_action(prob, i, nodesHalf(q), sourceLeft);
        end
        [Zmid{i}, midRanks(n, i)] = compress_factor([blocksHalf{:}], 0, tol);
    end

    Znew = cell(N, 1);
    for i = 1:N
        sourceMid = diffusion_source_factor(prob, Zmid, i);
        blocks = cell(1 + numel(nodes), 1);
        blocks{1} = diffusion_action(prob, i, h, Zold{i});
        for q = 1:numel(nodes)
            blocks{q + 1} = sqrt(weights(q)) * ...
                diffusion_action(prob, i, nodes(q), sourceMid);
        end
        [Znew{i}, ranks(n + 1, i)] = compress_factor([blocks{:}], 0, tol);
    end
    Z = Znew;
    Zprev = Zold;
    ZmidLast = Zmid;
    minEig(n + 1) = min_cell_eig(factors_to_cells(Z));
end
out.Z = Z;
out.Zprev = Zprev;
out.ZmidLast = ZmidLast;
out.P = factors_to_cells(Z);
out.h = h;
out.ranks = ranks;
out.midRanks = midRanks;
out.maxRank = max([max(ranks, [], 'all'), max(midRanks, [], 'all')]);
out.minEig = minEig;
end

function relres = diffusion_midpoint_residual(Znew, Zold, Zmid, prob, h, quadOrder)
N = prob.N;
[nodes, weights] = positive_quadrature_local(h, quadOrder);
num = 0;
den = 0;
for i = 1:N
    sourceMid = diffusion_source_factor(prob, Zmid, i);
    blocks = cell(1 + numel(nodes), 1);
    blocks{1} = diffusion_action(prob, i, h, Zold{i});
    for q = 1:numel(nodes)
        blocks{q + 1} = sqrt(weights(q)) * ...
            diffusion_action(prob, i, nodes(q), sourceMid);
    end
    Ztarget = [blocks{:}];
    res = Znew{i} * Znew{i}' - Ztarget * Ztarget';
    num = num + norm(res, 'fro')^2;
    den = den + norm(Ztarget * Ztarget', 'fro')^2 + eps;
end
relres = sqrt(num / den);
end

function source = diffusion_source_factor(prob, Z, i)
source = prob.G{i};
for j = 1:prob.N
    if j ~= i && prob.Pi(i, j) > 0
        source = [source, sqrt(prob.Pi(i, j)) * Z{j}]; %#ok<AGROW>
    end
end
end

function Y = diffusion_action(prob, i, t, V)
if isempty(V)
    Y = V;
    return;
end
beta = -prob.diffusion(i) * prob.lambda - prob.damping(i) + 0.5 * prob.Pi(i, i);
Y = prob.U * (exp(t * beta) .* (prob.U' * V));
end

function denseProb = diffusion_to_dense_problem(prob)
m = prob.m;
N = prob.N;
denseProb.m = m;
denseProb.N = N;
denseProb.Pi = prob.Pi;
denseProb.A = cell(N, 1);
denseProb.Q = cell(N, 1);
denseProb.P0 = cell(N, 1);
for i = 1:N
    denseProb.A{i} = prob.U * diag(-prob.diffusion(i) * prob.lambda - prob.damping(i)) * prob.U';
    denseProb.Q{i} = symm(prob.G{i} * prob.G{i}');
    denseProb.P0{i} = zeros(m);
end
end

function U = sine_basis(m)
j = (1:m)';
k = 1:m;
U = sqrt(2 / (m + 1)) * sin(pi * j * k / (m + 1));
end

function lambda = laplacian_eigs(m)
k = (1:m)';
hx = 1 / (m + 1);
lambda = 4 / hx^2 * sin(k * pi / (2 * (m + 1))).^2;
end

function [nodes, weights] = positive_quadrature_local(h, order)
if order == 1
    nodes = h / 2;
    weights = h;
elseif order == 2
    nodes = h * [0.5 - sqrt(3) / 6, 0.5 + sqrt(3) / 6];
    weights = h * [0.5, 0.5];
elseif order == 3
    nodes = h * [0.5 - sqrt(15) / 10, 0.5, 0.5 + sqrt(15) / 10];
    weights = h * [5 / 18, 4 / 9, 5 / 18];
else
    error('Only quadrature orders 1, 2, and 3 are used in this experiment.');
end
end
