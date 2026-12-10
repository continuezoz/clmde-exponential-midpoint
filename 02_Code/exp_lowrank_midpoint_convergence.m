function exp_lowrank_midpoint_convergence(root, plotOnly)
%EXP_LOWRANK_MIDPOINT_CONVERGENCE Test accuracy under genuine truncation.
%   With plotOnly=true, re-export the figure from archived 03_Data CSVs.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end

compressionPolicies = ["scaled"; "fixed-1e-5"; "tight-1e-12"];
actionTols = [1e-4 1e-6 1e-9];
if nargin >= 2 && plotOnly
    Traw = readtable(fullfile(root, '03_Data', 'lowrank_midpoint_raw.csv'), ...
        'TextType', 'string');
    sensPath = fullfile(root, '03_Data', 'lowrank_defect_sensitivity.csv');
    importOpts = detectImportOptions(sensPath);
    importOpts = setvartype(importOpts, {'study', 'policy_or_tolerance'}, 'string');
    sensitivityRows = readtable(sensPath, importOpts);
    write_figure(root, Traw, sensitivityRows, compressionPolicies, actionTols);
    return;
end

fprintf('Running genuine low-rank truncation experiment...\n');

prob = make_genuine_lowrank_problem(80, 3, 77, 18, 14);
T = 0.5;
steps = [8 16 32 64];
hlist = T ./ steps;
refOpts = struct('tol', 1e-11, 'krylovDim', 40);
ref = solve_matrixfree_expm_action(prob, T, refOpts);

nH = numel(hlist);
errEuler = zeros(nH, 1);
errMid = zeros(nH, 1);
realizationErrEuler = zeros(nH, 1);
realizationErrMid = zeros(nH, 1);
rankEuler = zeros(nH, 1);
rankMid = zeros(nH, 1);
cumDefectEuler = zeros(nH, 1);
cumDefectMid = zeros(nH, 1);
discardedEuler = zeros(nH, 1);
discardedMid = zeros(nH, 1);
minEigEuler = zeros(nH, 1);
minEigMid = zeros(nH, 1);
nCompression = nH * numel(compressionPolicies);
compressionPolicy = strings(nCompression, 1);
compressionH = zeros(nCompression, 1);
compressionError = zeros(nCompression, 1);
compressionRank = zeros(nCompression, 1);
compressionDefect = zeros(nCompression, 1);
compressionTruncations = zeros(nCompression, 1);

for k = 1:nH
    h = hlist(k);
    optsEuler = struct('relTol', 0.005 * h^2, 'quadOrder', 3);
    optsMid = struct('relTol', 0.005 * h^3, ...
        'relTolHalf', 0.005 * h^2, 'quadOrder', 3);
    solEuler = solve_lowrank(prob, T, h, optsEuler);
    solMid = solve_lowrank_midpoint(prob, T, h, optsMid);
    fullEuler = solve_proposed(prob, T, h);
    fullMid = solve_proposed_midpoint(prob, T, h);

    errEuler(k) = cell_error(solEuler.P, ref.P);
    errMid(k) = cell_error(solMid.P, ref.P);
    realizationErrEuler(k) = cell_error(solEuler.P, fullEuler.P);
    realizationErrMid(k) = cell_error(solMid.P, fullMid.P);
    rankEuler(k) = solEuler.maxRank;
    rankMid(k) = max(solMid.maxRank, solMid.maxMidRank);
    cumDefectEuler(k) = sum(solEuler.defects, 'all') / cell_fro_norm(ref.P);
    cumDefectMid(k) = (h * sum(solMid.halfDefects, 'all') + ...
        sum(solMid.defects, 'all')) / cell_fro_norm(ref.P);
    discardedEuler(k) = nnz(solEuler.defects > 10 * eps);
    discardedMid(k) = nnz(solMid.defects > 10 * eps) + ...
        nnz(solMid.halfDefects > 10 * eps);
    minEigEuler(k) = min(solEuler.minEig);
    minEigMid(k) = min(solMid.minEig);

    policyOpts = {
        optsMid
        struct('relTol', 1e-5, 'relTolHalf', 1e-5, 'quadOrder', 3)
        struct('relTol', 1e-12, 'relTolHalf', 1e-12, 'quadOrder', 3)
        };
    for p = 1:numel(compressionPolicies)
        row = (p - 1) * nH + k;
        if p == 1
            policySol = solMid;
        else
            policySol = solve_lowrank_midpoint(prob, T, h, policyOpts{p});
        end
        compressionPolicy(row) = compressionPolicies(p);
        compressionH(row) = h;
        compressionError(row) = cell_error(policySol.P, ref.P);
        compressionRank(row) = max(policySol.maxRank, policySol.maxMidRank);
        compressionDefect(row) = normalized_midpoint_defect( ...
            policySol, h, ref.P);
        compressionTruncations(row) = count_midpoint_truncations(policySol);
    end
end

if ~all(discardedEuler > 0) || ~all(discardedMid > 0)
    error('The low-rank test did not produce nonzero truncation on every grid.');
end

orderEuler = [NaN; log(errEuler(1:end-1) ./ errEuler(2:end)) / log(2)];
orderMid = [NaN; log(errMid(1:end-1) ./ errMid(2:end)) / log(2)];
Traw = table(steps(:), hlist(:), errEuler, errMid, orderEuler, orderMid, ...
    realizationErrEuler, realizationErrMid, rankEuler, rankMid, ...
    cumDefectEuler, cumDefectMid, discardedEuler, discardedMid, ...
    minEigEuler, minEigMid, ...
    'VariableNames', {'steps', 'h', 'error_euler', 'error_midpoint', ...
    'order_euler', 'order_midpoint', 'same_grid_realization_error_euler', ...
    'same_grid_realization_error_midpoint', 'max_rank_euler', 'max_rank_midpoint', ...
    'cumulative_defect_euler', 'cumulative_defect_midpoint', ...
    'nonzero_truncations_euler', 'nonzero_truncations_midpoint', ...
    'min_eig_euler', 'min_eig_midpoint'});
writetable(Traw, fullfile(root, '03_Data', 'lowrank_midpoint_raw.csv'));

actionProb = make_sparse_nonnormal_problem(40, 3, 4, 1);
actionT = 0.08;
actionSteps = [4 8 16 32];
actionRefOpts = struct('tol', 1e-11, 'krylovDim', 40, ...
    'initialSteps', 1, 'maxReject', 150);
actionRef = solve_matrixfree_expm_action(actionProb, actionT, actionRefOpts);
nAction = numel(actionSteps) * numel(actionTols);
actionTolerance = strings(nAction, 1);
actionH = zeros(nAction, 1);
actionError = zeros(nAction, 1);
sameGridActionError = zeros(nAction, 1);
actionRank = zeros(nAction, 1);
actionDefect = zeros(nAction, 1);
actionMatvecs = zeros(nAction, 1);
actionTruncations = zeros(nAction, 1);

exactLocalOpts = struct('relTol', 1e-12, 'relTolHalf', 1e-12, ...
    'quadOrder', 3);
for k = 1:numel(actionSteps)
    requestedH = actionT / actionSteps(k);
    exactLocal = solve_lowrank_midpoint( ...
        actionProb, actionT, requestedH, exactLocalOpts);
    for p = 1:numel(actionTols)
        row = (p - 1) * numel(actionSteps) + k;
        actionOpts = struct('relTol', 1e-12, 'relTolHalf', 1e-12, ...
            'quadOrder', 3, 'action', struct('tol', actionTols(p), ...
            'krylovDim', 6, 'initialSteps', 1, 'maxReject', 150));
        actionSol = solve_sparse_lowrank_midpoint( ...
            actionProb, actionT, requestedH, actionOpts);
        actionP = cellfun(@(Z) Z * Z', actionSol.Z, ...
            'UniformOutput', false);
        actionTolerance(row) = string(sprintf('%.0e', actionTols(p)));
        actionH(row) = actionSol.h;
        actionError(row) = cell_error(actionP, actionRef.P);
        sameGridActionError(row) = cell_error(actionP, exactLocal.P);
        actionRank(row) = actionSol.maxAllRank;
        actionDefect(row) = normalized_midpoint_defect( ...
            actionSol, actionSol.h, actionRef.P);
        actionMatvecs(row) = actionSol.actionMatvecs;
        actionTruncations(row) = count_midpoint_truncations(actionSol);
    end
end

compressionRows = table( ...
    repmat("compression", nCompression, 1), compressionPolicy, ...
    compressionH, compressionError, NaN(nCompression, 1), ...
    compressionRank, compressionDefect, NaN(nCompression, 1), ...
    compressionTruncations, repmat(prob.m, nCompression, 1), ...
    repmat(T, nCompression, 1), NaN(nCompression, 1), ...
    repmat(3, nCompression, 1), repmat(refOpts.tol, nCompression, 1), ...
    'VariableNames', {'study', 'policy_or_tolerance', 'h', 'error', ...
    'same_grid_action_error', 'max_rank', ...
    'cumulative_compression_defect', 'action_matvecs', ...
    'nonzero_truncations', 'm', 'T', 'krylov_dim', 'quad_order', ...
    'reference_tolerance'});
actionRows = table( ...
    repmat("action", nAction, 1), actionTolerance, actionH, actionError, ...
    sameGridActionError, actionRank, actionDefect, actionMatvecs, ...
    actionTruncations, repmat(actionProb.m, nAction, 1), ...
    repmat(actionT, nAction, 1), repmat(6, nAction, 1), ...
    repmat(3, nAction, 1), repmat(actionRefOpts.tol, nAction, 1), ...
    'VariableNames', compressionRows.Properties.VariableNames);
sensitivityRows = [compressionRows; actionRows];
assert_sensitivity_rows(sensitivityRows, compressionPolicies, hlist, ...
    actionTols, actionT, actionSteps);
writetable(sensitivityRows, ...
    fullfile(root, '03_Data', 'lowrank_defect_sensitivity.csv'));

write_figure(root, Traw, sensitivityRows, compressionPolicies, actionTols);
end

function write_figure(root, Traw, sensitivityRows, compressionPolicies, actionTols)
hlist = Traw.h(:);
errEuler = Traw.error_euler(:);
errMid = Traw.error_midpoint(:);
rankEuler = Traw.max_rank_euler(:);
rankMid = Traw.max_rank_midpoint(:);
compressionRows = sensitivityRows(sensitivityRows.study == "compression", :);
actionRows = sensitivityRows(sensitivityRows.study == "action", :);

fig = figure('Visible', 'off');
tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
nexttile;
loglog(hlist, errEuler, '-o', 'LineWidth', 1.3, 'MarkerSize', 5);
hold on;
loglog(hlist, errMid, '-s', 'LineWidth', 1.3, 'MarkerSize', 5);
ref1 = errEuler(end) / hlist(end);
ref2 = errMid(end) / hlist(end)^2;
loglog(hlist, ref1 * hlist, 'k--', 'LineWidth', 1.0);
loglog(hlist, ref2 * hlist.^2, 'k:', 'LineWidth', 1.0);
set(gca, 'XDir', 'reverse');
xlim([0.85 * min(hlist), 1.15 * max(hlist)]);
hSorted = sort(hlist);
hLabels = {'1/128', '1/64', '1/32', '1/16'};
xticks(hSorted);
xticklabels(hLabels);
grid on;
xlabel('step size \tau');
ylabel('relative error');
title('(a) Time-step convergence', 'FontWeight', 'normal');
legend({'LR Euler', 'LR midpoint', 'slope 1', 'slope 2'}, ...
    'Location', 'southoutside', 'NumColumns', 2, 'FontSize', 7.0);

nexttile;
semilogx(hlist, rankEuler, '-o', 'LineWidth', 1.3, 'MarkerSize', 5);
hold on;
semilogx(hlist, rankMid, '-s', 'LineWidth', 1.3, 'MarkerSize', 5);
set(gca, 'XDir', 'reverse');
xlim([0.85 * min(hlist), 1.15 * max(hlist)]);
xticks(hSorted);
xticklabels(hLabels);
ylim([0.95 * min([rankEuler; rankMid]), ...
    1.05 * max([rankEuler; rankMid])]);
grid on;
xlabel('step size \tau');
ylabel('maximum retained rank');
title('(b) Retained ranks', 'FontWeight', 'normal');
legend({'LR Euler', 'LR midpoint'}, 'Location', 'southoutside', ...
    'NumColumns', 2, 'FontSize', 7.0);

nexttile;
compressionStyles = {'-o', '-s', '-^'};
for p = 1:numel(compressionPolicies)
    mask = compressionRows.policy_or_tolerance == compressionPolicies(p);
    loglog(compressionRows.h(mask), compressionRows.error(mask), ...
        compressionStyles{p}, 'LineWidth', 1.3, 'MarkerSize', 5);
    hold on;
end
set(gca, 'XDir', 'reverse');
xlim([0.85 * min(compressionRows.h), ...
    1.15 * max(compressionRows.h)]);
xticks(hSorted);
xticklabels(hLabels);
ylim([0.75 * min(compressionRows.error), ...
    1.35 * max(compressionRows.error)]);
grid on;
xlabel('step size \tau');
ylabel('relative error');
title('(c) Compression sensitivity', 'FontWeight', 'normal');
compressionLegend = { ...
    'scaled (\tau^2, \tau^3)', ...
    'fixed: 1e-5', 'tight: 1e-12'};
legend(compressionLegend, 'Location', 'southoutside', ...
    'NumColumns', 2, 'FontSize', 7.0);

nexttile;
actionStyles = {'-o', '-s', '-^'};
for p = 1:numel(actionTols)
    label = string(sprintf('%.0e', actionTols(p)));
    mask = actionRows.policy_or_tolerance == label;
    loglog(actionRows.h(mask), actionRows.same_grid_action_error(mask), ...
        actionStyles{p}, 'LineWidth', 1.3, 'MarkerSize', 5);
    hold on;
end
set(gca, 'XDir', 'reverse');
xlim([0.85 * min(actionRows.h), 1.15 * max(actionRows.h)]);
ylim([0.75 * min(actionRows.same_grid_action_error), ...
    1.35 * max(actionRows.same_grid_action_error)]);
actionHvals = sort(unique(actionRows.h));
xticks(actionHvals);
xticklabels(arrayfun(@(v) regexprep(sprintf('%.2g', v), 'e([+-])0*', 'e$1'), ...
    actionHvals, 'UniformOutput', false));
grid on;
xlabel('step size \tau');
ylabel('same-grid realization error');
title('(d) Sparse-vs-dense local action', 'FontWeight', 'normal');
legend(cellstr(compose('tol = %.0e', actionTols)), ...
    'Location', 'southoutside', 'NumColumns', 2, 'FontSize', 7.0);

apply_figure_style(fig, 'four-square');
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'lowrank_midpoint_convergence.pdf'), ...
    'ContentType', 'vector');
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'lowrank_midpoint_convergence.png'), ...
    'Resolution', 300);
close(fig);
end

function value = normalized_midpoint_defect(sol, h, reference)
value = (h * sum(sol.halfDefects, 'all') + ...
    sum(sol.defects, 'all')) / cell_fro_norm(reference);
end

function count = count_midpoint_truncations(sol)
count = nnz(sol.defects > 10 * eps) + ...
    nnz(sol.halfDefects > 10 * eps);
end

function assert_sensitivity_rows(rows, compressionPolicies, hlist, ...
        actionTols, actionT, actionSteps)
compressionMask = rows.study == "compression";
actionMask = rows.study == "action";
assert(any(compressionMask) && any(actionMask));
assert(nnz(compressionMask) == 12 && nnz(actionMask) == 12);
assert(all(isfinite(rows.error)) && all(rows.error >= 0));
assert(all(isfinite(rows.cumulative_compression_defect)) && ...
    all(rows.cumulative_compression_defect >= 0));
assert(all(isfinite(rows.max_rank)) && all(rows.max_rank >= 0));
assert(all(isfinite(rows.nonzero_truncations)) && ...
    all(rows.nonzero_truncations >= 0));
assert(all(isnan(rows.action_matvecs(compressionMask))));
assert(all(isfinite(rows.action_matvecs(actionMask))) && ...
    all(rows.action_matvecs(actionMask) > 0));
assert(all(isnan(rows.same_grid_action_error(compressionMask))));
assert(all(isfinite(rows.same_grid_action_error(actionMask))) && ...
    all(rows.same_grid_action_error(actionMask) > 0));
assert(all(rows.m(compressionMask) == 80) && ...
    all(rows.T(compressionMask) == 0.5));
assert(all(rows.m(actionMask) == 40) && ...
    all(rows.T(actionMask) == actionT));
assert(all(isnan(rows.krylov_dim(compressionMask))) && ...
    all(rows.krylov_dim(actionMask) == 6));
assert(all(rows.quad_order == 3));
assert(all(rows.reference_tolerance == 1e-11));

for policy = compressionPolicies'
    mask = compressionMask & rows.policy_or_tolerance == policy;
    assert(nnz(mask) == numel(hlist));
    assert(isequal(sort(rows.h(mask)), sort(hlist(:))));
    if policy ~= "tight-1e-12"
        assert(any(rows.nonzero_truncations(mask) > 0));
    end
end

expectedActionH = actionT ./ actionSteps;
sameGridErrors = zeros(numel(actionSteps), numel(actionTols));
totalErrors = zeros(size(sameGridErrors));
actionWork = zeros(size(sameGridErrors));
for p = 1:numel(actionTols)
    label = string(sprintf('%.0e', actionTols(p)));
    for k = 1:numel(actionSteps)
        mask = actionMask & rows.policy_or_tolerance == label & ...
            rows.h == expectedActionH(k);
        assert(nnz(mask) == 1);
        sameGridErrors(k, p) = rows.same_grid_action_error(mask);
        totalErrors(k, p) = rows.error(mask);
        actionWork(k, p) = rows.action_matvecs(mask);
    end
end
assert(all(diff(actionWork, 1, 2) >= 0, 'all'));
assert(any(all(diff(sameGridErrors, 1, 2) < 0, 2)));
assert(any(sameGridErrors(:, 1) ./ sameGridErrors(:, end) >= 1e2));
assert(all(sameGridErrors(:, end) < 0.1 * totalErrors(:, end)));
end

function value = cell_fro_norm(P)
value = 0;
for i = 1:numel(P)
    value = value + norm(P{i}, 'fro')^2;
end
value = sqrt(value);
end
