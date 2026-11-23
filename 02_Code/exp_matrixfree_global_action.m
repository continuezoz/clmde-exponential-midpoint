function exp_matrixfree_global_action(root)
%EXP_MATRIXFREE_GLOBAL_ACTION Validate and time a global action baseline.

fprintf('Running matrix-free global exponential-action experiment...\n');
addpath(fullfile(root, '02_Code'));

% First validate the operator and action against dense augmented expm.
probCheck = make_problem(6, 3, 918);
[L, q] = build_vectorized_system(probCheck);
z = randn(numel(q), 1);
alpha = 0.37;
denseProduct = [L * z + alpha * q; 0];
actionProduct = global_affine_matvec([z; alpha], probCheck);
operatorError = norm(actionProduct - denseProduct) / norm(denseProduct);
if operatorError > 5e-13
    error('Matrix-free operator validation failed: %.3e.', operatorError);
end

T = 0.5;
denseReference = solve_vectorized_expm(probCheck, T);
checkOpts = struct('tol', 1e-10, 'krylovDim', 30);
actionReference = solve_matrixfree_expm_action(probCheck, T, checkOpts);
actionError = cell_error(actionReference.P, denseReference.P);
if actionError > 5e-9
    error('Matrix-free exponential action validation failed: %.3e.', actionError);
end

sizes = [10 20 30 40 60];
N = 3;
tol = 1e-8;
rows = struct([]);
for k = 1:numel(sizes)
    m = sizes(k);
    prob = make_problem(m, N, 900 + m);
    opts = struct('tol', tol, 'krylovDim', 30);
    tAction = time_call(@() solve_matrixfree_expm_action(prob, T, opts));
    solAction = solve_matrixfree_expm_action(prob, T, opts);
    if m <= 30
        tDense = time_call(@() solve_vectorized_expm(prob, T));
        dense = solve_vectorized_expm(prob, T);
        err = cell_error(solAction.P, dense.P);
    else
        tDense = NaN;
        err = NaN;
    end
    rows(k).m = m;
    rows(k).dimension = N * m^2;
    rows(k).tAction = tAction;
    rows(k).tDense = tDense;
    rows(k).error = err;
    rows(k).matvecs = solAction.stats.matvecs;
    rows(k).maxBasis = solAction.stats.maxBasis;
    rows(k).actionStorageMB = 8 * solAction.basisStorageEntries / 1024^2;
    rows(k).denseStorageMB = 8 * (N * m^2 + 1)^2 / 1024^2;
end

fid = fopen(fullfile(root, '03_Data', 'matrixfree_global_action.csv'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, ['m,dimension,t_action,t_dense,error_vs_dense,matvecs,' ...
    'max_basis,arnoldi_basis_projected_entry_proxy_MiB,' ...
    'dense_operator_entry_proxy_MiB,operator_check,action_check\n']);
for k = 1:numel(rows)
    fprintf(fid, '%d,%d,%.16g,%.16g,%.16g,%d,%d,%.16g,%.16g,%.16g,%.16g\n', ...
        rows(k).m, rows(k).dimension, rows(k).tAction, rows(k).tDense, ...
        rows(k).error, rows(k).matvecs, rows(k).maxBasis, ...
        rows(k).actionStorageMB, rows(k).denseStorageMB, ...
        operatorError, actionError);
end

fig = figure('Visible', 'off');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
nexttile;
loglog([rows.m], [rows.tAction], '-o', 'LineWidth', 1.5, 'MarkerSize', 6);
hold on;
loglog([rows.m], [rows.tDense], '-s', 'LineWidth', 1.5, 'MarkerSize', 6);
grid on;
xlabel('matrix size m');
ylabel('CPU time (s)');
legend({'matrix-free action', 'dense global expm'}, 'Location', 'best');

nexttile;
loglog([rows.m], [rows.actionStorageMB], '-o', 'LineWidth', 1.5, 'MarkerSize', 6);
hold on;
loglog([rows.m], [rows.denseStorageMB], '-s', 'LineWidth', 1.5, 'MarkerSize', 6);
grid on;
xlabel('matrix size m');
ylabel('selected entry-count proxy (MiB)');
legend({'Arnoldi basis/projected entries', 'dense-operator entries'}, ...
    'Location', 'best');
apply_figure_style(fig, 'two-square');
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'matrixfree_global_action.pdf'), ...
    'ContentType', 'vector');
close(fig);
end
