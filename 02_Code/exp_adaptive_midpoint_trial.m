function exp_adaptive_midpoint_trial(root)
%EXP_ADAPTIVE_MIDPOINT_TRIAL Work-precision check for adaptive midpoint.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
tmpDir = fullfile(root, 'tmp');
if ~exist(tmpDir, 'dir')
    mkdir(tmpDir);
end

fprintf('Running adaptive midpoint trial...\n');
m = 30;
N = 3;
Tfinal = 0.6;
prob = make_problem(m, N, 11);
prob.Pi = scale_generator(prob.Pi, 2);
ref = solve_vectorized_expm(prob, Tfinal);

fixedSteps = [16 32 64 128 256];
fixedRows = struct([]);
for k = 1:numel(fixedSteps)
    h = Tfinal / fixedSteps(k);
    timerVal = tic;
    sol = solve_proposed_midpoint(prob, Tfinal, h, true);
    elapsed = toc(timerVal);
    fixedRows(k).method = "fixed-midpoint";
    fixedRows(k).parameter = h;
    fixedRows(k).accepted_steps = fixedSteps(k);
    fixedRows(k).rejected_steps = 0;
    fixedRows(k).cpu = elapsed;
    fixedRows(k).error = cell_error(sol.P, ref.P);
    fixedRows(k).min_eig = min(sol.minEig);
end

relTols = [1e-3 3e-4 1e-4 3e-5 1e-5 3e-6 1e-6 3e-7];
adaptiveRows = struct([]);
for k = 1:numel(relTols)
    opts = struct();
    opts.relTol = relTols(k);
    opts.absTol = relTols(k) * 1e-3;
    opts.initialStep = Tfinal / 8;
    opts.maxStep = Tfinal / 2;
    timerVal = tic;
    sol = solve_proposed_midpoint_adaptive(prob, Tfinal, opts);
    elapsed = toc(timerVal);
    adaptiveRows(k).method = "adaptive-midpoint";
    adaptiveRows(k).parameter = relTols(k);
    adaptiveRows(k).accepted_steps = sol.steps;
    adaptiveRows(k).rejected_steps = sol.rejected;
    adaptiveRows(k).cpu = elapsed;
    adaptiveRows(k).error = cell_error(sol.P, ref.P);
    adaptiveRows(k).min_eig = min(sol.minEig);
    adaptiveRows(k).min_step = min(sol.hAccepted);
    adaptiveRows(k).max_step = max(sol.hAccepted);
    adaptiveRows(k).max_err_ratio = sol.maxErrRatio;
end

Tfixed = struct2table(fixedRows);
Tadaptive = struct2table(adaptiveRows);
writetable(Tfixed, fullfile(tmpDir, 'adaptive_midpoint_fixed.csv'));
writetable(Tadaptive, fullfile(tmpDir, 'adaptive_midpoint_adaptive.csv'));

fprintf('\nFixed midpoint:\n');
disp(Tfixed(:, ["parameter", "accepted_steps", "cpu", "error", "min_eig"]));
fprintf('\nAdaptive midpoint:\n');
disp(Tadaptive(:, ["parameter", "accepted_steps", "rejected_steps", "cpu", "error", "min_eig", "min_step", "max_step"]));

fig = figure('Visible', 'off');
tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
loglog(Tfixed.cpu, Tfixed.error, '-o', 'LineWidth', 1.4, 'MarkerSize', 6);
hold on;
loglog(Tadaptive.cpu, Tadaptive.error, '-s', 'LineWidth', 1.4, 'MarkerSize', 6);
grid on;
xlabel('CPU time (s)');
ylabel('relative error');
legend({'fixed midpoint', 'adaptive midpoint'}, 'Location', 'southwest', 'FontSize', 8);

nexttile;
loglog(Tfixed.accepted_steps, Tfixed.error, '-o', 'LineWidth', 1.4, 'MarkerSize', 6);
hold on;
loglog(Tadaptive.accepted_steps, Tadaptive.error, '-s', 'LineWidth', 1.4, 'MarkerSize', 6);
grid on;
xlabel('accepted steps');
ylabel('relative error');
legend({'fixed midpoint', 'adaptive midpoint'}, 'Location', 'southwest', 'FontSize', 8);

nexttile;
loglog(Tadaptive.parameter, Tadaptive.error, '-s', 'LineWidth', 1.4, 'MarkerSize', 6);
hold on;
loglog(Tadaptive.parameter, Tadaptive.parameter, 'k--', 'LineWidth', 1.1);
set(gca, 'XDir', 'reverse');
grid on;
xlabel('relative tolerance');
ylabel('relative error');
legend({'adaptive midpoint', 'error = tol'}, 'Location', 'southeast', 'FontSize', 8);

apply_figure_style(fig, 'three-panel');
exportgraphics(fig, fullfile(tmpDir, 'adaptive_midpoint_trial.png'), 'Resolution', 220);
exportgraphics(fig, fullfile(tmpDir, 'adaptive_midpoint_trial.pdf'), 'ContentType', 'vector');
close(fig);
end
