function exp_midpoint_work_precision(root)
%EXP_MIDPOINT_WORK_PRECISION Work-precision comparison for full-rank methods.

fprintf('Running midpoint work-precision experiment...\n');
if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end

m = 30;
N = 3;
T = 0.6;
prob = make_problem(m, N, 11);
prob.Pi = scale_generator(prob.Pi, 2);
ref = solve_vectorized_expm(prob, T);

stepsEuler = [16 32 64 128 256 512];
stepsMid = [8 16 32 64 128 256];
rtols = [1e-2 1e-3 1e-4 1e-5 1e-6 1e-7];
actionTols = [1e-2 1e-4 1e-6 1e-8];

rows = struct([]);
idx = 0;
for k = 1:numel(stepsEuler)
    h = T / stepsEuler(k);
    [timing, sol] = time_call_samples( ...
        @() solve_proposed(prob, T, h), 3);
    idx = idx + 1;
    rows(idx).method = "Euler";
    rows(idx).parameter = h;
    rows(idx).parameterMeaning = "step size";
    rows(idx).cpu = timing.median;
    rows(idx).cpuMinimum = timing.minimum;
    rows(idx).cpuMaximum = timing.maximum;
    rows(idx).cpuSamples = serialize_samples(timing.samples);
    rows(idx).error = cell_error(sol.P, ref.P);
    rows(idx).steps = sol.steps;
end
for k = 1:numel(stepsMid)
    h = T / stepsMid(k);
    [timing, sol] = time_call_samples( ...
        @() solve_proposed_midpoint(prob, T, h), 3);
    idx = idx + 1;
    rows(idx).method = "Midpoint";
    rows(idx).parameter = h;
    rows(idx).parameterMeaning = "step size";
    rows(idx).cpu = timing.median;
    rows(idx).cpuMinimum = timing.minimum;
    rows(idx).cpuMaximum = timing.maximum;
    rows(idx).cpuSamples = serialize_samples(timing.samples);
    rows(idx).error = cell_error(sol.P, ref.P);
    rows(idx).steps = sol.steps;
end
for k = 1:numel(rtols)
    relTol = rtols(k);
    absTol = relTol * 1e-2;
    [timing, sol] = time_call_samples( ...
        @() solve_ode15s_vec(prob, T, relTol, absTol), 3);
    idx = idx + 1;
    rows(idx).method = "ode15s";
    rows(idx).parameter = relTol;
    rows(idx).parameterMeaning = "relative tolerance";
    rows(idx).cpu = timing.median;
    rows(idx).cpuMinimum = timing.minimum;
    rows(idx).cpuMaximum = timing.maximum;
    rows(idx).cpuSamples = serialize_samples(timing.samples);
    rows(idx).error = cell_error(sol.P, ref.P);
    rows(idx).steps = NaN;
end
for k = 1:numel(actionTols)
    actionOpts = struct('tol', actionTols(k), 'krylovDim', 6);
    [timing, sol] = time_call_samples( ...
        @() solve_matrixfree_expm_action(prob, T, actionOpts), 3);
    idx = idx + 1;
    rows(idx).method = "Global action";
    rows(idx).parameter = actionTols(k);
    rows(idx).parameterMeaning = "action tolerance";
    rows(idx).cpu = timing.median;
    rows(idx).cpuMinimum = timing.minimum;
    rows(idx).cpuMaximum = timing.maximum;
    rows(idx).cpuSamples = serialize_samples(timing.samples);
    rows(idx).error = cell_error(sol.P, ref.P);
    rows(idx).steps = sol.stats.acceptedSteps;
end

[timing, sol] = time_call_samples( ...
    @() solve_expmv_global_action(prob, T), 3);
idx = idx + 1;
rows(idx).method = "MATLAB expmv";
% eps identifies this isolated machine-precision marker in the common
% parameter column; solve_expmv_global_action does not accept a tolerance.
rows(idx).parameter = eps;
rows(idx).parameterMeaning = ...
    "machine precision marker (not a solver tolerance)";
rows(idx).cpu = timing.median;
rows(idx).cpuMinimum = timing.minimum;
rows(idx).cpuMaximum = timing.maximum;
rows(idx).cpuSamples = serialize_samples(timing.samples);
rows(idx).error = cell_error(sol.P, ref.P);
rows(idx).steps = NaN;

Trows = struct2table(rows);
assert(any(Trows.method == "MATLAB expmv"));
markerMask = Trows.method == "MATLAB expmv";
assert(Trows.parameter(markerMask) == eps);
assert(Trows.parameterMeaning(markerMask) == ...
    "machine precision marker (not a solver tolerance)");
assert_timing_rows(Trows);
writetable(Trows, fullfile(root, '03_Data', 'midpoint_work_precision_raw.csv'));

fig = figure('Visible', 'off');
methods = ["Euler", "Midpoint", "ode15s", "Global action"];
styles = {'-o', '-s', '-^', '-d'};
for a = 1:numel(methods)
    mask = Trows.method == methods(a);
    loglog(Trows.cpu(mask), Trows.error(mask), styles{a}, ...
        'LineWidth', 1.5, 'MarkerSize', 6);
    hold on;
end
mask = Trows.method == "MATLAB expmv";
markerError = max(Trows.error(mask), eps);
loglog(Trows.cpu(mask), markerError, 'p', ...
    'LineStyle', 'none', 'LineWidth', 1.5, 'MarkerSize', 8);
set(gca, 'XScale', 'log', 'YScale', 'log');
grid on;
xlabel('CPU time (s)');
ylabel('relative error');
xlim([5e-3, 2e1]);
ylim([1e-16, 3e-3]);
legend({'Euler', 'midpoint', 'ode15s', 'global action', ...
    'MATLAB expmv (machine precision)'}, ...
    'Location', 'eastoutside', 'FontSize', 8);
apply_figure_style(fig, 'single-wide');
set(fig, 'Position', [1, 1, 7.2, 3.6]);
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'midpoint_work_precision.pdf'), ...
    'ContentType', 'vector');
close(fig);
end

function text = serialize_samples(samples)
parts = arrayfun(@(value) sprintf('%.16g', value), samples(:)', ...
    'UniformOutput', false);
text = string(strjoin(parts, ';'));
end

function assert_timing_rows(rows)
for k = 1:height(rows)
    samples = sscanf(char(rows.cpuSamples(k)), '%f;');
    assert(numel(samples) == 3 && all(isfinite(samples)));
    assert(rows.cpu(k) >= rows.cpuMinimum(k));
    assert(rows.cpu(k) <= rows.cpuMaximum(k));
end
end
