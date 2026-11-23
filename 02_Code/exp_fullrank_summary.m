function exp_fullrank_summary(root)
%EXP_FULLRANK_SUMMARY Consolidate full-rank accuracy and scaling results.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end

workPrecision = readtable( ...
    fullfile(root, '03_Data', 'midpoint_work_precision_raw.csv'), ...
    'TextType', 'string');
efficiency = readtable( ...
    fullfile(root, '03_Data', 'efficiency_raw.csv'), ...
    'TextType', 'string');
memory = readtable( ...
    fullfile(root, '03_Data', 'memory_proxy.csv'), ...
    'TextType', 'string');

colors = get(groot, 'defaultAxesColorOrder');
fig = figure('Visible', 'off');
layout = tiledlayout(fig, 1, 3, ...
    'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(layout);
methods = ["Euler", "Midpoint", "ode15s", "Global action"];
labels = {'Euler', 'midpoint', 'ode15s', 'global action'};
markers = {'o', 's', '^', 'd'};
for k = 1:numel(methods)
    mask = workPrecision.method == methods(k) & ...
        isfinite(workPrecision.cpu) & workPrecision.cpu > 0 & ...
        isfinite(workPrecision.error) & workPrecision.error > 0;
    loglog(ax, workPrecision.cpu(mask), workPrecision.error(mask), ...
        ['-' markers{k}], 'Color', colors(k, :), ...
        'LineWidth', 1.3, 'MarkerSize', 5, ...
        'DisplayName', labels{k});
    hold(ax, 'on');
end
mask = workPrecision.method == "MATLAB expmv" & ...
    isfinite(workPrecision.cpu) & workPrecision.cpu > 0 & ...
    isfinite(workPrecision.error);
markerError = max(workPrecision.error(mask), eps);
loglog(ax, workPrecision.cpu(mask), markerError, 'p', ...
    'Color', colors(5, :), 'LineStyle', 'none', ...
    'LineWidth', 1.3, 'MarkerSize', 7, ...
    'DisplayName', 'MATLAB expmv (machine precision)');
grid(ax, 'on');
xlabel(ax, 'CPU time (s)');
ylabel(ax, 'relative final error');
legend(ax, 'Location', 'southoutside', 'NumColumns', 2, ...
    'FontSize', 5.5);
panel_label(ax, '(a)');

ax = nexttile(layout);
timingColumns = {'t_euler', 't_midpoint', 't_ode15s', ...
    't_global_action', 't_vectorized'};
labels = {'Euler', 'midpoint', 'ode15s', ...
    'global action', 'vectorized expm'};
colorIndices = [1, 2, 3, 4, 6];
markers = {'o', 's', '^', 'd', 'v'};
for k = 1:numel(timingColumns)
    values = efficiency.(timingColumns{k});
    mask = isfinite(efficiency.m) & efficiency.m > 0 & ...
        isfinite(values) & values > 0;
    loglog(ax, efficiency.m(mask), values(mask), ...
        ['-' markers{k}], 'Color', colors(colorIndices(k), :), ...
        'LineWidth', 1.3, 'MarkerSize', 5, ...
        'DisplayName', labels{k});
    hold(ax, 'on');
end
grid(ax, 'on');
xlabel(ax, 'matrix size m');
xticks(ax, [10 20 30 40 60]);
ylabel(ax, 'median CPU time (s)');
legend(ax, 'Location', 'southoutside', 'NumColumns', 2, ...
    'FontSize', 5.5);
panel_label(ax, '(b)');

ax = nexttile(layout);
memoryColumns = {'dense_operator_entry_proxy_MiB', ...
    'state_generator_entry_proxy_MiB', ...
    'arnoldi_basis_projected_entry_proxy_MiB'};
labels = {'dense operator', 'state/generator', 'Arnoldi basis/projected'};
markers = {'s', 'o', 'd'};
for k = 1:numel(memoryColumns)
    values = memory.(memoryColumns{k});
    mask = isfinite(memory.m) & memory.m > 0 & ...
        isfinite(values) & values > 0;
    loglog(ax, memory.m(mask), values(mask), ...
        ['-' markers{k}], 'Color', colors(k, :), ...
        'LineWidth', 1.3, 'MarkerSize', 5, ...
        'DisplayName', labels{k});
    hold(ax, 'on');
end
grid(ax, 'on');
xlabel(ax, 'matrix size m');
xticks(ax, [10 20 30 40 60]);
ylabel(ax, 'storage proxy (MiB)');
legend(ax, 'Location', 'southoutside', 'NumColumns', 1, ...
    'FontSize', 5.5);
panel_label(ax, '(c)');

apply_figure_style(fig, 'three-panel');
set(fig, 'Position', [1, 1, 7.2, 3.8]);
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
outputFile = fullfile(root, '01_Paper', 'figures', 'fullrank_summary.pdf');
exportgraphics(fig, outputFile, 'ContentType', 'vector');
close(fig);

artifact = dir(outputFile);
assert(~isempty(artifact) && artifact.bytes > 0);
end

function panel_label(ax, label)
labelHandle = title(ax, label, 'FontWeight', 'bold');
set(labelHandle, 'Units', 'normalized', 'Position', [0, 1.02, 0], ...
    'HorizontalAlignment', 'left');
end
