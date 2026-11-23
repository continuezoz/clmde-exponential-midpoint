function plot_control_screening(root)
%PLOT_CONTROL_SCREENING Redraw the screening figure from the saved CSV.
%   Uses 03_Data/control_screening_raw.csv written by exp_control_screening,
%   so the figure can be restyled without repeating the timed runs.
if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
T = readtable(fullfile(root, '03_Data', 'control_screening_raw.csv'), 'TextType', 'string');
[sortedCosts, order] = sort(T.cost_midpoint);
nCand = height(T);
fam = T.family(order);
fig = figure('Visible', 'off');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
nexttile; hold on;
families = {'mild', 'balanced', 'aggressive', 'random'};
markers = {'o', 's', '^', 'd'};
colors = lines(numel(families));
for f = 1:numel(families)
    idx = fam == families{f};
    scatter(find(idx), sortedCosts(idx), 42, colors(f, :), markers{f}, ...
        'filled', 'DisplayName', families{f});
end
grid on; xlabel('candidate rank by cost'); ylabel('cost J(F)');
title('(a) Candidate feedback cost', 'FontWeight', 'normal');
legend('Location', 'northwest');
nexttile;
semilogy(1:nCand, T.error_euler(order), '-o', 'LineWidth', 1.4, 'MarkerSize', 5); hold on;
semilogy(1:nCand, T.error_midpoint(order), '-s', 'LineWidth', 1.4, 'MarkerSize', 5);
grid on; xlabel('candidate rank by cost'); ylabel('absolute cost error');
title('(b) Cost error by candidate rank', 'FontWeight', 'normal');
legend({'Euler', 'midpoint'}, 'Location', 'northwest');
apply_figure_style(fig, 'two-square');
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'control_screening.pdf'), 'ContentType', 'vector');
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'control_screening.png'), 'Resolution', 300);
close(fig);
end
