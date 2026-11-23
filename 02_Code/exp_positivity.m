function exp_positivity(root)
%EXP_POSITIVITY Compare minimum eigenvalue histories.

fprintf('Running positivity experiment...\n');
prob = make_problem(8, 3, 22);
T = 2.0;
h = 0.4;
prop = solve_proposed(prob, T, h, true);
euler = solve_forward_euler(prob, T, h);

fig = figure('Visible', 'off');
plot(prop.t, prop.minEig, 'LineWidth', 1.8); hold on;
plot(euler.t, euler.minEig, '--', 'LineWidth', 1.8);
yline(0, ':k', 'LineWidth', 1.0);
ylim([min([prop.minEig; euler.minEig; 0]) * 1.15, max([prop.minEig; euler.minEig]) * 1.05]);
xlabel('time');
ylabel('minimum eigenvalue');
legend('Proposed', 'Forward Euler', 'Location', 'best');
grid on;
apply_figure_style(fig, 'single-wide');
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'positivity_trace.pdf'), 'ContentType', 'vector');
close(fig);
end
