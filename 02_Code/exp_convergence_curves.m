function exp_convergence_curves(root)
%EXP_CONVERGENCE_CURVES Plot error curves for several coupling strengths.

fprintf('Running convergence-curve experiment...\n');
base = make_problem(5, 3, 11);
T = 0.6;
steps = [8 16 32 64 128 256];
hlist = T ./ steps;
scales = [0.5 1 2];
err = zeros(numel(scales), numel(hlist));

for a = 1:numel(scales)
    prob = base;
    prob.Pi = scale_generator(base.Pi, scales(a));
    ref = solve_vectorized_expm(prob, T);
    for k = 1:numel(hlist)
        sol = solve_proposed(prob, T, hlist(k));
        err(a, k) = cell_error(sol.P, ref.P);
    end
end

baseIdx = find(scales == 1, 1);
observedOrder = log(err(baseIdx, 1:end-1) ./ err(baseIdx, 2:end)) / log(2);

fig = figure('Visible', 'off');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
semilogx(steps(2:end), observedOrder, '-o', 'LineWidth', 1.4, 'MarkerSize', 6);
hold on;
yline(1, 'k--', 'LineWidth', 1.1);
grid on;
xlabel('number of steps');
ylabel('observed order');
legend({'observed', 'order 1'}, 'Location', 'best');
ylim([0.95, 1.08]);

nexttile;
hold on;
marks = {'-o', '-s', '-^'};
for a = 1:numel(scales)
    loglog(hlist, err(a, :), marks{a}, 'LineWidth', 1.4, 'MarkerSize', 6);
end
cref = err(2, end) / hlist(end);
loglog(hlist, cref * hlist, 'k--', 'LineWidth', 1.1);
grid on;
xlabel('step size \tau');
ylabel('relative error');
legend({'0.5\Pi', '\Pi', '2\Pi', 'slope 1'}, 'Location', 'northwest');
set(gca, 'XDir', 'reverse');
apply_figure_style(fig, 'two-square');
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'convergence_curves.pdf'), ...
    'ContentType', 'vector');
close(fig);

fid = fopen(fullfile(root, '03_Data', 'convergence_curves.csv'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, 'scale,steps,h,relative_error\n');
for a = 1:numel(scales)
    for k = 1:numel(hlist)
        fprintf(fid, '%.16g,%d,%.16g,%.16g\n', ...
            scales(a), steps(k), hlist(k), err(a, k));
    end
end
end
