function exp_midpoint_convergence(root)
%EXP_MIDPOINT_CONVERGENCE Compare first- and second-order full-rank methods.

fprintf('Running full-rank midpoint convergence experiment...\n');
if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end

base = make_problem(10, 3, 21);
T = 0.6;
steps = [8 16 32 64 128 256];
hlist = T ./ steps;
scales = [0.5 1 2 4];

errEuler = zeros(numel(scales), numel(hlist));
errMid = zeros(numel(scales), numel(hlist));
minEigMid = zeros(numel(scales), numel(hlist));

for a = 1:numel(scales)
    prob = base;
    prob.Pi = scale_generator(base.Pi, scales(a));
    ref = solve_vectorized_expm(prob, T);
    for k = 1:numel(hlist)
        solEuler = solve_proposed(prob, T, hlist(k));
        solMid = solve_proposed_midpoint(prob, T, hlist(k), true);
        errEuler(a, k) = cell_error(solEuler.P, ref.P);
        errMid(a, k) = cell_error(solMid.P, ref.P);
        minEigMid(a, k) = min(solMid.minEig);
    end
end

baseIdx = find(scales == 1, 1);
orderEuler = log(errEuler(baseIdx, 1:end-1) ./ errEuler(baseIdx, 2:end)) / log(2);
orderMid = log(errMid(baseIdx, 1:end-1) ./ errMid(baseIdx, 2:end)) / log(2);

fid = fopen(fullfile(root, '03_Data', 'midpoint_convergence_raw.csv'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, 'scale,steps,h,error_euler,error_midpoint,min_eig_midpoint\n');
for a = 1:numel(scales)
    for k = 1:numel(hlist)
        fprintf(fid, '%.16g,%d,%.16g,%.16g,%.16g,%.16g\n', ...
            scales(a), steps(k), hlist(k), errEuler(a, k), ...
            errMid(a, k), minEigMid(a, k));
    end
end

fid2 = fopen(fullfile(root, '03_Data', 'midpoint_convergence_summary.tex'), 'w');
cleanup2 = onCleanup(@() fclose(fid2));
fprintf(fid2, '\\begin{tabular}{rrrrr}\\toprule\n');
fprintf(fid2, '$\\alpha$ & Euler error & Midpoint error & Improvement & Min. eig.\\\\\\midrule\n');
for a = 1:numel(scales)
    fprintf(fid2, '%.2g & %.2e & %.2e & %.1f & %.2e\\\\\n', ...
        scales(a), errEuler(a, end), errMid(a, end), ...
        errEuler(a, end) / errMid(a, end), min(minEigMid(a, :)));
end
fprintf(fid2, '\\bottomrule\\end{tabular}\n');

fig = figure('Visible', 'off');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
loglog(hlist, errEuler(baseIdx, :), '-o', 'LineWidth', 1.4, 'MarkerSize', 6);
hold on;
loglog(hlist, errMid(baseIdx, :), '-s', 'LineWidth', 1.4, 'MarkerSize', 6);
ref1 = errEuler(baseIdx, end) / hlist(end);
ref2 = errMid(baseIdx, end) / hlist(end)^2;
loglog(hlist, ref1 * hlist, 'k--', 'LineWidth', 1.1);
loglog(hlist, ref2 * hlist.^2, 'k:', 'LineWidth', 1.1);
set(gca, 'XDir', 'reverse');
grid on;
xlabel('step size \tau');
ylabel('relative error');
legend({'Euler', 'midpoint', 'slope 1', 'slope 2'}, ...
    'Location', 'best', 'FontSize', 8);

nexttile;
semilogx(steps(2:end), orderEuler, '-o', 'LineWidth', 1.4, 'MarkerSize', 6);
hold on;
semilogx(steps(2:end), orderMid, '-s', 'LineWidth', 1.4, 'MarkerSize', 6);
yline(1, 'k--', 'LineWidth', 1.1);
yline(2, 'k:', 'LineWidth', 1.1);
grid on;
xlabel('number of steps');
ylabel('observed order');
legend({'Euler', 'midpoint', 'order 1', 'order 2'}, ...
    'Location', 'best', 'FontSize', 8);
ylim([0.8, 2.25]);

apply_figure_style(fig, 'two-square');
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'midpoint_convergence.pdf'), ...
    'ContentType', 'vector');
close(fig);
end
