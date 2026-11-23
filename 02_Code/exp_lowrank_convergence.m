function exp_lowrank_convergence(root)
%EXP_LOWRANK_CONVERGENCE Test low-rank time error and truncation effects.

fprintf('Running low-rank convergence experiment...\n');
prob = make_lowrank_problem(30, 3, 77, 20, 18);
T = 0.5;
ref = solve_proposed(prob, T, T / 512);
hlist = T ./ [8 16 32 64 128];
tols = [1e-2 1e-4 1e-6];
tolScaled = 0.1 * hlist.^2;

err = zeros(numel(hlist), numel(tols));
finalRank = zeros(numel(hlist), numel(tols));
minEig = zeros(numel(hlist), numel(tols));
for a = 1:numel(tols)
    opts = struct('relTol', tols(a), 'quadOrder', 3);
    for k = 1:numel(hlist)
        sol = solve_lowrank(prob, T, hlist(k), opts);
        err(k, a) = cell_error(sol.P, ref.P);
        finalRank(k, a) = max(sol.ranks(end, :));
        minEig(k, a) = min(sol.minEig);
    end
end

errScaled = zeros(numel(hlist), 1);
finalRankScaled = zeros(numel(hlist), 1);
minEigScaled = zeros(numel(hlist), 1);
orderScaled = NaN(numel(hlist), 1);
for k = 1:numel(hlist)
    opts = struct('relTol', tolScaled(k), 'quadOrder', 3);
    sol = solve_lowrank(prob, T, hlist(k), opts);
    errScaled(k) = cell_error(sol.P, ref.P);
    finalRankScaled(k) = max(sol.ranks(end, :));
    minEigScaled(k) = min(sol.minEig);
    if k > 1
        orderScaled(k) = log(errScaled(k - 1) / errScaled(k)) / ...
            log(hlist(k - 1) / hlist(k));
    end
end

fid = fopen(fullfile(root, '03_Data', 'lowrank_convergence_table.tex'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '\\begin{tabular}{rllrrrr}\\toprule\n');
fprintf(fid, '$\\tau$ & Regime & tol & Rel. error & Order & Final rank & Min. eig.\\\\\\midrule\n');
for a = 1:numel(tols)
    for k = 1:numel(hlist)
        eigStr = format_min_eig_for_table(minEig(k, a));
        fprintf(fid, '%.4f & fixed & %.0e & %.3e & -- & %d & %s\\\\\n', ...
            hlist(k), tols(a), err(k, a), round(finalRank(k, a)), ...
            eigStr);
    end
end
fprintf(fid, '\\midrule\n');
for k = 1:numel(hlist)
    orderStr = format_num_or_dash(orderScaled(k), '%.2f');
    eigStr = format_min_eig_for_table(minEigScaled(k));
    fprintf(fid, '%.4f & scaled & %.1e & %.3e & %s & %d & %s\\\\\n', ...
        hlist(k), tolScaled(k), errScaled(k), orderStr, ...
        round(finalRankScaled(k)), eigStr);
end
fprintf(fid, '\\bottomrule\\end{tabular}\n');

fid2 = fopen(fullfile(root, '03_Data', 'lowrank_convergence_raw.csv'), 'w');
cleanup2 = onCleanup(@() fclose(fid2));
fprintf(fid2, 'regime,h,tol,error,observed_order,final_rank,min_eig\n');
for a = 1:numel(tols)
    for k = 1:numel(hlist)
        fprintf(fid2, 'fixed,%.16g,%.16g,%.16g,NaN,%.16g,%.16g\n', ...
            hlist(k), tols(a), err(k, a), finalRank(k, a), minEig(k, a));
    end
end
for k = 1:numel(hlist)
    fprintf(fid2, 'scaled,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g\n', ...
        hlist(k), tolScaled(k), errScaled(k), orderScaled(k), ...
        finalRankScaled(k), minEigScaled(k));
end

fig = figure('Visible', 'off');
tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
axLegend = nexttile;
styles = {'-o', '-s', '-^', '-d'};
legendHandles = gobjects(1, 4);
for a = 1:numel(tols)
    legendHandles(a) = loglog(hlist, err(:, a), styles{a}, ...
        'LineWidth', 1.5, 'MarkerSize', 6);
    hold on;
end
legendHandles(4) = loglog(hlist, errScaled, styles{4}, ...
    'LineWidth', 1.5, 'MarkerSize', 6);
set(gca, 'XDir', 'reverse');
xlim([1e-5, 1]);
grid on;
xlabel('step size \tau');
ylabel('relative error');
legend(axLegend, legendHandles, ...
    {'tol=1e-2', 'tol=1e-4', 'tol=1e-6', 'tol=0.1\tau^2'}, ...
    'Location', 'northeast', 'FontSize', 7);

nexttile;
semilogx(hlist(2:end), orderScaled(2:end), '-d', 'LineWidth', 1.5, 'MarkerSize', 6);
hold on;
yline(1, 'k--', 'LineWidth', 1.1);
set(gca, 'XDir', 'reverse');
xlim([1e-5, 1]);
grid on;
xlabel('step size \tau');
ylabel('observed order');
legend({'tol=0.1\tau^2', 'order 1'}, 'Location', 'northeast', 'FontSize', 7);
ylim([0.8, 1.8]);

nexttile;
for a = 1:numel(tols)
    semilogx(hlist, finalRank(:, a), styles{a}, 'LineWidth', 1.5, 'MarkerSize', 6);
    hold on;
end
semilogx(hlist, finalRankScaled, styles{4}, 'LineWidth', 1.5, 'MarkerSize', 6);
set(gca, 'XDir', 'reverse');
xlim([1e-5, 1]);
grid on;
xlabel('step size \tau');
ylabel('final rank');
apply_figure_style(fig, 'three-panel');
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'lowrank_convergence.pdf'), ...
    'ContentType', 'vector');
close(fig);
end

function s = format_min_eig_for_table(x)
%FORMAT_MIN_EIG_FOR_TABLE Display roundoff-level PSD violations as zero.

if abs(x) < 1e-12
    s = '$\approx 0$';
else
    s = sprintf('%.2e', x);
end
end
