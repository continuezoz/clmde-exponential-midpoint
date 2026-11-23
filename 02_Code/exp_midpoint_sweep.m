function exp_midpoint_sweep(root)
%EXP_MIDPOINT_SWEEP Robustness sweep for midpoint-freezing trial.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
tmpDir = fullfile(root, 'tmp');
if ~exist(tmpDir, 'dir')
    mkdir(tmpDir);
end

fprintf('Running midpoint-freezing robustness sweep...\n');
mvals = [5 10 20];
seeds = [11 21 31];
scales = [0.25 0.5 1 2 4];
T = 0.6;
steps = [16 32 64 128];
hlist = T ./ steps;

rows = struct([]);
idx = 0;
summaryRows = struct([]);
sidx = 0;

for im = 1:numel(mvals)
    m = mvals(im);
    for iseed = 1:numel(seeds)
        seed = seeds(iseed);
        base = make_problem(m, 3, seed);
        for a = 1:numel(scales)
            scale = scales(a);
            prob = base;
            prob.Pi = scale_generator(base.Pi, scale);
            fprintf('  m=%d, seed=%d, scale=%.2g: reference...\n', m, seed, scale);
            ref = solve_vectorized_expm(prob, T);

            errEuler = zeros(1, numel(hlist));
            errMid = zeros(1, numel(hlist));
            minEigEuler = zeros(1, numel(hlist));
            minEigMid = zeros(1, numel(hlist));
            tEuler = zeros(1, numel(hlist));
            tMid = zeros(1, numel(hlist));

            for k = 1:numel(hlist)
                h = hlist(k);
                timerVal = tic;
                solEuler = solve_proposed(prob, T, h, true);
                tEuler(k) = toc(timerVal);

                timerVal = tic;
                solMid = solve_proposed_midpoint(prob, T, h, true);
                tMid(k) = toc(timerVal);

                errEuler(k) = cell_error(solEuler.P, ref.P);
                errMid(k) = cell_error(solMid.P, ref.P);
                minEigEuler(k) = min(solEuler.minEig);
                minEigMid(k) = min(solMid.minEig);

                idx = idx + 1;
                rows(idx).m = m;
                rows(idx).seed = seed;
                rows(idx).scale = scale;
                rows(idx).steps = steps(k);
                rows(idx).h = h;
                rows(idx).error_algorithm1 = errEuler(k);
                rows(idx).error_midpoint = errMid(k);
                rows(idx).improvement = errEuler(k) / errMid(k);
                rows(idx).min_eig_algorithm1 = minEigEuler(k);
                rows(idx).min_eig_midpoint = minEigMid(k);
                rows(idx).time_algorithm1 = tEuler(k);
                rows(idx).time_midpoint = tMid(k);
            end

            orderEuler = log(errEuler(1:end-1) ./ errEuler(2:end)) / log(2);
            orderMid = log(errMid(1:end-1) ./ errMid(2:end)) / log(2);
            sidx = sidx + 1;
            summaryRows(sidx).m = m;
            summaryRows(sidx).seed = seed;
            summaryRows(sidx).scale = scale;
            summaryRows(sidx).coarse_improvement = errEuler(1) / errMid(1);
            summaryRows(sidx).fine_improvement = errEuler(end) / errMid(end);
            summaryRows(sidx).final_error_algorithm1 = errEuler(end);
            summaryRows(sidx).final_error_midpoint = errMid(end);
            summaryRows(sidx).final_order_algorithm1 = orderEuler(end);
            summaryRows(sidx).final_order_midpoint = orderMid(end);
            summaryRows(sidx).min_eig_midpoint = min(minEigMid);
            summaryRows(sidx).time_ratio_fine = tMid(end) / tEuler(end);
        end
    end
end

Traw = struct2table(rows);
Tsummary = struct2table(summaryRows);
writetable(Traw, fullfile(tmpDir, 'midpoint_sweep_raw.csv'));
writetable(Tsummary, fullfile(tmpDir, 'midpoint_sweep_summary.csv'));

fprintf('\nOverall summary across %d test cases:\n', height(Tsummary));
print_stats('fine improvement', Tsummary.fine_improvement);
print_stats('midpoint final order', Tsummary.final_order_midpoint);
print_stats('algorithm1 final order', Tsummary.final_order_algorithm1);
print_stats('midpoint min eigenvalue', Tsummary.min_eig_midpoint);
print_stats('fine time ratio midpoint/alg1', Tsummary.time_ratio_fine);

fprintf('\nSummary by matrix size:\n');
for im = 1:numel(mvals)
    mask = Tsummary.m == mvals(im);
    fprintf('  m=%d: median improvement %.1f x, median midpoint order %.3f, median time ratio %.2f\n', ...
        mvals(im), median(Tsummary.fine_improvement(mask)), ...
        median(Tsummary.final_order_midpoint(mask)), ...
        median(Tsummary.time_ratio_fine(mask)));
end

fprintf('\nSummary by Pi scale:\n');
for a = 1:numel(scales)
    mask = abs(Tsummary.scale - scales(a)) < 10 * eps(scales(a) + 1);
    fprintf('  scale=%.2g: median improvement %.1f x, median midpoint order %.3f\n', ...
        scales(a), median(Tsummary.fine_improvement(mask)), ...
        median(Tsummary.final_order_midpoint(mask)));
end

fig = figure('Visible', 'off');
tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
boxchart(categorical(Tsummary.m), log10(Tsummary.fine_improvement));
grid on;
xlabel('matrix size m');
ylabel('log10 improvement');

nexttile;
boxchart(categorical(Tsummary.scale), Tsummary.final_order_midpoint);
hold on;
yline(2, 'k:', 'LineWidth', 1.1);
grid on;
xlabel('\Pi scale');
ylabel('midpoint observed order');

nexttile;
scatter(Tsummary.final_error_algorithm1, Tsummary.final_error_midpoint, 36, ...
    Tsummary.m, 'filled');
set(gca, 'XScale', 'log', 'YScale', 'log');
hold on;
lims = [min([Tsummary.final_error_algorithm1; Tsummary.final_error_midpoint]), ...
    max([Tsummary.final_error_algorithm1; Tsummary.final_error_midpoint])];
loglog(lims, lims, 'k--', 'LineWidth', 1.1);
grid on;
xlabel('Algorithm 1 error');
ylabel('Midpoint error');
colorbar;

apply_figure_style(fig, 'three-panel');
exportgraphics(fig, fullfile(tmpDir, 'midpoint_sweep_summary.png'), 'Resolution', 220);
exportgraphics(fig, fullfile(tmpDir, 'midpoint_sweep_summary.pdf'), 'ContentType', 'vector');
close(fig);
end

function print_stats(name, x)
fprintf('  %s: min %.4g, median %.4g, max %.4g\n', ...
    name, min(x), median(x), max(x));
end
