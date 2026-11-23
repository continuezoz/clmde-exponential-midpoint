function exp_lowrank_scaling(root)
%EXP_LOWRANK_SCALING Compare full-rank and low-rank cost on larger problems.

fprintf('Running low-rank scaling experiment...\n');
sizes = [20 40 80 120];
N = 3;
T = 0.3;
h = 0.01;
opts = struct('relTol', 1e-6, 'quadOrder', 3, ...
    'relTolHalf', 1e-6);

rows = struct([]);
for k = 1:numel(sizes)
    m = sizes(k);
    prob = make_genuine_lowrank_problem(m, N, 200 + m, 12, 10);
    tFullEuler = time_call(@() solve_proposed(prob, T, h));
    fullEuler = solve_proposed(prob, T, h);
    tLowEuler = time_call(@() solve_lowrank(prob, T, h, opts));
    lowEuler = solve_lowrank(prob, T, h, opts);
    tFullMidpoint = time_call(@() solve_proposed_midpoint(prob, T, h));
    fullMidpoint = solve_proposed_midpoint(prob, T, h);
    tLowMidpoint = time_call(@() solve_lowrank_midpoint(prob, T, h, opts));
    lowMidpoint = solve_lowrank_midpoint(prob, T, h, opts);

    rows(k).m = m;
    rows(k).dim = N * m * m;
    rows(k).tFullEuler = tFullEuler;
    rows(k).tLowEuler = tLowEuler;
    rows(k).tFullMidpoint = tFullMidpoint;
    rows(k).tLowMidpoint = tLowMidpoint;
    rows(k).errLowEuler = cell_error(lowEuler.P, fullEuler.P);
    rows(k).errLowMidpoint = cell_error(lowMidpoint.P, fullMidpoint.P);
    rows(k).maxRankEuler = lowEuler.maxRank;
    rows(k).maxRankMidpoint = max(lowMidpoint.maxRank, lowMidpoint.maxMidRank);
    rows(k).fullStorageMB = 8 * N * m^2 / 1024^2;
    rows(k).lowEulerStorageMB = 8 * N * m * lowEuler.maxRank / 1024^2;
    rows(k).lowMidpointStorageMB = ...
        8 * N * m * rows(k).maxRankMidpoint / 1024^2;
end

fid = fopen(fullfile(root, '03_Data', 'lowrank_scaling_table.tex'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '\\begin{tabular}{rrrrrrrr}\\toprule\n');
fprintf(fid, '$m$ & FE (s) & LR-FE (s) & FM (s) & LR-FM (s) & LR-FE err. & LR-FM err. & Max rank\\\\\\midrule\n');
for k = 1:numel(rows)
    fprintf(fid, '%d & %.3g & %.3g & %.3g & %.3g & %.2e & %.2e & %d/%d\\\\\n', ...
        rows(k).m, rows(k).tFullEuler, rows(k).tLowEuler, ...
        rows(k).tFullMidpoint, rows(k).tLowMidpoint, ...
        rows(k).errLowEuler, rows(k).errLowMidpoint, ...
        rows(k).maxRankEuler, rows(k).maxRankMidpoint);
end
fprintf(fid, '\\bottomrule\\end{tabular}\n');

fid2 = fopen(fullfile(root, '03_Data', 'lowrank_scaling_raw.csv'), 'w');
cleanup2 = onCleanup(@() fclose(fid2));
fprintf(fid2, ['m,dimension,t_full_euler,t_low_euler,t_full_midpoint,' ...
    't_low_midpoint,error_low_euler,error_low_midpoint,max_rank_euler,' ...
    'max_rank_midpoint,full_state_entry_proxy_MiB,' ...
    'low_euler_factor_entry_proxy_MiB,' ...
    'low_midpoint_factor_entry_proxy_MiB\n']);
for k = 1:numel(rows)
    fprintf(fid2, '%d,%d,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%d,%d,%.16g,%.16g,%.16g\n', ...
        rows(k).m, rows(k).dim, rows(k).tFullEuler, rows(k).tLowEuler, ...
        rows(k).tFullMidpoint, rows(k).tLowMidpoint, rows(k).errLowEuler, ...
        rows(k).errLowMidpoint, rows(k).maxRankEuler, ...
        rows(k).maxRankMidpoint, rows(k).fullStorageMB, ...
        rows(k).lowEulerStorageMB, rows(k).lowMidpointStorageMB);
end

mvals = [rows.m];
fullEulerTimes = [rows.tFullEuler];
lowEulerTimes = [rows.tLowEuler];
fullMidpointTimes = [rows.tFullMidpoint];
lowMidpointTimes = [rows.tLowMidpoint];
maxRanksEuler = [rows.maxRankEuler];
maxRanksMidpoint = [rows.maxRankMidpoint];
fullStorage = [rows.fullStorageMB];
lowEulerStorage = [rows.lowEulerStorageMB];
lowMidpointStorage = [rows.lowMidpointStorageMB];

fig = figure('Visible', 'off');
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
nexttile;
loglog(mvals, fullEulerTimes, '-o', 'LineWidth', 1.5, 'MarkerSize', 6);
hold on;
loglog(mvals, lowEulerTimes, '-s', 'LineWidth', 1.5, 'MarkerSize', 6);
loglog(mvals, fullMidpointTimes, '-d', 'LineWidth', 1.5, 'MarkerSize', 6);
loglog(mvals, lowMidpointTimes, '-^', 'LineWidth', 1.5, 'MarkerSize', 6);
grid on;
xlabel('matrix size m');
ylabel('CPU time (s)');
legend({'full Euler', 'low-rank Euler', 'full midpoint', ...
    'low-rank midpoint'}, 'Location', 'northwest', 'FontSize', 7);

nexttile;
yyaxis left;
loglog(mvals, fullStorage, '-o', 'LineWidth', 1.5, 'MarkerSize', 6);
hold on;
loglog(mvals, lowEulerStorage, '-s', 'LineWidth', 1.5, 'MarkerSize', 6);
loglog(mvals, lowMidpointStorage, '-^', 'LineWidth', 1.5, 'MarkerSize', 6);
ylabel('state entry-count proxy (MiB)');
yyaxis right;
plot(mvals, maxRanksEuler, '--s', 'LineWidth', 1.3, 'MarkerSize', 6);
hold on;
plot(mvals, maxRanksMidpoint, '--^', 'LineWidth', 1.3, 'MarkerSize', 6);
ylabel('maximum rank');
grid on;
xlabel('matrix size m');
legend({'full-state entries', 'LR Euler factor entries', ...
    'LR midpoint factor entries', ...
    'Euler rank', 'midpoint rank'}, 'Location', 'northwest', 'FontSize', 7);
apply_figure_style(fig, 'two-square');
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'lowrank_scaling.pdf'), ...
    'ContentType', 'vector');
close(fig);
end
