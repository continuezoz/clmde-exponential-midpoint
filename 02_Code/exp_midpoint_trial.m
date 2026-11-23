function exp_midpoint_trial(root)
%EXP_MIDPOINT_TRIAL Compare left-freezing and midpoint-freezing updates.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
tmpDir = fullfile(root, 'tmp');
if ~exist(tmpDir, 'dir')
    mkdir(tmpDir);
end

fprintf('Running midpoint-freezing trial experiment...\n');
base = make_problem(5, 3, 11);
T = 0.6;
steps = [8 16 32 64 128 256 512];
hlist = T ./ steps;
scales = [0.5 1 2];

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

fid = fopen(fullfile(tmpDir, 'midpoint_trial.csv'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, 'scale,steps,h,error_algorithm1,error_midpoint,min_eig_midpoint\n');
for a = 1:numel(scales)
    for k = 1:numel(hlist)
        fprintf(fid, '%.16g,%d,%.16g,%.16g,%.16g,%.16g\n', ...
            scales(a), steps(k), hlist(k), errEuler(a, k), ...
            errMid(a, k), minEigMid(a, k));
    end
end

fprintf('\nScale Pi = 1 comparison:\n');
fprintf('%8s %12s %14s %14s %10s %10s\n', ...
    'steps', 'h', 'Alg1 err', 'Mid err', 'Alg1 ord', 'Mid ord');
for k = 1:numel(hlist)
    if k == 1
        fprintf('%8d %12.4g %14.4e %14.4e %10s %10s\n', ...
            steps(k), hlist(k), errEuler(baseIdx, k), errMid(baseIdx, k), ...
            '--', '--');
    else
        fprintf('%8d %12.4g %14.4e %14.4e %10.3f %10.3f\n', ...
            steps(k), hlist(k), errEuler(baseIdx, k), errMid(baseIdx, k), ...
            orderEuler(k - 1), orderMid(k - 1));
    end
end
fprintf('\nFinal-step improvement factors at scale Pi = 1:\n');
fprintf('coarsest: %.2f x, finest: %.2f x\n', ...
    errEuler(baseIdx, 1) / errMid(baseIdx, 1), ...
    errEuler(baseIdx, end) / errMid(baseIdx, end));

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
legend({'Algorithm 1', 'Midpoint trial', 'slope 1', 'slope 2'}, ...
    'Location', 'southeast', 'FontSize', 8);

nexttile;
semilogx(steps(2:end), orderEuler, '-o', 'LineWidth', 1.4, 'MarkerSize', 6);
hold on;
semilogx(steps(2:end), orderMid, '-s', 'LineWidth', 1.4, 'MarkerSize', 6);
yline(1, 'k--', 'LineWidth', 1.1);
yline(2, 'k:', 'LineWidth', 1.1);
grid on;
xlabel('number of steps');
ylabel('observed order');
legend({'Algorithm 1', 'Midpoint trial', 'order 1', 'order 2'}, ...
    'Location', 'southeast', 'FontSize', 8);
ylim([0.8, 2.3]);

apply_figure_style(fig, 'two-square');
exportgraphics(fig, fullfile(tmpDir, 'midpoint_trial.pdf'), ...
    'ContentType', 'vector');
exportgraphics(fig, fullfile(tmpDir, 'midpoint_trial.png'), ...
    'Resolution', 200);
close(fig);
end
