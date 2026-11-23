function exp_lowrank_midpoint_trial(root)
%EXP_LOWRANK_MIDPOINT_TRIAL Experimental low-rank midpoint comparison.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
tmpDir = fullfile(root, 'tmp');
if ~exist(tmpDir, 'dir')
    mkdir(tmpDir);
end

fprintf('Running low-rank midpoint trial...\n');
prob = make_lowrank_problem(50, 3, 77, 18, 14);
T = 0.5;
steps = [8 16 32 64 128];
hlist = T ./ steps;

fprintf('  computing full-rank midpoint reference...\n');
ref = solve_proposed_midpoint(prob, T, T / 1024);

errEuler = zeros(numel(hlist), 1);
errMidTight = zeros(numel(hlist), 1);
errMidScaled = zeros(numel(hlist), 1);
rankEuler = zeros(numel(hlist), 1);
rankMidTight = zeros(numel(hlist), 1);
rankMidScaled = zeros(numel(hlist), 1);
minEigEuler = zeros(numel(hlist), 1);
minEigMidTight = zeros(numel(hlist), 1);
minEigMidScaled = zeros(numel(hlist), 1);
timeEuler = zeros(numel(hlist), 1);
timeMidTight = zeros(numel(hlist), 1);
timeMidScaled = zeros(numel(hlist), 1);

for k = 1:numel(hlist)
    h = hlist(k);
    optsEuler = struct('relTol', 1e-12, 'quadOrder', 3);
    optsMidTight = struct('relTol', 1e-12, 'quadOrder', 3);
    optsMidScaled = struct('relTol', 0.1 * h^3, ...
        'relTolHalf', 0.1 * h^3, 'quadOrder', 3);

    timerVal = tic;
    solEuler = solve_lowrank(prob, T, h, optsEuler);
    timeEuler(k) = toc(timerVal);

    timerVal = tic;
    solMidTight = solve_lowrank_midpoint(prob, T, h, optsMidTight);
    timeMidTight(k) = toc(timerVal);

    timerVal = tic;
    solMidScaled = solve_lowrank_midpoint(prob, T, h, optsMidScaled);
    timeMidScaled(k) = toc(timerVal);

    errEuler(k) = cell_error(solEuler.P, ref.P);
    errMidTight(k) = cell_error(solMidTight.P, ref.P);
    errMidScaled(k) = cell_error(solMidScaled.P, ref.P);
    rankEuler(k) = solEuler.maxRank;
    rankMidTight(k) = solMidTight.maxRank;
    rankMidScaled(k) = solMidScaled.maxRank;
    minEigEuler(k) = min(solEuler.minEig);
    minEigMidTight(k) = min(solMidTight.minEig);
    minEigMidScaled(k) = min(solMidScaled.minEig);

    fprintf('  steps=%d: Euler %.3e, midpoint tight %.3e, midpoint scaled %.3e\n', ...
        steps(k), errEuler(k), errMidTight(k), errMidScaled(k));
end

orderEuler = observed_order(errEuler);
orderMidTight = observed_order(errMidTight);
orderMidScaled = observed_order(errMidScaled);

Traw = table(steps(:), hlist(:), errEuler, errMidTight, errMidScaled, ...
    [NaN; orderEuler(:)], [NaN; orderMidTight(:)], [NaN; orderMidScaled(:)], ...
    rankEuler, rankMidTight, rankMidScaled, ...
    minEigEuler, minEigMidTight, minEigMidScaled, ...
    timeEuler, timeMidTight, timeMidScaled, ...
    'VariableNames', {'steps', 'h', ...
    'error_euler', 'error_midpoint_tight', 'error_midpoint_scaled', ...
    'order_euler', 'order_midpoint_tight', 'order_midpoint_scaled', ...
    'rank_euler', 'rank_midpoint_tight', 'rank_midpoint_scaled', ...
    'min_eig_euler', 'min_eig_midpoint_tight', 'min_eig_midpoint_scaled', ...
    'time_euler', 'time_midpoint_tight', 'time_midpoint_scaled'});
writetable(Traw, fullfile(tmpDir, 'lowrank_midpoint_trial.csv'));

fprintf('\nLow-rank midpoint trial summary:\n');
disp(Traw(:, {'steps', 'error_euler', 'error_midpoint_tight', ...
    'error_midpoint_scaled', 'order_euler', 'order_midpoint_tight', ...
    'order_midpoint_scaled', 'rank_euler', 'rank_midpoint_tight', ...
    'rank_midpoint_scaled'}));
fprintf('Finest-step improvement over Euler: tight %.1f x, scaled %.1f x\n', ...
    errEuler(end) / errMidTight(end), errEuler(end) / errMidScaled(end));

fig = figure('Visible', 'off');
tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile;
loglog(hlist, errEuler, '-o', 'LineWidth', 1.4, 'MarkerSize', 6);
hold on;
loglog(hlist, errMidTight, '-s', 'LineWidth', 1.4, 'MarkerSize', 6);
loglog(hlist, errMidScaled, '-d', 'LineWidth', 1.4, 'MarkerSize', 6);
ref1 = errEuler(end) / hlist(end);
ref2 = errMidTight(end) / hlist(end)^2;
loglog(hlist, ref1 * hlist, 'k--', 'LineWidth', 1.1);
loglog(hlist, ref2 * hlist.^2, 'k:', 'LineWidth', 1.1);
set(gca, 'XDir', 'reverse');
grid on;
xlabel('step size \tau');
ylabel('relative error');
legend({'Euler LR', 'midpoint tight', 'midpoint tol=0.1\tau^3', ...
    'slope 1', 'slope 2'}, 'Location', 'southeast', 'FontSize', 7);

nexttile;
semilogx(steps(2:end), orderEuler, '-o', 'LineWidth', 1.4, 'MarkerSize', 6);
hold on;
semilogx(steps(2:end), orderMidTight, '-s', 'LineWidth', 1.4, 'MarkerSize', 6);
semilogx(steps(2:end), orderMidScaled, '-d', 'LineWidth', 1.4, 'MarkerSize', 6);
yline(1, 'k--', 'LineWidth', 1.1);
yline(2, 'k:', 'LineWidth', 1.1);
grid on;
xlabel('number of steps');
ylabel('observed order');
legend({'Euler LR', 'midpoint tight', 'midpoint scaled', ...
    'order 1', 'order 2'}, 'Location', 'southeast', 'FontSize', 7);
ylim([0.8, 2.3]);

nexttile;
semilogx(steps, rankEuler, '-o', 'LineWidth', 1.4, 'MarkerSize', 6);
hold on;
semilogx(steps, rankMidTight, '-s', 'LineWidth', 1.4, 'MarkerSize', 6);
semilogx(steps, rankMidScaled, '-d', 'LineWidth', 1.4, 'MarkerSize', 6);
grid on;
xlabel('number of steps');
ylabel('maximum rank');
legend({'Euler LR', 'midpoint tight', 'midpoint scaled'}, ...
    'Location', 'northwest', 'FontSize', 7);

apply_figure_style(fig, 'three-panel');
exportgraphics(fig, fullfile(tmpDir, 'lowrank_midpoint_trial.png'), 'Resolution', 220);
exportgraphics(fig, fullfile(tmpDir, 'lowrank_midpoint_trial.pdf'), 'ContentType', 'vector');
close(fig);
end

function order = observed_order(err)
order = log(err(1:end-1) ./ err(2:end)) / log(2);
end
