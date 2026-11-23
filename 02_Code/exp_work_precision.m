function exp_work_precision(root, m)
%EXP_WORK_PRECISION Work-precision comparison for full-rank solvers.

fprintf('Running work-precision experiment...\n');

if nargin < 2 || isempty(m)
    m = 20;
end
N = 3;
T = 0.4;
seed = 100 + m;
prob = make_problem(m, N, seed);
ref = solve_vectorized_expm(prob, T);

hs = [0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125];
rtols = [1e-1, 5e-2, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8];

rows = struct([]);
idx = 0;

for k = 1:numel(hs)
    h = hs(k);
    t = time_call(@() solve_proposed(prob, T, h));
    sol = solve_proposed(prob, T, h);
    idx = idx + 1;
    rows(idx).method = "Proposed";
    rows(idx).parameter = h;
    rows(idx).cpu = t;
    rows(idx).error = cell_error(sol.P, ref.P);
    rows(idx).steps = sol.steps;
end

for k = 1:numel(rtols)
    relTol = rtols(k);
    absTol = relTol * 1e-2;
    t = time_call(@() solve_ode15s_vec(prob, T, relTol, absTol));
    sol = solve_ode15s_vec(prob, T, relTol, absTol);
    idx = idx + 1;
    rows(idx).method = "ode15s";
    rows(idx).parameter = relTol;
    rows(idx).cpu = t;
    rows(idx).error = cell_error(sol.P, ref.P);
    rows(idx).steps = NaN;
end

rawName = sprintf('work_precision_m%d_raw.csv', m);
figName = sprintf('work_precision_m%d.pdf', m);

fid = fopen(fullfile(root, '03_Data', rawName), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, 'method,parameter,cpu,error,steps\n');
for k = 1:numel(rows)
    fprintf(fid, '%s,%.16g,%.16g,%.16g,%.16g\n', ...
        rows(k).method, rows(k).parameter, rows(k).cpu, rows(k).error, rows(k).steps);
end

isProp = [rows.method] == "Proposed";
isOde = [rows.method] == "ode15s";

fig = figure('Visible', 'off');
loglog([rows(isProp).cpu], [rows(isProp).error], '-o', ...
    'LineWidth', 1.5, 'MarkerSize', 6);
hold on;
loglog([rows(isOde).cpu], [rows(isOde).error], '-^', ...
    'LineWidth', 1.5, 'MarkerSize', 6);
xvals = [rows.cpu];
xlim([min(xvals) / 1.5, max(xvals) * 8]);
grid on;
xlabel('CPU time (s)');
ylabel('relative error');
legend({'Proposed', 'ode15s'}, 'Location', 'southeast', 'FontSize', 8);
apply_figure_style(fig, 'single');
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', figName), ...
    'ContentType', 'vector');
close(fig);
end
