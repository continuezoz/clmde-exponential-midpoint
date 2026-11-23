function exp_midpoint_large_pilot(root)
%EXP_MIDPOINT_LARGE_PILOT Medium-size exact-reference pilot for m=30.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
tmpDir = fullfile(root, 'tmp');
if ~exist(tmpDir, 'dir')
    mkdir(tmpDir);
end

fprintf('Running m=30 midpoint-freezing pilot...\n');
m = 30;
N = 3;
seed = 11;
scales = [0.5 1 2 4];
T = 0.6;
steps = [32 64 128];
hlist = T ./ steps;
base = make_problem(m, N, seed);

rows = struct([]);
idx = 0;
for a = 1:numel(scales)
    scale = scales(a);
    prob = base;
    prob.Pi = scale_generator(base.Pi, scale);
    fprintf('  m=%d, seed=%d, scale=%.2g: vectorized reference...\n', ...
        m, seed, scale);
    refTimer = tic;
    ref = solve_vectorized_expm(prob, T);
    refTime = toc(refTimer);

    errEuler = zeros(1, numel(hlist));
    errMid = zeros(1, numel(hlist));
    minEigMid = zeros(1, numel(hlist));
    tEuler = zeros(1, numel(hlist));
    tMid = zeros(1, numel(hlist));
    for k = 1:numel(hlist)
        timerVal = tic;
        solEuler = solve_proposed(prob, T, hlist(k));
        tEuler(k) = toc(timerVal);
        timerVal = tic;
        solMid = solve_proposed_midpoint(prob, T, hlist(k), true);
        tMid(k) = toc(timerVal);

        errEuler(k) = cell_error(solEuler.P, ref.P);
        errMid(k) = cell_error(solMid.P, ref.P);
        minEigMid(k) = min(solMid.minEig);

        idx = idx + 1;
        rows(idx).m = m;
        rows(idx).seed = seed;
        rows(idx).scale = scale;
        rows(idx).steps = steps(k);
        rows(idx).h = hlist(k);
        rows(idx).reference_time = refTime;
        rows(idx).error_algorithm1 = errEuler(k);
        rows(idx).error_midpoint = errMid(k);
        rows(idx).improvement = errEuler(k) / errMid(k);
        rows(idx).min_eig_midpoint = minEigMid(k);
        rows(idx).time_algorithm1 = tEuler(k);
        rows(idx).time_midpoint = tMid(k);
    end
    orderEuler = log(errEuler(1:end-1) ./ errEuler(2:end)) / log(2);
    orderMid = log(errMid(1:end-1) ./ errMid(2:end)) / log(2);
    fprintf('    finest improvement %.1f x, orders: alg1 %.3f, midpoint %.3f, min eig %.3e\n', ...
        errEuler(end) / errMid(end), orderEuler(end), orderMid(end), ...
        min(minEigMid));
end

Traw = struct2table(rows);
writetable(Traw, fullfile(tmpDir, 'midpoint_large_pilot_m30.csv'));

fprintf('\nm=30 pilot summary by scale:\n');
for a = 1:numel(scales)
    mask = abs(Traw.scale - scales(a)) < 10 * eps(scales(a) + 1);
    G = Traw(mask, :);
    e1 = G.error_algorithm1;
    e2 = G.error_midpoint;
    ord1 = log(e1(1:end-1) ./ e1(2:end)) / log(2);
    ord2 = log(e2(1:end-1) ./ e2(2:end)) / log(2);
    fprintf('  scale=%.2g: fine alg1 %.3e, fine midpoint %.3e, improvement %.1f x, midpoint order %.3f\n', ...
        scales(a), e1(end), e2(end), e1(end) / e2(end), ord2(end));
end
end
