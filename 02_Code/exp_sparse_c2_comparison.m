function Tbl = exp_sparse_c2_comparison(root)
%EXP_SPARSE_C2_COMPARISON Compare midpoint (5.4, c2=1/2) vs. Heun (5.3, c2=1).
%   Verifies second-order convergence and PSD preservation of the sparse
%   low-rank family-(5.3) c2=1 solver, then benchmarks both unconditional-PSD
%   second-order exponential Runge-Kutta schemes on existing 1D (m=500) and
%   2D (m=900) sparse nonnormal problems under a common 1e-4 target.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
root = string(root);
fprintf('Running c2=1/2 (family 5.4) vs. c2=1 (family 5.3) comparison...\n');

%% 1. Built-in order-2 and PSD verification on a nonnormal m=6, N=2 problem
rng(23);
verProb = struct('m', 6, 'N', 2, 'Pi', [-0.6, 0.6; 0.4, -0.4]);
verProb.A = cell(2, 1);
verProb.Qfac = cell(2, 1);
verProb.Q = cell(2, 1);
verProb.P0fac = cell(2, 1);
verProb.P0 = cell(2, 1);
for i = 1:2
    J = -2 * eye(6) + diag(1.4 * ones(5, 1), 1) + 0.1 * randn(6);
    verProb.A{i} = sparse(J - 0.5 * i * eye(6));
    verProb.Qfac{i} = randn(6, 2);
    verProb.Q{i} = verProb.Qfac{i} * verProb.Qfac{i}';
    verProb.P0fac{i} = zeros(6, 0);
    verProb.P0{i} = zeros(6);
end
Tver = 0.4;
refVer = solve_vectorized_expm(verProb, Tver);
verOpts = struct('relTol', 1e-12, 'relTolHalf', 1e-12, 'quadOrder', 3, ...
    'action', struct('tol', 1e-12, 'krylovDim', 6, 'initialSteps', 1, 'maxReject', 100));
verSteps = [8, 16, 32];
verErr = zeros(size(verSteps));
for k = 1:numel(verSteps)
    h = Tver / verSteps(k);
    outH = solve_sparse_lowrank_heun(verProb, Tver, h, verOpts);
    Pcells = factors_to_cells(outH.Z);
    minEig = min_cell_eig(Pcells);
    assert(minEig >= -1e-14, 'PSD violated: minEig = %.3e', minEig);
    verErr(k) = cell_error(Pcells, refVer.P);
end
verOrders = log2(verErr(1:end-1) ./ verErr(2:end));
assert(all(verOrders >= 1.9 & verOrders <= 2.15), ...
    'Family (5.3) c2=1 order check failed: %s', mat2str(verOrders));
fprintf('  Verification passed (orders: %.3f, %.3f; err@32=%.2e).\n', ...
    verOrders(1), verOrders(2), verErr(end));

rows = {};

%% 2. Case A: 1D sparse nonnormal (Table 1 benchmark, m=500, N=3, T=0.08)
mA = 500;
NA = 3;
TA = 0.08;
probA = make_sparse_nonnormal_problem(mA, NA, 6, 1, 1, false);
refPathA = fullfile(root, '03_Data', 'sparse_cases', 'reference_m500_d1.mat');
cachedA = load(refPathA, 'reference');
refA = cachedA.reference;
stepsA = [2, 3, 4, 5, 6, 8];
for steps = stepsA
    h = TA / steps;
    optsA = struct('relTol', 1e-10, 'relTolHalf', 1e-10, 'quadOrder', 3, ...
        'action', struct('tol', min(1e-10, h^3), 'krylovDim', 30, ...
        'initialSteps', 1, 'maxReject', 150));

    [tM, outM, tH, outH] = time_interleaved_pair( ...
        @() solve_sparse_lowrank_midpoint(probA, TA, h, optsA), ...
        @() solve_sparse_lowrank_heun(probA, TA, h, optsA), 5);
    errM = factor_vs_dense_error(outM.Z, refA.P);
    rows{end + 1} = make_row("1D_m500", mA, NA, TA, "midpoint_c2_0p5", ...
        steps, h, tM, errM, outM.maxAllRank, outM.maxHalfPreCols, ...
        outM.maxFullPreCols, outM.actionMatvecs); %#ok<AGROW>

    errH = factor_vs_dense_error(outH.Z, refA.P);
    rows{end + 1} = make_row("1D_m500", mA, NA, TA, "heun53_c2_1p0", ...
        steps, h, tH, errH, outH.maxAllRank, outH.maxPredPreCols, ...
        outH.maxFullPreCols, outH.actionMatvecs); %#ok<AGROW>

    fprintf('  [Case A 1D m=500] steps=%d (h=%.4g): c2=1/2 %.3fs err=%.2e preCols=%d mv=%d | c2=1 %.3fs err=%.2e preCols=%d mv=%d\n', ...
        steps, h, tM.median, errM, outM.maxFullPreCols, outM.actionMatvecs, ...
        tH.median, errH, outH.maxFullPreCols, outH.actionMatvecs);
end

%% 3. Case B: 2D six-mode sparse nonnormal (Table 2 benchmark, nx=30, m=900, N=6, T=0.08)
nxB = 30;
mB = nxB^2;
NB = 6;
TB = 0.08;
probB = make_sparse_2d_multimode_problem(nxB, NB, false);
probBFull = make_sparse_2d_multimode_problem(nxB, NB, true);
refOptsB = struct('tol', 1e-10, 'krylovDim', 35, 'initialSteps', 1, 'maxReject', 100);
refB = solve_matrixfree_expm_action(probBFull, TB, refOptsB);
stepsB = [3, 4, 5, 6, 8];
for steps = stepsB
    h = TB / steps;
    optsB = struct('relTol', 1e-6, 'relTolHalf', 1e-5, 'quadOrder', 3, ...
        'action', struct('tol', 1e-7, 'krylovDim', 25, ...
        'initialSteps', 1, 'maxReject', 100));

    [tM, outM, tH, outH] = time_interleaved_pair( ...
        @() solve_sparse_lowrank_midpoint(probB, TB, h, optsB), ...
        @() solve_sparse_lowrank_heun(probB, TB, h, optsB), 5);
    errM = factor_vs_dense_error(outM.Z, refB.P);
    rows{end + 1} = make_row("2D_m900", mB, NB, TB, "midpoint_c2_0p5", ...
        steps, h, tM, errM, outM.maxAllRank, outM.maxHalfPreCols, ...
        outM.maxFullPreCols, outM.actionMatvecs); %#ok<AGROW>

    errH = factor_vs_dense_error(outH.Z, refB.P);
    rows{end + 1} = make_row("2D_m900", mB, NB, TB, "heun53_c2_1p0", ...
        steps, h, tH, errH, outH.maxAllRank, outH.maxPredPreCols, ...
        outH.maxFullPreCols, outH.actionMatvecs); %#ok<AGROW>

    fprintf('  [Case B 2D m=900] steps=%d (h=%.4g): c2=1/2 %.3fs err=%.2e preCols=%d mv=%d | c2=1 %.3fs err=%.2e preCols=%d mv=%d\n', ...
        steps, h, tM.median, errM, outM.maxFullPreCols, outM.actionMatvecs, ...
        tH.median, errH, outH.maxFullPreCols, outH.actionMatvecs);
end

Tbl = struct2table(vertcat(rows{:}));
writetable(Tbl, fullfile(root, '03_Data', 'sparse_c2_comparison.csv'));
end

function [timingA, repA, timingB, repB] = time_interleaved_pair(funA, funB, repeats)
warmA = funA(); %#ok<NASGU>
warmB = funB(); %#ok<NASGU>
clear warmA warmB;
samplesA = zeros(repeats, 1);
samplesB = zeros(repeats, 1);
outputsA = cell(repeats, 1);
outputsB = cell(repeats, 1);
for r = 1:repeats
    tId = tic;
    outputsA{r} = funA();
    samplesA(r) = toc(tId);

    tId = tic;
    outputsB{r} = funB();
    samplesB(r) = toc(tId);
end
medA = median(samplesA);
[~, idxA] = min(abs(samplesA - medA));
repA = outputsA{idxA};
timingA = struct('samples', samplesA, 'median', medA, ...
    'minimum', min(samplesA), 'maximum', max(samplesA), 'repeats', repeats);

medB = median(samplesB);
[~, idxB] = min(abs(samplesB - medB));
repB = outputsB{idxB};
timingB = struct('samples', samplesB, 'median', medB, ...
    'minimum', min(samplesB), 'maximum', max(samplesB), 'repeats', repeats);
end

function row = make_row(caseName, m, N, T, method, steps, h, timing, ...
    relErr, maxRank, stage1PreCols, fullPreCols, matvecs)
sampleStr = string(strjoin(arrayfun(@(v) sprintf('%.16g', v), ...
    timing.samples(:)', 'UniformOutput', false), ';'));
row = struct( ...
    'case_name', caseName, 'm', m, 'N', N, 'T', T, 'method', method, ...
    'steps', steps, 'h', h, 'cpu_median', timing.median, ...
    'cpu_minimum', timing.minimum, 'cpu_maximum', timing.maximum, ...
    'cpu_samples', sampleStr, 'relative_error', relErr, ...
    'meets_1e4', relErr <= 1e-4, 'max_rank', maxRank, ...
    'max_stage1_pre_cols', stage1PreCols, ...
    'max_full_pre_cols', fullPreCols, 'lr_matvecs', matvecs);
end

function relerr = factor_vs_dense_error(Z, Pref)
num2 = 0;
den2 = 0;
for i = 1:numel(Z)
    diffMat = Z{i} * Z{i}' - Pref{i};
    num2 = num2 + norm(diffMat, 'fro')^2;
    den2 = den2 + norm(Pref{i}, 'fro')^2;
end
relerr = sqrt(num2 / max(den2, realmin));
end
