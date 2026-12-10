function Tbl = exp_sparse_2d_multimode(root, writeStrangPartA)
%EXP_SPARSE_2D_MULTIMODE Run 2D multi-mode sparse low-rank scaling benchmark.
%   When WRITESTRANGPARTA is true, Table 3 and Table 4 Part A are measured
%   in the same loop and share the exact midpoint timings and errors.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
if nargin < 2 || isempty(writeStrangPartA)
    writeStrangPartA = false;
end
fprintf('Running 2D multi-mode sparse nonnormal scaling benchmark...\n');

nxList = [15, 20, 30, 45, 70];
N = 6;
T = 0.08;
h = 0.016;
targetErr = 1e-4;
kdCandidates = 6:12;
lrOpts = struct('relTol', 1e-6, 'relTolHalf', 1e-5, 'quadOrder', 3, ...
    'action', struct('tol', 1e-7, 'krylovDim', 25, ...
    'initialSteps', 1, 'maxReject', 100));
strangOpts = struct('relTol', 1e-6, 'quadOrder', 3, ...
    'action', struct('tol', 1e-7, 'krylovDim', 25, ...
    'initialSteps', 1, 'maxReject', 100));
globalTol = 1e-4;
refOpts = struct('tol', 1e-10, 'krylovDim', 35, ...
    'initialSteps', 1, 'maxReject', 100);

nCases = numel(nxList);
nxCol = nxList(:);
mCol = nxCol.^2;
lrTime = zeros(nCases, 1);
lrErr = zeros(nCases, 1);
lrRank = zeros(nCases, 1);
lrRankRatio = zeros(nCases, 1);
lrMatvecs = zeros(nCases, 1);
lrMemMiB = zeros(nCases, 1);
globDim = NaN(nCases, 1);
globTime = NaN(nCases, 1);
globErr = NaN(nCases, 1);
globCalls = NaN(nCases, 1);
globMinEig = NaN(nCases, 1);
slowdown = NaN(nCases, 1);
errKind = strings(nCases, 1);
rowsStrangA = {};

for k = 1:nCases
    nx = nxList(k);
    m = nx^2;
    hasGlobal = (nx <= 30);
    prob = make_sparse_2d_multimode_problem(nx, N, false);

    [tLR, outLR] = time_call_samples( ...
        @() solve_sparse_lowrank_midpoint(prob, T, h, lrOpts), 3);
    lrTime(k) = tLR.median;
    lrRank(k) = outLR.maxAllRank;
    lrRankRatio(k) = outLR.maxAllRank / m;
    lrMatvecs(k) = outLR.actionMatvecs;
    entryCount = sum(cellfun(@numel, outLR.Z));
    lrMemMiB(k) = entryCount * 8 / (1024^2);

    if hasGlobal
        probFull = make_sparse_2d_multimode_problem(nx, N, true);
        ref = solve_matrixfree_expm_action(probFull, T, refOpts);
        lrErr(k) = factor_vs_dense_error(outLR.Z, ref.P);
        assert(lrErr(k) <= targetErr, ...
            'Low-rank error %.3e exceeds target %.3e at nx=%d.', ...
            lrErr(k), targetErr, nx);

        bestTime = Inf;
        bestKd = NaN;
        bestErr = NaN;
        bestCalls = NaN;
        bestMinEig = NaN;
        for kd = kdCandidates
            gOpts = struct('tol', globalTol, 'krylovDim', kd, ...
                'initialSteps', 1, 'maxReject', 100);
            [tCand, outCand] = time_call_samples( ...
                @() solve_matrixfree_expm_action(probFull, T, gOpts), 3);
            errCand = cell_error(outCand.P, ref.P);
            if errCand <= targetErr && tCand.median < bestTime
                bestTime = tCand.median;
                bestKd = kd;
                bestErr = errCand;
                bestCalls = outCand.stats.matvecs;
                bestMinEig = min_cell_eig(outCand.P);
            end
        end
        assert(~isnan(bestKd), ...
            'No global Arnoldi dimension in %d:%d met target %.3e at nx=%d.', ...
            kdCandidates(1), kdCandidates(end), targetErr, nx);

        globDim(k) = bestKd;
        globTime(k) = bestTime;
        globErr(k) = bestErr;
        globCalls(k) = bestCalls;
        globMinEig(k) = bestMinEig;
        slowdown(k) = globTime(k) / lrTime(k);
        errKind(k) = "global_ref";
    else
        outFine = solve_sparse_lowrank_midpoint(prob, T, 0.5 * h, lrOpts);
        lrErr(k) = factor_vs_factor_error(outLR.Z, outFine.Z);
        assert(lrErr(k) <= targetErr, ...
            'Low-rank step-refinement error %.3e exceeds target %.3e at nx=%d.', ...
            lrErr(k), targetErr, nx);
        errKind(k) = "step_refinement";
    end
    fprintf('  nx=%d (m=%d, N=%d): LR=%.3fs (err=%.2e, r=%d) | glob(dim=%g)=%.3fs (err=%.2e, slowdown=%.2fx)\n', ...
        nx, m, N, lrTime(k), lrErr(k), lrRank(k), globDim(k), globTime(k), globErr(k), slowdown(k));

    if writeStrangPartA
        strangErrKind = errKind(k);
        if ~hasGlobal
            strangErrKind = "midpoint_halfstep_ref";
        end
        rowsStrangA{end + 1} = make_strang_row_a(nx, m, N, "midpoint", h, ...
            tLR, lrErr(k), strangErrKind, lrRank(k), ...
            max_active_degree(prob.Pi), lrMatvecs(k), lrErr(k) <= targetErr); %#ok<AGROW>

        for variant = ["kdk", "dkd"]
            hCur = h;
            matchedRun = false;
            for refine = 1:3
                [tStr, outStr] = time_call_samples( ...
                    @() solve_sparse_lowrank_strang( ...
                    prob, T, hCur, char(variant), strangOpts), 3);
                if hasGlobal
                    errStr = factor_vs_dense_error(outStr.Z, ref.P);
                else
                    errStr = factor_vs_factor_error(outStr.Z, outFine.Z);
                end
                rowsStrangA{end + 1} = make_strang_row_a(nx, m, N, ...
                    "strang_" + variant, hCur, tStr, errStr, strangErrKind, ...
                    outStr.maxAllRank, outStr.maxCouplingInputs, ...
                    outStr.actionMatvecs, errStr <= targetErr); %#ok<AGROW>
                fprintf('    Strang Part A nx=%d %-4s h=%.4g: med=%.3fs, err=%.2e, r=%d, coupIn=%d, mv=%d\n', ...
                    nx, char(variant), hCur, tStr.median, errStr, ...
                    outStr.maxAllRank, outStr.maxCouplingInputs, outStr.actionMatvecs);
                if errStr <= targetErr
                    matchedRun = true;
                    break;
                end
                if ~hasGlobal
                    break;
                end
                hCur = 0.5 * hCur;
            end
            if hasGlobal && ~matchedRun
                warning('Strang %s did not reach %.1e by h=%.4g at nx=%d.', ...
                    variant, targetErr, hCur, nx);
            end
        end
    end
end

Tbl = table(nxCol, mCol, repmat(N, nCases, 1), lrTime, lrErr, errKind, ...
    lrRank, lrRankRatio, lrMatvecs, lrMemMiB, globDim, globTime, globErr, ...
    globCalls, globMinEig, slowdown, ...
    'VariableNames', {'nx', 'm', 'N', 'lr_time', 'lr_error', 'error_kind', ...
    'max_rank', 'rank_ratio', 'lr_matvecs', 'lr_mib', 'global_dim', ...
    'global_time', 'global_error', 'global_calls', 'global_min_eig', 'speedup'});
writetable(Tbl, fullfile(root, '03_Data', 'sparse_2d_multimode_raw.csv'));
write_latex_table(fullfile(root, '03_Data', 'sparse_2d_multimode_table.tex'), Tbl);
if writeStrangPartA
    tblStrangA = struct2table(vertcat(rowsStrangA{:}));
    writetable(tblStrangA, fullfile(root, '03_Data', 'sparse_2d_strang_comparison.csv'));
end
end

function d = max_active_degree(Pi)
N = size(Pi, 1);
off = Pi;
off(1:N+1:end) = 0;
d = max(sum(off > 0, 2));
end

function row = make_strang_row_a(nx, m, N, method, h, timing, relErr, ...
    errKind, maxRank, coupInputs, matvecs, meetsTarget)
row = struct( ...
    'nx', nx, 'm', m, 'N', N, 'method', method, 'h', h, ...
    'steps', round(0.08 / h), 'cpu_median', timing.median, ...
    'cpu_minimum', timing.minimum, 'cpu_maximum', timing.maximum, ...
    'relative_error', relErr, 'error_kind', errKind, ...
    'max_rank', maxRank, 'rank_ratio', maxRank / m, ...
    'max_coupling_inputs', coupInputs, 'lr_matvecs', matvecs, ...
    'meets_target', meetsTarget);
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

function relerr = factor_vs_factor_error(Z, Zref)
num2 = 0;
den2 = 0;
for i = 1:numel(Z)
    dist = factor_psd_distance(Z{i}, Zref{i});
    refNorm = norm(Zref{i}' * Zref{i}, 'fro');
    num2 = num2 + dist^2;
    den2 = den2 + refNorm^2;
end
relerr = sqrt(num2 / max(den2, realmin));
end

function write_latex_table(path, Tbl)
fid = fopen(path, 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '\\begin{tabular}{@{}rrrrrrrrr@{}}\\toprule\n');
fprintf(fid, '$m$ ($n_x^2$) & LR time & LR error & rank$/m$ & LR matvecs & global dim. & global time & global error & speedup\\\\\\midrule\n');
for k = 1:height(Tbl)
    mLabel = sprintf('%d ($%d^2$)', Tbl.m(k), Tbl.nx(k));
    errCell = fmt_sci(Tbl.lr_error(k));
    if Tbl.error_kind(k) == "step_refinement"
        errCell = [errCell, '$^{\dagger}$']; %#ok<AGROW>
    end
    fprintf(fid, '%s & %.3g & %s & %.4g & %s & %s & %s & %s & %s\\\\\n', ...
        mLabel, Tbl.lr_time(k), errCell, ...
        Tbl.rank_ratio(k), fmt_sci(Tbl.lr_matvecs(k)), ...
        fmt_int_or_dash(Tbl.global_dim(k)), ...
        fmt_float_or_dash(Tbl.global_time(k)), ...
        fmt_sci_or_dash(Tbl.global_error(k)), ...
        fmt_float_or_dash(Tbl.speedup(k)));
end
fprintf(fid, '\\bottomrule\\end{tabular}\n');
end

function s = fmt_sci(val)
valR = round(val, 3, 'significant');
e = floor(log10(abs(valR)));
m = valR / 10^e;
s = sprintf('$%.2f\\times 10^{%d}$', m, e);
end

function s = fmt_sci_or_dash(val)
if isnan(val)
    s = '--';
else
    s = fmt_sci(val);
end
end

function s = fmt_int_or_dash(val)
if isnan(val)
    s = '--';
else
    s = sprintf('%d', round(val));
end
end

function s = fmt_float_or_dash(val)
if isnan(val)
    s = '--';
else
    s = sprintf('%.3g', val);
end
end
