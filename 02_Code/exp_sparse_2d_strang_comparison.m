function [tblA, tblB] = exp_sparse_2d_strang_comparison(root)
%EXP_SPARSE_2D_STRANG_COMPARISON Compare low-rank midpoint vs. low-rank Strang.
%   Part A runs exp_sparse_2d_multimode(root, true) in the same session so
%   Table 2 and Table 3 Part A share exact midpoint timings and errors.
%   Part B tests a stiff-contrast 2D six-mode problem (fast strongly damped
%   even modes with zero source coupled to slow odd modes, T=0.4, 4*Pi)
%   that triggers Proposition 3.11 Strang order reduction in factored form.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
root = string(root);
fprintf('Running 2D six-mode low-rank Strang vs. midpoint comparison...\n');

%% Part A: Table 2 problem (mild stiffness contrast, N=6 tridiagonal chain)
exp_sparse_2d_multimode(char(root), true);
tblA = readtable(fullfile(root, "03_Data", "sparse_2d_strang_comparison.csv"), ...
    "TextType", "string");

%% Part B: Stiff-contrast 2D six-mode family (nx=20, m=400, N=6, T=0.4)
N = 6;
TB = 0.4;
nxB = 20;
mB = nxB^2;
probStiff = make_sparse_2d_multimode_problem(nxB, N, false);
probStiffFull = make_sparse_2d_multimode_problem(nxB, N, true);

PiStiff = 4 * probStiff.Pi;
probStiff.Pi = PiStiff;
probStiffFull.Pi = PiStiff;
for i = [2, 4, 6]
    probStiff.A{i} = probStiff.A{i} - 400 * speye(mB);
    probStiffFull.A{i} = probStiff.A{i};
    probStiff.Qfac{i} = zeros(mB, 0);
    probStiffFull.Qfac{i} = zeros(mB, 0);
    probStiffFull.Q{i} = zeros(mB);
end

% Compute Example 3.9 uniform sector-angle upper bound for Part B.
tanThetaMax = 0;
for i = 1:N
    nu = 0.008 + 0.003 * i;
    wx = 0.50 + 0.15 * i;
    wy = 0.40 + 0.10 * mod(i, 3);
    wbar = hypot(wx, wy);
    alpha = (0.35 + 0.05 * i) + 400 * (mod(i, 2) == 0);
    alphaTilde = alpha - 0.5 * PiStiff(i, i) - 0.05;
    tanThetaMax = max(tanThetaMax, wbar / (2 * sqrt(nu * alphaTilde)));
end
fprintf('  Part B Example 3.9 sector bound: theta <= %.2f deg\n', atand(tanThetaMax));

refOpts = struct('tol', 1e-10, 'krylovDim', 35, ...
    'initialSteps', 1, 'maxReject', 300);
refStiff = solve_matrixfree_expm_action(probStiffFull, TB, refOpts);
stepsB = [5, 10, 20, 40];
rowsB = {};
for steps = stepsB
    h = TB / steps;
    optsMidB = struct('relTol', min(1e-6, 0.01 * h^3), ...
        'relTolHalf', min(1e-5, 0.01 * h^2), 'quadOrder', 3, ...
        'action', struct('tol', min(1e-7, 0.01 * h^3), 'krylovDim', 25, ...
        'initialSteps', 1, 'maxReject', 100));
    optsStrB = struct('relTol', optsMidB.relTol, 'quadOrder', 3, ...
        'action', optsMidB.action);

    [tM, outM] = time_call_samples( ...
        @() solve_sparse_lowrank_midpoint(probStiff, TB, h, optsMidB), 3);
    errM = factor_vs_dense_error(outM.Z, refStiff.P);
    rowsB{end + 1} = make_row_b(nxB, mB, N, "midpoint", steps, h, tM, errM, ...
        outM.maxAllRank, max_active_degree(probStiff.Pi), outM.actionMatvecs); %#ok<AGROW>

    for variant = ["kdk", "dkd"]
        [tS, outS] = time_call_samples( ...
            @() solve_sparse_lowrank_strang( ...
            probStiff, TB, h, char(variant), optsStrB), 3);
        errS = factor_vs_dense_error(outS.Z, refStiff.P);
        rowsB{end + 1} = make_row_b(nxB, mB, N, "strang_" + variant, steps, h, ...
            tS, errS, outS.maxAllRank, outS.maxCouplingInputs, ...
            outS.actionMatvecs); %#ok<AGROW>
    end
    fprintf('  Part B stiff steps=%2d (h=%.4g): mid=%.2e (%.2fs, r=%d), kdk=%.2e (%.2fs, r=%d), dkd=%.2e (%.2fs, r=%d)\n', ...
        steps, h, rowsB{end - 2}.relative_error, rowsB{end - 2}.cpu_median, rowsB{end - 2}.max_rank, ...
        rowsB{end - 1}.relative_error, rowsB{end - 1}.cpu_median, rowsB{end - 1}.max_rank, ...
        rowsB{end}.relative_error, rowsB{end}.cpu_median, rowsB{end}.max_rank);
end

tblB = struct2table(vertcat(rowsB{:}));
writetable(tblB, fullfile(root, "03_Data", "sparse_2d_stiff_strang_comparison.csv"));
end

function d = max_active_degree(Pi)
N = size(Pi, 1);
off = Pi;
off(1:N+1:end) = 0;
d = max(sum(off > 0, 2));
end

function row = make_row_b(nx, m, N, method, steps, h, timing, relErr, ...
    maxRank, coupInputs, matvecs)
row = struct( ...
    'nx', nx, 'm', m, 'N', N, 'method', method, 'steps', steps, 'h', h, ...
    'cpu_median', timing.median, 'cpu_minimum', timing.minimum, ...
    'cpu_maximum', timing.maximum, 'relative_error', relErr, ...
    'max_rank', maxRank, 'max_coupling_inputs', coupInputs, ...
    'lr_matvecs', matvecs);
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
