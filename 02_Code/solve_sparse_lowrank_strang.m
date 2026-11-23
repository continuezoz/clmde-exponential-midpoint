function out = solve_sparse_lowrank_strang(prob, T, h, variant, opts)
%SOLVE_SPARSE_LOWRANK_STRANG Sparse factor-only Strang splitting (KDK or DKD).
%   OUT = SOLVE_SPARSE_LOWRANK_STRANG(PROB, T, H, VARIANT, OPTS) integrates
%   the coupled Lyapunov equation in square-root factor form using the
%   symmetric Strang composition of the local affine flow and the coupling
%   flow exp(t*K). VARIANT must be 'kdk' or 'dkd'.

if nargin < 4 || isempty(variant)
    variant = 'kdk';
end
if nargin < 5
    opts = struct();
end

variant = lower(strip(string(variant)));
if ~isscalar(variant) || ~ismember(variant, ["kdk", "dkd"])
    error('solve_sparse_lowrank_strang:Variant', ...
        'variant must be ''kdk'' or ''dkd''.');
end

[prob, ~, h, M, opts, Bt] = sparse_solver_prepare( ...
    prob, T, h, opts, 'solve_sparse_lowrank_strang');

Koff = prob.Pi - diag(diag(prob.Pi));
Z = prob.P0fac(:);
N = prob.N;
ranks = zeros(M + 1, N);
for i = 1:N
    ranks(1, i) = size(Z{i}, 2);
end
maxAllRank = max(ranks(1, :));
maxCouplingCols = 0;
maxCouplingInputs = 0;
actionMatvecs = 0;
actionMaxBasis = 0;
defects = zeros(M, N);

% Precompute time-invariant forcing quadrature blocks once before stepping.
[nodesFull, weightsFull] = positive_gauss_quadrature(h, opts.quadOrder);
WG_full = cell(N, 1);
if variant == "dkd"
    [nodesHalf, weightsHalf] = positive_gauss_quadrature( ...
        0.5 * h, opts.quadOrder);
    WG_half = cell(N, 1);
    allQuadTimes = [nodesHalf, nodesFull];
    nHalf = numel(nodesHalf);
    for i = 1:N
        [qBlocks, qStats] = sparse_factor_trajectory_action( ...
            Bt{i}, allQuadTimes, prob.Qfac{i}, opts.action);
        actionMatvecs = actionMatvecs + qStats.matvecs;
        actionMaxBasis = max(actionMaxBasis, qStats.maxBasis);
        WG_half{i} = assemble_weighted_blocks(qBlocks(1:nHalf), weightsHalf);
        WG_full{i} = assemble_weighted_blocks( ...
            qBlocks((nHalf + 1):end), weightsFull);
    end
else
    for i = 1:N
        [qBlocks, qStats] = sparse_factor_trajectory_action( ...
            Bt{i}, nodesFull, prob.Qfac{i}, opts.action);
        actionMatvecs = actionMatvecs + qStats.matvecs;
        actionMaxBasis = max(actionMaxBasis, qStats.maxBasis);
        WG_full{i} = assemble_weighted_blocks(qBlocks, weightsFull);
    end
end

if variant == "kdk"
    EK_half = max(expm(0.5 * h * Koff), 0);
    EK_full = max(expm(h * Koff), 0);

    % Initial half-kick (no-op when initial factors are all empty).
    [Z, cCols, cInputs, stepMaxRank] = apply_coupling_flow( ...
        Z, EK_half, opts.relTol);
    maxCouplingCols = max(maxCouplingCols, cCols);
    maxCouplingInputs = max(maxCouplingInputs, cInputs);
    maxAllRank = max(maxAllRank, stepMaxRank);

    for n = 1:M
        [Z, stepDefects, stepMaxRank, mv, mb] = apply_local_flow( ...
            Z, Bt, h, WG_full, opts);
        actionMatvecs = actionMatvecs + mv;
        actionMaxBasis = max(actionMaxBasis, mb);
        maxAllRank = max(maxAllRank, stepMaxRank);

        if n < M
            EK = EK_full;
        else
            EK = EK_half;
        end
        [Z, cCols, cInputs, stepMaxRank, kickDefects] = ...
            apply_coupling_flow(Z, EK, opts.relTol);
        maxCouplingCols = max(maxCouplingCols, cCols);
        maxCouplingInputs = max(maxCouplingInputs, cInputs);
        maxAllRank = max(maxAllRank, stepMaxRank);
        defects(n, :) = stepDefects + kickDefects;
        for i = 1:N
            ranks(n + 1, i) = size(Z{i}, 2);
        end
    end
else
    EK_full = max(expm(h * Koff), 0);

    [Z, halfDefects, stepMaxRank, mv, mb] = apply_local_flow( ...
        Z, Bt, 0.5 * h, WG_half, opts);
    actionMatvecs = actionMatvecs + mv;
    actionMaxBasis = max(actionMaxBasis, mb);
    maxAllRank = max(maxAllRank, stepMaxRank);

    for n = 1:M
        [Z, cCols, cInputs, stepMaxRank, kickDefects] = ...
            apply_coupling_flow(Z, EK_full, opts.relTol);
        maxCouplingCols = max(maxCouplingCols, cCols);
        maxCouplingInputs = max(maxCouplingInputs, cInputs);
        maxAllRank = max(maxAllRank, stepMaxRank);

        if n < M
            [Z, stepDefects, stepMaxRank, mv, mb] = apply_local_flow( ...
                Z, Bt, h, WG_full, opts);
        else
            [Z, stepDefects, stepMaxRank, mv, mb] = apply_local_flow( ...
                Z, Bt, 0.5 * h, WG_half, opts);
        end
        actionMatvecs = actionMatvecs + mv;
        actionMaxBasis = max(actionMaxBasis, mb);
        maxAllRank = max(maxAllRank, stepMaxRank);
        defects(n, :) = (n == 1) * halfDefects + kickDefects + stepDefects;
        for i = 1:N
            ranks(n + 1, i) = size(Z{i}, 2);
        end
    end
end

out.Z = Z;
out.h = h;
out.steps = M;
out.variant = char(variant);
out.ranks = ranks;
out.maxRank = max(ranks, [], 'all');
out.maxAllRank = maxAllRank;
out.maxCouplingCols = maxCouplingCols;
out.maxCouplingInputs = maxCouplingInputs;
out.defects = defects;
out.actionMatvecs = actionMatvecs;
out.actionMaxBasis = actionMaxBasis;
end

function WG = assemble_weighted_blocks(blocks, weights)
nQ = numel(weights);
weighted = cell(1, nQ);
for q = 1:nQ
    weighted{q} = sqrt(weights(q)) * blocks{q};
end
WG = [weighted{:}];
end

function [Zout, defects, maxRank, totalMv, maxBasis] = apply_local_flow( ...
    Z, Bt, duration, WG, opts)
N = numel(Z);
Zout = cell(N, 1);
defects = zeros(1, N);
maxRank = 0;
totalMv = 0;
maxBasis = 0;
for i = 1:N
    [zBlocks, zStats] = sparse_factor_trajectory_action( ...
        Bt{i}, duration, Z{i}, opts.action);
    totalMv = totalMv + zStats.matvecs;
    maxBasis = max(maxBasis, zStats.maxBasis);
    target = [zBlocks{1}, WG{i}];
    [Zout{i}, rk, defects(i)] = compress_factor(target, 0, opts.relTol);
    maxRank = max(maxRank, rk);
end
end

function [Zout, maxCols, maxInputs, maxRank, defects] = ...
    apply_coupling_flow(Z, EK, relTol)
N = numel(Z);
m = size(Z{1}, 1);
Zout = cell(N, 1);
maxCols = 0;
maxInputs = 0;
maxRank = 0;
defects = zeros(1, N);
for i = 1:N
    parts = cell(1, N);
    count = 0;
    for j = 1:N
        if EK(i, j) > 0 && ~isempty(Z{j})
            count = count + 1;
            parts{count} = sqrt(EK(i, j)) * Z{j};
        end
    end
    maxInputs = max(maxInputs, count);
    if count == 0
        Zout{i} = zeros(m, 0);
    else
        concat = [parts{1:count}];
        maxCols = max(maxCols, size(concat, 2));
        [Zout{i}, rk, defects(i)] = compress_factor(concat, 0, relTol);
        maxRank = max(maxRank, rk);
    end
end
end
