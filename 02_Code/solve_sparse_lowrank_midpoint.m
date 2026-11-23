function out = solve_sparse_lowrank_midpoint(prob, T, h, opts)
%SOLVE_SPARSE_LOWRANK_MIDPOINT Sparse factor-only exponential midpoint solve.

if nargin < 4
    opts = struct();
end
[prob, ~, h, M, opts, Bt] = sparse_solver_prepare( ...
    prob, T, h, opts, 'solve_sparse_lowrank_midpoint');

[nodes, weights] = positive_gauss_quadrature(h, opts.quadOrder);
[nodesHalf, weightsHalf] = positive_gauss_quadrature( ...
    0.5 * h, opts.quadOrder);

Z = prob.P0fac(:);
ranks = zeros(M + 1, prob.N);
midRanks = zeros(M, prob.N);
halfPreCols = zeros(M, prob.N);
fullPreCols = zeros(M, prob.N);
defects = zeros(M, prob.N);
halfDefects = zeros(M, prob.N);
for i = 1:prob.N
    ranks(1, i) = size(Z{i}, 2);
end

actionMatvecs = 0;
actionMaxBasis = 0;
finalTarget = cell(prob.N, 1);

% Precompute time-invariant forcing quadrature blocks in one trajectory per mode.
WG_half = cell(prob.N, 1);
WG_full = cell(prob.N, 1);
allQuadTimes = [nodesHalf, nodes];
nHalf = numel(nodesHalf);
for i = 1:prob.N
    [qBlocks, qStats] = sparse_factor_trajectory_action( ...
        Bt{i}, allQuadTimes, prob.Qfac{i}, opts.action);
    actionMatvecs = actionMatvecs + qStats.matvecs;
    actionMaxBasis = max(actionMaxBasis, qStats.maxBasis);

    qHalfCell = cell(1, nHalf);
    for q = 1:nHalf
        qHalfCell{q} = sqrt(weightsHalf(q)) * qBlocks{q};
    end
    WG_half{i} = [qHalfCell{:}];

    qFullCell = cell(1, numel(nodes));
    for q = 1:numel(nodes)
        qFullCell{q} = sqrt(weights(q)) * qBlocks{nHalf + q};
    end
    WG_full{i} = [qFullCell{:}];
end

stateTimes = [0.5 * h, h];
for n = 1:M
    Zold = Z;
    Zmid = cell(prob.N, 1);
    ZoldFull = cell(prob.N, 1);
    for i = 1:prob.N
        % Propagate homogeneous factor along [0.5*h, h] in one trajectory.
        [zBlocks, zStats] = sparse_factor_trajectory_action( ...
            Bt{i}, stateTimes, Zold{i}, opts.action);
        actionMatvecs = actionMatvecs + zStats.matvecs;
        actionMaxBasis = max(actionMaxBasis, zStats.maxBasis);
        ZoldHalf = zBlocks{1};
        ZoldFull{i} = zBlocks{2};

        coupSource = sparse_coupling_factor( ...
            prob, Zold, i, 0.01 * opts.relTolHalf);
        [cHalfBlocks, cStats] = sparse_factor_trajectory_action( ...
            Bt{i}, nodesHalf, coupSource, opts.action);
        actionMatvecs = actionMatvecs + cStats.matvecs;
        actionMaxBasis = max(actionMaxBasis, cStats.maxBasis);
        for q = 1:nHalf
            cHalfBlocks{q} = sqrt(weightsHalf(q)) * cHalfBlocks{q};
        end

        targetHalf = [ZoldHalf, WG_half{i}, cHalfBlocks{:}];
        halfPreCols(n, i) = size(targetHalf, 2);
        [Zmid{i}, midRanks(n, i), halfDefects(n, i)] = ...
            compress_factor(targetHalf, 0, opts.relTolHalf);
    end

    Znew = cell(prob.N, 1);
    for i = 1:prob.N
        coupSource = sparse_coupling_factor(prob, Zmid, i, 0.01 * opts.relTol);
        [cFullBlocks, cStats] = sparse_factor_trajectory_action( ...
            Bt{i}, nodes, coupSource, opts.action);
        actionMatvecs = actionMatvecs + cStats.matvecs;
        actionMaxBasis = max(actionMaxBasis, cStats.maxBasis);
        for q = 1:numel(nodes)
            cFullBlocks{q} = sqrt(weights(q)) * cFullBlocks{q};
        end

        target = [ZoldFull{i}, WG_full{i}, cFullBlocks{:}];
        fullPreCols(n, i) = size(target, 2);
        [Znew{i}, ranks(n + 1, i), defects(n, i)] = ...
            compress_factor(target, 0, opts.relTol);
        if n == M
            finalTarget{i} = target;
        end
    end
    Z = Znew;
end

out.Z = Z;
out.h = h;
out.steps = M;
out.ranks = ranks;
out.midRanks = midRanks;
out.halfPreCols = halfPreCols;
out.fullPreCols = fullPreCols;
out.maxHalfPreCols = max(halfPreCols, [], 'all');
out.maxFullPreCols = max(fullPreCols, [], 'all');
out.maxRank = max(ranks, [], 'all');
out.maxMidRank = max(midRanks, [], 'all');
out.maxAllRank = max(out.maxRank, out.maxMidRank);
out.defects = defects;
out.halfDefects = halfDefects;
out.actionMatvecs = actionMatvecs;
out.actionMaxBasis = actionMaxBasis;
out.finalUpdateResidual = sparse_combined_residual(Z, finalTarget);
end
