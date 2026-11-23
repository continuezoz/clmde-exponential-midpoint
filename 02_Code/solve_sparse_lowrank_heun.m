function out = solve_sparse_lowrank_heun(prob, T, h, opts)
%SOLVE_SPARSE_LOWRANK_HEUN Sparse factor-only family-(5.3) c2=1 solve.
%   Implements the c2=1 member of Hochbruck--Ostermann (2005) family (5.3),
%   with b1(z) = phi1(z) - phi2(z) and b2(z) = phi2(z), in positive-weight
%   open-Gauss factored form while reusing constant-forcing and left-stage
%   trajectory blocks across the predictor and full step.

if nargin < 4
    opts = struct();
end
[prob, ~, h, M, opts, Bt] = sparse_solver_prepare( ...
    prob, T, h, opts, 'solve_sparse_lowrank_heun');

[nodes, weights] = positive_gauss_quadrature(h, opts.quadOrder);
nQuad = numel(nodes);
wLeft = weights .* (nodes / h);
wRight = weights .* (1 - nodes / h);

Z = prob.P0fac(:);
ranks = zeros(M + 1, prob.N);
predRanks = zeros(M, prob.N);
predPreCols = zeros(M, prob.N);
fullPreCols = zeros(M, prob.N);
defects = zeros(M, prob.N);
predDefects = zeros(M, prob.N);
for i = 1:prob.N
    ranks(1, i) = size(Z{i}, 2);
end

actionMatvecs = 0;
actionMaxBasis = 0;
finalTarget = cell(prob.N, 1);

% Precompute time-invariant forcing quadrature blocks once (b1 + b2 = phi1).
WG_full = cell(prob.N, 1);
for i = 1:prob.N
    [qBlocks, qStats] = sparse_factor_trajectory_action( ...
        Bt{i}, nodes, prob.Qfac{i}, opts.action);
    actionMatvecs = actionMatvecs + qStats.matvecs;
    actionMaxBasis = max(actionMaxBasis, qStats.maxBasis);

    qFullCell = cell(1, nQuad);
    for q = 1:nQuad
        qFullCell{q} = sqrt(weights(q)) * qBlocks{q};
    end
    WG_full{i} = [qFullCell{:}];
end

preTolOld = 0.01 * min(opts.relTolHalf, opts.relTol);
for n = 1:M
    Zold = Z;
    Zpred = cell(prob.N, 1);
    ZoldFull = cell(prob.N, 1);
    cOldBlocksAll = cell(prob.N, 1);
    for i = 1:prob.N
        [zBlocks, zStats] = sparse_factor_trajectory_action( ...
            Bt{i}, h, Zold{i}, opts.action);
        actionMatvecs = actionMatvecs + zStats.matvecs;
        actionMaxBasis = max(actionMaxBasis, zStats.maxBasis);
        ZoldFull{i} = zBlocks{1};

        coupSourceOld = sparse_coupling_factor(prob, Zold, i, preTolOld);
        [cOldBlocks, cStats] = sparse_factor_trajectory_action( ...
            Bt{i}, nodes, coupSourceOld, opts.action);
        actionMatvecs = actionMatvecs + cStats.matvecs;
        actionMaxBasis = max(actionMaxBasis, cStats.maxBasis);
        cOldBlocksAll{i} = cOldBlocks;

        cPredQuad = cell(1, nQuad);
        for q = 1:nQuad
            cPredQuad{q} = sqrt(weights(q)) * cOldBlocks{q};
        end
        targetPred = [ZoldFull{i}, WG_full{i}, cPredQuad{:}];
        predPreCols(n, i) = size(targetPred, 2);
        [Zpred{i}, predRanks(n, i), predDefects(n, i)] = ...
            compress_factor(targetPred, 0, opts.relTolHalf);
    end

    Znew = cell(prob.N, 1);
    for i = 1:prob.N
        coupSourcePred = sparse_coupling_factor( ...
            prob, Zpred, i, 0.01 * opts.relTol);
        [cPredBlocks, cStats] = sparse_factor_trajectory_action( ...
            Bt{i}, nodes, coupSourcePred, opts.action);
        actionMatvecs = actionMatvecs + cStats.matvecs;
        actionMaxBasis = max(actionMaxBasis, cStats.maxBasis);

        cOldBlocks = cOldBlocksAll{i};
        cLeftQuad = cell(1, nQuad);
        cRightQuad = cell(1, nQuad);
        for q = 1:nQuad
            cLeftQuad{q} = sqrt(wLeft(q)) * cOldBlocks{q};
            cRightQuad{q} = sqrt(wRight(q)) * cPredBlocks{q};
        end

        targetFull = [ZoldFull{i}, WG_full{i}, cLeftQuad{:}, cRightQuad{:}];
        fullPreCols(n, i) = size(targetFull, 2);
        [Znew{i}, ranks(n + 1, i), defects(n, i)] = ...
            compress_factor(targetFull, 0, opts.relTol);
        if n == M
            finalTarget{i} = targetFull;
        end
    end
    Z = Znew;
end

out.Z = Z;
out.h = h;
out.steps = M;
out.ranks = ranks;
out.predRanks = predRanks;
out.predPreCols = predPreCols;
out.fullPreCols = fullPreCols;
out.maxPredPreCols = max(predPreCols, [], 'all');
out.maxFullPreCols = max(fullPreCols, [], 'all');
out.maxRank = max(ranks, [], 'all');
out.maxPredRank = max(predRanks, [], 'all');
out.maxAllRank = max(out.maxRank, out.maxPredRank);
out.defects = defects;
out.predDefects = predDefects;
out.actionMatvecs = actionMatvecs;
out.actionMaxBasis = actionMaxBasis;
out.finalUpdateResidual = sparse_combined_residual(Z, finalTarget);
end
