function out = solve_diffusion_lowrank_midpoint_fast(prob, T, h, relTol, quadOrder)
%SOLVE_DIFFUSION_LOWRANK_MIDPOINT_FAST Factor-only exponential midpoint solve.

M = max(1, round(T / h));
h = T / M;
[nodes, weights] = positive_gauss_quadrature(h, quadOrder);
[nodesHalf, weightsHalf] = positive_gauss_quadrature(0.5 * h, quadOrder);
Z = prob.Z0(:);
ranks = zeros(M + 1, prob.N);
midRanks = zeros(M, prob.N);
defects = zeros(M, prob.N);
halfDefects = zeros(M, prob.N);
for i = 1:prob.N
    ranks(1, i) = size(Z{i}, 2);
end
finalResidual = NaN;

for n = 1:M
    Zold = Z;
    Zmid = cell(prob.N, 1);
    for i = 1:prob.N
        sourceLeft = diffusion_source_factor(prob, Zold, i);
        blocksHalf = cell(1 + numel(nodesHalf), 1);
        blocksHalf{1} = diffusion_factor_action(prob, i, 0.5 * h, Zold{i});
        for q = 1:numel(nodesHalf)
            blocksHalf{q + 1} = sqrt(weightsHalf(q)) * ...
                diffusion_factor_action(prob, i, nodesHalf(q), sourceLeft);
        end
        [Zmid{i}, midRanks(n, i), halfDefects(n, i)] = ...
            compress_factor([blocksHalf{:}], 0, relTol);
    end

    Znew = cell(prob.N, 1);
    targetLast = cell(prob.N, 1);
    for i = 1:prob.N
        sourceMid = diffusion_source_factor(prob, Zmid, i);
        blocks = cell(1 + numel(nodes), 1);
        blocks{1} = diffusion_factor_action(prob, i, h, Zold{i});
        for q = 1:numel(nodes)
            blocks{q + 1} = sqrt(weights(q)) * ...
                diffusion_factor_action(prob, i, nodes(q), sourceMid);
        end
        Zhat = [blocks{:}];
        [Znew{i}, ranks(n + 1, i), defects(n, i)] = ...
            compress_factor(Zhat, 0, relTol);
        if n == M
            targetLast{i} = Zhat;
        end
    end
    Z = Znew;
    if n == M
        finalResidual = combined_factor_residual(Z, targetLast);
    end
end

out.Z = Z;
out.h = h;
out.steps = M;
out.ranks = ranks;
out.midRanks = midRanks;
out.maxRank = max(ranks, [], 'all');
out.maxMidRank = max(midRanks, [], 'all');
out.maxAllRank = max(out.maxRank, out.maxMidRank);
out.defects = defects;
out.halfDefects = halfDefects;
out.finalUpdateResidual = finalResidual;
end

function relres = combined_factor_residual(Z, target)
num = 0;
den = 0;
for i = 1:numel(Z)
    value = factor_psd_distance(Z{i}, target{i});
    scale = norm(target{i}' * target{i}, 'fro');
    num = num + value^2;
    den = den + scale^2;
end
relres = sqrt(num / max(den, realmin));
end
