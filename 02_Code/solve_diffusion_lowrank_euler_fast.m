function out = solve_diffusion_lowrank_euler_fast(prob, T, h, relTol, quadOrder)
%SOLVE_DIFFUSION_LOWRANK_EULER_FAST Factor-only exponential Euler solve.

M = max(1, round(T / h));
h = T / M;
[nodes, weights] = positive_gauss_quadrature(h, quadOrder);
Z = prob.Z0(:);
ranks = zeros(M + 1, prob.N);
defects = zeros(M, prob.N);
for i = 1:prob.N
    ranks(1, i) = size(Z{i}, 2);
end
finalResidual = NaN;

for n = 1:M
    Zold = Z;
    Znew = cell(prob.N, 1);
    targetLast = cell(prob.N, 1);
    for i = 1:prob.N
        source = diffusion_source_factor(prob, Zold, i);
        blocks = cell(1 + numel(nodes), 1);
        blocks{1} = diffusion_factor_action(prob, i, h, Zold{i});
        for q = 1:numel(nodes)
            blocks{q + 1} = sqrt(weights(q)) * ...
                diffusion_factor_action(prob, i, nodes(q), source);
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
out.maxRank = max(ranks, [], 'all');
out.defects = defects;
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
