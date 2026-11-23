function out = solve_sparse_lowrank_euler(prob, T, h, opts)
%SOLVE_SPARSE_LOWRANK_EULER Sparse factor-only exponential Euler solve.

if nargin < 4
    opts = struct();
end
[prob, ~, h, M, opts, Bt] = sparse_solver_prepare( ...
    prob, T, h, opts, 'solve_sparse_lowrank_euler');

[nodes, weights] = positive_gauss_quadrature(h, opts.quadOrder);

Z = prob.P0fac(:);
ranks = zeros(M + 1, prob.N);
defects = zeros(M, prob.N);
for i = 1:prob.N
    ranks(1, i) = size(Z{i}, 2);
end

actionMatvecs = 0;
actionMaxBasis = 0;
finalTarget = cell(prob.N, 1);

WG_full = cell(prob.N, 1);
for i = 1:prob.N
    [qBlocks, qStats] = sparse_factor_trajectory_action( ...
        Bt{i}, nodes, prob.Qfac{i}, opts.action);
    actionMatvecs = actionMatvecs + qStats.matvecs;
    actionMaxBasis = max(actionMaxBasis, qStats.maxBasis);
    qCell = cell(1, numel(nodes));
    for q = 1:numel(nodes)
        qCell{q} = sqrt(weights(q)) * qBlocks{q};
    end
    WG_full{i} = [qCell{:}];
end

for n = 1:M
    Zold = Z;
    Znew = cell(prob.N, 1);
    for i = 1:prob.N
        [zBlocks, zStats] = sparse_factor_trajectory_action( ...
            Bt{i}, h, Zold{i}, opts.action);
        actionMatvecs = actionMatvecs + zStats.matvecs;
        actionMaxBasis = max(actionMaxBasis, zStats.maxBasis);

        coupSource = sparse_coupling_factor( ...
            prob, Zold, i, 0.01 * opts.relTol);
        [cBlocks, cStats] = sparse_factor_trajectory_action( ...
            Bt{i}, nodes, coupSource, opts.action);
        actionMatvecs = actionMatvecs + cStats.matvecs;
        actionMaxBasis = max(actionMaxBasis, cStats.maxBasis);
        for q = 1:numel(nodes)
            cBlocks{q} = sqrt(weights(q)) * cBlocks{q};
        end

        target = [zBlocks{1}, WG_full{i}, cBlocks{:}];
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
out.maxRank = max(ranks, [], 'all');
out.defects = defects;
out.actionMatvecs = actionMatvecs;
out.actionMaxBasis = actionMaxBasis;
out.finalUpdateResidual = sparse_combined_residual(Z, finalTarget);
end
