function out = solve_matrixfree_expm_action(prob, T, opts)
%SOLVE_MATRIXFREE_EXPM_ACTION Global affine exponential without Kronecker assembly.

if nargin < 3
    opts = struct();
end
z0 = stack_cells(prob.P0);
v0 = [z0; 1];
d = numel(v0);
Afun = @(x) global_affine_matvec(x, prob);
[wT, stats] = arnoldi_expm_action(Afun, d, T, v0, opts);

out.P = unstack_cells(wT(1:end - 1), prob.m, prob.N);
out.affineCoordinate = wT(end);
out.dimension = d - 1;
out.stats = stats;
out.basisStorageEntries = d * (stats.maxBasis + 1) + ...
    (stats.maxBasis + 1) * stats.maxBasis;
end
