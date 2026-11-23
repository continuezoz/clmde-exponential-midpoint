function [Y, stats] = sparse_factor_action(prob, i, t, V, opts)
%SPARSE_FACTOR_ACTION Apply a sparse mode exponential to thin factors.

if nargin < 5
    opts = struct();
end

stats = struct('matvecs', 0, 'maxBasis', 0, ...
    'acceptedSteps', 0, 'rejectedSteps', 0);
if isempty(V)
    Y = V;
    return;
end

B = prob.A{i} + 0.5 * prob.Pi(i, i) * speye(prob.m);
Afun = @(x) B' * x;
Y = zeros(size(V), 'like', V);

for k = 1:size(V, 2)
    [Y(:, k), columnStats] = arnoldi_expm_action( ...
        Afun, prob.m, t, V(:, k), opts);
    stats.matvecs = stats.matvecs + columnStats.matvecs;
    stats.maxBasis = max(stats.maxBasis, columnStats.maxBasis);
    stats.acceptedSteps = stats.acceptedSteps + columnStats.acceptedSteps;
    stats.rejectedSteps = stats.rejectedSteps + columnStats.rejectedSteps;
end
end
