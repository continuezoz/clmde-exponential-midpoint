function [prob, T, h, M, opts, Bt] = sparse_solver_prepare(prob, T, h, opts, caller)
%SPARSE_SOLVER_PREPARE Validate inputs and build local mode operators.

if nargin < 4 || isempty(opts)
    opts = struct();
end
if ~(isnumeric(T) && isreal(T) && isscalar(T) && isfinite(T) && T > 0)
    error([caller ':FinalTime'], 'T must be a finite positive scalar.');
end
if ~(isnumeric(h) && isreal(h) && isscalar(h) && isfinite(h) && h > 0)
    error([caller ':StepSize'], 'h must be a finite positive scalar.');
end
if ~isfield(opts, 'relTol'), opts.relTol = 1e-9; end
if ~isfield(opts, 'relTolHalf'), opts.relTolHalf = opts.relTol; end
if ~isfield(opts, 'quadOrder'), opts.quadOrder = 3; end
if ~isfield(opts, 'action'), opts.action = struct(); end
if ~isfield(opts.action, 'tol'), opts.action.tol = 1e-9; end
if ~isfield(opts.action, 'krylovDim'), opts.action.krylovDim = 30; end
if ~isfield(opts.action, 'initialSteps'), opts.action.initialSteps = 1; end
if ~isfield(opts.action, 'maxReject'), opts.action.maxReject = 100; end
if ~(isnumeric(opts.relTol) && isreal(opts.relTol) && ...
        isscalar(opts.relTol) && isfinite(opts.relTol) && opts.relTol >= 0)
    error([caller ':RelativeTolerance'], ...
        'relTol must be a finite nonnegative scalar.');
end
if ~(isnumeric(opts.relTolHalf) && isreal(opts.relTolHalf) && ...
        isscalar(opts.relTolHalf) && isfinite(opts.relTolHalf) && ...
        opts.relTolHalf >= 0)
    error([caller ':HalfRelativeTolerance'], ...
        'relTolHalf must be a finite nonnegative scalar.');
end

prob.P0fac = normalized_factors(prob, 'P0fac', caller);
prob.Qfac = normalized_factors(prob, 'Qfac', caller);
validate_coupling(prob, caller);

activeNeighbors = cell(prob.N, 1);
for i = 1:prob.N
    rowMask = prob.Pi(i, :) > 0;
    rowMask(i) = false;
    activeNeighbors{i} = find(rowMask);
end
prob.activeNeighbors = activeNeighbors;

M = max(1, round(T / h));
h = T / M;

hasFeedback = isfield(prob, 'Bu') && isfield(prob, 'F') && ~isempty(prob.F);
Bt = cell(prob.N, 1);
for i = 1:prob.N
    S = (prob.A{i} + 0.5 * prob.Pi(i, i) * speye(prob.m))';
    if hasFeedback
        Bt{i} = struct('S', S, 'U', prob.F', 'V', prob.Bu{i});
    else
        Bt{i} = S;
    end
end
end

function factors = normalized_factors(prob, fieldName, caller)
if ~isfield(prob, fieldName) || ~iscell(prob.(fieldName)) || ...
        numel(prob.(fieldName)) ~= prob.N
    error([caller ':FactorCount'], ...
        '%s must contain one factor for each mode.', fieldName);
end
factors = prob.(fieldName)(:);
for i = 1:prob.N
    if isempty(factors{i})
        factors{i} = zeros(prob.m, 0);
    elseif ~isnumeric(factors{i}) || ~ismatrix(factors{i}) || ...
            size(factors{i}, 1) ~= prob.m
        error([caller ':FactorDimension'], ...
            'Every nonempty %s entry must have prob.m rows.', fieldName);
    end
end
end

function validate_coupling(prob, caller)
validMatrix = isfield(prob, 'Pi') && isnumeric(prob.Pi) && ...
    isreal(prob.Pi) && isequal(size(prob.Pi), [prob.N, prob.N]) && ...
    all(isfinite(prob.Pi(:)));
if ~validMatrix
    error([caller ':Coupling'], ...
        'Pi must be a finite real prob.N-by-prob.N matrix.');
end
offDiagonal = ~eye(prob.N);
if any(prob.Pi(offDiagonal) < 0)
    error([caller ':Coupling'], ...
        'Negative off-diagonal couplings are unsupported.');
end
end
