function prob = make_sparse_nonnormal_problem( ...
    m, N, sourceRank, difficulty, couplingScale, materializeFull)
%MAKE_SPARSE_NONNORMAL_PROBLEM Sparse coupled advection-diffusion problem.
%   By default, Q and P0 are materialized as dense matrices for compatibility
%   with the five-argument interface. Set MATERIALIZEFULL to false to retain
%   the Q and P0 cell fields with empty entries while still constructing the
%   thin Qfac and P0fac factors.

if nargin < 2
    N = 3;
end
if nargin < 3
    sourceRank = 6;
end
if nargin < 4
    difficulty = 1;
end
if nargin < 5
    couplingScale = 1;
end
if nargin < 6
    materializeFull = true;
end

if ~(isnumeric(m) && isreal(m) && isscalar(m) && ...
        isfinite(m) && m >= 1 && m == fix(m))
    error('make_sparse_nonnormal_problem:Dimension', ...
        'm must be a positive integer.');
end
if ~(isnumeric(N) && isreal(N) && isscalar(N) && isfinite(N) && N == 3)
    error('make_sparse_nonnormal_problem:ModeCount', ...
        'The sparse nonnormal problem is defined for N=3 modes.');
end
if ~(isnumeric(sourceRank) && isreal(sourceRank) && isscalar(sourceRank) && ...
        isfinite(sourceRank) && sourceRank >= 0 && sourceRank == fix(sourceRank))
    error('make_sparse_nonnormal_problem:SourceRank', ...
        'sourceRank must be a nonnegative integer.');
end
if ~(isnumeric(difficulty) && isreal(difficulty) && isscalar(difficulty) && ...
        isfinite(difficulty) && difficulty >= 0)
    error('make_sparse_nonnormal_problem:Difficulty', ...
        'difficulty must be a finite nonnegative scalar.');
end
if ~(isnumeric(couplingScale) && isreal(couplingScale) && ...
        isscalar(couplingScale) && isfinite(couplingScale) && ...
        couplingScale >= 0)
    error('make_sparse_nonnormal_problem:CouplingScale', ...
        'couplingScale must be a finite nonnegative scalar.');
end
if ~(islogical(materializeFull) && isscalar(materializeFull))
    error('make_sparse_nonnormal_problem:MaterializeFull', ...
        'materializeFull must be a logical scalar.');
end

prob.m = m;
prob.N = N;
prob.Pi = couplingScale * ...
    [-0.30 0.20 0.10; 0.15 -0.40 0.25; 0.12 0.18 -0.30];

e = ones(m, 1);
hx = 1 / (m + 1);
L = spdiags([e, -2 * e, e], -1:1, m, m) / hx^2;
D = spdiags([-e, e], [-1, 1], m, m) / (2 * hx);
x = (1:m)' / (m + 1);

nu = [0.010 0.015 0.022];
beta = difficulty * [0.8 1.2 1.6];
damping = [0.4 0.5 0.6];
prob.A = cell(N, 1);
prob.Qfac = cell(N, 1);
prob.Q = cell(N, 1);
prob.P0fac = cell(N, 1);
prob.P0 = cell(N, 1);

centers = linspace(0.15, 0.85, sourceRank);
G = zeros(m, sourceRank);
for q = 1:sourceRank
    width = 0.025 + 0.005 * mod(q - 1, 3);
    G(:, q) = exp(-((x - centers(q)).^2) / (2 * width^2));
end
G = G / sqrt(m);

for i = 1:N
    potential = 0.05 * i * sin((i + 1) * pi * x) + ...
        0.02 * difficulty * cos((i + 2) * pi * x);
    prob.A{i} = nu(i) * L + beta(i) * D + ...
        spdiags(potential, 0, m, m) - damping(i) * speye(m);
    prob.Qfac{i} = G;
    prob.P0fac{i} = zeros(m, 0);
    if materializeFull
        prob.Q{i} = G * G';
        prob.P0{i} = zeros(m);
    else
        prob.Q{i} = [];
        prob.P0{i} = [];
    end
end
end
