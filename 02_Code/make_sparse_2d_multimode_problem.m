function prob = make_sparse_2d_multimode_problem(nx, N, materializeFull)
%MAKE_SPARSE_2D_MULTIMODE_PROBLEM 2D switched convection-diffusion problem.

if nargin < 1 || isempty(nx)
    nx = 15;
end
if nargin < 2 || isempty(N)
    N = 6;
end
if nargin < 3 || isempty(materializeFull)
    materializeFull = false;
end

if ~(isnumeric(nx) && isreal(nx) && isscalar(nx) && ...
        isfinite(nx) && nx >= 2 && nx == fix(nx))
    error('make_sparse_2d_multimode_problem:GridSize', ...
        'nx must be an integer >= 2.');
end
if ~(isnumeric(N) && isreal(N) && isscalar(N) && ...
        isfinite(N) && N >= 2 && N == fix(N))
    error('make_sparse_2d_multimode_problem:ModeCount', ...
        'N must be an integer >= 2.');
end
if ~(islogical(materializeFull) && isscalar(materializeFull))
    error('make_sparse_2d_multimode_problem:MaterializeFull', ...
        'materializeFull must be a logical scalar.');
end

m = nx^2;
e = ones(nx, 1);
hx = 1 / (nx + 1);
L1 = spdiags([e, -2 * e, e], -1:1, nx, nx) / hx^2;
D1 = spdiags([-e, e], [-1, 1], nx, nx) / (2 * hx);
Ix = speye(nx);
L2 = kron(Ix, L1) + kron(L1, Ix);
Dx = kron(D1, Ix);
Dy = kron(Ix, D1);

% Tridiagonal birth-death Markov chain (active out-degree <= 2).
Pi = zeros(N);
for i = 1:N
    if i > 1
        Pi(i, i - 1) = 0.25;
    end
    if i < N
        Pi(i, i + 1) = 0.30;
    end
    Pi(i, i) = -sum(Pi(i, :));
end

[xg, yg] = meshgrid((1:nx) / (nx + 1), (1:nx) / (nx + 1));
x = xg(:);
y = yg(:);
centers = [0.30, 0.30; 0.70, 0.50; 0.40, 0.75];
G = zeros(m, size(centers, 1));
for q = 1:size(centers, 1)
    r2 = (x - centers(q, 1)).^2 + (y - centers(q, 2)).^2;
    G(:, q) = exp(-r2 / (2 * 0.06^2));
end
G = G / nx;

prob.nx = nx;
prob.m = m;
prob.N = N;
prob.Pi = Pi;
prob.A = cell(N, 1);
prob.Qfac = cell(N, 1);
prob.P0fac = cell(N, 1);
prob.Q = cell(N, 1);
prob.P0 = cell(N, 1);

for i = 1:N
    nu = 0.008 + 0.003 * i;
    wx = 0.50 + 0.15 * i;
    wy = 0.40 + 0.10 * mod(i, 3);
    pot = 0.05 * sin(2 * pi * i * x) .* cos(2 * pi * y);
    damp = 0.35 + 0.05 * i;
    prob.A{i} = nu * L2 + wx * Dx + wy * Dy + ...
        spdiags(pot, 0, m, m) - damp * speye(m);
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
