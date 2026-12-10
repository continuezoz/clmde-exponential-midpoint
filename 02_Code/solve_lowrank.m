function out = solve_lowrank(prob, T, h, opts)
%SOLVE_LOWRANK Low-rank exponential Euler solver with positive quadrature.

if nargin < 4
    opts = struct();
end
if ~isfield(opts, 'relTol'), opts.relTol = 1e-10; end
if ~isfield(opts, 'absTol'), opts.absTol = 0; end
if ~isfield(opts, 'quadOrder'), opts.quadOrder = 2; end
if ~isfield(opts, 'factorTol'), opts.factorTol = 1e-12; end

m = prob.m;
N = prob.N;
Pi = prob.Pi;
M = max(1, round(T / h));
h = T / M;

B = cell(N, 1);
E = cell(N, 1);
Eq = cell(N, 1);
for i = 1:N
    B{i} = prob.A{i} + 0.5 * Pi(i, i) * eye(m);
    E{i} = expm(h * B{i}');
end

if isfield(prob, 'P0fac')
    Z = prob.P0fac(:);
    for i = 1:N
        if isempty(Z{i})
            Z{i} = zeros(m, 0);
        end
    end
else
    Z = cell(N, 1);
    for i = 1:N
        Z{i} = psd_factor(prob.P0{i}, opts.factorTol);
    end
end
if isfield(prob, 'Qfac')
    G = prob.Qfac(:);
    for i = 1:N
        if isempty(G{i})
            G{i} = zeros(m, 0);
        end
    end
else
    G = cell(N, 1);
    for i = 1:N
        G{i} = psd_factor(prob.Q{i}, opts.factorTol);
    end
end

[nodes, weights] = positive_quadrature(h, opts.quadOrder);
for i = 1:N
    Eq{i} = cell(numel(nodes), 1);
    for q = 1:numel(nodes)
        Eq{i}{q} = expm(nodes(q) * B{i}');
    end
end
ranks = zeros(M + 1, N);
defects = zeros(M, N);
minEig = zeros(M + 1, 1);
for i = 1:N
    ranks(1, i) = size(Z{i}, 2);
end
minEig(1) = min_cell_eig(factors_to_cells(Z));

for n = 1:M
    Zold = Z;
    Znew = cell(N, 1);
    for i = 1:N
        source = G{i};
        for j = 1:N
            if j ~= i && Pi(i, j) > 0
                source = [source, sqrt(Pi(i, j)) * Zold{j}]; %#ok<AGROW>
            end
        end

        blocks = cell(1 + numel(nodes), 1);
        blocks{1} = E{i} * Zold{i};
        for q = 1:numel(nodes)
            blocks{q + 1} = sqrt(weights(q)) * (Eq{i}{q} * source);
        end
        Zhat = [blocks{:}];
        [Znew{i}, ranks(n + 1, i), defects(n, i)] = ...
            compress_factor(Zhat, opts.absTol, opts.relTol);
    end
    Z = Znew;
    minEig(n + 1) = min_cell_eig(factors_to_cells(Z));
end

out.Z = Z;
out.P = factors_to_cells(Z);
out.h = h;
out.steps = M;
out.t = linspace(0, T, M + 1).';
out.ranks = ranks;
out.maxRank = max(ranks, [], 'all');
out.defects = defects;
out.minEig = minEig;
end

function [nodes, weights] = positive_quadrature(h, order)
%POSITIVE_QUADRATURE Gauss-Legendre nodes and positive weights on [0,h].

switch order
    case 1
        nodes = h / 2;
        weights = h;
    case 2
        nodes = h * [0.5 - sqrt(3) / 6, 0.5 + sqrt(3) / 6];
        weights = h * [0.5, 0.5];
    case 3
        nodes = h * [0.5 - sqrt(15) / 10, 0.5, 0.5 + sqrt(15) / 10];
        weights = h * [5 / 18, 4 / 9, 5 / 18];
    otherwise
        error('Quadrature order must be 1, 2, or 3.');
end
end
