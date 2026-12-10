function out = solve_lowrank_midpoint(prob, T, h, opts)
%SOLVE_LOWRANK_MIDPOINT Low-rank exponential midpoint trial.

if nargin < 4
    opts = struct();
end
if ~isfield(opts, 'relTol'), opts.relTol = 1e-10; end
if ~isfield(opts, 'absTol'), opts.absTol = 0; end
if ~isfield(opts, 'relTolHalf'), opts.relTolHalf = opts.relTol; end
if ~isfield(opts, 'absTolHalf'), opts.absTolHalf = opts.absTol; end
if ~isfield(opts, 'quadOrder'), opts.quadOrder = 3; end
if ~isfield(opts, 'factorTol'), opts.factorTol = 1e-12; end

m = prob.m;
N = prob.N;
Pi = prob.Pi;
M = max(1, round(T / h));
h = T / M;

B = cell(N, 1);
E = cell(N, 1);
Ehalf = cell(N, 1);
for i = 1:N
    B{i} = prob.A{i} + 0.5 * Pi(i, i) * eye(m);
    E{i} = expm(h * B{i}');
    Ehalf{i} = expm(0.5 * h * B{i}');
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

[nodes, weights] = positive_quadrature_local(h, opts.quadOrder);
[nodesHalf, weightsHalf] = positive_quadrature_local(0.5 * h, opts.quadOrder);
Eq = build_actions(B, nodes);
EqHalf = build_actions(B, nodesHalf);

ranks = zeros(M + 1, N);
midRanks = zeros(M, N);
defects = zeros(M, N);
halfDefects = zeros(M, N);
minEig = zeros(M + 1, 1);
for i = 1:N
    ranks(1, i) = size(Z{i}, 2);
end
minEig(1) = min_cell_eig(factors_to_cells(Z));

for n = 1:M
    Zold = Z;
    Zmid = cell(N, 1);
    for i = 1:N
        sourceLeft = source_factor(G{i}, Zold, Pi, i);
        blocksHalf = cell(1 + numel(nodesHalf), 1);
        blocksHalf{1} = Ehalf{i} * Zold{i};
        for q = 1:numel(nodesHalf)
            blocksHalf{q + 1} = sqrt(weightsHalf(q)) * ...
                (EqHalf{i}{q} * sourceLeft);
        end
        ZhatHalf = [blocksHalf{:}];
        [Zmid{i}, midRanks(n, i), halfDefects(n, i)] = ...
            compress_factor(ZhatHalf, opts.absTolHalf, opts.relTolHalf);
    end

    Znew = cell(N, 1);
    for i = 1:N
        sourceMid = source_factor(G{i}, Zmid, Pi, i);
        blocks = cell(1 + numel(nodes), 1);
        blocks{1} = E{i} * Zold{i};
        for q = 1:numel(nodes)
            blocks{q + 1} = sqrt(weights(q)) * (Eq{i}{q} * sourceMid);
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
out.midRanks = midRanks;
out.maxRank = max(ranks, [], 'all');
out.maxMidRank = max(midRanks, [], 'all');
out.defects = defects;
out.halfDefects = halfDefects;
out.minEig = minEig;
end

function source = source_factor(Gi, Z, Pi, i)
N = numel(Z);
source = Gi;
for j = 1:N
    if j ~= i && Pi(i, j) > 0
        source = [source, sqrt(Pi(i, j)) * Z{j}]; %#ok<AGROW>
    end
end
end

function Eq = build_actions(B, nodes)
N = numel(B);
Eq = cell(N, 1);
for i = 1:N
    Eq{i} = cell(numel(nodes), 1);
    for q = 1:numel(nodes)
        Eq{i}{q} = expm(nodes(q) * B{i}');
    end
end
end

function [nodes, weights] = positive_quadrature_local(h, order)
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
