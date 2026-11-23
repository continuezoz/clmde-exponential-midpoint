function data = make_medium_control_problem(m, seed)
%MAKE_MEDIUM_CONTROL_PROBLEM Reproducible finite-horizon MJLS test case.

if nargin < 1
    m = 20;
end
if nargin < 2
    seed = 314;
end

rng(seed);
N = 3;
data.m = m;
data.N = N;
data.T = 1.5;
data.h = 0.02;
data.p0 = [0.50; 0.30; 0.20];
data.Pi = [-0.35 0.25 0.10; 0.18 -0.40 0.22; 0.12 0.28 -0.40];

e = ones(m, 1);
Acore = -0.12 * eye(m) + diag(0.35 * e(1:end - 1), 1) ...
    + diag(-0.08 * e(1:end - 1), -1);
shape = exp(-(((1:m)' - 0.35 * m) / (0.18 * m)).^2);
shape = shape / norm(shape);

data.A = cell(N, 1);
data.B = cell(N, 1);
for i = 1:N
    drift = zeros(m);
    drift(i, i) = 0.12 + 0.04 * i;
    drift(i + 1, i + 1) = 0.05 * i;
    coupling = 0.04 * (randn(m, 2) * randn(2, m)) / sqrt(m);
    data.A{i} = Acore + drift + coupling - 0.03 * (i - 1) * eye(m);
    data.B{i} = (0.75 + 0.10 * i) * shape;
end

data.Qx = diag(linspace(1.0, 2.0, m));
data.Ru = 0.05;
xgrid = linspace(0, 1, m)';
data.x0 = sin(pi * xgrid) + 0.35 * sin(3 * pi * xgrid);
data.x0 = data.x0 / norm(data.x0);

baseDirection = shape';
K = [];
names = {};
families = {};

[K, names, families] = add_family(K, names, families, baseDirection, ...
    [0.25 0.45 0.65 0.85 1.05], 0.015, 'mild');
[K, names, families] = add_family(K, names, families, baseDirection, ...
    [1.20 1.45 1.70 1.95 2.20], 0.025, 'balanced');
[K, names, families] = add_family(K, names, families, baseDirection, ...
    [2.50 3.00 3.60 4.20 5.00], 0.035, 'aggressive');
for q = 1:15
    scale = 1.45 + 0.55 * randn();
    perturb = 0.08 * randn(1, m) / sqrt(m);
    K = [K; -scale * baseDirection + perturb]; %#ok<AGROW>
    names{end + 1, 1} = sprintf('rand-%02d', q); %#ok<AGROW>
    families{end + 1, 1} = 'random'; %#ok<AGROW>
end

data.K = K;
data.names = names;
data.families = families;
end

function [K, names, families] = add_family(K, names, families, direction, ...
    scales, noiseLevel, family)
for q = 1:numel(scales)
    perturb = noiseLevel * randn(1, numel(direction)) / sqrt(numel(direction));
    K = [K; -scales(q) * direction + perturb]; %#ok<AGROW>
    names{end + 1, 1} = sprintf('%s-%02d', family, q); %#ok<AGROW>
    families{end + 1, 1} = family; %#ok<AGROW>
end
end
