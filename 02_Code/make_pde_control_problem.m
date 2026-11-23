function data = make_pde_control_problem(nx, seed)
%MAKE_PDE_CONTROL_PROBLEM Switched 2D convection-diffusion-reaction MJLS.

if nargin < 1 || isempty(nx)
    nx = 25;
end
if nargin < 2 || isempty(seed)
    seed = 314;
end

rng(seed);
N = 3;
m = nx^2;
data.nx = nx;
data.m = m;
data.N = N;
data.T = 0.5;
data.h = 0.025;
data.p0 = [0.50; 0.30; 0.20];
data.Pi = [-0.35 0.25 0.10; 0.18 -0.40 0.22; 0.12 0.28 -0.40];

e = ones(nx, 1);
hx = 1 / (nx + 1);
L1 = spdiags([e, -2 * e, e], -1:1, nx, nx) / hx^2;
D1 = spdiags([-e, e], [-1, 1], nx, nx) / (2 * hx);
Ix = speye(nx);
L2 = kron(Ix, L1) + kron(L1, Ix);
Dx = kron(Ix, D1);
Dy = kron(D1, Ix);

[xg, yg] = meshgrid((1:nx) / (nx + 1), (1:nx) / (nx + 1));
x = xg(:);
y = yg(:);

% Open-loop convection-diffusion-reaction operators.
nu = [0.012, 0.016, 0.020];
wx = [0.45, 0.65, 0.85];
wy = [0.35, 0.25, 0.50];
reactShift = [0.32, 0.18, -0.05];

% Two actuators and three sensors with smooth spatial profiles.
b1 = exp(-((x - 0.35).^2 + (y - 0.45).^2) / (2 * 0.12^2));
b2 = exp(-((x - 0.65).^2 + (y - 0.55).^2) / (2 * 0.12^2));
b1 = b1 / norm(b1);
b2 = b2 / norm(b2);
B0 = [b1, b2];

sensorCenters = [0.30, 0.35; 0.50, 0.50; 0.70, 0.65];
C0 = zeros(size(sensorCenters, 1), m);
for q = 1:size(sensorCenters, 1)
    r2 = (x - sensorCenters(q, 1)).^2 + (y - sensorCenters(q, 2)).^2;
    prof = exp(-r2 / (2 * 0.14^2));
    C0(q, :) = (prof / norm(prof))';
end

data.A = cell(N, 1);
data.B = cell(N, 1);
for i = 1:N
    pot = reactShift(i) + 0.08 * sin(2 * pi * i * x) .* cos(2 * pi * y);
    data.A{i} = nu(i) * L2 + wx(i) * Dx + wy(i) * Dy + spdiags(pot, 0, m, m);
    data.B{i} = (0.80 + 0.10 * i) * B0;
end

data.C0 = C0;
data.Ru = 0.05 * eye(size(B0, 2));
x0 = sin(pi * x) .* sin(pi * y) + 0.40 * sin(2 * pi * x) .* sin(pi * y);
data.x0 = x0 / norm(x0);

% Smooth baseline actuator directions for structured and random gain families.
baseDir = B0';
nCand = 30;
data.F = cell(nCand, 1);
data.names = cell(nCand, 1);
data.families = cell(nCand, 1);

idx = 0;
[idx, data] = append_family(idx, data, baseDir, ...
    [0.25 0.45 0.65 0.85 1.05], 0.02, 'mild');
[idx, data] = append_family(idx, data, baseDir, ...
    [1.30 1.60 1.95 2.30 2.70], 0.03, 'balanced');
[idx, data] = append_family(idx, data, baseDir, ...
    [3.10 3.70 4.30 5.00 5.80], 0.04, 'aggressive');

smoothModes = [sin(pi * x) .* sin(pi * y), ...
    sin(2 * pi * x) .* sin(pi * y), ...
    sin(pi * x) .* sin(2 * pi * y)];
for j = 1:size(smoothModes, 2)
    smoothModes(:, j) = smoothModes(:, j) / norm(smoothModes(:, j));
end
for q = 1:15
    scale = 2.0 + 1.1 * randn(2, 1);
    scale = max(scale, 0.25);
    perturb = 0.25 * (randn(2, size(smoothModes, 2)) * smoothModes');
    idx = idx + 1;
    data.F{idx} = -scale .* baseDir + perturb;
    data.names{idx} = sprintf('rand-%02d', q);
    data.families{idx} = 'random';
end
end

function [idx, data] = append_family(idx, data, baseDir, scales, noiseAmp, family)
noiseBasis = baseDir;
for q = 1:numel(scales)
    idx = idx + 1;
    jitter = noiseAmp * randn(size(baseDir, 1), 1) .* mean(noiseBasis, 1);
    data.F{idx} = -scales(q) * baseDir + jitter;
    data.names{idx} = sprintf('%s-%02d', family, q);
    data.families{idx} = family;
end
end
