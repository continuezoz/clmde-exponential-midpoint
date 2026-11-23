function prob = make_diffusion_lowrank_problem(m, N)
%MAKE_DIFFUSION_LOWRANK_PROBLEM Low-rank coupled diffusion test problem.

if nargin < 2
    N = 3;
end
if N ~= 3
    error('make_diffusion_lowrank_problem:ModeCount', ...
        'The published diffusion test is defined for N=3 modes.');
end

prob.m = m;
prob.N = N;
prob.Pi = [-0.30 0.20 0.10; 0.15 -0.40 0.25; 0.12 0.18 -0.30];
prob.diffusion = [0.55 0.75 1.00];
prob.damping = [0.20 0.25 0.30];
k = (1:m)';
hx = 1 / (m + 1);
prob.lambda = 4 / hx^2 * sin(k * pi / (2 * (m + 1))).^2;
prob.G = cell(N, 1);
prob.Z0 = cell(N, 1);

x = linspace(0, 1, m).';
centers = [0.25 0.50 0.75];
width = 0.06;
for i = 1:N
    G = zeros(m, numel(centers));
    for q = 1:numel(centers)
        G(:, q) = exp(-((x - centers(q)).^2) / (2 * width^2));
    end
    prob.G{i} = G / sqrt(m);
    prob.Z0{i} = zeros(m, 0);
end
end
