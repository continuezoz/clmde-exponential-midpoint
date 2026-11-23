function prob = make_diffusion_global_problem(m, N)
%MAKE_DIFFUSION_GLOBAL_PROBLEM Full-state sparse diffusion test problem.

low = make_diffusion_lowrank_problem(m, N);
prob = low;
e = ones(m, 1);
hx = 1 / (m + 1);
L = spdiags([e, -2 * e, e], -1:1, m, m) / hx^2;
prob.A = cell(N, 1);
prob.Q = cell(N, 1);
prob.P0 = cell(N, 1);
for i = 1:N
    prob.A{i} = low.diffusion(i) * L - low.damping(i) * speye(m);
    prob.Q{i} = low.G{i} * low.G{i}';
    prob.P0{i} = zeros(m);
end
end
