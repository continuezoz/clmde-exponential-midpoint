function prob = make_problem(m, N, seed)
%MAKE_PROBLEM Build a reproducible positive semidefinite test problem.

rng(seed);
prob.m = m;
prob.N = N;
prob.A = cell(N, 1);
prob.Q = cell(N, 1);
prob.P0 = cell(N, 1);

for i = 1:N
    G = randn(m);
    prob.A{i} = 0.15 * G - (0.8 + 0.08 * i) * eye(m);

    H = randn(m);
    prob.Q{i} = (H' * H) / m + 0.05 * eye(m);

    Z = randn(m);
    prob.P0{i} = (Z' * Z) / m + 0.05 * eye(m);
    prob.Q{i} = symm(prob.Q{i});
    prob.P0{i} = symm(prob.P0{i});
end

R = rand(N);
R(1:N+1:end) = 0;
R = 0.15 * R;
Pi = R;
for i = 1:N
    Pi(i, i) = -sum(Pi(i, :));
end
prob.Pi = Pi;
end
