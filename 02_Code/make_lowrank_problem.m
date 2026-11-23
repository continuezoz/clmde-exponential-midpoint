function prob = make_lowrank_problem(m, N, seed, r0, rq)
%MAKE_LOWRANK_PROBLEM Build a reproducible low-rank PSD test problem.

if nargin < 4
    r0 = 4;
end
if nargin < 5
    rq = 3;
end
r0 = min(r0, m);
rq = min(rq, m);
rspace = min(m, max([r0, rq, 12]));

rng(seed);
prob.m = m;
prob.N = N;
prob.A = cell(N, 1);
prob.Q = cell(N, 1);
prob.P0 = cell(N, 1);
prob.Qfac = cell(N, 1);
prob.P0fac = cell(N, 1);

[U, ~] = qr(randn(m, rspace), 0);

for i = 1:N
    S = 0.04 * randn(rspace) - 0.03 * eye(rspace);
    prob.A{i} = -(0.45 + 0.04 * i) * eye(m) + U * S * U';

    [Wq, ~] = qr(randn(rspace, rq), 0);
    [W0, ~] = qr(randn(rspace, r0), 0);
    qWeights = exp(-0.45 * (0:rq - 1));
    pWeights = exp(-0.35 * (0:r0 - 1));
    X = U * Wq * diag(qWeights);
    Y = U * W0 * diag(pWeights);
    prob.Qfac{i} = X;
    prob.P0fac{i} = Y;
    prob.Q{i} = symm(X * X');
    prob.P0{i} = symm(Y * Y');
end

R = rand(N);
R(1:N+1:end) = 0;
R = 0.10 * R;
Pi = R;
for i = 1:N
    Pi(i, i) = -sum(Pi(i, :));
end
prob.Pi = Pi;
end
