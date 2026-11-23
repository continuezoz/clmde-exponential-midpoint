function prob = make_genuine_lowrank_problem(m, N, seed, r0, rq)
%MAKE_GENUINE_LOWRANK_PROBLEM Compressible data with mode-dependent leakage.

if nargin < 4, r0 = min(16, m); end
if nargin < 5, rq = min(14, m); end
r0 = min(r0, m);
rq = min(rq, m);

rng(seed);
prob.m = m;
prob.N = N;
prob.A = cell(N, 1);
prob.Q = cell(N, 1);
prob.P0 = cell(N, 1);
prob.Qfac = cell(N, 1);
prob.P0fac = cell(N, 1);

rspace = min(m, max([r0, rq, 20]));
leakRank = min(5, max(0, m - rspace));
[U, ~] = qr(randn(m, rspace), 0);

for i = 1:N
    S = 0.06 * randn(rspace) - 0.04 * eye(rspace);
    if leakRank > 0
        Wraw = randn(m, leakRank);
        Wraw = Wraw - U * (U' * Wraw);
        [W, ~] = qr(Wraw, 0);
        C = 0.01 * randn(leakRank, rspace);
        D = 0.005 * randn(rspace, leakRank);
        leakage = W * C * U' + U * D * W';
    else
        leakage = zeros(m);
    end
    prob.A{i} = -(0.55 + 0.04 * i) * eye(m) + U * S * U' + leakage;

    [Wq, ~] = qr(randn(rspace, rq), 0);
    [W0, ~] = qr(randn(rspace, r0), 0);
    qWeights = 10 .^ linspace(0, -3, rq);
    pWeights = 10 .^ linspace(0, -2.5, r0);
    X = U * Wq * diag(qWeights) + ...
        2e-4 * randn(m, rq) * diag(10 .^ linspace(0, -2, rq));
    Y = U * W0 * diag(pWeights) + ...
        2e-4 * randn(m, r0) * diag(10 .^ linspace(0, -2, r0));
    prob.Qfac{i} = X;
    prob.P0fac{i} = Y;
    prob.Q{i} = symm(X * X');
    prob.P0{i} = symm(Y * Y');
end

R = 0.18 * rand(N);
R(1:N+1:end) = 0;
Pi = R;
for i = 1:N
    Pi(i, i) = -sum(Pi(i, :));
end
prob.Pi = Pi;
end
