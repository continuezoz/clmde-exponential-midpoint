function test_lowrank_scaling_primitives
%TEST_LOWRANK_SCALING_PRIMITIVES Verify fast DST and factor-space distances.

rng(17);
for m = [7 16 31]
    V = randn(m, 4);
    j = (1:m)';
    k = 1:m;
    U = sqrt(2 / (m + 1)) * sin(pi * j * k / (m + 1));
    relerr = norm(dst1_orth(V) - U' * V, 'fro') / norm(V, 'fro');
    assert(relerr < 5e-13, 'DST-I relative error %.3e is too large.', relerr);
end

Z = randn(23, 5);
Y = randn(23, 7);
direct = norm(Z * Z' - Y * Y', 'fro');
factorOnly = factor_psd_distance(Z, Y);
relerr = abs(factorOnly - direct) / direct;
assert(relerr < 5e-13, ...
    'Factor-space distance relative error %.3e is too large.', relerr);

assert(factor_psd_distance(zeros(11, 0), zeros(11, 0)) == 0);

prob = make_diffusion_lowrank_problem(40, 3);
assert(~isfield(prob, 'U'), 'The optimized problem must not store a dense sine basis.');
V = randn(prob.m, 6);
j = (1:prob.m)';
k = 1:prob.m;
U = sqrt(2 / (prob.m + 1)) * sin(pi * j * k / (prob.m + 1));
beta = -prob.diffusion(2) * prob.lambda - prob.damping(2) ...
    + 0.5 * prob.Pi(2, 2);
expected = U * (exp(0.013 * beta) .* (U' * V));
actual = diffusion_factor_action(prob, 2, 0.013, V);
relerr = norm(actual - expected, 'fro') / norm(expected, 'fro');
assert(relerr < 2e-12, ...
    'Diffusion factor action relative error %.3e is too large.', relerr);

small = make_diffusion_lowrank_problem(30, 3);
euler = solve_diffusion_lowrank_euler_fast(small, 0.04, 0.02, 1e-12, 3);
midpoint = solve_diffusion_lowrank_midpoint_fast(small, 0.04, 0.02, 1e-12, 3);
assert(~isfield(euler, 'P') && ~isfield(midpoint, 'P'), ...
    'Timed factor solvers must not materialize full matrices.');
assert(all(cellfun(@(Z) size(Z, 1) == small.m, euler.Z)));
assert(all(cellfun(@(Z) size(Z, 1) == small.m, midpoint.Z)));
assert(isfinite(euler.finalUpdateResidual) && euler.finalUpdateResidual < 1e-10);
assert(isfinite(midpoint.finalUpdateResidual) && midpoint.finalUpdateResidual < 1e-10);

globalProb = make_diffusion_global_problem(20, 3);
assert(issparse(globalProb.A{1}));
j = (1:globalProb.m)';
k = 1:globalProb.m;
U = sqrt(2 / (globalProb.m + 1)) * sin(pi * j * k / (globalProb.m + 1));
expectedA = U * diag(-globalProb.diffusion(1) * globalProb.lambda ...
    - globalProb.damping(1)) * U';
relerr = norm(full(globalProb.A{1}) - expectedA, 'fro') / norm(expectedA, 'fro');
assert(relerr < 2e-13, 'Sparse diffusion matrix mismatch %.3e.', relerr);

referenceProb = make_diffusion_global_problem(5, 3);
spectral = solve_diffusion_spectral_reference(referenceProb, 0.03);
vectorized = solve_vectorized_expm(referenceProb, 0.03);
relerr = cell_error(spectral.P, vectorized.P);
assert(relerr < 5e-13, 'Spectral reference mismatch %.3e.', relerr);

% Verify sparse-plus-low-rank trajectory action and sparse Euler/midpoint feedback.
S = sparse(-diag(1:16) + diag(0.2 * ones(15, 1), 1));
U = randn(16, 2);
V = randn(16, 2);
X0 = randn(16, 3);
opStruct = struct('S', S, 'U', U, 'V', V);
[bStruct, ~] = sparse_factor_trajectory_action( ...
    opStruct, [0.02, 0.05], X0, struct('tol', 1e-12, 'krylovDim', 16));
[bFull, ~] = sparse_factor_trajectory_action( ...
    full(S) + U * V', [0.02, 0.05], X0, struct('tol', 1e-12, 'krylovDim', 16));
assert(norm(bStruct{1} - bFull{1}, 'fro') / norm(bFull{1}, 'fro') < 1e-12);
assert(norm(bStruct{2} - bFull{2}, 'fro') / norm(bFull{2}, 'fro') < 1e-12);

fbProb = make_sparse_nonnormal_problem(16, 3, 3, 1);
fbProb.Bu = cell(3, 1);
fbProbExplicit = fbProb;
F = randn(2, 16) / sqrt(16);
fbProb.F = F;
for i = 1:3
    fbProb.Bu{i} = randn(16, 2) / sqrt(16);
    fbProbExplicit.A{i} = fbProb.A{i} + sparse(fbProb.Bu{i} * F);
end
spOpts = struct('relTol', 1e-12, 'relTolHalf', 1e-12, 'quadOrder', 3, ...
    'action', struct('tol', 1e-12, 'krylovDim', 16));
eStruct = solve_sparse_lowrank_euler(fbProb, 0.04, 0.02, spOpts);
eExpl = solve_sparse_lowrank_euler(fbProbExplicit, 0.04, 0.02, spOpts);
mStruct = solve_sparse_lowrank_midpoint(fbProb, 0.04, 0.02, spOpts);
mExpl = solve_sparse_lowrank_midpoint(fbProbExplicit, 0.04, 0.02, spOpts);
eRef = solve_proposed(fbProbExplicit, 0.04, 0.02);
mRef = solve_proposed_midpoint(fbProbExplicit, 0.04, 0.02);
assert(cell_error(factors_to_cells(eStruct.Z), factors_to_cells(eExpl.Z)) < 1e-12);
assert(cell_error(factors_to_cells(mStruct.Z), factors_to_cells(mExpl.Z)) < 1e-12);
assert(cell_error(factors_to_cells(eStruct.Z), eRef.P) < 1e-6);
assert(cell_error(factors_to_cells(mStruct.Z), mRef.P) < 1e-6);

% Verify low-rank KDK and DKD Strang splitting against dense Strang flow.
kdkSol = solve_sparse_lowrank_strang(fbProbExplicit, 0.04, 0.02, 'kdk', spOpts);
dkdSol = solve_sparse_lowrank_strang(fbProbExplicit, 0.04, 0.02, 'dkd', spOpts);
kdkRef = dense_strang_ref(fbProbExplicit, 0.04, 0.02, 'kdk');
dkdRef = dense_strang_ref(fbProbExplicit, 0.04, 0.02, 'dkd');
assert(cell_error(factors_to_cells(kdkSol.Z), kdkRef) < 1e-6);
assert(cell_error(factors_to_cells(dkdSol.Z), dkdRef) < 1e-6);
kdkQuadRef = dense_strang_ref_quad(fbProbExplicit, 0.04, 0.02, 'kdk', 3);
dkdQuadRef = dense_strang_ref_quad(fbProbExplicit, 0.04, 0.02, 'dkd', 3);
assert(cell_error(factors_to_cells(kdkSol.Z), kdkQuadRef) < 1e-10);
assert(cell_error(factors_to_cells(dkdSol.Z), dkdQuadRef) < 1e-10);

% Verify family (5.3) c2=1 sparse low-rank Heun solver (order 2 + PSD + diagnostics).
rng(23);
heunProb = struct('m', 6, 'N', 2, 'Pi', [-0.6, 0.6; 0.4, -0.4]);
heunProb.A = cell(2, 1);
heunProb.Qfac = cell(2, 1);
heunProb.Q = cell(2, 1);
heunProb.P0fac = cell(2, 1);
heunProb.P0 = cell(2, 1);
for i = 1:2
    J = -2 * eye(6) + diag(1.4 * ones(5, 1), 1) + 0.1 * randn(6);
    heunProb.A{i} = sparse(J - 0.5 * i * eye(6));
    heunProb.Qfac{i} = randn(6, 2);
    heunProb.Q{i} = heunProb.Qfac{i} * heunProb.Qfac{i}';
    heunProb.P0fac{i} = zeros(6, 0);
    heunProb.P0{i} = zeros(6);
end
heunRef = solve_vectorized_expm(heunProb, 0.4);
heunOpts = struct('relTol', 1e-12, 'relTolHalf', 1e-12, 'quadOrder', 3, ...
    'action', struct('tol', 1e-12, 'krylovDim', 6, 'initialSteps', 1, 'maxReject', 100));
heunSteps = [8, 16, 32];
heunErr = zeros(size(heunSteps));
for idx = 1:numel(heunSteps)
    hStep = 0.4 / heunSteps(idx);
    solH = solve_sparse_lowrank_heun(heunProb, 0.4, hStep, heunOpts);
    solM = solve_sparse_lowrank_midpoint(heunProb, 0.4, hStep, heunOpts);
    assert(solH.maxFullPreCols > solM.maxFullPreCols, ...
        'Expected c2=1 full-step factor column count to exceed c2=1/2.');
    cellsH = factors_to_cells(solH.Z);
    assert(min_cell_eig(cellsH) >= -1e-14);
    heunErr(idx) = cell_error(cellsH, heunRef.P);
end
heunOrders = log2(heunErr(1:end-1) ./ heunErr(2:end));
assert(all(heunOrders > 1.9 & heunOrders < 2.15), ...
    'Unexpected c2=1 Heun observed orders: %s', mat2str(heunOrders));

fprintf('Low-rank scaling primitive tests passed.\n');
end

function P = dense_strang_ref_quad(prob, T, h, variant, quadOrder)
N = prob.N;
m = prob.m;
M = max(1, round(T / h));
h = T / M;
Koff = prob.Pi - diag(diag(prob.Pi));
P = prob.P0(:);
B = cell(N, 1);
for i = 1:N
    B{i} = full(prob.A{i}) + 0.5 * prob.Pi(i, i) * eye(m);
end
for step = 1:M
    if strcmpi(variant, 'kdk')
        P = apply_dense_K(P, Koff, 0.5 * h);
        P = apply_dense_Phi_quad(P, B, prob.Q, h, quadOrder);
        P = apply_dense_K(P, Koff, 0.5 * h);
    else
        if step == 1
            P = apply_dense_Phi_quad(P, B, prob.Q, 0.5 * h, quadOrder);
        end
        P = apply_dense_K(P, Koff, h);
        if step < M
            P = apply_dense_Phi_quad(P, B, prob.Q, h, quadOrder);
        else
            P = apply_dense_Phi_quad(P, B, prob.Q, 0.5 * h, quadOrder);
        end
    end
end
end

function Pout = apply_dense_Phi_quad(P, B, Q, dt, quadOrder)
[nodes, weights] = positive_gauss_quadrature(dt, quadOrder);
N = numel(P);
Pout = cell(N, 1);
for i = 1:N
    E = expm(dt * B{i});
    YQ = zeros(size(Q{i}));
    for q = 1:numel(nodes)
        Eq = expm(nodes(q) * B{i});
        YQ = YQ + weights(q) * (Eq' * Q{i} * Eq);
    end
    Pout{i} = symm(E' * P{i} * E + YQ);
end
end

function P = dense_strang_ref(prob, T, h, variant)
N = prob.N;
m = prob.m;
M = max(1, round(T / h));
h = T / M;
Koff = prob.Pi - diag(diag(prob.Pi));
P = prob.P0(:);
B = cell(N, 1);
for i = 1:N
    B{i} = full(prob.A{i}) + 0.5 * prob.Pi(i, i) * eye(m);
end
for step = 1:M
    if strcmpi(variant, 'kdk')
        P = apply_dense_K(P, Koff, 0.5 * h);
        P = apply_dense_Phi(P, B, prob.Q, h);
        P = apply_dense_K(P, Koff, 0.5 * h);
    else
        P = apply_dense_Phi(P, B, prob.Q, 0.5 * h);
        P = apply_dense_K(P, Koff, h);
        P = apply_dense_Phi(P, B, prob.Q, 0.5 * h);
    end
end
end

function Pout = apply_dense_K(P, Koff, dt)
EK = expm(dt * Koff);
N = numel(P);
m = size(P{1}, 1);
Pout = cell(N, 1);
for i = 1:N
    acc = zeros(m);
    for j = 1:N
        acc = acc + EK(i, j) * P{j};
    end
    Pout{i} = symm(acc);
end
end

function Pout = apply_dense_Phi(P, B, Q, dt)
N = numel(P);
Pout = cell(N, 1);
for i = 1:N
    E = expm(dt * B{i});
    [U, T] = schur(B{i}, 'complex');
    YQ = solve_lyap_schur(U, T, E' * Q{i} * E - Q{i});
    Pout{i} = symm(E' * P{i} * E + YQ);
end
end
