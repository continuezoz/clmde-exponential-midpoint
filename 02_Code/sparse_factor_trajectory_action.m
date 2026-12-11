function [blocks, stats] = sparse_factor_trajectory_action(Bt, times, V, opts)
%SPARSE_FACTOR_TRAJECTORY_ACTION Evaluate exp(t * Bt) * V along sorted times.
%   [BLOCKS, STATS] = SPARSE_FACTOR_TRAJECTORY_ACTION(BT, TIMES, V, OPTS)
%   approximates exp(TIMES(q) * BT) * V for each time point TIMES(q) >= 0
%   by marching a single adaptive Krylov trajectory over [0, max(TIMES)] and
%   harvesting intermediate time points directly from accepted Krylov bases.

if nargin < 4 || isempty(opts)
    opts = struct();
end
if ~isfield(opts, 'tol') || isempty(opts.tol)
    opts.tol = 1e-10;
end
if ~isfield(opts, 'krylovDim') || isempty(opts.krylovDim)
    opts.krylovDim = 30;
end
if ~isfield(opts, 'initialSteps') || isempty(opts.initialSteps)
    opts.initialSteps = 1;
end
if ~isfield(opts, 'maxReject') || isempty(opts.maxReject)
    opts.maxReject = 50;
end
if ~(isnumeric(opts.tol) && isreal(opts.tol) && isscalar(opts.tol) && ...
        isfinite(opts.tol) && opts.tol > 0)
    error('sparse_factor_trajectory_action:InvalidTolerance', ...
        'opts.tol must be a finite positive scalar.');
end
if ~(isnumeric(opts.krylovDim) && isreal(opts.krylovDim) && ...
        isscalar(opts.krylovDim) && isfinite(opts.krylovDim) && ...
        opts.krylovDim >= 1 && opts.krylovDim == fix(opts.krylovDim))
    error('sparse_factor_trajectory_action:InvalidKrylovDim', ...
        'opts.krylovDim must be a positive integer.');
end

nTimes = numel(times);
blocks = cell(1, nTimes);
stats = struct('matvecs', 0, 'maxBasis', 0, 'acceptedSteps', 0, ...
    'rejectedSteps', 0, 'estimatedError', 0);

if nTimes == 0
    return;
end

[m, p] = size(V);
for q = 1:nTimes
    blocks{q} = zeros(m, p, 'like', V);
end
if p == 0
    return;
end

[sortedTimes, order] = sort(times(:).', 'ascend');
if any(sortedTimes < 0)
    error('sparse_factor_trajectory_action:NegativeTime', ...
        'Expected non-negative trajectory evaluation times.');
end

horizon = sortedTimes(end);
if horizon == 0
    for q = 1:nTimes
        blocks{order(q)} = V;
    end
    return;
end

nextIdx = 1;
while nextIdx <= nTimes && sortedTimes(nextIdx) == 0
    blocks{order(nextIdx)} = V;
    nextIdx = nextIdx + 1;
end

nzCols = find(vecnorm(V, 2, 1) > 0);
if isempty(nzCols) || nextIdx > nTimes
    return;
end

nNz = numel(nzCols);
Ynz = V(:, nzCols);
tCur = 0;
remaining = horizon;
dt = horizon / max(1, opts.initialSteps);
kEff = min(opts.krylovDim, m);
isStructOp = isstruct(Bt) && all(isfield(Bt, {'S', 'U', 'V'}));
if kEff >= 15 && (isStructOp || ~isa(Bt, 'function_handle'))
    if isStructOp
        normBt = norm(Bt.S, 1) + norm(Bt.U, 1) * norm(Bt.V, inf);
    else
        normBt = norm(Bt, 1);
    end
    if normBt > 0
        dt = min(dt, (0.35 * kEff^2) / normBt);
    end
end
timeEps = 10 * eps(horizon);

while remaining > timeEps && nextIdx <= nTimes
    dt = min(dt, remaining);
    [V1, H1, beta1, nMv1, maxK1, hasRes1, hLast1] = batched_arnoldi_basis( ...
        Bt, Ynz, opts.krylovDim);
    if min(opts.krylovDim, m) == 1 && hasRes1
        error('sparse_factor_trajectory_action:InsufficientKrylovDim', ...
            'krylovDim=1 cannot converge on a non-invariant subspace; use krylovDim >= 2.');
    end
    Ehalf1 = batched_expm_pade13(0.5 * dt * H1);
    cHalf = reshape(beta1, 1, 1, []) .* Ehalf1(:, 1, :);
    Yhalf = reshape(pagemtimes(V1, cHalf), m, nNz);
    cFull = pagemtimes(Ehalf1, cHalf);
    Yfull = reshape(pagemtimes(V1, cFull), m, nNz);

    [V2, H2, beta2, nMv2, maxK2, ~, hLast2] = batched_arnoldi_basis( ...
        Bt, Yhalf, opts.krylovDim);
    Ehalf2 = batched_expm_pade13(0.5 * dt * H2);
    cFine = reshape(beta2, 1, 1, []) .* Ehalf2(:, 1, :);
    Yfine = reshape(pagemtimes(V2, cFine), m, nNz);

    stats.matvecs = stats.matvecs + nMv1 + nMv2;
    stats.maxBasis = max([stats.maxBasis, maxK1, maxK2]);

    diffCols = vecnorm(Yfine - Yfull, 2, 1);
    scaleCols = max(vecnorm(Yfine, 2, 1), vecnorm(Ynz, 2, 1));
    err = max(diffCols ./ max(scaleCols, realmin));
    target = opts.tol * max(dt / horizon, 0.1);

    failTau = NaN;
    if err <= target && (any(hLast1 > 0) || any(hLast2 > 0))
        glX = [0.5 - sqrt(15) / 10, 0.5, 0.5 + sqrt(15) / 10];
        glW = [5 / 18, 8 / 18, 5 / 18];
        halfRes1 = integrated_arnoldi_residual( ...
            H1, hLast1, 0.5 * dt, glX, glW);
        endResVec = halfRes1 + (beta2 ./ max(beta1, realmin)) .* ...
            integrated_arnoldi_residual(H2, hLast2, 0.5 * dt, glX, glW);
        endRes = max(endResVec);
        if endRes > err
            err = endRes;
        end
        isLastCheck = (remaining - dt) <= timeEps;
        qIdx = nextIdx;
        while qIdx <= nTimes && ...
                (isLastCheck || sortedTimes(qIdx) <= tCur + dt + timeEps)
            tau = sortedTimes(qIdx) - tCur;
            if tau > timeEps && abs(tau - dt) > timeEps
                tauClamped = min(tau, dt);
                if tauClamped <= 0.5 * dt
                    nodeErrVec = integrated_arnoldi_residual( ...
                        H1, hLast1, tauClamped, glX, glW);
                else
                    remRes2 = (beta2 ./ max(beta1, realmin)) .* ...
                        integrated_arnoldi_residual( ...
                            H2, hLast2, tauClamped - 0.5 * dt, glX, glW);
                    nodeErrVec = halfRes1 + remRes2;
                end
                nodeErr = max(nodeErrVec);
                if nodeErr > err
                    err = nodeErr;
                end
                if nodeErr > target && isnan(failTau)
                    failTau = tauClamped;
                end
            end
            qIdx = qIdx + 1;
        end
    end

    if err <= target
        isLastStep = (remaining - dt) <= timeEps;
        while nextIdx <= nTimes && ...
                (isLastStep || sortedTimes(nextIdx) <= tCur + dt + timeEps)
            tau = min(max(sortedTimes(nextIdx) - tCur, 0), dt);
            if abs(tau - dt) <= timeEps
                Yq = Yfine;
            elseif abs(tau - 0.5 * dt) <= timeEps
                Yq = Yhalf;
            elseif tau == 0
                Yq = Ynz;
            elseif tau < 0.5 * dt
                Eq = batched_expm_pade13(tau * H1);
                cq = reshape(beta1, 1, 1, []) .* Eq(:, 1, :);
                Yq = reshape(pagemtimes(V1, cq), m, nNz);
            else
                Eq = batched_expm_pade13((tau - 0.5 * dt) * H2);
                cq = reshape(beta2, 1, 1, []) .* Eq(:, 1, :);
                Yq = reshape(pagemtimes(V2, cq), m, nNz);
            end
            blocks{order(nextIdx)}(:, nzCols) = Yq;
            nextIdx = nextIdx + 1;
        end

        Ynz = Yfine;
        tCur = tCur + dt;
        remaining = max(0, horizon - tCur);
        stats.acceptedSteps = stats.acceptedSteps + 1;
        stats.estimatedError = stats.estimatedError + err;

        if err == 0
            growth = 2;
        else
            growth = min(2, max(0.5, 0.9 * (target / err)^(1 / 2)));
        end
        dt = min(max(dt * growth, eps(horizon)), max(remaining, eps(horizon)));
        if all(vecnorm(Ynz, 2, 1) == 0)
            break;
        end
    else
        stats.rejectedSteps = stats.rejectedSteps + 1;
        if stats.rejectedSteps > opts.maxReject
            error('sparse_factor_trajectory_action:NoConvergence', ...
                'Batched step-doubling rejected more than %d steps.', ...
                opts.maxReject);
        end
        if dt <= 100 * eps(horizon)
            error('sparse_factor_trajectory_action:NoConvergence', ...
                'Batched step size reached precision floor (dt=%.3e) without meeting tolerance.', dt);
        end
        dtNew = dt * max(0.1, 0.8 * (target / err)^(1 / 2));
        if ~isnan(failTau)
            dt = min(dtNew, failTau);
        else
            dt = dtNew;
        end
    end
end
end

function resInt = integrated_arnoldi_residual(H, hLast, span, glX, glW)
k = size(H, 1);
p = size(H, 3);
acc = zeros(1, p, 'like', hLast);
for q = 1:3
    Eq = batched_expm_pade13((span * glX(q)) * H);
    acc = acc + (span * glW(q)) * reshape(abs(Eq(end, 1, :)), 1, []);
end
Haug = zeros(k + 1, k + 1, p, 'like', H);
Haug(1:k, 1:k, :) = span * H;
Haug(1, k + 1, :) = span;
Eaug = batched_expm_pade13(Haug);
phi1Int = reshape(abs(Eaug(k, k + 1, :)), 1, []);
resInt = hLast .* max(acc, phi1Int);
end

function [Vbasis, H, beta, totalMatvecs, maxK, hasResidual, hLast] = batched_arnoldi_basis( ...
    Bt, X, krylovDim)
[m, p] = size(X);
kmax = min(krylovDim, m);
beta = vecnorm(X, 2, 1);
alive = beta > 0;
allAlive = all(alive);
kUsed = zeros(1, p);
kUsed(alive) = kmax;
totalMatvecs = 0;
maxK = 0;
hasResidual = false;
hLast = zeros(1, p, 'like', X);

Vbasis = zeros(m, kmax, p, 'like', X);
H = zeros(kmax, kmax, p, 'like', X);
if ~any(alive) || kmax == 0
    return;
end

if allAlive
    Vbasis(:, 1, :) = reshape(X ./ beta, m, 1, p);
else
    Vbasis(:, 1, alive) = reshape( ...
        X(:, alive) ./ beta(alive), m, 1, nnz(alive));
end
isStructOp = isstruct(Bt) && all(isfield(Bt, {'S', 'U', 'V'}));
isFun = isa(Bt, 'function_handle');

for j = 1:kmax
    Vcur = reshape(Vbasis(:, j, :), m, p);
    if isStructOp
        W = Bt.S * Vcur + Bt.U * (Bt.V' * Vcur);
        if ~allAlive
            W(:, ~alive) = 0;
        end
    elseif isFun
        W = zeros(m, p, 'like', X);
        for c = find(alive)
            W(:, c) = Bt(Vcur(:, c));
        end
    elseif allAlive
        W = Bt * Vcur;
    else
        W = Bt * Vcur;
        W(:, ~alive) = 0;
    end
    totalMatvecs = totalMatvecs + nnz(alive);

    Wpage = reshape(W, m, 1, p);
    % Full zero-padded Vbasis avoids slow 3D slice copies and keeps zero cols inactive.
    for pass = 1:2
        c = pagemtimes(Vbasis, 'ctranspose', Wpage, 'none');
        H(1:j, j, :) = H(1:j, j, :) + c(1:j, 1, :);
        Wpage = Wpage - pagemtimes(Vbasis, c);
    end

    wn = sqrt(sum(abs(Wpage).^2, 1));
    wnVec = reshape(wn, 1, p);
    hColNorm = reshape(sqrt(sum(abs(H(1:j, j, :)).^2, 1)), 1, p);
    broken = alive & (wnVec <= 10 * eps * max(1, hColNorm));
    if any(broken)
        kUsed(broken) = j;
        alive(broken) = false;
        allAlive = false;
    end
    if j == kmax
        hLast(alive) = wnVec(alive);
    end
    if j < kmax
        if ~any(alive)
            break;
        end
        if allAlive
            Vbasis(:, j + 1, :) = Wpage ./ wn;
            H(j + 1, j, :) = wn;
        else
            Vbasis(:, j + 1, alive) = Wpage(:, 1, alive) ./ wn(:, 1, alive);
            H(j + 1, j, alive) = wn(:, 1, alive);
        end
    end
end

hasResidual = any(alive);
maxK = max(kUsed);
end

function E = batched_expm_pade13(A)
if isempty(A) || size(A, 1) == 0 || size(A, 3) == 0
    E = zeros(size(A), 'like', A);
    return;
end

k = size(A, 1);
p = size(A, 3);
b = [64764752532480000, 32382376266240000, 7771770303897600, ...
    1187353796428800, 129060195264000, 10559470521600, 670442572800, ...
    33522128640, 1323241920, 40840800, 960960, 16380, 182, 1];
theta13 = 5.371920351148152;

normA = max(sum(abs(A), 1), [], [2, 3]);
s = max(0, ceil(log2(max(normA / theta13, realmin))));
As = A * (0.5^s);

I = repmat(eye(k, 'like', A), 1, 1, p);
A2 = pagemtimes(As, As);
A4 = pagemtimes(A2, A2);
A6 = pagemtimes(A4, A2);

U = pagemtimes(As, pagemtimes(A6, b(14) * A6 + b(12) * A4 + b(10) * A2) + ...
    b(8) * A6 + b(6) * A4 + b(4) * A2 + b(2) * I);
V = pagemtimes(A6, b(13) * A6 + b(11) * A4 + b(9) * A2) + ...
    b(7) * A6 + b(5) * A4 + b(3) * A2 + b(1) * I;

E = pagemldivide(V - U, V + U);
for q = 1:s
    E = pagemtimes(E, E);
end
end
