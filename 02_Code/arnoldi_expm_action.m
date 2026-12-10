function [y, stats] = arnoldi_expm_action(Afun, n, t, v, opts)
%ARNOLDI_EXPM_ACTION Matrix-free exp(t*A)*v by restarted Arnoldi.
%
% Acceptance uses step doubling.  The returned value is the more accurate
% two-half-step approximation, while the full-step result estimates error.

if nargin < 5
    opts = struct();
end
if ~isfield(opts, 'tol'), opts.tol = 1e-8; end
if ~isfield(opts, 'krylovDim'), opts.krylovDim = min(30, n); end
if ~isfield(opts, 'initialSteps'), opts.initialSteps = 1; end
if ~isfield(opts, 'maxReject'), opts.maxReject = 20; end
if ~(isnumeric(opts.tol) && isreal(opts.tol) && isscalar(opts.tol) && ...
        isfinite(opts.tol) && opts.tol > 0)
    error('arnoldi_expm_action:InvalidTolerance', ...
        'opts.tol must be a finite positive scalar.');
end
if ~(isnumeric(opts.krylovDim) && isreal(opts.krylovDim) && ...
        isscalar(opts.krylovDim) && isfinite(opts.krylovDim) && ...
        opts.krylovDim >= 1 && opts.krylovDim == fix(opts.krylovDim))
    error('arnoldi_expm_action:InvalidKrylovDim', ...
        'opts.krylovDim must be a positive integer.');
end

if t == 0 || norm(v) == 0
    y = v;
    stats = struct('acceptedSteps', 0, 'rejectedSteps', 0, ...
        'matvecs', 0, 'maxBasis', 0, 'estimatedError', 0);
    return;
end

direction = sign(t);
remaining = abs(t);
dt = remaining / max(1, opts.initialSteps);
y = v;
accepted = 0;
rejected = 0;
matvecs = 0;
maxBasis = 0;
errorSum = 0;

while remaining > 10 * eps(abs(t))
    dt = min(dt, remaining);
    % Share the initial Krylov basis between the dt and dt/2 evaluations.
    [V1, H1, beta1, k1, info1] = arnoldi_basis(Afun, n, y, opts.krylovDim);
    if k1 == 1 && info1.hNext > 10 * eps * max(1, abs(H1(1, 1)))
        error('arnoldi_expm_action:InsufficientKrylovDim', ...
            'krylovDim=1 cannot converge on a non-invariant subspace; use krylovDim >= 2.');
    end
    yFull = eval_arnoldi_expm(V1, H1, beta1, k1, direction * dt, y);
    yHalf = eval_arnoldi_expm(V1, H1, beta1, k1, direction * dt / 2, y);
    [yFine, infoHalf2] = arnoldi_single( ...
        Afun, n, direction * dt / 2, yHalf, opts.krylovDim);
    matvecs = matvecs + info1.matvecs + infoHalf2.matvecs;
    maxBasis = max([maxBasis, info1.basisSize, infoHalf2.basisSize]);

    scale = max(norm(yFine), norm(y));
    err = norm(yFine - yFull) / max(scale, realmin);
    target = opts.tol * max(dt / abs(t), 0.1);
    if err <= target
        y = yFine;
        remaining = max(0, remaining - dt);
        accepted = accepted + 1;
        errorSum = errorSum + err;
        if err == 0
            growth = 2;
        else
            growth = min(2, max(0.5, 0.9 * (target / err)^(1 / 2)));
        end
        dt = min(max(dt * growth, eps(abs(t))), max(remaining, eps(abs(t))));
    else
        rejected = rejected + 1;
        if rejected > opts.maxReject
            error('arnoldi_expm_action:NoConvergence', ...
                'Step-doubling estimator rejected more than %d steps.', opts.maxReject);
        end
        if dt <= 100 * eps(abs(t))
            error('arnoldi_expm_action:NoConvergence', ...
                'Step size reached precision floor (dt=%.3e) without meeting tolerance.', dt);
        end
        dt = dt * max(0.1, 0.8 * (target / err)^(1 / 2));
    end
end

stats = struct('acceptedSteps', accepted, 'rejectedSteps', rejected, ...
    'matvecs', matvecs, 'maxBasis', maxBasis, ...
    'estimatedError', errorSum);
end

function [y, info] = arnoldi_single(Afun, n, h, v, krylovDim)
[V, H, beta, k, info] = arnoldi_basis(Afun, n, v, krylovDim);
y = eval_arnoldi_expm(V, H, beta, k, h, v);
end

function [V, H, beta, k, info] = arnoldi_basis(Afun, n, v, krylovDim)
beta = norm(v);
if beta == 0
    V = zeros(n, 0, 'like', v);
    H = zeros(0, 0, 'like', v);
    k = 0;
    info = struct('matvecs', 0, 'basisSize', 0, 'hNext', 0);
    return;
end

kmax = min(krylovDim, n);
V = zeros(n, kmax + 1, 'like', v);
H = zeros(kmax + 1, kmax, 'like', v);
V(:, 1) = v / beta;
k = kmax;

for j = 1:kmax
    w = Afun(V(:, j));
    for pass = 1:2
        coeff = V(:, 1:j)' * w;
        H(1:j, j) = H(1:j, j) + coeff;
        w = w - V(:, 1:j) * coeff;
    end
    H(j + 1, j) = norm(w);
    if H(j + 1, j) <= 10 * eps * max(1, norm(H(1:j, j)))
        k = j;
        break;
    end
    V(:, j + 1) = w / H(j + 1, j);
end

info = struct('matvecs', k, 'basisSize', k, 'hNext', H(k + 1, k));
end

function y = eval_arnoldi_expm(V, H, beta, k, h, vRef)
if beta == 0 || k == 0
    y = zeros(size(vRef), 'like', vRef);
    return;
end
e1 = zeros(k, 1, 'like', vRef);
e1(1) = 1;
y = beta * V(:, 1:k) * (expm(h * H(1:k, 1:k)) * e1);
end
