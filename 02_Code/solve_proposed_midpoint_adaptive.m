function out = solve_proposed_midpoint_adaptive(prob, T, opts)
%SOLVE_PROPOSED_MIDPOINT_ADAPTIVE Adaptive step-doubling midpoint trial.

if nargin < 3
    opts = struct();
end
relTol = get_opt(opts, 'relTol', 1e-5);
absTol = get_opt(opts, 'absTol', 1e-12);
h = get_opt(opts, 'initialStep', T / 16);
hMin = get_opt(opts, 'minStep', T * 1e-10);
hMax = get_opt(opts, 'maxStep', T / 2);
safety = get_opt(opts, 'safety', 0.9);
maxSteps = get_opt(opts, 'maxSteps', 100000);

m = prob.m;
N = prob.N;
Pi = prob.Pi;
B = cell(N, 1);
U = cell(N, 1);
Tschur = cell(N, 1);
isSingularOrIllCond = false(N, 1);
bNorms = zeros(N, 1);
for i = 1:N
    B{i} = full(prob.A{i}) + 0.5 * Pi(i, i) * eye(m);
    bNorms(i) = norm(B{i}, 'fro');
    [U{i}, Tschur{i}] = schur(B{i}, 'complex');
    d = diag(Tschur{i});
    minRcond = inf;
    if m > 0
        Th = Tschur{i}';
        Im = eye(m);
        for q = 1:m
            minRcond = min(minRcond, rcond(Th + d(q) * Im));
        end
    end
    isSingularOrIllCond(i) = m > 0 && ( ...
        min(abs(conj(d) + d.'), [], 'all') <= 1e-10 * max(1, norm(Tschur{i}, 'fro')) || ...
        minRcond < 1e-10);
end

P = prob.P0(:);
t = 0;
accepted = 0;
rejected = 0;
errMax = 0;
minEig = min_cell_eig(P);
tvals = zeros(maxSteps + 1, 1);
hvals = zeros(maxSteps, 1);
errvals = zeros(maxSteps, 1);
tvals(1) = 0;

while t < T - 10 * eps(T)
    if accepted + rejected >= maxSteps
        error('Adaptive midpoint exceeded maxSteps=%d.', maxSteps);
    end
    remaining = T - t;
    h = min([h, hMax, remaining]);
    if h < hMin && remaining > hMin
        error('Adaptive midpoint step size %.3e fell below minStep %.3e.', h, hMin);
    end

    Pbig = midpoint_step(prob, P, h, B, U, Tschur, isSingularOrIllCond, bNorms);
    Phalf = midpoint_step(prob, P, 0.5 * h, B, U, Tschur, isSingularOrIllCond, bNorms);
    Psmall = midpoint_step(prob, Phalf, 0.5 * h, B, U, Tschur, isSingularOrIllCond, bNorms);

    defect = cell_norm_diff(Psmall, Pbig) / 3;
    scale = absTol + relTol * max(cell_norm(Psmall), cell_norm(P));
    errRatio = defect / scale;

    if errRatio <= 1
        accepted = accepted + 1;
        t = t + h;
        P = Psmall;
        tvals(accepted + 1) = t;
        hvals(accepted) = h;
        errvals(accepted) = errRatio;
        errMax = max(errMax, errRatio);
        minEig(end + 1, 1) = min_cell_eig(P); %#ok<AGROW>
        h = h * step_factor(errRatio, safety);
    else
        rejected = rejected + 1;
        h = h * max(0.2, safety * errRatio^(-1 / 3));
    end
end

out.P = P;
out.t = tvals(1:accepted + 1);
out.hAccepted = hvals(1:accepted);
out.errRatio = errvals(1:accepted);
out.steps = accepted;
out.rejected = rejected;
out.minEig = minEig;
out.maxErrRatio = errMax;
out.relTol = relTol;
out.absTol = absTol;
end

function Pnew = midpoint_step(prob, Pold, h, B, U, Tschur, isSingularOrIllCond, bNorms)
N = prob.N;
Pi = prob.Pi;
E = cell(N, 1);
Ehalf = cell(N, 1);
for i = 1:N
    E{i} = expm(h * B{i});
    Ehalf{i} = expm(0.5 * h * B{i});
end

Cleft = cell(N, 1);
for i = 1:N
    C = prob.Q{i};
    for j = 1:N
        if j ~= i
            C = C + Pi(i, j) * Pold{j};
        end
    end
    Cleft{i} = symm(C);
end

Pmid = cell(N, 1);
for i = 1:N
    if isSingularOrIllCond(i) || 0.5 * h * bNorms(i) <= 1e-4
        Yhalf = lyap_integral_expm(B{i}, Cleft{i}, 0.5 * h);
    else
        rhsHalf = Ehalf{i}' * Cleft{i} * Ehalf{i} - Cleft{i};
        Yhalf = solve_lyap_schur(U{i}, Tschur{i}, rhsHalf, isreal(B{i}) && isreal(Cleft{i}));
    end
    Pmid{i} = symm(Ehalf{i}' * Pold{i} * Ehalf{i} + Yhalf);
end

Pnew = cell(N, 1);
for i = 1:N
    Cmid = prob.Q{i};
    for j = 1:N
        if j ~= i
            Cmid = Cmid + Pi(i, j) * Pmid{j};
        end
    end
    Cmid = symm(Cmid);
    if isSingularOrIllCond(i) || h * bNorms(i) <= 1e-4
        Y = lyap_integral_expm(B{i}, Cmid, h);
    else
        rhs = E{i}' * Cmid * E{i} - Cmid;
        Y = solve_lyap_schur(U{i}, Tschur{i}, rhs, isreal(B{i}) && isreal(Cmid));
    end
    Pnew{i} = symm(E{i}' * Pold{i} * E{i} + Y);
end
end

function val = get_opt(opts, name, default)
if isfield(opts, name) && ~isempty(opts.(name))
    val = opts.(name);
else
    val = default;
end
end

function factor = step_factor(errRatio, safety)
if errRatio == 0
    factor = 2.5;
else
    factor = min(2.5, max(0.3, safety * errRatio^(-1 / 3)));
end
end

function nrm = cell_norm(P)
nrm2 = 0;
for i = 1:numel(P)
    nrm2 = nrm2 + norm(P{i}, 'fro')^2;
end
nrm = sqrt(nrm2);
end

function nrm = cell_norm_diff(A, B)
nrm2 = 0;
for i = 1:numel(A)
    nrm2 = nrm2 + norm(A{i} - B{i}, 'fro')^2;
end
nrm = sqrt(nrm2);
end
