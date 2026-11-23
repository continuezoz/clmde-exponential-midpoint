function relres = coupled_residual_norm(Pnew, Pold, prob, h)
%COUPLED_RESIDUAL_NORM Relative residual proxy for coupled Lyapunov steps.
%
% Pnew and Pold may contain dense matrices or low-rank factors. For the
% diffusion experiments, factors are transformed to the sine basis so the
% residual of the uncompressed exponential Euler update can be evaluated
% without forming dense diffusion matrices.

N = prob.N;

if isfield(prob, 'U') && isfield(prob, 'lambda')
    relres = diffusion_residual(Pnew, Pold, prob, h);
    return;
end

num = 0;
den = 0;
for i = 1:N
    Ai = prob.A{i};
    Qi = prob.Q{i};
    rhs = Ai' * Pnew{i} + Pnew{i} * Ai + Qi;
    for j = 1:N
        rhs = rhs + prob.Pi(i, j) * Pnew{j};
    end
    res = (Pnew{i} - Pold{i}) / h - rhs;
    num = num + norm(res, 'fro')^2;
    den = den + norm(rhs, 'fro')^2 + eps;
end
relres = sqrt(num / den);
end

function relres = diffusion_residual(Znew, Zold, prob, h)
N = prob.N;
U = prob.U;
Pi = prob.Pi;
[nodes, weights] = positive_quadrature_local(h, 3);
ZhatNew = cell(N, 1);
ZhatOld = cell(N, 1);
Ghat = cell(N, 1);

for i = 1:N
    ZhatNew{i} = to_spectral_factor(Znew{i}, U);
    ZhatOld{i} = to_spectral_factor(Zold{i}, U);
    Ghat{i} = U' * prob.G{i};
end

num = 0;
den = 0;
for i = 1:N
    beta = -prob.diffusion(i) * prob.lambda - prob.damping(i) ...
        + 0.5 * Pi(i, i);
    source = Ghat{i};
    for j = 1:N
        if j ~= i && Pi(i, j) > 0
            source = [source, sqrt(Pi(i, j)) * ZhatOld{j}]; %#ok<AGROW>
        end
    end
    blocks = cell(1 + numel(nodes), 1);
    blocks{1} = exp(h * beta) .* ZhatOld{i};
    for q = 1:numel(nodes)
        blocks{q + 1} = sqrt(weights(q)) * (exp(nodes(q) * beta) .* source);
    end
    Ztarget = [blocks{:}];
    Ptarget = Ztarget * Ztarget';
    PnewHat = ZhatNew{i} * ZhatNew{i}';
    res = PnewHat - Ptarget;
    num = num + norm(res, 'fro')^2;
    den = den + norm(Ptarget, 'fro')^2 + eps;
end
relres = sqrt(num / den);
end

function Zhat = to_spectral_factor(X, U)
m = size(U, 1);
if isempty(X)
    Zhat = zeros(m, 0);
elseif size(X, 1) == m && size(X, 2) == m
    [V, D] = eig(symm(X));
    d = max(real(diag(D)), 0);
    keep = d > max(d) * 1e-14;
    Zhat = U' * (V(:, keep) * diag(sqrt(d(keep))));
else
    Zhat = U' * X;
end
end

function [nodes, weights] = positive_quadrature_local(h, order)
if order == 1
    nodes = h / 2;
    weights = h;
elseif order == 2
    nodes = h * [0.5 - sqrt(3) / 6, 0.5 + sqrt(3) / 6];
    weights = h * [0.5, 0.5];
elseif order == 3
    nodes = h * [0.5 - sqrt(15) / 10, 0.5, 0.5 + sqrt(15) / 10];
    weights = h * [5 / 18, 4 / 9, 5 / 18];
else
    error('Only quadrature orders 1, 2, and 3 are used in this diagnostic.');
end
end
