function out = solve_diffusion_spectral_reference(prob, T)
%SOLVE_DIFFUSION_SPECTRAL_REFERENCE Exact modal solution for validation.
%
% This routine exploits simultaneous diagonalization of the one-dimensional
% diffusion operators.  It is intended for moderate dimensions only because
% it materializes the full solution matrices and solves one small affine
% system for every pair of spatial modes.

m = prob.m;
N = prob.N;
if N ~= 3
    error('solve_diffusion_spectral_reference:ModeCount', ...
        'The diffusion reference is implemented for N=3.');
end

Ghat = cell(N, 1);
Qhat = cell(N, 1);
Phat = cell(N, 1);
for i = 1:N
    Ghat{i} = dst1_orth(prob.G{i});
    Qhat{i} = Ghat{i} * Ghat{i}';
    Phat{i} = zeros(m);
end

for p = 1:m
    for q = p:m
        decay = -(prob.lambda(p) + prob.lambda(q)) * prob.diffusion ...
            - 2 * prob.damping;
        D = prob.Pi + diag(decay);
        source = zeros(N, 1);
        for i = 1:N
            source(i) = Qhat{i}(p, q);
        end
        Aug = [D, source; zeros(1, N + 1)];
        E = expm(T * Aug);
        value = E(1:N, end);
        for i = 1:N
            Phat{i}(p, q) = value(i);
            Phat{i}(q, p) = value(i);
        end
    end
end

out.P = cell(N, 1);
for i = 1:N
    out.P{i} = dst1_orth(dst1_orth(Phat{i})')';
    out.P{i} = (out.P{i} + out.P{i}') / 2;
end
out.method = 'exact modal affine exponential';
end
