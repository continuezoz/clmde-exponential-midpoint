function Y = lyap_integral_expm(B, C, tau)
%LYAP_INTEGRAL_EXPM Compute int_0^tau exp(s*B') * C * exp(s*B) ds.
%   Y = LYAP_INTEGRAL_EXPM(B, C, TAU) evaluates the finite-horizon Lyapunov
%   integral using a scaling-and-squaring Van Loan block matrix exponential.
%   Unlike algebraic Lyapunov back-substitution, this routine remains valid
%   when B' and B have eigenvalues summing to zero or nearly zero.

Bfull = full(B);
Cfull = symm(full(C));
m = size(Bfull, 1);

if tau == 0 || m == 0
    Y = zeros(m, m, 'like', Bfull + Cfull);
    return;
end
if tau < 0
    error('lyap_integral_expm:NegativeStep', ...
        'Integration interval tau must be nonnegative.');
end

cScale = norm(Cfull, 'fro');
if cScale == 0
    Y = zeros(m, m, 'like', Bfull + Cfull);
    return;
end
Cn = Cfull / cScale;

scale = tau * norm(Bfull, 'inf');
if scale > 1
    k = ceil(log2(scale));
else
    k = 0;
end
delta = tau / (2^k);

Z = zeros(m, m, 'like', Bfull + Cn);
M = delta * [-Bfull', Cn; Z, Bfull];
F = expm(M);
Edelta = F(m + 1:2 * m, m + 1:2 * m);
Y = symm(Edelta' * F(1:m, m + 1:2 * m));

for step = 1:k
    Y = symm(Y + Edelta' * Y * Edelta);
    if step < k
        Edelta = Edelta * Edelta;
    end
end

Y = cScale * Y;
if isreal(Bfull) && isreal(Cfull)
    Y = real(Y);
elseif isreal(Cfull) && max(abs(imag(Y(:)))) <= 1e-12 * max(1, max(abs(Y(:))))
    Y = real(Y);
end
Y = symm(Y);
end
