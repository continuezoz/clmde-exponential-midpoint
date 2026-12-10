function Y = solve_lyap_schur(U, T, rhs, isRealProblem)
%SOLVE_LYAP_SCHUR Solve B'*Y + Y*B = rhs using complex Schur factors.
%   Y = SOLVE_LYAP_SCHUR(U, T, RHS) solves B' * Y + Y * B = RHS where
%   [U, T] = schur(full(B), 'complex'), returning a Hermitianized solution.

if nargin < 4 || isempty(isRealProblem)
    isRealProblem = false;
end

m = size(T, 1);
if m > 0
    d = diag(T);
    minSum = min(abs(conj(d) + d.'), [], 'all');
    if minSum <= 1e-12 * max(1, norm(T, 'fro'))
        error('solve_lyap_schur:SingularOperator', ...
            ['Local Lyapunov operator is singular or nearly singular ' ...
             '(min |conj(lambda_p)+lambda_q| = %.3e); use lyap_integral_expm instead.'], ...
            minSum);
    end
end
R = U' * rhs * U;
Th = T';
Yh = zeros(m, m, 'like', R);
I = eye(m, 'like', R);

for q = 1:m
    if q == 1
        v = R(:, 1);
    else
        v = R(:, q) - Yh(:, 1:(q - 1)) * T(1:(q - 1), q);
    end
    Yh(:, q) = (Th + T(q, q) * I) \ v;
end

Y = U * Yh * U';
if isRealProblem || (isreal(U) && isreal(rhs) && isreal(T))
    Y = real(Y);
elseif isreal(rhs)
    maxY = max(abs(Y(:)));
    if maxY > 0 && max(abs(imag(Y(:)))) <= 1e-12 * maxY
        Y = real(Y);
    end
end
Y = symm(Y);
end
