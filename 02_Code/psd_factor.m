function Z = psd_factor(P, tol)
%PSD_FACTOR Compute a compact factor Z such that P is approximately Z*Z'.

if nargin < 2
    tol = 1e-12;
end
P = symm(P);
[V, D] = eig(P);
d = real(diag(D));
scale = max(1, max(d));
idx = d > tol * scale;
if any(idx)
    Z = V(:, idx) * diag(sqrt(d(idx)));
else
    Z = zeros(size(P, 1), 0);
end
end
