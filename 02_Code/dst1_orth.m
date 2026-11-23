function Y = dst1_orth(X)
%DST1_ORTH Orthonormal type-I discrete sine transform along rows.

m = size(X, 1);
if m == 0
    Y = X;
    return;
end
z = zeros(1, size(X, 2), 'like', X);
W = [z; X; z; -flipud(X)];
F = fft(W, [], 1);
Y = -imag(F(2:m + 1, :)) / sqrt(2 * (m + 1));
end
