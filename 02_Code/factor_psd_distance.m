function value = factor_psd_distance(Z, Y)
%FACTOR_PSD_DISTANCE Frobenius distance between ZZ' and YY' from Gram data.

if size(Z, 1) ~= size(Y, 1)
    error('factor_psd_distance:DimensionMismatch', ...
        'The two factors must have the same number of rows.');
end
if isempty(Z) && isempty(Y)
    value = 0;
    return;
end
rZ = size(Z, 2);
[~, R] = qr([Z, Y], 0);
RZ = R(:, 1:rZ);
RY = R(:, rZ + 1:end);
value = norm(RZ * RZ' - RY * RY', 'fro');
end
