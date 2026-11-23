function relres = sparse_combined_residual(Z, target)
%SPARSE_COMBINED_RESIDUAL Relative Frobenius residual across mode factors.

numerator = 0;
denominator = 0;
for i = 1:numel(Z)
    distance = factor_psd_distance(Z{i}, target{i});
    scale = norm(target{i}' * target{i}, 'fro');
    numerator = numerator + distance^2;
    denominator = denominator + scale^2;
end
relres = sqrt(numerator / max(denominator, realmin));
end
