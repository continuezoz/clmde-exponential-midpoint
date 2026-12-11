function relerr = cell_error(P, Pref)
%CELL_ERROR Relative Frobenius error for two cell arrays of matrices.

num = 0;
den = 0;
for i = 1:numel(P)
    num = num + norm(P{i} - Pref{i}, 'fro')^2;
    den = den + norm(Pref{i}, 'fro')^2;
end
if den == 0
    relerr = sqrt(num);
else
    relerr = sqrt(num / den);
end
end
