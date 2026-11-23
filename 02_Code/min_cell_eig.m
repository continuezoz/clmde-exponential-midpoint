function val = min_cell_eig(P)
%MIN_CELL_EIG Smallest eigenvalue among a cell array of symmetric matrices.

val = inf;
for i = 1:numel(P)
    ev = eig(symm(P{i}));
    val = min(val, min(real(ev)));
end
end
