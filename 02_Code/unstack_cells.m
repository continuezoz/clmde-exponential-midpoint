function P = unstack_cells(z, m, N)
%UNSTACK_CELLS Convert stacked vector into matrix cells.

P = cell(N, 1);
for i = 1:N
    idx = (i - 1) * m * m + (1:m * m);
    P{i} = symm(reshape(z(idx), m, m));
end
end
