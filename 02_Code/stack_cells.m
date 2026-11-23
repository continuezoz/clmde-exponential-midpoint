function z = stack_cells(P)
%STACK_CELLS Stack matrix cells by vec order.

N = numel(P);
m = size(P{1}, 1);
z = zeros(N * m * m, 1);
for i = 1:N
    idx = (i - 1) * m * m + (1:m * m);
    z(idx) = P{i}(:);
end
end
