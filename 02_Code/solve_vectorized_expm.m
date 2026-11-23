function out = solve_vectorized_expm(prob, T)
%SOLVE_VECTORIZED_EXPM Dense vectorized matrix-exponential reference.

[L, q] = build_vectorized_system(prob);
z0 = stack_cells(prob.P0);
d = numel(z0);
Aug = [L, q; zeros(1, d), 0];
wT = expm(T * Aug) * [z0; 1];

out.P = unstack_cells(wT(1:d), prob.m, prob.N);
out.dimension = d;
out.globalMatrixEntries = numel(L);
end
