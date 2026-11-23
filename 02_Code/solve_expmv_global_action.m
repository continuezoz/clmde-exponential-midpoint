function out = solve_expmv_global_action(prob, T)
%SOLVE_EXPMV_GLOBAL_ACTION Global affine action using MATLAB's EXPMV.

z0 = stack_cells(prob.P0);
v0 = [z0; 1];
Afun = @(flag, X) global_affine_expmv(flag, X, prob);
wT = expmv(Afun, v0, T);

out.P = unstack_cells(wT(1:end - 1), prob.m, prob.N);
out.affineCoordinate = wT(end);
out.dimension = numel(z0);
end
