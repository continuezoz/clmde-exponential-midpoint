function out = solve_ode15s_vec(prob, T, relTol, absTol)
%SOLVE_ODE15S_VEC General-purpose vectorized ODE baseline.

if nargin < 3 || isempty(relTol)
    relTol = 1e-8;
end
if nargin < 4 || isempty(absTol)
    absTol = 1e-10;
end

[L, q] = build_vectorized_system(prob);
z0 = stack_cells(prob.P0);
opts = odeset('RelTol', relTol, 'AbsTol', absTol);
[~, Z] = ode15s(@(~, z) L * z + q, [0 T], z0, opts);
out.P = unstack_cells(Z(end, :).', prob.m, prob.N);
out.dimension = numel(z0);
out.relTol = relTol;
out.absTol = absTol;
end
