function Y = diffusion_factor_action(prob, i, t, V)
%DIFFUSION_FACTOR_ACTION Apply exp(t*B_i') to a thin factor by DST-I.

if isempty(V)
    Y = V;
    return;
end
beta = -prob.diffusion(i) * prob.lambda - prob.damping(i) ...
    + 0.5 * prob.Pi(i, i);
Y = dst1_orth(exp(t * beta) .* dst1_orth(V));
end
