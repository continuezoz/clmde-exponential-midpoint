function bytes = estimate_global_action_storage(m, N, krylovDim)
%ESTIMATE_GLOBAL_ACTION_STORAGE Arnoldi-basis storage proxy in bytes.

d = N * m^2 + 1;
bytes = 8 * d * (krylovDim + 1) ...
    + 8 * (krylovDim + 1) * krylovDim;
end
