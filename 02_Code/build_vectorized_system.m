function [L, q] = build_vectorized_system(prob)
%BUILD_VECTORIZED_SYSTEM Assemble dz/dt = L z + q.

m = prob.m;
N = prob.N;
mm = m * m;
I = eye(m);
L = zeros(N * mm);
q = zeros(N * mm, 1);

for i = 1:N
    rows = (i - 1) * mm + (1:mm);
    Ai = prob.A{i};
    Lii = kron(I, Ai') + kron(Ai.', I) + prob.Pi(i, i) * eye(mm);
    L(rows, rows) = Lii;
    q(rows) = prob.Q{i}(:);
    for j = 1:N
        if j ~= i
            cols = (j - 1) * mm + (1:mm);
            L(rows, cols) = prob.Pi(i, j) * eye(mm);
        end
    end
end
end
