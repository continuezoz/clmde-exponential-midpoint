function out = solve_forward_euler(prob, T, h)
%SOLVE_FORWARD_EULER Diagnostic explicit Euler baseline.

m = prob.m;
N = prob.N;
M = max(1, round(T / h));
h = T / M;
P = prob.P0(:);
minEig = zeros(M + 1, 1);
minEig(1) = min_cell_eig(P);

for n = 1:M
    Pold = P;
    Pnew = cell(N, 1);
    for i = 1:N
        rhs = prob.A{i}' * Pold{i} + Pold{i} * prob.A{i} + prob.Q{i};
        for j = 1:N
            rhs = rhs + prob.Pi(i, j) * Pold{j};
        end
        Pnew{i} = symm(Pold{i} + h * rhs);
    end
    P = Pnew;
    minEig(n + 1) = min_cell_eig(P);
end

out.P = P;
out.h = h;
out.steps = M;
out.t = linspace(0, T, M + 1).';
out.minEig = minEig;
end
