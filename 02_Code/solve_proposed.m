function out = solve_proposed(prob, T, h, trackMinEig)
%SOLVE_PROPOSED Structure-preserving exponential Euler solver.

if nargin < 4 || isempty(trackMinEig)
    trackMinEig = false;
end

m = prob.m;
N = prob.N;
Pi = prob.Pi;
M = max(1, round(T / h));
h = T / M;

B = cell(N, 1);
E = cell(N, 1);
U = cell(N, 1);
Tschur = cell(N, 1);
useExpm = false(N, 1);
YQ = cell(N, 1);
for i = 1:N
    B{i} = full(prob.A{i}) + 0.5 * Pi(i, i) * eye(m);
    E{i} = expm(h * B{i});
    [U{i}, Tschur{i}] = schur(B{i}, 'complex');
    d = diag(Tschur{i});
    minRcond = inf;
    if m > 0
        Th = Tschur{i}';
        Im = eye(m);
        for q = 1:m
            minRcond = min(minRcond, rcond(Th + d(q) * Im));
        end
    end
    useExpm(i) = m > 0 && ( ...
        min(abs(conj(d) + d.'), [], 'all') <= 1e-10 * max(1, norm(Tschur{i}, 'fro')) || ...
        minRcond < 1e-10 || ...
        h * norm(B{i}, 'fro') <= 1e-4);
    Qsym = symm(prob.Q{i});
    if useExpm(i)
        YQ{i} = lyap_integral_expm(B{i}, Qsym, h);
    else
        rhsQ = E{i}' * Qsym * E{i} - Qsym;
        YQ{i} = solve_lyap_schur(U{i}, Tschur{i}, rhsQ, isreal(B{i}) && isreal(Qsym));
    end
end

P = prob.P0(:);
if trackMinEig
    minEig = zeros(M + 1, 1);
    minEig(1) = min_cell_eig(P);
else
    minEig = [];
end

for n = 1:M
    Pold = P;
    Pnew = cell(N, 1);
    for i = 1:N
        C_coup = zeros(m, m);
        hasCoup = false;
        for j = 1:N
            if j ~= i && Pi(i, j) ~= 0
                C_coup = C_coup + Pi(i, j) * Pold{j};
                hasCoup = true;
            end
        end
        if hasCoup
            C_coup = symm(C_coup);
            if useExpm(i)
                Ycoup = lyap_integral_expm(B{i}, C_coup, h);
            else
                rhsCoup = E{i}' * C_coup * E{i} - C_coup;
                Ycoup = solve_lyap_schur(U{i}, Tschur{i}, rhsCoup, isreal(B{i}) && isreal(C_coup));
            end
            Pnew{i} = symm(E{i}' * Pold{i} * E{i} + YQ{i} + Ycoup);
        else
            Pnew{i} = symm(E{i}' * Pold{i} * E{i} + YQ{i});
        end
    end
    P = Pnew;
    if trackMinEig
        minEig(n + 1) = min_cell_eig(P);
    end
end

out.P = P;
out.h = h;
out.steps = M;
out.t = linspace(0, T, M + 1).';
out.minEig = minEig;
end
