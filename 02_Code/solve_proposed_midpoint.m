function out = solve_proposed_midpoint(prob, T, h, trackMinEig)
%SOLVE_PROPOSED_MIDPOINT Structure-preserving exponential midpoint trial.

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
Ehalf = cell(N, 1);
U = cell(N, 1);
Tschur = cell(N, 1);
useExpm = false(N, 1);
YQ = cell(N, 1);
YQhalf = cell(N, 1);
for i = 1:N
    B{i} = full(prob.A{i}) + 0.5 * Pi(i, i) * eye(m);
    E{i} = expm(h * B{i});
    Ehalf{i} = expm(0.5 * h * B{i});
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
        0.5 * h * norm(B{i}, 'fro') <= 1e-4);
    Qsym = symm(prob.Q{i});
    if useExpm(i)
        YQhalf{i} = lyap_integral_expm(B{i}, Qsym, 0.5 * h);
        YQ{i} = lyap_integral_expm(B{i}, Qsym, h);
    else
        YQhalf{i} = solve_lyap_schur(U{i}, Tschur{i}, Ehalf{i}' * Qsym * Ehalf{i} - Qsym, isreal(B{i}) && isreal(Qsym));
        YQ{i} = solve_lyap_schur(U{i}, Tschur{i}, E{i}' * Qsym * E{i} - Qsym, isreal(B{i}) && isreal(Qsym));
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
    Pmid = advance_coupled_stage(Pold, Pold, Pi, Ehalf, B, U, Tschur, useExpm, YQhalf, 0.5 * h);
    P = advance_coupled_stage(Pold, Pmid, Pi, E, B, U, Tschur, useExpm, YQ, h);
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

function Pout = advance_coupled_stage(Pbase, Psrc, Pi, Estage, B, U, Tschur, useExpm, YQstage, stepLen)
N = numel(Pbase);
m = size(Pbase{1}, 1);
Pout = cell(N, 1);
for i = 1:N
    C_coup = zeros(m, m);
    hasCoup = false;
    for j = 1:N
        if j ~= i && Pi(i, j) ~= 0
            C_coup = C_coup + Pi(i, j) * Psrc{j};
            hasCoup = true;
        end
    end
    if hasCoup
        C_coup = symm(C_coup);
        if useExpm(i)
            Ycoup = lyap_integral_expm(B{i}, C_coup, stepLen);
        else
            rhs = Estage{i}' * C_coup * Estage{i} - C_coup;
            Ycoup = solve_lyap_schur(U{i}, Tschur{i}, rhs, isreal(B{i}) && isreal(C_coup));
        end
        Pout{i} = symm(Estage{i}' * Pbase{i} * Estage{i} + YQstage{i} + Ycoup);
    else
        Pout{i} = symm(Estage{i}' * Pbase{i} * Estage{i} + YQstage{i});
    end
end
end
