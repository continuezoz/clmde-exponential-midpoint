function exp_splitting_comparison(root, plotOnly)
%EXP_SPLITTING_COMPARISON Exponential midpoint versus Strang splittings.
%   Panel (a): diffusion family with mode-dependent diffusion coefficients.
%   All local operators are diagonal in the orthonormal sine basis, so every
%   matrix entry evolves by an independent N-dimensional affine system; the
%   schemes and the reference are evaluated entrywise without approximation.
%   Panel (b): two-mode family A_1 = -gamma*I, A_2 = 0 (scalar reduction),
%   error maximized over gamma in [1, 1e6].
%   With plotOnly=true, re-export the figure from 03_Data/splitting_comparison.csv.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end

if nargin >= 2 && plotOnly
    tbl = readtable(fullfile(root, '03_Data', 'splitting_comparison.csv'), ...
        'TextType', 'string');
    maskA = tbl.panel == "a";
    maskB = tbl.panel == "b";
    tauA = tbl.tau(maskA);
    tauB = tbl.tau(maskB);
    errA = [tbl.euler(maskA), tbl.midpoint(maskA), ...
        tbl.strang_kdk(maskA), tbl.strang_dkd(maskA)];
    errB = [tbl.euler(maskB), tbl.midpoint(maskB), ...
        tbl.strang_kdk(maskB), tbl.strang_dkd(maskB)];
    write_figure(root, tauA, errA, tauB, errB);
    return;
end

fprintf('Running splitting comparison...\n');

% ---------------- (a) diffusion family ----------------
m = 100; N = 3; T = 0.2;
nu = [1 0.1 10]; alpha = [0.5 1 0.2];
Pi = [-2 1 1; 1 -3 2; 2 1 -3];
steps = [10 20 40 80 160 320];
h = 1/(m+1); k = (1:m)'; x = k*h;
lam = -(4/h^2)*sin(k*pi*h/2).^2;
S = sqrt(2*h)*sin(pi*x*k');
g = double(x > 0.2 & x < 0.4);
gh = S'*g;
lk = lam + lam';
M = m^2;
D = zeros(M, N);
for i = 1:N
    di = nu(i)*lk - 2*alpha(i) + Pi(i,i);
    D(:, i) = di(:);
end
qq = gh*gh';
Q = repmat(qq(:), 1, N);
Poff = Pi - diag(diag(Pi));

Yex = zeros(M, N);
for e = 1:M
    A = zeros(N+1); A(1:N,1:N) = diag(D(e,:)) + Poff; A(1:N,N+1) = Q(e,:)';
    E = expm(T*A); Yex(e,:) = E(1:N,N+1)';
end
nrm = norm(Yex, 'fro');
errA = zeros(numel(steps), 4);  % Euler, midpoint, KDK, DKD
for s = 1:numel(steps)
    tau = T/steps(s);
    Y = cell(1,4);
    for j = 1:4, Y{j} = zeros(M, N); end
    for n = 1:steps(s)
        Y = scheme_step(Y, D, Q, Poff, tau);
    end
    for j = 1:4, errA(s,j) = norm(Y{j} - Yex, 'fro')/nrm; end
end

% ---------------- (b) two-mode stiffness family ----------------
a = 1; b = 1; Tb = 1;
gammas = logspace(0, 6, 61);
stepsB = [10 20 40 80 160];
errB = zeros(numel(stepsB), 4);
Pb = [0 a; b 0];
for s = 1:numel(stepsB)
    tau = Tb/stepsB(s);
    worst = zeros(1,4);
    for gm = gammas
        Db = [-(2*gm + a), -b]; Qb = [0, 1];
        A = zeros(3); A(1:2,1:2) = diag(Db) + Pb; A(1:2,3) = Qb';
        E = expm(Tb*A); yex = E(1:2,3)';
        Y = {zeros(1,2), zeros(1,2), zeros(1,2), zeros(1,2)};
        for n = 1:stepsB(s)
            Y = scheme_step(Y, Db, Qb, Pb, tau);
        end
        for j = 1:4, worst(j) = max(worst(j), norm(Y{j} - yex)/norm(yex)); end
    end
    errB(s,:) = worst;
end

% ---------------- output ----------------
fid = fopen(fullfile(root, '03_Data', 'splitting_comparison.csv'), 'w');
c1 = onCleanup(@() fclose(fid));
fprintf(fid, 'panel,steps,tau,euler,midpoint,strang_kdk,strang_dkd\n');
for s = 1:numel(steps)
    fprintf(fid, 'a,%d,%.16g,%.6e,%.6e,%.6e,%.6e\n', steps(s), T/steps(s), errA(s,:));
end
for s = 1:numel(stepsB)
    fprintf(fid, 'b,%d,%.16g,%.6e,%.6e,%.6e,%.6e\n', stepsB(s), Tb/stepsB(s), errB(s,:));
end

write_figure(root, T ./ steps(:), errA, Tb ./ stepsB(:), errB);
disp(errA); disp(errB);
end

function write_figure(root, tauA, errA, tauB, errB)
fig = figure('Visible', 'off');
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
mk = {'-o', '-s', '-^', '-d'};
names = {'exponential Euler', 'exponential midpoint', 'Strang KDK', 'Strang DKD'};
panels = {tauA(:)', errA; tauB(:)', errB};
handles = gobjects(1, 6);
for p = 1:2
    nexttile(layout);
    tl = panels{p,1}; er = panels{p,2};
    for j = 1:4
        hLine = loglog(tl, er(:,j), mk{j}, 'LineWidth', 1.3, 'MarkerSize', 5);
        hold on;
        if p == 2, handles(j) = hLine; end
    end
    hSlope1 = loglog(tl, er(end,1)*(tl/tl(end)), 'k--', 'LineWidth', 1.0);
    hSlope2 = loglog(tl, 0.5*er(end,2)*(tl/tl(end)).^2, 'k:', 'LineWidth', 1.0);
    if p == 2
        handles(5) = hSlope1;
        handles(6) = hSlope2;
    end
    set(gca, 'XDir', 'reverse'); grid on;
    xlabel('step size \tau');
    if p == 1
        ylabel('relative error');
        title('(a) Diffusion, $\nu=(1,\,0.1,\,10)$', 'Interpreter', 'latex', 'FontWeight', 'normal');
    else
        ylabel('max. relative error over $\gamma$', 'Interpreter', 'latex');
        title('(b) $A_1=-\gamma I$, $1\le\gamma\le10^6$', 'Interpreter', 'latex', 'FontWeight', 'normal');
    end
end
apply_figure_style(fig, 'two-square-legend');
set(fig, 'Position', [1, 1, 5.8, 3.0]);
lgd = legend(handles, [names, {'slope 1', 'slope 2'}], ...
    'NumColumns', 3, 'FontSize', 7.0);
lgd.Layout.Tile = 'south';
figDir = fullfile(root, '01_Paper', 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'splitting_comparison.pdf'), 'ContentType', 'vector');
exportgraphics(fig, fullfile(root, '01_Paper', 'figures', 'splitting_comparison.png'), 'Resolution', 300);
close(fig);
end

function Y = scheme_step(Y, D, Q, Poff, tau)
% One step of Euler, midpoint, Strang KDK and Strang DKD; rows are entries.
E = exp(tau*D); Eh = exp(tau*D/2);
F = tau*phi1(tau*D); Fh = (tau/2)*phi1(tau*D/2);
Kh = expm((tau/2)*Poff); K = expm(tau*Poff);
y = Y{1}; Y{1} = E.*y + F.*(Q + y*Poff');
y = Y{2}; yh = Eh.*y + Fh.*(Q + y*Poff'); Y{2} = E.*y + F.*(Q + yh*Poff');
y = Y{3}; y = y*Kh'; y = E.*y + F.*Q; Y{3} = y*Kh';
y = Y{4}; y = Eh.*y + Fh.*Q; y = y*K'; Y{4} = Eh.*y + Fh.*Q;
end

function v = phi1(z)
v = ones(size(z));
s = abs(z) > 1e-8;
v(s) = expm1(z(s))./z(s);
v(~s) = 1 + z(~s)/2;
end
