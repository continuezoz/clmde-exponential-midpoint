function tbl = exp_nonnormal_stiff_convergence(root)
%EXP_NONNORMAL_STIFF_CONVERGENCE Verify stiffness-uniform O(tau^2) convergence on nonnormal operators.
%   Tests a two-mode, 2x2 defective/nonnormal coupled Lyapunov family with
%   source only on the slow mode (Q_1 = 0) across 51 logarithmically spaced
%   stiffness parameters gamma in [1, 1e5], reporting worst-case relative
%   errors and observed convergence orders for full-rank Euler and midpoint.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
fprintf('Running nonnormal stiffness-uniform convergence test...\n');

T = 1.0;
Pi = [-1, 1; 1, -1];
B1 = [-1, 1.8; 0, -1];
A2 = [0, 1; 0, -0.5];
Q1 = zeros(2);
Q2 = [1, 0.4; 0.4, 0.5];
P0 = {zeros(2); zeros(2)};

gammas = logspace(0, 5, 51);
stepsList = [10, 20, 40, 80, 160];
taus = T ./ stepsList;

nGam = numel(gammas);
nSteps = numel(stepsList);

probs = cell(nGam, 1);
exactRefs = cell(nGam, 1);
for gIdx = 1:nGam
    gm = gammas(gIdx);
    prob = struct();
    prob.m = 2;
    prob.N = 2;
    prob.Pi = Pi;
    prob.A = {gm * B1; A2};
    prob.Q = {Q1; Q2};
    prob.P0 = P0;
    probs{gIdx} = prob;
    exactRefs{gIdx} = solve_vectorized_expm(prob, T);
end

eulerMaxErr = zeros(nSteps, 1);
midMaxErr = zeros(nSteps, 1);
midMinEig = inf(nSteps, 1);
midPosMinEig = inf(nSteps, 1);

for sIdx = 1:nSteps
    h = taus(sIdx);
    worstEuler = 0;
    worstMid = 0;
    minEigStep = inf;
    posMinEigStep = inf;
    for gIdx = 1:nGam
        prob = probs{gIdx};
        ref = exactRefs{gIdx};
        solEuler = solve_proposed(prob, T, h, false);
        solMid = solve_proposed_midpoint(prob, T, h, true);
        worstEuler = max(worstEuler, cell_error(solEuler.P, ref.P));
        worstMid = max(worstMid, cell_error(solMid.P, ref.P));
        minEigStep = min(minEigStep, min(solMid.minEig));
        posMinEigStep = min(posMinEigStep, min(solMid.minEig(2:end)));
    end
    eulerMaxErr(sIdx) = worstEuler;
    midMaxErr(sIdx) = worstMid;
    midMinEig(sIdx) = minEigStep;
    midPosMinEig(sIdx) = posMinEigStep;
end

eulerOrder = NaN(nSteps, 1);
midOrder = NaN(nSteps, 1);
for sIdx = 2:nSteps
    eulerOrder(sIdx) = log2(eulerMaxErr(sIdx - 1) / eulerMaxErr(sIdx));
    midOrder(sIdx) = log2(midMaxErr(sIdx - 1) / midMaxErr(sIdx));
end

tbl = table(stepsList(:), taus(:), eulerMaxErr, eulerOrder, ...
    midMaxErr, midOrder, midMinEig, midPosMinEig, ...
    'VariableNames', {'steps', 'tau', 'euler_max_err', 'euler_order', ...
    'midpoint_max_err', 'midpoint_order', 'midpoint_min_eig', ...
    'midpoint_pos_time_min_eig'});

outDir = fullfile(root, '03_Data');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end
writetable(tbl, fullfile(outDir, 'nonnormal_stiff_convergence.csv'));
disp(tbl);
end
