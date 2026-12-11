function test_submission_experiment_helpers
%TEST_SUBMISSION_EXPERIMENT_HELPERS Verify submission-benchmark utilities.

A = reshape(1:40, 8, 5);
[timing, value] = time_call_samples(@() sum(A, 2), 3);
assert(isequal(value, sum(A, 2)));
assert(numel(timing.samples) == 3);
assert(all(isfinite(timing.samples)) && all(timing.samples >= 0));
assert(timing.minimum == min(timing.samples));
assert(timing.maximum == max(timing.samples));
assert(timing.median == median(timing.samples));

callCount = 0;
requestedOutputCount = 0;
[timing, representative] = time_call_samples(@counted_output, 3);
assert(callCount == 4);
assert(requestedOutputCount == 4);
assert(timing.repeats == 3);
[~, representativeIndex] = min(abs(timing.samples - timing.median));
assert(representative == representativeIndex + 1);

invalidRepeatsRejected = false;
try
    time_call_samples(@() 1, 1.5);
catch
    invalidRepeatsRejected = true;
end
assert(invalidRepeatsRejected);

nestedTiming = time_call_samples(@nested_tic_output, 2);
assert(all(nestedTiming.samples >= 0.02));

prob = make_sparse_nonnormal_problem(24, 3, 6, 1);
assert(all(cellfun(@issparse, prob.A)));
assert(norm(sum(prob.Pi, 2), inf) < 100 * eps);
for i = 1:prob.N
    reconstructedQ = prob.Qfac{i} * prob.Qfac{i}';
    assert(norm(prob.Q{i} - reconstructedQ, 'fro') < ...
        100 * eps * max(1, norm(reconstructedQ, 'fro')));
    symmetricQ = (prob.Q{i} + prob.Q{i}') / 2;
    assert(min(eig(symmetricQ)) >= ...
        -100 * eps * max(1, norm(symmetricQ, 'fro')));
end
commutator = prob.A{1} * prob.A{2} - prob.A{2} * prob.A{1};
relativeCommutator = norm(commutator, 'fro') / ...
    max(norm(prob.A{1}, 'fro') * norm(prob.A{2}, 'fro'), realmin);
assert(relativeCommutator > 1e-6);

scaledCoupling = make_sparse_nonnormal_problem(24, 3, 6, 1, 2.5);
assert(isequal(scaledCoupling.Pi, 2.5 * prob.Pi));
assert(all(cellfun(@isequal, scaledCoupling.A, prob.A)));
assert(all(cellfun(@isequal, scaledCoupling.Qfac, prob.Qfac)));
assert(all(cellfun(@isequal, scaledCoupling.P0fac, prob.P0fac)));

factorOnly = make_sparse_nonnormal_problem(24, 3, 6, 1, 1, false);
assert(all(cellfun(@isempty, factorOnly.Q)));
assert(all(cellfun(@isempty, factorOnly.P0)));
assert(all(cellfun(@(value) ~isempty(value), factorOnly.Qfac)));
assert(all(cellfun(@(value) isequal(size(value), [prob.m, 0]), ...
    factorOnly.P0fac)));

assert_constructor_rejects(@() make_sparse_nonnormal_problem(0), ...
    'make_sparse_nonnormal_problem:Dimension');
assert_constructor_rejects(@() make_sparse_nonnormal_problem(4.5), ...
    'make_sparse_nonnormal_problem:Dimension');
assert_constructor_rejects(@() make_sparse_nonnormal_problem(12, 2), ...
    'make_sparse_nonnormal_problem:ModeCount');
assert_constructor_rejects(@() make_sparse_nonnormal_problem(12, 3, -1), ...
    'make_sparse_nonnormal_problem:SourceRank');
assert_constructor_rejects(@() make_sparse_nonnormal_problem(12, 3, 1.5), ...
    'make_sparse_nonnormal_problem:SourceRank');
assert_constructor_rejects(@() make_sparse_nonnormal_problem(12, 3, 2, Inf), ...
    'make_sparse_nonnormal_problem:Difficulty');
assert_constructor_rejects(@() make_sparse_nonnormal_problem(12, 3, 2, -1), ...
    'make_sparse_nonnormal_problem:Difficulty');
assert_constructor_rejects( ...
    @() make_sparse_nonnormal_problem(12, 3, 2, 1, NaN), ...
    'make_sparse_nonnormal_problem:CouplingScale');
assert_constructor_rejects( ...
    @() make_sparse_nonnormal_problem(12, 3, 2, 1, -1), ...
    'make_sparse_nonnormal_problem:CouplingScale');
assert_constructor_rejects( ...
    @() make_sparse_nonnormal_problem(12, 3, 2, 1, 1, 0), ...
    'make_sparse_nonnormal_problem:MaterializeFull');

V = reshape(sin(1:(prob.m * 3)), prob.m, 3);
opts = struct('tol', 1e-11, 'krylovDim', 24, ...
    'initialSteps', 1, 'maxReject', 100);
[actual, stats] = sparse_factor_action(prob, 2, 0.003, V, opts);
B = prob.A{2} + 0.5 * prob.Pi(2, 2) * speye(prob.m);
expected = expm(0.003 * builtin('full', B')) * V;
assert(norm(actual - expected, 'fro') / norm(expected, 'fro') < 1e-9);
assert(stats.matvecs > 0);
assert(stats.maxBasis > 0);

explicitStats = struct('matvecs', 0, 'maxBasis', 0, ...
    'acceptedSteps', 0, 'rejectedSteps', 0);
for k = 1:size(V, 2)
    [columnActual, columnStats] = arnoldi_expm_action( ...
        @(x) B' * x, prob.m, 0.003, V(:, k), opts);
    assert(isequal(actual(:, k), columnActual));
    explicitStats.matvecs = explicitStats.matvecs + columnStats.matvecs;
    explicitStats.maxBasis = max(explicitStats.maxBasis, columnStats.maxBasis);
    explicitStats.acceptedSteps = explicitStats.acceptedSteps + ...
        columnStats.acceptedSteps;
    explicitStats.rejectedSteps = explicitStats.rejectedSteps + ...
        columnStats.rejectedSteps;
end
assert(isequal(stats, explicitStats));

[emptyActual, emptyStats] = sparse_factor_action(prob, 1, 0.1, zeros(prob.m, 0));
assert(isequal(size(emptyActual), [prob.m, 0]));
assert(all(structfun(@(value) value == 0, emptyStats)));

small = make_sparse_nonnormal_problem(12, 3, 3, 1);
solverOpts = struct('relTol', 1e-12, 'relTolHalf', 1e-12, ...
    'quadOrder', 3, 'action', struct('tol', 1e-12, ...
    'krylovDim', 12, 'initialSteps', 1, 'maxReject', 100));
low = solve_sparse_lowrank_midpoint(small, 0.02, 0.01, solverOpts);
full = solve_proposed_midpoint(small, 0.02, 0.01);
expanded = cellfun(@(Z) Z * Z', low.Z, 'UniformOutput', false);
assert(cell_error(expanded, full.P) < 1e-7);
assert(low.maxAllRank <= small.m);
assert(low.actionMatvecs > 0);
assert(isfinite(low.finalUpdateResidual));

% Verify batched trajectory propagation and Schur Lyapunov solver.
times = [0.001, 0.003, 0.007];
Vaug = [V, zeros(prob.m, 1)];
[trajBlocks, trajStats] = sparse_factor_trajectory_action(B', times, Vaug, opts);
assert(numel(trajBlocks) == numel(times));
assert(trajStats.matvecs > 0 && trajStats.maxBasis > 0);
for q = 1:numel(times)
    expectedQ = [expm(times(q) * builtin('full', B')) * V, zeros(prob.m, 1)];
    assert(norm(trajBlocks{q} - expectedQ, 'fro') / ...
        norm(expectedQ, 'fro') < 1e-9);
end
[zeroBlocks, zeroStats] = sparse_factor_trajectory_action(B', [0, 0.01], zeros(prob.m, 2), opts);
assert(all(zeroBlocks{1}(:) == 0) && all(zeroBlocks{2}(:) == 0) && zeroStats.matvecs == 0);
[singleBlocks, ~] = sparse_factor_trajectory_action(B', [0.002, 0.007], V(:, 1), opts);
assert(norm(singleBlocks{2} - expm(0.007 * builtin('full', B')) * V(:, 1)) / ...
    norm(expm(0.007 * builtin('full', B')) * V(:, 1)) < 1e-9);

Bfull = builtin('full', B);
Estep = expm(0.01 * Bfull);
Qsym = prob.Qfac{2} * prob.Qfac{2}';
rhsReal = Estep' * Qsym * Estep - Qsym;
[Uschur, Tschur] = schur(Bfull, 'complex');
Yschur = solve_lyap_schur(Uschur, Tschur, rhsReal);
Ylyap = solve_lyap_rhs(Bfull, rhsReal);
assert(norm(Yschur - Ylyap, 'fro') / max(1, norm(Ylyap, 'fro')) < 1e-12);

rng(7);
Bcmp = randn(8) + 1i * randn(8) - 4 * eye(8);
Xcmp = randn(8);
Xcmp = 0.5 * (Xcmp + Xcmp');
[Ucmp, Tcmp] = schur(Bcmp, 'complex');
YcmpSchur = solve_lyap_schur(Ucmp, Tcmp, Xcmp);
YcmpLyap = solve_lyap_rhs(Bcmp, Xcmp);
assert(norm(YcmpSchur - YcmpLyap, 'fro') / max(1, norm(YcmpLyap, 'fro')) < 1e-12);

assert_solver_rejects(@() solve_lyap_schur(1, 0, 1), ...
    'solve_lyap_schur:SingularOperator');

singProb = struct('m', 1, 'N', 1, 'Pi', 0, ...
    'A', {{0}}, 'Q', {{1}}, 'P0', {{0}});
singMid = solve_proposed_midpoint(singProb, 1, 0.25);
singEuler = solve_proposed(singProb, 1, 0.25);
assert(isfinite(singMid.P{1}) && abs(singMid.P{1} - 1) < 1e-14);
assert(isfinite(singEuler.P{1}) && abs(singEuler.P{1} - 1) < 1e-14);

mixProb = struct('m', 2, 'N', 1, 'Pi', 0, ...
    'A', {{diag([0, -1e4])}}, 'Q', {{[1, 0.3; 0.3, 1]}}, 'P0', {{zeros(2)}});
Tmix = 0.5;
mixExpected = [Tmix, 0.3 * (1 - exp(-1e4 * Tmix)) / 1e4; ...
    0.3 * (1 - exp(-1e4 * Tmix)) / 1e4, (1 - exp(-2e4 * Tmix)) / (2e4)];
mixMid = solve_proposed_midpoint(mixProb, Tmix, 0.1);
mixEuler = solve_proposed(mixProb, Tmix, 0.1);
assert(all(isfinite(mixMid.P{1}(:))) && ...
    norm(mixMid.P{1} - mixExpected, 'fro') < 1e-12);
assert(all(isfinite(mixEuler.P{1}(:))) && ...
    norm(mixEuler.P{1} - mixExpected, 'fro') < 1e-12);

fullDefault = solve_proposed_midpoint(small, 0.02, 0.01);
fullTracked = solve_proposed_midpoint(small, 0.02, 0.01, true);
assert(isempty(fullDefault.minEig));
assert(numel(fullTracked.minEig) == 3);
assert(cell_error(fullDefault.P, fullTracked.P) < 1e-14);
eulerDefault = solve_proposed(small, 0.02, 0.01);
eulerTracked = solve_proposed(small, 0.02, 0.01, true);
assert(isempty(eulerDefault.minEig));
assert(numel(eulerTracked.minEig) == 3);
assert(cell_error(eulerDefault.P, eulerTracked.P) < 1e-14);

rawEmpty = make_sparse_nonnormal_problem(8, 3, 0, 1, 1, false);
rawEmpty.P0fac(:) = {[]};
rawEmpty.Qfac(:) = {[]};
rawEmpty.P0(:) = {[]};
rawEmpty.Q(:) = {[]};
emptyLow = solve_sparse_lowrank_midpoint(rawEmpty, 0.01, 0.01);
assert(all(cellfun(@(Z) isequal(size(Z), [rawEmpty.m, 0]), emptyLow.Z)));
assert(emptyLow.maxRank == 0);
assert(emptyLow.maxMidRank == 0);
assert(emptyLow.maxAllRank == 0);
assert(emptyLow.actionMatvecs == 0);
assert(emptyLow.finalUpdateResidual == 0);

assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint(small, -0.01, 0.01), ...
    'solve_sparse_lowrank_midpoint:FinalTime');
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint(small, 0, 0.01), ...
    'solve_sparse_lowrank_midpoint:FinalTime');
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint(small, Inf, 0.01), ...
    'solve_sparse_lowrank_midpoint:FinalTime');
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint(small, 0.01, 0), ...
    'solve_sparse_lowrank_midpoint:StepSize');
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint(small, 0.01, Inf), ...
    'solve_sparse_lowrank_midpoint:StepSize');
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint( ...
    small, 0.01, 0.01, struct('relTol', -eps)), ...
    'solve_sparse_lowrank_midpoint:RelativeTolerance');
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint( ...
    small, 0.01, 0.01, struct('relTol', Inf)), ...
    'solve_sparse_lowrank_midpoint:RelativeTolerance');
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint( ...
    small, 0.01, 0.01, struct('relTolHalf', -eps)), ...
    'solve_sparse_lowrank_midpoint:HalfRelativeTolerance');
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint( ...
    small, 0.01, 0.01, struct('relTolHalf', Inf)), ...
    'solve_sparse_lowrank_midpoint:HalfRelativeTolerance');

badFactors = small;
badFactors.P0fac = badFactors.P0fac(1:end - 1);
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint(badFactors, 0.01, 0.01), ...
    'solve_sparse_lowrank_midpoint:FactorCount');
badFactors = small;
badFactors.Qfac = badFactors.Qfac(1:end - 1);
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint(badFactors, 0.01, 0.01), ...
    'solve_sparse_lowrank_midpoint:FactorCount');
badFactors = small;
badFactors.P0fac{1} = zeros(small.m - 1, 1);
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint(badFactors, 0.01, 0.01), ...
    'solve_sparse_lowrank_midpoint:FactorDimension');
badFactors = small;
badFactors.Qfac{1} = zeros(small.m + 1, 1);
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint(badFactors, 0.01, 0.01), ...
    'solve_sparse_lowrank_midpoint:FactorDimension');

negativeCoupling = small;
negativeCoupling.Pi(1, 2) = -0.1;
assert_solver_rejects( ...
    @() solve_sparse_lowrank_midpoint(negativeCoupling, 0.01, 0.01), ...
    'solve_sparse_lowrank_midpoint:Coupling');

largeFactorOnly = make_sparse_nonnormal_problem(2000, 3, 6, 1, 1, false);
assert(all(cellfun(@isempty, largeFactorOnly.Q)));
assert(all(cellfun(@isempty, largeFactorOnly.P0)));

artifactRoot = string(tempname);
mkdir(artifactRoot);
cleanupArtifacts = onCleanup(@() rmdir(artifactRoot, 's')); %#ok<NASGU>
mkdir(fullfile(artifactRoot, "03_Data"));
mkdir(fullfile(artifactRoot, "03_Data", "sparse_cases"));
mkdir(fullfile(artifactRoot, "01_Paper", "figures"));

candidateRows = table( ...
    ["lowrank"; "lowrank"; "global"; "global"], ...
    [0.02; 0.01; 1e-3; 1e-4], ...
    ["h"; "h"; "tol"; "tol"], ...
    [7e-5; 2e-5; 4e-5; 1e-6], ...
    [1; 2; 3; 4], [0.9; 1.9; 2.9; 3.9], ...
    [1.1; 2.1; 3.1; 4.1], ...
    ["0.9;1;1.1"; "1.9;2;2.1"; ...
    "2.9;3;3.1"; "3.9;4;4.1"], ...
    false(4, 1), repmat(8e-5, 4, 1), ...
    'VariableNames', {'method', 'parameter', 'parameter_name', ...
    'relative_error', 'cpu_median', 'cpu_minimum', 'cpu_maximum', ...
    'cpu_samples', 'selected', 'target_error'});
calibrated = calibrate_sparse_nonnormal_benchmark( ...
    artifactRoot, candidateRows);
assert(nnz(calibrated.selected & calibrated.method == "lowrank") == 1);
assert(nnz(calibrated.selected & calibrated.method == "global") == 1);
assert(all(calibrated.target_error == 1e-4));
assert(all(calibrated.selection_error_limit == 8e-5));
assert(calibrated.parameter( ...
    calibrated.selected & calibrated.method == "lowrank") == 0.02);
assert(calibrated.parameter( ...
    calibrated.selected & calibrated.method == "global") == 1e-3);

infeasibleRows = candidateRows;
infeasibleRows.relative_error(infeasibleRows.method == "global") = 1e-3;
assert_solver_rejects(@() calibrate_sparse_nonnormal_benchmark( ...
    artifactRoot, infeasibleRows), ...
    'calibrate_sparse_nonnormal_benchmark:NoFeasibleSetting');
calibrate_sparse_nonnormal_benchmark(artifactRoot, candidateRows);

write_sparse_case_status(artifactRoot, 200, "GLOBAL", 1, "timeout");
statusPath = fullfile(artifactRoot, "03_Data", "sparse_cases", ...
    "m200_global_d1.csv");
statusRow = readtable(statusPath, 'TextType', 'string');
requiredCaseColumns = ["m", "method", "difficulty", "source_rank", ...
    "target_error", "status", "cpu_median", "cpu_minimum", ...
    "cpu_maximum", "cpu_samples", "relative_error", "error_kind", ...
    "max_rank", "rank_to_m", "matvecs", "storage_MiB", ...
    "storage_kind", "selected_parameter", "selected_parameter_name", ...
    "cpu_unit", "timing_protocol", "error_metric", ...
    "reference_method", "difficulty_meaning"];
assert(all(ismember(requiredCaseColumns, ...
    string(statusRow.Properties.VariableNames))));
assert(statusRow.method == "global");
assert(statusRow.status == "timeout");
assert(all(isnan([statusRow.cpu_median, statusRow.cpu_minimum, ...
    statusRow.cpu_maximum])));
assert(ismissing(statusRow.cpu_samples) || strlength(statusRow.cpu_samples) == 0);
assert(isnan(statusRow.relative_error));
assert(statusRow.error_kind == "unavailable");
assert(statusRow.selected_parameter == 1e-3);
assert(statusRow.selected_parameter_name == "tol");
assert(statusRow.action_tolerance == 1e-3);
assert(statusRow.krylov_dimension == 30);
assert(statusRow.initial_steps == 1);
assert(statusRow.max_reject == 150);
assert_solver_rejects(@() write_sparse_case_status( ...
    artifactRoot, 200, "global", 1, "completed"), ...
    'write_sparse_case_status:Status');

inconsistentCompleted = statusRow;
inconsistentCompleted.status = "completed";
inconsistentCompleted.cpu_median = 2;
inconsistentCompleted.cpu_minimum = 1;
inconsistentCompleted.cpu_maximum = 3;
inconsistentCompleted.cpu_samples = "1;2;4";
inconsistentCompleted.relative_error = 1e-5;
inconsistentCompleted.error_kind = ...
    "cached_high_accuracy_global_reference";
inconsistentCompleted.reference_method = ...
    "synthetic high-accuracy reference";
writetable(inconsistentCompleted, statusPath);

write_sparse_case_status(artifactRoot, 200, "lowrank", 0.5, "failed");
write_sparse_case_status(artifactRoot, 500, "expmv", 1, "memory_cap");
aggregate = assemble_sparse_nonnormal_results(artifactRoot);
assert(height(aggregate) == 3);
assert(isequal(aggregate.difficulty(:)', [0.5 1 1]));
assert(isequal(aggregate.method(:)', ["lowrank" "expmv" "global"]));
assert(isequal(aggregate.m(:)', [200 500 200]));
gateText = string(fileread(fullfile(artifactRoot, "03_Data", ...
    "sparse_nonnormal_gate.txt")));
assert(contains(gateText, ...
    "expected-case completeness: FAIL (reported=3/12; missing=9"));
assert(contains(gateText, "m200_lowrank_d2"));
assert(contains(gateText, ...
    "Overall generic sparse nonnormal gate: FAIL"));
assert(contains(gateText, ...
    "completed/noncompleted timing discipline: FAIL"));

driverRoot = string(tempname);
mkdir(driverRoot);
cleanupDriver = onCleanup(@() rmdir(driverRoot, 's')); %#ok<NASGU>
mkdir(fullfile(driverRoot, "03_Data"));
mkdir(fullfile(driverRoot, "03_Data", "sparse_cases"));
mkdir(fullfile(driverRoot, "01_Paper", "figures"));
calibrate_sparse_nonnormal_benchmark(driverRoot, candidateRows);

smallCase = benchmark_sparse_nonnormal_case( ...
    driverRoot, 12, "LR", 1);
assert(smallCase.status == "completed");
assert(smallCase.method == "lowrank");
assert(smallCase.error_kind == ...
    "cached_high_accuracy_global_reference");
assert(smallCase.selected_parameter == 0.02);
assert(numel(sscanf(char(smallCase.cpu_samples), '%f;')) == 3);
assert(isfinite(smallCase.relative_error));
assert(isfinite(smallCase.max_rank));

notRunCase = benchmark_sparse_nonnormal_case( ...
    driverRoot, 501, "expmv", 1);
assert(notRunCase.status == "not_run");
assert(all(isnan([notRunCase.cpu_median, notRunCase.cpu_minimum, ...
    notRunCase.cpu_maximum])));
assert(notRunCase.error_kind == "unavailable");

cappedCase = benchmark_sparse_nonnormal_case( ...
    driverRoot, 100000, "global", 1);
assert(cappedCase.status == "memory_cap");
assert(cappedCase.storage_MiB > 24 * 1024);
assert(contains(cappedCase.storage_kind, "projected"));
assert(~contains(lower(cappedCase.notes), "observed oom"));

assert_solver_rejects(@() benchmark_sparse_nonnormal_case( ...
    driverRoot, 12, "mystery", 1), ...
    'benchmark_sparse_nonnormal_case:Method');

% Regression checks from adversarial audit (C1, M1, M2, M3, M5).
assert_solver_rejects(@() arnoldi_expm_action( ...
    @(x) [-2 1; 0 0] * x, 2, 1.0, [0; 1], ...
    struct('krylovDim', 1, 'tol', 1e-12)), ...
    'arnoldi_expm_action:InsufficientKrylovDim');
assert_solver_rejects(@() sparse_factor_trajectory_action( ...
    [-1 1; 0 -1], [0.5, 1.0], [0; 1], ...
    struct('krylovDim', 1, 'tol', 1e-12)), ...
    'sparse_factor_trajectory_action:InsufficientKrylovDim');
[yScalar1, sScalar1] = arnoldi_expm_action( ...
    @(x) -x, 1, 0.5, 2.0, struct('krylovDim', 1, 'tol', 1e-12));
assert(abs(yScalar1 - 2.0 * exp(-0.5)) < 1e-12 && sScalar1.acceptedSteps >= 1);
[bScalar1, ~] = sparse_factor_trajectory_action( ...
    -1, [0.25, 0.5], 2.0, struct('krylovDim', 1, 'tol', 1e-12));
assert(abs(bScalar1{1} - 2.0 * exp(-0.25)) < 1e-12 && ...
    abs(bScalar1{2} - 2.0 * exp(-0.5)) < 1e-12);

probSing = struct('m', 1, 'N', 1, 'Pi', 0, 'A', {{0}}, 'Q', {{1}}, 'P0', {{0}});
outAdSing = solve_proposed_midpoint_adaptive(probSing, 1.0);
assert(abs(outAdSing.P{1} - 1.0) < 1e-12);

Yc = lyap_integral_expm([0 1i; 0 0], [1e-14 0; 0 0], 1.0);
assert(abs(Yc(1, 2) - 5e-15i) < 1e-18);
probRealSmall = struct('m', 1, 'N', 1, 'Pi', 0, 'A', {{-1}}, 'Q', {{1}}, 'P0', {{0}});
outSmall = solve_proposed_midpoint(probRealSmall, 1e-10, 1e-10);
assert(abs(outSmall.P{1} - (-0.5 * expm1(-2e-10))) < 1e-22);

[ZcUnder, rkUnder, dfUnder] = compress_factor(1e-90, 0, 0);
assert(rkUnder == 1 && dfUnder == 0 && abs(ZcUnder - 1e-90) < 1e-100);
Zsmall = psd_factor([1e-20, 0; 0, 1e-22], 1e-12);
assert(size(Zsmall, 2) == 2);

assert(cell_error({zeros(2)}, {zeros(2)}) == 0);

% Verify 2D Dx, Dy act on physical x and y coordinates after meshgrid(:).
nxTest = 5;
hxTest = 1 / (nxTest + 1);
eTest = ones(nxTest, 1);
D1Test = spdiags([-eTest, eTest], [-1, 1], nxTest, nxTest) / (2 * hxTest);
IxTest = speye(nxTest);
[xgTest, ygTest] = meshgrid((1:nxTest) / (nxTest + 1), (1:nxTest) / (nxTest + 1));
xTest = xgTest(:);
yTest = ygTest(:);
DxTest = kron(D1Test, IxTest);
DyTest = kron(IxTest, D1Test);
interiorMask = xTest > hxTest + 1e-12 & xTest < 1 - hxTest - 1e-12 & ...
    yTest > hxTest + 1e-12 & yTest < 1 - hxTest - 1e-12;
assert(norm(DxTest(interiorMask, :) * xTest - 1, inf) < 1e-12);
assert(norm(DxTest(interiorMask, :) * yTest, inf) < 1e-12);
assert(norm(DyTest(interiorMask, :) * yTest - 1, inf) < 1e-12);
assert(norm(DyTest(interiorMask, :) * xTest, inf) < 1e-12);

assert(cell_error({zeros(2)}, {zeros(2)}) == 0);
assert(abs(cell_error({[3, 4; 0, 0]}, {zeros(2)}) - 5) < 1e-14);

BNode = -100 * eye(3) + diag([100, 100], -1);
[blksNode, ~] = sparse_factor_trajectory_action(BNode, [0.01, 1], [1; 0; 0], ...
    struct('tol', 1e-4, 'krylovDim', 2, 'initialSteps', 1, 'maxReject', 200));
expectedNode = expm(0.01 * BNode) * [1; 0; 0];
assert(norm(blksNode{1} - expectedNode) / norm(expectedNode) < 1e-3);

BStiff = [-1e4, 0, 0; 1e4, -1e4, 0; 0, 100, -1];
[blksStiff, ~] = sparse_factor_trajectory_action(BStiff, [0.25, 1], [1; 0; 0], ...
    struct('tol', 1e-4, 'krylovDim', 2, 'initialSteps', 1, 'maxReject', 200));
expStiff1 = expm(0.25 * BStiff) * [1; 0; 0];
expStiff2 = expm(1.0 * BStiff) * [1; 0; 0];
assert(norm(blksStiff{1} - expStiff1) / norm(expStiff1) < 5e-2);
assert(norm(blksStiff{2} - expStiff2) / norm(expStiff2) < 5e-2);
[blksStiffFine, ~] = sparse_factor_trajectory_action(BStiff, [0.25, 1], [1; 0; 0], ...
    struct('tol', 1e-6, 'krylovDim', 2, 'initialSteps', 1, 'maxReject', 200));
assert(norm(blksStiffFine{1} - expStiff1) / norm(expStiff1) < 5e-3);
assert(norm(blksStiffFine{2} - expStiff2) / norm(expStiff2) < 5e-3);
[blksEndOnly, ~] = sparse_factor_trajectory_action(BStiff, 1, [1; 0; 0], ...
    struct('tol', 1e-4, 'krylovDim', 2, 'initialSteps', 1, 'maxReject', 200));
assert(norm(blksEndOnly{1} - expStiff2) / norm(expStiff2) < 5e-2);

fprintf('Submission experiment helper tests passed.\n');

    function value = counted_output
        callCount = callCount + 1;
        if nargout > 0
            requestedOutputCount = requestedOutputCount + 1;
        end
        value = callCount;
    end

    function value = nested_tic_output
        pause(0.03);
        tic;
        value = 1;
    end

    function assert_constructor_rejects(constructor, expectedIdentifier)
        rejected = false;
        try
            constructor();
        catch ME
            rejected = strcmp(ME.identifier, expectedIdentifier);
        end
        assert(rejected);
    end

    function assert_solver_rejects(solver, expectedIdentifier)
        rejected = false;
        try
            solver();
        catch ME
            rejected = strcmp(ME.identifier, expectedIdentifier);
        end
        assert(rejected);
    end
end
