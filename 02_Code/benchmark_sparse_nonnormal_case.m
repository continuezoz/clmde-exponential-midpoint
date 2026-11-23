function row = benchmark_sparse_nonnormal_case(root, m, method, difficulty)
%BENCHMARK_SPARSE_NONNORMAL_CASE Run one bounded sparse nonnormal case.
%   Each completed row contains one untimed warm-up and three measured
%   solver calls. Reference and step-refinement solves are outside timing.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
validateattributes(m, {'numeric'}, ...
    {'real', 'scalar', 'finite', 'integer', 'positive'});
validateattributes(difficulty, {'numeric'}, ...
    {'real', 'scalar', 'finite', 'nonnegative'});
method = normalize_method(method);
root = string(root);
ensure_output_directories(root);

N = 3;
T = 0.08;
sourceRank = 6;
couplingScale = 1;
repeats = 3;
storageCapBytes = 24 * 1024^3;
[selectedParameter, selectedName] = selected_setting(root, method);

if method == "global"
    projectedBytes = estimate_global_action_storage(m, N, 30);
    if projectedBytes > storageCapBytes
        row = write_sparse_case_status( ...
            root, m, method, difficulty, "memory_cap");
        return;
    end
end

if method == "expmv" && m > 500
    record = empty_case_record();
    record.m = m;
    record.method = method;
    record.difficulty = difficulty;
    record.status = "not_run";
    record.reference_method = "unavailable (case not run by design)";
    record.storage_kind = ...
        "not reported (expmv internal storage unavailable)";
    record.notes = "expmv is intentionally limited to m<=500";
    row = write_record(root, record);
    return;
end

record = empty_case_record();
record.m = m;
record.method = method;
record.difficulty = difficulty;
record.selected_parameter = selectedParameter;
record.selected_parameter_name = selectedName;

try
    if method == "lowrank"
        record = run_lowrank_case(root, record, N, T, sourceRank, ...
            couplingScale, repeats);
    elseif method == "global"
        record = run_global_case(root, record, N, T, sourceRank, ...
            couplingScale, repeats);
    else
        record = run_expmv_case(root, record, N, T, sourceRank, ...
            couplingScale, repeats);
    end
    record.status = "completed";
    row = write_record(root, record);
catch ME
    warning('benchmark_sparse_nonnormal_case:CaseFailed', ...
        'Sparse case m=%d, method=%s, difficulty=%g failed: %s', ...
        m, method, difficulty, ME.message);
    row = write_sparse_case_status( ...
        root, m, method, difficulty, "failed");
    row.notes = "case failed: " + sanitized_identifier(ME);
    writetable(row, case_path(root, m, method, difficulty));
end
end

function record = run_lowrank_case( ...
        root, record, N, T, sourceRank, couplingScale, repeats)
h = record.selected_parameter;
if record.selected_parameter_name ~= "h" || ...
        ~isfinite(h) || h <= 0
    error('benchmark_sparse_nonnormal_case:LowrankCalibration', ...
        'The selected lowrank calibration row must provide a positive h.');
end
prob = make_sparse_nonnormal_problem(record.m, N, sourceRank, ...
    record.difficulty, couplingScale, false);
if any(~cellfun(@isempty, prob.Q)) || ...
        any(~cellfun(@isempty, prob.P0))
    error('benchmark_sparse_nonnormal_case:DenseRetention', ...
        'The timed lowrank problem retained dense Q or P0 entries.');
end

record.compression_tolerance = 1e-10;
record.compression_half_tolerance = 1e-10;
record.quadrature_order = 3;
record.action_tolerance = min(1e-10, h^3);
record.krylov_dimension = 30;
record.initial_steps = 1;
record.max_reject = 150;
opts = lowrank_options(record, record.action_tolerance);

reference = struct();
if record.m <= 500
    [reference, referenceFile] = get_reference(root, record.m, ...
        record.difficulty, N, T, sourceRank, couplingScale);
    record.reference_file = referenceFile;
end

fprintf('Sparse case lowrank: m=%d, difficulty=%g, h=%.4g\n', ...
    record.m, record.difficulty, h);
[timing, out] = time_call_samples(@() ...
    solve_sparse_lowrank_midpoint(prob, T, h, opts), repeats);
record = add_timing(record, timing);
record.max_rank = out.maxAllRank;
record.rank_to_m = out.maxAllRank / record.m;
record.matvecs = out.actionMatvecs;
record.accepted_steps = out.steps;
record.storage_MiB = ...
    8 * N * record.m * out.maxAllRank / 1024^2;
record.storage_kind = ...
    "factor entry-count proxy from measured maximum rank (not peak memory)";

if record.m <= 500
    expanded = cellfun(@(Z) Z * Z', out.Z, ...
        'UniformOutput', false);
    record.relative_error = cell_error(expanded, reference.P);
    record.error_kind = "cached_high_accuracy_global_reference";
    record.reference_method = ...
        "cached matrix-free global affine Arnoldi; tol=1e-11; k=50";
else
    halfH = 0.5 * h;
    refinementRecord = record;
    refinementRecord.compression_tolerance = 1e-11;
    refinementRecord.compression_half_tolerance = 1e-11;
    refinementActionTol = min(1e-11, halfH^3);
    refinementOpts = lowrank_options( ...
        refinementRecord, refinementActionTol);
    refined = solve_sparse_lowrank_midpoint( ...
        prob, T, halfH, refinementOpts);
    record.relative_error = ...
        relative_factor_distance(out.Z, refined.Z);
    record.error_kind = "step_refinement_factor_distance";
    record.reference_method = ...
        "independent half-step low-rank factor solution";
    record.reference_file = "";
end
end

function record = run_global_case( ...
        root, record, N, T, sourceRank, couplingScale, repeats)
tol = record.selected_parameter;
if record.selected_parameter_name ~= "tol" || ...
        ~isfinite(tol) || tol <= 0
    error('benchmark_sparse_nonnormal_case:GlobalCalibration', ...
        'The selected global calibration row must provide a positive tol.');
end
prob = make_sparse_nonnormal_problem(record.m, N, sourceRank, ...
    record.difficulty, couplingScale, true);
[reference, referenceFile] = get_reference(root, record.m, ...
    record.difficulty, N, T, sourceRank, couplingScale, prob);
record.reference_file = referenceFile;
record.action_tolerance = tol;
record.krylov_dimension = 30;
record.initial_steps = 1;
record.max_reject = 150;
opts = struct('tol', tol, 'krylovDim', 30, ...
    'initialSteps', 1, 'maxReject', 150);

fprintf('Sparse case global: m=%d, difficulty=%g, tol=%.1e\n', ...
    record.m, record.difficulty, tol);
[timing, out] = time_call_samples(@() ...
    solve_matrixfree_expm_action(prob, T, opts), repeats);
record = add_timing(record, timing);
record.relative_error = cell_error(out.P, reference.P);
record.error_kind = "cached_high_accuracy_global_reference";
record.matvecs = out.stats.matvecs;
record.accepted_steps = out.stats.acceptedSteps;
record.rejected_steps = out.stats.rejectedSteps;
record.storage_MiB = ...
    estimate_global_action_storage(record.m, N, 30) / 1024^2;
record.storage_kind = ...
    "projected Arnoldi-basis capacity (not observed peak memory)";
record.reference_method = ...
    "cached matrix-free global affine Arnoldi; tol=1e-11; k=50";
end

function record = run_expmv_case( ...
        root, record, N, T, sourceRank, couplingScale, repeats)
prob = make_sparse_nonnormal_problem(record.m, N, sourceRank, ...
    record.difficulty, couplingScale, true);
[reference, referenceFile] = get_reference(root, record.m, ...
    record.difficulty, N, T, sourceRank, couplingScale, prob);
record.reference_file = referenceFile;

fprintf('Sparse case expmv: m=%d, difficulty=%g\n', ...
    record.m, record.difficulty);
[timing, out] = time_call_samples(@() ...
    solve_expmv_global_action(prob, T), repeats);
record = add_timing(record, timing);
record.relative_error = cell_error(out.P, reference.P);
record.error_kind = "cached_high_accuracy_global_reference";
record.storage_kind = ...
    "not reported (expmv internal storage unavailable)";
record.reference_method = ...
    "cached matrix-free global affine Arnoldi; tol=1e-11; k=50";
end

function opts = lowrank_options(record, actionTolerance)
opts = struct( ...
    'relTol', record.compression_tolerance, ...
    'relTolHalf', record.compression_half_tolerance, ...
    'quadOrder', record.quadrature_order, ...
    'action', struct('tol', actionTolerance, ...
    'krylovDim', record.krylov_dimension, ...
    'initialSteps', record.initial_steps, ...
    'maxReject', record.max_reject));
end

function [reference, relativePath] = get_reference( ...
        root, m, difficulty, N, T, sourceRank, couplingScale, fullProb)
relativePath = fullfile("03_Data", "sparse_cases", ...
    reference_filename(m, difficulty));
path = fullfile(root, relativePath);
metadata = make_reference_metadata( ...
    m, difficulty, N, T, sourceRank, couplingScale);
if isfile(path)
    cached = load(path, 'reference', 'reference_metadata');
    if isfield(cached, 'reference') && ...
            isfield(cached, 'reference_metadata') && ...
            isequal(cached.reference_metadata, metadata)
        reference = cached.reference;
        return;
    end
end

if nargin < 8
    fullProb = make_sparse_nonnormal_problem( ...
        m, N, sourceRank, difficulty, couplingScale, true);
end
opts = struct('tol', 1e-11, 'krylovDim', 50, ...
    'initialSteps', 1, 'maxReject', 250);
fprintf('Sparse case reference: m=%d, difficulty=%g, tol=1e-11\n', ...
    m, difficulty);
reference = solve_matrixfree_expm_action(fullProb, T, opts);
reference_metadata = metadata;
save(path, 'reference', 'reference_metadata');
end

function metadata = make_reference_metadata( ...
        m, difficulty, N, T, sourceRank, couplingScale)
metadata = struct( ...
    'm', m, ...
    'N', N, ...
    'T', T, ...
    'difficulty', difficulty, ...
    'source_rank', sourceRank, ...
    'coupling_scale', couplingScale, ...
    'tolerance', 1e-11, ...
    'krylov_dimension', 50, ...
    'initial_steps', 1, ...
    'max_reject', 250, ...
    'method', "matrix-free global affine Arnoldi");
end

function value = relative_factor_distance(Z, Y)
if numel(Z) ~= numel(Y)
    error('benchmark_sparse_nonnormal_case:FactorCount', ...
        'The base and refined solutions have different mode counts.');
end
numerator = 0;
denominator = 0;
for k = 1:numel(Z)
    distance = factor_psd_distance(Z{k}, Y{k});
    scale = norm(Y{k}' * Y{k}, 'fro');
    numerator = numerator + distance^2;
    denominator = denominator + scale^2;
end
value = sqrt(numerator / max(denominator, realmin));
end

function record = add_timing(record, timing)
record.cpu_median = timing.median;
record.cpu_minimum = timing.minimum;
record.cpu_maximum = timing.maximum;
record.cpu_samples = serialize_samples(timing.samples);
end

function record = empty_case_record()
record = struct( ...
    'm', NaN, ...
    'N', 3, ...
    'T', 0.08, ...
    'method', "", ...
    'difficulty', NaN, ...
    'difficulty_meaning', ...
    "multiplier on convection and a potential term; coupling fixed at 1", ...
    'coupling_scale', 1, ...
    'source_rank', 6, ...
    'target_error', 1e-4, ...
    'status', "not_run", ...
    'cpu_median', NaN, ...
    'cpu_minimum', NaN, ...
    'cpu_maximum', NaN, ...
    'cpu_samples', "", ...
    'relative_error', NaN, ...
    'error_kind', "unavailable", ...
    'max_rank', NaN, ...
    'rank_to_m', NaN, ...
    'matvecs', NaN, ...
    'accepted_steps', NaN, ...
    'rejected_steps', NaN, ...
    'storage_MiB', NaN, ...
    'storage_kind', "", ...
    'selected_parameter', NaN, ...
    'selected_parameter_name', "none", ...
    'compression_tolerance', NaN, ...
    'compression_half_tolerance', NaN, ...
    'quadrature_order', NaN, ...
    'action_tolerance', NaN, ...
    'krylov_dimension', NaN, ...
    'initial_steps', NaN, ...
    'max_reject', NaN, ...
    'cpu_unit', "seconds", ...
    'timing_protocol', ...
    "one untimed warm-up; median of three measured runs; samples retained", ...
    'error_metric', ...
    "relative coupled Frobenius norm at final time", ...
    'reference_method', "", ...
    'reference_file', "", ...
    'notes', "");
end

function row = write_record(root, record)
row = struct2table(record);
writetable(row, case_path( ...
    root, record.m, record.method, record.difficulty));
end

function [parameter, parameterName] = selected_setting(root, method)
parameter = NaN;
parameterName = "none";
if method == "expmv"
    return;
end
path = fullfile(root, "03_Data", ...
    "sparse_nonnormal_calibration.csv");
if ~isfile(path)
    error('benchmark_sparse_nonnormal_case:CalibrationMissing', ...
        'Run sparse nonnormal calibration before benchmark cases.');
end
rows = readtable(path, 'TextType', 'string');
required = ["method", "parameter", "parameter_name", ...
    "relative_error", "selected"];
if ~all(ismember(required, string(rows.Properties.VariableNames)))
    error('benchmark_sparse_nonnormal_case:CalibrationSchema', ...
        'The calibration CSV is missing selected-setting columns.');
end
selected = logical(rows.selected) & ...
    lower(strip(string(rows.method))) == method;
if nnz(selected) ~= 1
    error('benchmark_sparse_nonnormal_case:CalibrationSelection', ...
        'Calibration must contain exactly one selected %s row.', method);
end
if ~isfinite(rows.relative_error(selected)) || ...
        rows.relative_error(selected) > 8e-5
    error('benchmark_sparse_nonnormal_case:CalibrationAccuracy', ...
        'The selected %s setting does not meet 8e-5.', method);
end
parameter = rows.parameter(selected);
parameterName = string(rows.parameter_name(selected));
end

function method = normalize_method(method)
method = lower(strip(string(method)));
if ~isscalar(method)
    error('benchmark_sparse_nonnormal_case:Method', ...
        'method must be a scalar string.');
end
if ismember(method, ["lr", "low-rank", "low-rank midpoint"])
    method = "lowrank";
elseif ismember(method, ["global arnoldi", "arnoldi"])
    method = "global";
elseif ismember(method, ["matlab expmv", "expmv global"])
    method = "expmv";
end
if ~ismember(method, ["lowrank", "global", "expmv"])
    error('benchmark_sparse_nonnormal_case:Method', ...
        'method must identify lowrank, global, or expmv.');
end
end

function path = case_path(root, m, method, difficulty)
difficultyToken = regexprep(sprintf('%.15g', difficulty), ...
    {'-', '\.'}, {'m', 'p'});
path = fullfile(root, "03_Data", "sparse_cases", ...
    sprintf('m%d_%s_d%s.csv', m, char(method), difficultyToken));
end

function name = reference_filename(m, difficulty)
difficultyToken = regexprep(sprintf('%.15g', difficulty), ...
    {'-', '\.'}, {'m', 'p'});
name = sprintf('reference_m%d_d%s.mat', m, difficultyToken);
end

function text = serialize_samples(samples)
parts = arrayfun(@(value) sprintf('%.16g', value), samples(:)', ...
    'UniformOutput', false);
text = string(strjoin(parts, ';'));
end

function identifier = sanitized_identifier(ME)
identifier = string(ME.identifier);
if strlength(identifier) == 0
    identifier = "unidentified_error";
end
identifier = regexprep(identifier, '[,\r\n"]', '_');
end

function ensure_output_directories(root)
resultsDir = fullfile(root, "03_Data");
caseDir = fullfile(resultsDir, "sparse_cases");
if ~isfolder(resultsDir)
    mkdir(resultsDir);
end
if ~isfolder(caseDir)
    mkdir(caseDir);
end
end
