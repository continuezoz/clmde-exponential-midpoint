function rows = calibrate_sparse_nonnormal_benchmark(root, candidateRows)
%CALIBRATE_SPARSE_NONNORMAL_BENCHMARK Calibrate fixed sparse-case settings.
%   ROWS = CALIBRATE_SPARSE_NONNORMAL_BENCHMARK(ROOT) measures every
%   prescribed low-rank and global candidate at m=100 and writes the full
%   candidate table to results/sparse_nonnormal_calibration.csv.
%
%   ROWS = CALIBRATE_SPARSE_NONNORMAL_BENCHMARK(ROOT, CANDIDATEROWS)
%   applies the same deterministic selection and metadata rules to an
%   already measured candidate table. This supports audit/recovery without
%   retuning by matrix size or difficulty.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
root = string(root);
ensure_output_directories(root);

targetError = 1e-4;
selectionErrorLimit = 8e-5;
if nargin < 2
    rows = measure_candidates(root, targetError);
else
    rows = canonicalize_candidates(candidateRows, ...
        targetError, selectionErrorLimit);
end

[rows, missingMethods] = select_cheapest_feasible( ...
    rows, selectionErrorLimit);
calibrationPath = fullfile(root, "03_Data", ...
    "sparse_nonnormal_calibration.csv");
writetable(rows, calibrationPath);

if ~isempty(missingMethods)
    error('calibrate_sparse_nonnormal_benchmark:NoFeasibleSetting', ...
        'No measured setting met the target for: %s.', ...
        strjoin(cellstr(missingMethods), ', '));
end
end

function rows = measure_candidates(root, targetError)
m = 100;
N = 3;
T = 0.08;
sourceRank = 6;
difficulty = 1;
couplingScale = 1;
repeats = 3;

prob = make_sparse_nonnormal_problem( ...
    m, N, sourceRank, difficulty, couplingScale, true);
referencePath = fullfile(root, "03_Data", "sparse_cases", ...
    "reference_m100_d1.mat");
reference = load_or_create_reference(prob, T, referencePath);

lowrankSteps = [4 8 16 32 64];
globalTolerances = [1e-3 1e-4 1e-5 1e-6 1e-7];
template = calibration_row();
records = repmat(template, ...
    numel(lowrankSteps) + numel(globalTolerances), 1);
next = 0;

for steps = lowrankSteps
    next = next + 1;
    h = T / steps;
    row = populate_common_metadata(template, "lowrank", h, "h", ...
        "fixed step size T/steps", targetError);
    row.compression_tolerance = 1e-10;
    row.compression_half_tolerance = 1e-10;
    row.quadrature_order = 3;
    row.action_tolerance = min(1e-10, h^3);
    row.krylov_dimension = 30;
    row.initial_steps = 1;
    row.max_reject = 150;
    opts = struct('relTol', row.compression_tolerance, ...
        'relTolHalf', row.compression_half_tolerance, ...
        'quadOrder', row.quadrature_order, ...
        'action', struct('tol', row.action_tolerance, ...
        'krylovDim', row.krylov_dimension, ...
        'initialSteps', row.initial_steps, ...
        'maxReject', row.max_reject));
    fprintf('Sparse calibration lowrank: m=%d, steps=%d, h=%.4g\n', ...
        m, steps, h);
    try
        [timing, out] = time_call_samples(@() ...
            solve_sparse_lowrank_midpoint(prob, T, h, opts), repeats);
        expanded = cellfun(@(Z) Z * Z', out.Z, ...
            'UniformOutput', false);
        row = add_timing(row, timing);
        row.relative_error = cell_error(expanded, reference.P);
        row.max_rank = out.maxAllRank;
        row.matvecs = out.actionMatvecs;
        row.accepted_steps = out.steps;
        row.status = "completed";
    catch ME
        row.status = "failed";
        row.notes = failure_note(ME);
    end
    records(next) = row;
end

for tol = globalTolerances
    next = next + 1;
    row = populate_common_metadata(template, "global", tol, "tol", ...
        "adaptive Arnoldi action tolerance", targetError);
    row.action_tolerance = tol;
    row.krylov_dimension = 30;
    row.initial_steps = 1;
    row.max_reject = 150;
    opts = struct('tol', tol, 'krylovDim', row.krylov_dimension, ...
        'initialSteps', row.initial_steps, ...
        'maxReject', row.max_reject);
    fprintf('Sparse calibration global: m=%d, tol=%.1e\n', m, tol);
    try
        [timing, out] = time_call_samples(@() ...
            solve_matrixfree_expm_action(prob, T, opts), repeats);
        row = add_timing(row, timing);
        row.relative_error = cell_error(out.P, reference.P);
        row.matvecs = out.stats.matvecs;
        row.accepted_steps = out.stats.acceptedSteps;
        row.rejected_steps = out.stats.rejectedSteps;
        row.status = "completed";
    catch ME
        row.status = "failed";
        row.notes = failure_note(ME);
    end
    records(next) = row;
end

rows = struct2table(records);
end

function reference = load_or_create_reference(prob, T, referencePath)
metadata = calibration_reference_metadata(prob, T);
if isfile(referencePath)
    cached = load(referencePath, 'reference', 'reference_metadata');
    if isfield(cached, 'reference') && ...
            isfield(cached, 'reference_metadata') && ...
            isequal(cached.reference_metadata, metadata)
        reference = cached.reference;
        return;
    end
end

opts = struct('tol', 1e-12, 'krylovDim', 50, ...
    'initialSteps', 1, 'maxReject', 250);
fprintf('Sparse calibration reference: m=%d, tol=1e-12, k=50\n', ...
    prob.m);
reference = solve_matrixfree_expm_action(prob, T, opts);
reference_metadata = metadata;
save(referencePath, 'reference', 'reference_metadata');
end

function metadata = calibration_reference_metadata(prob, T)
metadata = struct( ...
    'm', prob.m, 'N', prob.N, 'T', T, ...
    'difficulty', 1, 'source_rank', 6, 'coupling_scale', 1, ...
    'tolerance', 1e-12, 'krylov_dimension', 50, ...
    'initial_steps', 1, 'max_reject', 250, ...
    'method', "matrix-free global affine Arnoldi");
end

function row = calibration_row()
row = struct( ...
    'method', "", ...
    'parameter', NaN, ...
    'parameter_name', "", ...
    'parameter_meaning', "", ...
    'relative_error', NaN, ...
    'cpu_median', NaN, ...
    'cpu_minimum', NaN, ...
    'cpu_maximum', NaN, ...
    'cpu_samples', "", ...
    'selected', false, ...
    'target_error', 1e-4, ...
    'selection_error_limit', 8e-5, ...
    'status', "not_run", ...
    'm', 100, ...
    'N', 3, ...
    'T', 0.08, ...
    'source_rank', 6, ...
    'difficulty', 1, ...
    'coupling_scale', 1, ...
    'cpu_unit', "seconds", ...
    'timing_protocol', ...
    "one untimed warm-up; median of three measured runs; samples retained", ...
    'error_metric', ...
    "relative coupled Frobenius norm at final time", ...
    'reference_method', ...
    "matrix-free global affine Arnoldi; tol=1e-12; k=50", ...
    'compression_tolerance', NaN, ...
    'compression_half_tolerance', NaN, ...
    'quadrature_order', NaN, ...
    'action_tolerance', NaN, ...
    'krylov_dimension', NaN, ...
    'initial_steps', NaN, ...
    'max_reject', NaN, ...
    'accepted_steps', NaN, ...
    'rejected_steps', NaN, ...
    'matvecs', NaN, ...
    'max_rank', NaN, ...
    'notes', "");
end

function row = populate_common_metadata( ...
        row, method, parameter, parameterName, parameterMeaning, target)
row.method = method;
row.parameter = parameter;
row.parameter_name = parameterName;
row.parameter_meaning = parameterMeaning;
row.target_error = target;
end

function row = add_timing(row, timing)
row.cpu_median = timing.median;
row.cpu_minimum = timing.minimum;
row.cpu_maximum = timing.maximum;
row.cpu_samples = serialize_samples(timing.samples);
end

function rows = canonicalize_candidates( ...
        candidateRows, targetError, selectionErrorLimit)
if isstruct(candidateRows)
    candidateRows = struct2table(candidateRows);
end
if ~istable(candidateRows)
    error('calibrate_sparse_nonnormal_benchmark:CandidateType', ...
        'candidateRows must be a table or struct array.');
end
required = ["method", "parameter", "parameter_name", ...
    "relative_error", "cpu_median", "cpu_minimum", "cpu_maximum", ...
    "cpu_samples"];
if ~all(ismember(required, string(candidateRows.Properties.VariableNames)))
    error('calibrate_sparse_nonnormal_benchmark:CandidateSchema', ...
        'The candidate table is missing required measured columns.');
end

template = calibration_row();
names = string(fieldnames(template));
n = height(candidateRows);
records = repmat(template, n, 1);
for k = 1:n
    for name = names'
        if ismember(name, string(candidateRows.Properties.VariableNames))
            records(k).(name) = candidateRows.(name)(k);
        end
    end
end
rows = struct2table(records);
rows.method = lower(strip(string(rows.method)));
rows.parameter_name = string(rows.parameter_name);
rows.cpu_samples = string(rows.cpu_samples);
rows.selected(:) = false;
rows.target_error(:) = targetError;
rows.selection_error_limit(:) = selectionErrorLimit;
rows.status(:) = "completed";
invalid = ~isfinite(rows.relative_error) | ...
    ~isfinite(rows.cpu_median) | rows.cpu_median < 0;
rows.status(invalid) = "failed";
end

function [rows, missingMethods] = select_cheapest_feasible(rows, target)
rows.method = lower(strip(string(rows.method)));
rows.selected(:) = false;
missingMethods = strings(0, 1);
for method = ["lowrank", "global"]
    eligible = rows.method == method & rows.status == "completed" & ...
        isfinite(rows.relative_error) & rows.relative_error <= target & ...
        isfinite(rows.cpu_median) & rows.cpu_median >= 0;
    indices = find(eligible);
    if isempty(indices)
        missingMethods(end + 1, 1) = method; %#ok<AGROW>
        continue;
    end
    [~, localIndex] = min(rows.cpu_median(indices));
    rows.selected(indices(localIndex)) = true;
end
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

function text = serialize_samples(samples)
parts = arrayfun(@(value) sprintf('%.16g', value), samples(:)', ...
    'UniformOutput', false);
text = string(strjoin(parts, ';'));
end

function note = failure_note(ME)
identifier = string(ME.identifier);
if strlength(identifier) == 0
    identifier = "unidentified_error";
end
identifier = regexprep(identifier, '[,\r\n"]', '_');
note = "candidate failed: " + identifier;
end
