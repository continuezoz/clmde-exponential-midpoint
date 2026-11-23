function raw = assemble_sparse_nonnormal_results(root)
%ASSEMBLE_SPARSE_NONNORMAL_RESULTS Aggregate sparse-case evidence.
%   Reads only per-case CSV files from 03_Data/sparse_cases, checks the
%   expected-case matrix, writes the aggregate CSV and gate, and exports a
%   vector two-panel summary figure.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
root = string(root);
ensure_output_directories(root);

raw = read_case_rows(root);
if ~isempty(raw)
    raw.method = lower(strip(string(raw.method)));
    raw.status = lower(strip(string(raw.status)));
    raw.error_kind = string(raw.error_kind);
    raw.cpu_samples = string(raw.cpu_samples);
    raw = sortrows(raw, {'difficulty', 'method', 'm'});
end
writetable(raw, fullfile(root, "03_Data", ...
    "sparse_nonnormal_raw.csv"));

expected = expected_cases();
[reportedMask, missingLabels] = expected_case_coverage(raw, expected);
gate = evaluate_gate(root, raw, expected, reportedMask, missingLabels);
write_gate(root, gate);
write_figure(root, raw);
end

function raw = read_case_rows(root)
caseDir = fullfile(root, "03_Data", "sparse_cases");
files = dir(fullfile(caseDir, "*.csv"));
raw = table();
for k = 1:numel(files)
    path = fullfile(files(k).folder, files(k).name);
    row = readtable(path, 'TextType', 'string');
    if height(row) ~= 1
        error('assemble_sparse_nonnormal_results:CaseRowCount', ...
            'Each per-case CSV must contain exactly one row: %s.', path);
    end
    assert_case_schema(row, path);
    if isempty(raw)
        raw = row;
    else
        raw = [raw; row]; %#ok<AGROW>
    end
end
if ~isempty(raw)
    keys = case_keys(raw.m, raw.method, raw.difficulty);
    if numel(unique(keys)) ~= numel(keys)
        error('assemble_sparse_nonnormal_results:DuplicateCase', ...
            'Duplicate m/method/difficulty case rows were found.');
    end
end
end

function expected = expected_cases()
expected = table( ...
    [200; 200; 200; 500; 500; 500; 1000; 2000; ...
    200; 200; 200; 200], ...
    ["lowrank"; "global"; "expmv"; ...
    "lowrank"; "global"; "expmv"; ...
    "lowrank"; "lowrank"; ...
    "lowrank"; "global"; "lowrank"; "global"], ...
    [1; 1; 1; 1; 1; 1; 1; 1; 0.5; 0.5; 2; 2], ...
    'VariableNames', {'m', 'method', 'difficulty'});
end

function [reported, missingLabels] = ...
        expected_case_coverage(raw, expected)
expectedKeys = case_keys(expected.m, expected.method, expected.difficulty);
if isempty(raw)
    reported = false(height(expected), 1);
else
    actualKeys = case_keys(raw.m, raw.method, raw.difficulty);
    reported = ismember(expectedKeys, actualKeys);
end
missingLabels = expectedKeys(~reported);
end

function gate = evaluate_gate( ...
        root, raw, expected, reportedMask, missingLabels)
gate = struct();
[gate.calibration_pass, gate.calibration_detail] = ...
    calibration_gate(root);
gate.expected_count = height(expected);
gate.reported_count = nnz(reportedMask);
gate.missing_labels = missingLabels;
gate.completeness_pass = all(reportedMask);

[gate.row_discipline_pass, gate.row_discipline_detail] = ...
    row_discipline_gate(raw);
[gate.reference_kind_pass, gate.reference_kind_detail] = ...
    reference_kind_gate(raw);
[gate.accuracy_pass, gate.accuracy_detail, ...
    gate.shared_high_reference_count] = accuracy_gate(raw);
[gate.shared_primary_pass, gate.shared_primary_detail, ...
    sharedPrimary] = shared_primary_gate(raw);
[gate.large_diagnostic_pass, gate.large_diagnostic_detail] = ...
    large_diagnostic_gate(raw);
[gate.rank_pass, gate.rank_detail] = rank_gate(raw);
[gate.any_crossover_pass, gate.all_crossover_pass, ...
    gate.crossover_detail] = crossover_gate(raw, sharedPrimary);
[gate.expmv_honesty_pass, gate.expmv_detail] = expmv_gate(raw);

gate.overall_pass = gate.calibration_pass && ...
    gate.completeness_pass && gate.row_discipline_pass && ...
    gate.reference_kind_pass && gate.accuracy_pass && ...
    gate.shared_primary_pass && gate.large_diagnostic_pass && ...
    gate.rank_pass && gate.all_crossover_pass && ...
    gate.expmv_honesty_pass;
end

function [pass, detail] = calibration_gate(root)
path = fullfile(root, "03_Data", ...
    "sparse_nonnormal_calibration.csv");
pass = false;
detail = "file missing";
if ~isfile(path)
    return;
end
rows = readtable(path, 'TextType', 'string');
required = ["method", "selected", "relative_error", "target_error"];
if ~all(ismember(required, string(rows.Properties.VariableNames)))
    detail = "required columns missing";
    return;
end
methods = lower(strip(string(rows.method)));
selected = logical(rows.selected);
parts = strings(0, 1);
pass = true;
for method = ["lowrank", "global"]
    mask = selected & methods == method;
    methodPass = nnz(mask) == 1 && ...
        isfinite(rows.relative_error(mask)) && ...
        rows.relative_error(mask) <= 8e-5;
    pass = pass && methodPass;
    if nnz(mask) == 1
        parts(end + 1, 1) = sprintf('%s error=%.3g', ...
            method, rows.relative_error(mask)); %#ok<AGROW>
    else
        parts(end + 1, 1) = sprintf('%s selected=%d', ...
            method, nnz(mask)); %#ok<AGROW>
    end
end
detail = strjoin(parts, ", ");
end

function [pass, detail] = row_discipline_gate(raw)
if isempty(raw)
    pass = false;
    detail = "no per-case rows";
    return;
end
allowed = ["completed", "timeout", "memory_cap", "failed", "not_run"];
statusOk = all(ismember(raw.status, allowed));
completed = raw.status == "completed";
noncompleted = ~completed;
completedOk = true;
for k = find(completed(:))'
    samples = parse_samples(raw.cpu_samples(k));
    sampleOk = numel(samples) == 3 && ...
        all(isfinite(samples)) && all(samples >= 0);
    rangeOk = isfinite(raw.cpu_median(k)) && ...
        isfinite(raw.cpu_minimum(k)) && ...
        isfinite(raw.cpu_maximum(k)) && ...
        raw.cpu_minimum(k) <= raw.cpu_median(k) && ...
        raw.cpu_median(k) <= raw.cpu_maximum(k);
    medianOk = sampleOk && abs(median(samples) - raw.cpu_median(k)) <= ...
        1e-12 * max(1, abs(raw.cpu_median(k)));
    minimumOk = sampleOk && ...
        abs(min(samples) - raw.cpu_minimum(k)) <= ...
        1e-12 * max(1, abs(raw.cpu_minimum(k)));
    maximumOk = sampleOk && ...
        abs(max(samples) - raw.cpu_maximum(k)) <= ...
        1e-12 * max(1, abs(raw.cpu_maximum(k)));
    completedOk = completedOk && sampleOk && rangeOk && medianOk && ...
        minimumOk && maximumOk;
end
noncompletedSamplesOk = true;
for k = find(noncompleted(:))'
    noncompletedSamplesOk = noncompletedSamplesOk && ...
        isempty(parse_samples(raw.cpu_samples(k)));
end
noncompletedOk = all(isnan(raw.cpu_median(noncompleted))) && ...
    all(isnan(raw.cpu_minimum(noncompleted))) && ...
    all(isnan(raw.cpu_maximum(noncompleted))) && ...
    noncompletedSamplesOk && ...
    all(isnan(raw.relative_error(noncompleted))) && ...
    all(raw.error_kind(noncompleted) == "unavailable");
pass = statusOk && completedOk && noncompletedOk;
detail = sprintf( ...
    'statuses=%d, completed timings=%d, noncompleted NaN timings=%d', ...
    statusOk, completedOk, noncompletedOk);
end

function [pass, detail] = reference_kind_gate(raw)
if isempty(raw)
    pass = false;
    detail = "no per-case rows";
    return;
end
completed = raw.status == "completed";
small = completed & raw.m <= 500;
large = completed & raw.m > 500;
noncompleted = ~completed;
smallOk = all(raw.error_kind(small) == ...
    "cached_high_accuracy_global_reference");
largeOk = all(raw.method(large) == "lowrank") && ...
    all(raw.error_kind(large) == "step_refinement_factor_distance");
noncompletedOk = all(raw.error_kind(noncompleted) == "unavailable");
pass = smallOk && largeOk && noncompletedOk;
detail = sprintf('small=%d, large=%d, noncompleted=%d', ...
    smallOk, largeOk, noncompletedOk);
end

function [pass, detail, count] = accuracy_gate(raw)
groups = [200 0.5; 200 1; 500 1; 200 2];
ratios = NaN(size(groups, 1), 1);
errors = NaN(size(groups, 1), 2);
measured = false(size(groups, 1), 1);
for k = 1:size(groups, 1)
    low = matching_row(raw, groups(k, 1), "lowrank", groups(k, 2));
    globalRow = matching_row(raw, groups(k, 1), "global", groups(k, 2));
    if height(low) == 1 && height(globalRow) == 1 && ...
            low.status == "completed" && ...
            globalRow.status == "completed" && ...
            low.error_kind == "cached_high_accuracy_global_reference" && ...
            globalRow.error_kind == ...
            "cached_high_accuracy_global_reference"
        measured(k) = true;
        errors(k, :) = [low.relative_error, globalRow.relative_error];
        ratios(k) = low.relative_error / globalRow.relative_error;
    end
end
count = nnz(measured);
finitePositive = all(isfinite(errors(measured, :)), 2) & ...
    all(errors(measured, :) >= 0, 2) & ...
    errors(measured, 2) > 0;
withinTarget = all(errors(measured, :) <= 1e-4, 2);
matched = max(ratios(measured), 1 ./ ratios(measured)) <= 3;
pass = count == size(groups, 1) && all(finitePositive) && ...
    all(withinTarget) && all(matched);
detail = sprintf('shared=%d, low/global ratios=%s', ...
    count, numeric_vector(ratios(measured)));
end

function [pass, detail, shared] = shared_primary_gate(raw)
sizes = [200 500];
shared = table();
for m = sizes
    low = matching_row(raw, m, "lowrank", 1);
    globalRow = matching_row(raw, m, "global", 1);
    if height(low) == 1 && height(globalRow) == 1 && ...
            low.status == "completed" && globalRow.status == "completed"
        pair = table(m, low.cpu_median, globalRow.cpu_median, ...
            'VariableNames', {'m', 'lowrank_cpu', 'global_cpu'});
        shared = [shared; pair]; %#ok<AGROW>
    end
end
pass = height(shared) == numel(sizes);
if isempty(shared)
    detail = "none";
else
    detail = "m=" + strjoin(string(shared.m'), ",");
end
end

function [pass, detail] = large_diagnostic_gate(raw)
sizes = [1000 2000];
values = NaN(numel(sizes), 1);
complete = false(numel(sizes), 1);
for k = 1:numel(sizes)
    row = matching_row(raw, sizes(k), "lowrank", 1);
    if height(row) == 1 && row.status == "completed" && ...
            row.error_kind == "step_refinement_factor_distance"
        complete(k) = true;
        values(k) = row.relative_error;
    end
end
pass = all(complete) && all(isfinite(values)) && ...
    all(values >= 0) && all(values <= 1e-4);
detail = sprintf('m=[1000,2000], diagnostics=%s', ...
    numeric_vector(values));
end

function [pass, detail] = rank_gate(raw)
sizes = [500 1000 2000];
ratios = NaN(numel(sizes), 1);
complete = false(numel(sizes), 1);
for k = 1:numel(sizes)
    row = matching_row(raw, sizes(k), "lowrank", 1);
    if height(row) == 1 && row.status == "completed"
        complete(k) = true;
        ratios(k) = row.rank_to_m;
    end
end
pass = all(complete) && all(isfinite(ratios)) && ...
    all(ratios >= 0) && all(ratios <= 0.05);
detail = sprintf('m=[500,1000,2000], rank/m=%s', ...
    numeric_vector(ratios));
end

function [anyPass, allPass, detail] = crossover_gate(~, shared)
if isempty(shared)
    ratios = zeros(0, 1);
else
    ratios = shared.global_cpu ./ shared.lowrank_cpu;
end
valid = isfinite(ratios) & ratios > 0;
anyPass = any(valid & ratios > 1);
allPass = ~isempty(ratios) && all(valid) && all(ratios > 1);
detail = sprintf('global/lowrank=%s', numeric_vector(ratios));
end

function [pass, detail] = expmv_gate(raw)
sizes = [200 500];
statuses = strings(numel(sizes), 1);
reported = false(numel(sizes), 1);
honest = false(numel(sizes), 1);
for k = 1:numel(sizes)
    row = matching_row(raw, sizes(k), "expmv", 1);
    if height(row) == 1
        reported(k) = true;
        statuses(k) = row.status;
        if row.status == "completed"
            honest(k) = isfinite(row.cpu_median) && ...
                numel(parse_samples(row.cpu_samples)) == 3;
        else
            honest(k) = all(isnan([row.cpu_median, ...
                row.cpu_minimum, row.cpu_maximum])) && ...
                ismember(row.status, ...
                ["timeout", "memory_cap", "failed", "not_run"]);
        end
    end
end
pass = all(reported) && all(honest);
detail = sprintf('m200=%s, m500=%s', statuses(1), statuses(2));
end

function row = matching_row(raw, m, method, difficulty)
if isempty(raw)
    row = raw;
    return;
end
mask = raw.m == m & raw.method == method & ...
    abs(raw.difficulty - difficulty) <= ...
    10 * eps(max(1, abs(difficulty)));
row = raw(mask, :);
end

function write_gate(root, gate)
path = fullfile(root, "03_Data", "sparse_nonnormal_gate.txt");
fid = fopen(path, 'w');
assert(fid >= 0, 'Could not open the sparse nonnormal gate.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, 'Overall generic sparse nonnormal gate: %s\n', ...
    pass_word(gate.overall_pass));
fprintf(fid, ...
    'calibration selected lowrank/global <=8e-5: %s (%s)\n', ...
    pass_word(gate.calibration_pass), gate.calibration_detail);
fprintf(fid, ...
    'expected-case completeness: %s (reported=%d/%d; missing=%d', ...
    pass_word(gate.completeness_pass), gate.reported_count, ...
    gate.expected_count, numel(gate.missing_labels));
if ~isempty(gate.missing_labels)
    fprintf(fid, ': %s', strjoin(cellstr(gate.missing_labels), ', '));
end
fprintf(fid, ')\n');
fprintf(fid, ...
    ['shared high-reference accuracy <=1e-4 and low/global error ' ...
    'ratio <=3: %s (%s)\n'], ...
    pass_word(gate.accuracy_pass), gate.accuracy_detail);
fprintf(fid, 'primary condition has completed shared sizes: %s (%s)\n', ...
    pass_word(gate.shared_primary_pass), gate.shared_primary_detail);
fprintf(fid, ...
    'large lowrank step-refinement diagnostic finite and <=1e-4: %s (%s)\n', ...
    pass_word(gate.large_diagnostic_pass), gate.large_diagnostic_detail);
fprintf(fid, 'rank/m<=.05 for primary m>=500: %s (%s)\n', ...
    pass_word(gate.rank_pass), gate.rank_detail);
fprintf(fid, 'any measured CPU crossover global/lowrank>1: %s (%s)\n', ...
    pass_word(gate.any_crossover_pass), gate.crossover_detail);
fprintf(fid, 'all shared primary cases cross global/lowrank>1: %s (%s)\n', ...
    pass_word(gate.all_crossover_pass), gate.crossover_detail);
fprintf(fid, 'expmv rows/statuses reported honestly: %s (%s)\n', ...
    pass_word(gate.expmv_honesty_pass), gate.expmv_detail);
fprintf(fid, 'completed/noncompleted timing discipline: %s (%s)\n', ...
    pass_word(gate.row_discipline_pass), gate.row_discipline_detail);
fprintf(fid, 'reference/error kinds consistent: %s (%s)\n', ...
    pass_word(gate.reference_kind_pass), gate.reference_kind_detail);
end

function write_figure(root, raw)
fig = figure('Visible', 'off', 'Color', 'w');
layout = tiledlayout(fig, 1, 2, ...
    'TileSpacing', 'compact', 'Padding', 'compact');

ax1 = nexttile(layout);
hold(ax1, 'on');
colors = [0 0.4470 0.7410; 0.8500 0.3250 0.0980; ...
    0.4660 0.6740 0.1880];
styles = {'-o', '--s', '-.d'};
methods = ["lowrank", "global", "expmv"];
labels = ["LR midpoint", "global Arnoldi", "MATLAB expmv"];
timingHandles = gobjects(0);
timingLabels = strings(0);
for k = 1:numel(methods)
    if isempty(raw)
        continue;
    end
    mask = raw.difficulty == 1 & raw.method == methods(k) & ...
        raw.status == "completed" & isfinite(raw.cpu_median) & ...
        raw.cpu_median > 0 & isfinite(raw.cpu_minimum) & ...
        isfinite(raw.cpu_maximum);
    data = sortrows(raw(mask, :), 'm');
    if isempty(data)
        continue;
    end
    lower = data.cpu_median - data.cpu_minimum;
    upper = data.cpu_maximum - data.cpu_median;
    handle = errorbar(ax1, data.m, data.cpu_median, lower, upper, ...
        styles{k}, 'Color', colors(k, :), 'LineWidth', 1.3, ...
        'MarkerSize', 5, 'CapSize', 4);
    timingHandles(end + 1) = handle; %#ok<AGROW>
    timingLabels(end + 1) = labels(k); %#ok<AGROW>
end
set(ax1, 'XScale', 'log', 'YScale', 'log');
xlim(ax1, [160, 2500]);
yMaxObs = 100;
if ~isempty(raw)
    visMask = raw.difficulty == 1 & raw.status == "completed" & ...
        isfinite(raw.cpu_maximum) & raw.cpu_maximum > 0;
    if any(visMask)
        yMaxObs = max(raw.cpu_maximum(visMask));
    end
end
yTop = 10^ceil(log10(max(120, 2.5 * yMaxObs)));
ylim(ax1, [0.7, yTop]);
xticks(ax1, [200, 500, 1000, 2000]);
xticklabels(ax1, {'200', '500', '1000', '2000'});
xlabel(ax1, 'matrix size m');
ylabel(ax1, 'median elapsed time (s)');
t1 = title(ax1, '(a) Median elapsed time vs. m');
t1.Units = 'normalized';
t1.Position(2) = 1.03;
grid(ax1, 'on');
if isempty(timingHandles)
    text(ax1, 0.5, 0.5, 'No completed measured timings', ...
        'Units', 'normalized', 'HorizontalAlignment', 'center');
else
    legend(ax1, timingHandles, cellstr(timingLabels), ...
        'Location', 'southoutside', 'Orientation', 'horizontal', ...
        'NumColumns', 2, 'FontSize', 6.5);
end
add_boundary_status_note(ax1, raw);

ax2 = nexttile(layout);
hold(ax2, 'on');
diagnosticHandles = gobjects(0);
diagnosticLabels = strings(0);
if ~isempty(raw)
    primaryLow = raw(raw.difficulty == 1 & ...
        raw.method == "lowrank" & raw.status == "completed", :);
    primaryLow = sortrows(primaryLow, 'm');
else
    primaryLow = table();
end
yyaxis(ax2, 'left');
if ~isempty(primaryLow)
    rankMask = isfinite(primaryLow.rank_to_m) & ...
        primaryLow.rank_to_m >= 0;
    if any(rankMask)
        h = semilogx(ax2, primaryLow.m(rankMask), ...
            primaryLow.rank_to_m(rankMask), '-o', ...
            'Color', colors(1, :), 'LineWidth', 1.3, ...
            'MarkerSize', 5);
        diagnosticHandles(end + 1) = h;
        diagnosticLabels(end + 1) = "LR rank/m";
        for index = find(rankMask(:))'
            text(ax2, primaryLow.m(index), ...
                primaryLow.rank_to_m(index), ...
                sprintf('  r=%g', primaryLow.max_rank(index)), ...
                'Color', colors(1, :), 'FontSize', 6.5, ...
                'VerticalAlignment', 'bottom', 'HorizontalAlignment', 'left', ...
                'BackgroundColor', 'w', 'Margin', 1);
        end
    end
end
ylabel(ax2, 'maximum rank / m');

yyaxis(ax2, 'right');
shortWorkLabels = ["LR", "global"];
for k = 1:2
    if isempty(raw)
        continue;
    end
    mask = raw.difficulty == 1 & raw.method == methods(k) & ...
        raw.status == "completed" & isfinite(raw.matvecs) & ...
        raw.matvecs > 0;
    data = sortrows(raw(mask, :), 'm');
    if isempty(data)
        continue;
    end
    style = {'--^', ':s'};
    h = semilogx(ax2, data.m, data.matvecs, style{k}, ...
        'Color', colors(k, :), 'LineWidth', 1.2, ...
        'MarkerSize', 4.5);
    diagnosticHandles(end + 1) = h; %#ok<AGROW>
    diagnosticLabels(end + 1) = shortWorkLabels(k) + " matvecs"; %#ok<AGROW>
end
ax2.YAxis(2).Scale = 'log';
xlim(ax2, [160, 2500]);
xticks(ax2, [200, 500, 1000, 2000]);
xticklabels(ax2, {'200', '500', '1000', '2000'});
ylabel(ax2, 'matrix-vector products');
xlabel(ax2, 'matrix size m');
t2 = title(ax2, '(b) Rank and action work');
t2.Units = 'normalized';
t2.Position(2) = 1.03;
grid(ax2, 'on');
if isempty(diagnosticHandles)
    text(ax2, 0.5, 0.5, 'No completed rank/work diagnostics', ...
        'Units', 'normalized', 'HorizontalAlignment', 'center');
else
    legend(ax2, diagnosticHandles, cellstr(diagnosticLabels), ...
        'Location', 'southoutside', 'Orientation', 'horizontal', ...
        'NumColumns', 2, 'FontSize', 6.5);
end

apply_figure_style(fig, 'two-square-legend');
drawnow;
exportgraphics(fig, fullfile(root, "01_Paper", "figures", ...
    "sparse_nonnormal_scaling.pdf"), 'ContentType', 'vector');
exportgraphics(fig, fullfile(root, "01_Paper", "figures", ...
    "sparse_nonnormal_scaling.png"), 'Resolution', 300);
close(fig);
end

function add_boundary_status_note(ax, raw)
if isempty(raw)
    return;
end
mask = raw.difficulty == 1 & ...
    ismember(raw.status, ["timeout", "memory_cap", "not_run"]);
rows = raw(mask, :);
if isempty(rows)
    return;
end
parts = strings(height(rows), 1);
for k = 1:height(rows)
    parts(k) = sprintf('%s m=%g: %s', ...
        rows.method(k), rows.m(k), rows.status(k));
end
text(ax, 0.03, 0.97, strjoin(parts, newline), ...
    'Units', 'normalized', 'FontSize', 6.5, ...
    'VerticalAlignment', 'top', 'BackgroundColor', 'w', ...
    'Margin', 2, 'Clipping', 'on');
end

function assert_case_schema(row, path)
required = ["m", "N", "T", "method", "difficulty", ...
    "difficulty_meaning", "coupling_scale", "source_rank", ...
    "target_error", "status", "cpu_median", "cpu_minimum", ...
    "cpu_maximum", "cpu_samples", "relative_error", "error_kind", ...
    "max_rank", "rank_to_m", "matvecs", "accepted_steps", ...
    "rejected_steps", "storage_MiB", "storage_kind", ...
    "selected_parameter", "selected_parameter_name", ...
    "compression_tolerance", "compression_half_tolerance", ...
    "quadrature_order", "action_tolerance", "krylov_dimension", ...
    "initial_steps", "max_reject", "cpu_unit", "timing_protocol", ...
    "error_metric", "reference_method", "reference_file", "notes"];
if ~all(ismember(required, string(row.Properties.VariableNames)))
    error('assemble_sparse_nonnormal_results:CaseSchema', ...
        'A per-case CSV is missing required columns: %s.', path);
end
end

function keys = case_keys(m, method, difficulty)
method = lower(strip(string(method)));
keys = strings(numel(m), 1);
for k = 1:numel(m)
    difficultyToken = regexprep(sprintf('%.15g', difficulty(k)), ...
        {'-', '\.'}, {'m', 'p'});
    keys(k) = sprintf('m%d_%s_d%s', ...
        m(k), method(k), difficultyToken);
end
end

function values = parse_samples(serialized)
serialized = string(serialized);
if ismissing(serialized) || strlength(serialized) == 0
    values = zeros(0, 1);
else
    values = sscanf(char(serialized), '%f;');
end
end

function text = numeric_vector(values)
if isempty(values)
    text = 'none';
    return;
end
parts = arrayfun(@(value) sprintf('%.4g', value), values(:)', ...
    'UniformOutput', false);
text = ['[', strjoin(parts, ','), ']'];
end

function word = pass_word(tf)
if tf
    word = 'PASS';
else
    word = 'FAIL';
end
end

function ensure_output_directories(root)
resultsDir = fullfile(root, "03_Data");
caseDir = fullfile(resultsDir, "sparse_cases");
figureDir = fullfile(root, "01_Paper", "figures");
if ~isfolder(resultsDir)
    mkdir(resultsDir);
end
if ~isfolder(caseDir)
    mkdir(caseDir);
end
if ~isfolder(figureDir)
    mkdir(figureDir);
end
end
