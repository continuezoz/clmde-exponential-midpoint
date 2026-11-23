function exp_efficiency(root)
%EXP_EFFICIENCY Compare CPU time with vectorized baselines.

fprintf('Running efficiency experiment...\n');
sizes = [10 20 30 40 60];
N = 3;
T = 0.4;
h = 0.01;

rows = struct([]);
for k = 1:numel(sizes)
    m = sizes(k);
    prob = make_problem(m, N, 100 + m);

    [timingEuler, euler] = time_call_samples( ...
        @() solve_proposed(prob, T, h), 3);
    [timingMidpoint, midpoint] = time_call_samples( ...
        @() solve_proposed_midpoint(prob, T, h), 3);
    actionOpts = struct('tol', 1e-8, 'krylovDim', 30);
    [timingAction, action] = time_call_samples( ...
        @() solve_matrixfree_expm_action(prob, T, actionOpts), 3);

    if N * m * m <= 2000
        [timingVec, vec] = time_call_samples( ...
            @() solve_vectorized_expm(prob, T), 3);
        errEuler = cell_error(euler.P, vec.P);
        errMidpoint = cell_error(midpoint.P, vec.P);
    else
        timingVec = skipped_timing();
        vec = [];
        errEuler = NaN;
        errMidpoint = NaN;
    end

    if N * m * m <= 3000
        [timingOde, ode] = time_call_samples( ...
            @() solve_ode15s_vec(prob, T), 3);
    else
        timingOde = skipped_timing();
        ode = [];
    end

    rows(k).m = m;
    rows(k).dim = N * m * m;
    rows(k).timingEuler = timingEuler;
    rows(k).timingMidpoint = timingMidpoint;
    rows(k).timingVec = timingVec;
    rows(k).timingOde = timingOde;
    rows(k).timingAction = timingAction;
    rows(k).errEuler = errEuler;
    rows(k).errMidpoint = errMidpoint;
    if ~isempty(vec) && ~isempty(ode)
        rows(k).errOde = cell_error(ode.P, vec.P);
    else
        rows(k).errOde = NaN;
    end
    rows(k).entries = (N * m * m)^2;
    rows(k).actionStorageEntries = action.basisStorageEntries;
end

assert_efficiency_timings(rows);

fid = fopen(fullfile(root, '03_Data', 'efficiency_table.tex'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '\\begin{tabular}{rrrrrrrr}\\toprule\n');
fprintf(fid, '$m$ & $Nm^2$ & Euler (s) & Midpoint (s) & Global action (s) & Vectorized expm (s) & ode15s (s) & Midpoint error\\\\\\midrule\n');
for k = 1:numel(rows)
    vecTime = format_num_or_dash(rows(k).timingVec.median, '%.3g');
    odeTime = format_num_or_dash(rows(k).timingOde.median, '%.3g');
    errMidpoint = format_num_or_dash(rows(k).errMidpoint, '%.2e');
    fprintf(fid, '%d & %d & %.3g & %.3g & %.3g & %s & %s & %s\\\\\n', ...
        rows(k).m, rows(k).dim, rows(k).timingEuler.median, ...
        rows(k).timingMidpoint.median, rows(k).timingAction.median, ...
        vecTime, odeTime, errMidpoint);
end
fprintf(fid, '\\bottomrule\\end{tabular}\n');

fid2 = fopen(fullfile(root, '03_Data', 'efficiency_raw.csv'), 'w');
cleanup2 = onCleanup(@() fclose(fid2));
fprintf(fid2, ['m,dimension,t_euler,t_midpoint,t_global_action,' ...
    't_vectorized,t_ode15s,' ...
    't_euler_minimum,t_euler_maximum,t_euler_samples,' ...
    't_midpoint_minimum,t_midpoint_maximum,t_midpoint_samples,' ...
    't_global_action_minimum,t_global_action_maximum,' ...
    't_global_action_samples,' ...
    't_vectorized_minimum,t_vectorized_maximum,t_vectorized_samples,' ...
    't_ode15s_minimum,t_ode15s_maximum,t_ode15s_samples,' ...
    'err_euler,err_midpoint,err_ode15s,global_matrix_entries,' ...
    'action_storage_entries\n']);
for k = 1:numel(rows)
    fprintf(fid2, ['%d,%d,%.16g,%.16g,%.16g,%.16g,%.16g,' ...
        '%.16g,%.16g,%s,%.16g,%.16g,%s,%.16g,%.16g,%s,' ...
        '%.16g,%.16g,%s,%.16g,%.16g,%s,' ...
        '%.16g,%.16g,%.16g,%d,%d\n'], ...
        rows(k).m, rows(k).dim, ...
        rows(k).timingEuler.median, rows(k).timingMidpoint.median, ...
        rows(k).timingAction.median, rows(k).timingVec.median, ...
        rows(k).timingOde.median, ...
        rows(k).timingEuler.minimum, rows(k).timingEuler.maximum, ...
        serialize_samples(rows(k).timingEuler.samples), ...
        rows(k).timingMidpoint.minimum, rows(k).timingMidpoint.maximum, ...
        serialize_samples(rows(k).timingMidpoint.samples), ...
        rows(k).timingAction.minimum, rows(k).timingAction.maximum, ...
        serialize_samples(rows(k).timingAction.samples), ...
        rows(k).timingVec.minimum, rows(k).timingVec.maximum, ...
        serialize_samples(rows(k).timingVec.samples), ...
        rows(k).timingOde.minimum, rows(k).timingOde.maximum, ...
        serialize_samples(rows(k).timingOde.samples), ...
        rows(k).errEuler, rows(k).errMidpoint, rows(k).errOde, ...
        rows(k).entries, rows(k).actionStorageEntries);
end

mvals = [rows.m];
dims = [rows.dim];
vecMemoryMB = 8 * dims.^2 / 1024^2;
structuredMemoryMB = 8 * (N * mvals.^2 + N^2) / 1024^2;
actionMemoryMB = 8 * [rows.actionStorageEntries] / 1024^2;

fid3 = fopen(fullfile(root, '03_Data', 'memory_proxy.csv'), 'w');
cleanup3 = onCleanup(@() fclose(fid3));
fprintf(fid3, ['m,dimension,dense_operator_entry_proxy_MiB,' ...
    'state_generator_entry_proxy_MiB,arnoldi_basis_projected_entry_proxy_MiB\n']);
for k = 1:numel(rows)
    fprintf(fid3, '%d,%d,%.16g,%.16g,%.16g\n', ...
        rows(k).m, rows(k).dim, vecMemoryMB(k), structuredMemoryMB(k), ...
        actionMemoryMB(k));
end
end

function timing = skipped_timing
timing = struct('samples', [NaN; NaN; NaN], 'median', NaN, ...
    'minimum', NaN, 'maximum', NaN, 'repeats', 3);
end

function text = serialize_samples(samples)
parts = arrayfun(@(value) sprintf('%.16g', value), samples(:)', ...
    'UniformOutput', false);
text = strjoin(parts, ';');
end

function assert_efficiency_timings(rows)
timingFields = {'timingEuler', 'timingMidpoint', 'timingAction', ...
    'timingVec', 'timingOde'};
for k = 1:numel(rows)
    for j = 1:numel(timingFields)
        timing = rows(k).(timingFields{j});
        assert(numel(timing.samples) == 3);
        if isfinite(timing.median)
            assert(all(isfinite(timing.samples)));
            assert(timing.median >= timing.minimum);
            assert(timing.median <= timing.maximum);
        else
            assert(all(isnan(timing.samples)));
            assert(isnan(timing.minimum) && isnan(timing.maximum));
        end
    end
end
end
