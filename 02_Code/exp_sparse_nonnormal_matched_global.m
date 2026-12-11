function sweepTbl = exp_sparse_nonnormal_matched_global(root)
%EXP_SPARSE_NONNORMAL_MATCHED_GLOBAL Sweep global Arnoldi under 1e-4 target.
%   Finds the fastest global Arnoldi (tol, krylovDim) configuration meeting
%   the common 1e-4 relative error target for m=200 and m=500 (difficulty=1),
%   updates m200_global_d1.csv and m500_global_d1.csv, and writes the full
%   sweep record to 03_Data/sparse_nonnormal_global_sweep.csv.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
root = string(root);
fprintf('Sweeping matched-accuracy global Arnoldi configurations (Table 1)...\n');

sizes = [200, 500];
N = 3;
T = 0.08;
sourceRank = 6;
difficulty = 1;
couplingScale = 1;
targetErr = 1e-4;
tolList = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5];
kdList = [30, 25, 20, 15];

records = struct([]);
idx = 0;

for sIdx = 1:numel(sizes)
    m = sizes(sIdx);
    prob = make_sparse_nonnormal_problem( ...
        m, N, sourceRank, difficulty, couplingScale, true);
    refPath = fullfile(root, "03_Data", "sparse_cases", ...
        sprintf("reference_m%d_d1.mat", m));
    cached = load(refPath, 'reference');
    reference = cached.reference;

    feasibleIdx = zeros(0, 1);
    for kd = kdList
        for tol = tolList
            opts = struct('tol', tol, 'krylovDim', kd, ...
                'initialSteps', 1, 'maxReject', 150);
            idx = idx + 1;
            records(idx).m = m;
            records(idx).tol = tol;
            records(idx).krylov_dim = kd;
            records(idx).storage_MiB = ...
                estimate_global_action_storage(m, N, kd) / 1024^2;
            records(idx).status = "completed";
            records(idx).selected = false;
            records(idx).cpu_median = NaN;
            records(idx).cpu_minimum = NaN;
            records(idx).cpu_maximum = NaN;
            records(idx).cpu_samples = "";
            records(idx).global_min_eig = NaN;

            try
                t0 = tic;
                out = solve_matrixfree_expm_action(prob, T, opts);
                dt = toc(t0);
                relErr = cell_error(out.P, reference.P);
                records(idx).single_time = dt;
                records(idx).relative_error = relErr;
                records(idx).matvecs = out.stats.matvecs;
                records(idx).accepted_steps = out.stats.acceptedSteps;
                records(idx).rejected_steps = out.stats.rejectedSteps;
                records(idx).feasible = (relErr <= targetErr);
                fprintf('  m=%d kd=%d tol=%.1e: t1=%.2fs, err=%.3e, mv=%d, feasible=%d\n', ...
                    m, kd, tol, dt, relErr, out.stats.matvecs, records(idx).feasible);
                if records(idx).feasible
                    feasibleIdx(end + 1, 1) = idx; %#ok<AGROW>
                    % Tighter tolerances for the same kd add work without speed gain.
                    break;
                end
            catch ME
                records(idx).status = "failed";
                records(idx).single_time = NaN;
                records(idx).relative_error = NaN;
                records(idx).matvecs = NaN;
                records(idx).accepted_steps = NaN;
                records(idx).rejected_steps = NaN;
                records(idx).feasible = false;
                fprintf('  m=%d kd=%d tol=%.1e: FAILED (%s)\n', ...
                    m, kd, tol, ME.message);
            end
        end
    end

    assert(~isempty(feasibleIdx), ...
        'No feasible global Arnoldi configuration reached %.1e at m=%d.', ...
        targetErr, m);

    % Benchmark promising feasible configurations (skip clearly dominated >120s ones).
    [~, ord] = sort([records(feasibleIdx).single_time], 'ascend');
    feasibleIdx = feasibleIdx(ord);
    bestSingleTime = records(feasibleIdx(1)).single_time;
    bestMedian = Inf;
    bestIdx = NaN;
    bestOut = [];
    for q = 1:numel(feasibleIdx)
        rIdx = feasibleIdx(q);
        if m >= 500 && q > 1 && records(rIdx).single_time > max(120, 1.35 * bestSingleTime)
            fprintf('  Skipping timing for dominated m=%d kd=%d tol=%.1e (t1=%.2fs vs best %.2fs)\n', ...
                m, records(rIdx).krylov_dim, records(rIdx).tol, ...
                records(rIdx).single_time, bestSingleTime);
            continue;
        end
        opts = struct('tol', records(rIdx).tol, ...
            'krylovDim', records(rIdx).krylov_dim, ...
            'initialSteps', 1, 'maxReject', 150);
        [timing, out] = time_call_samples( ...
            @() solve_matrixfree_expm_action(prob, T, opts), 3);
        relErr = cell_error(out.P, reference.P);
        records(rIdx).cpu_median = timing.median;
        records(rIdx).cpu_minimum = timing.minimum;
        records(rIdx).cpu_maximum = timing.maximum;
        records(rIdx).cpu_samples = serialize_samples(timing.samples);
        records(rIdx).relative_error = relErr;
        records(rIdx).matvecs = out.stats.matvecs;
        records(rIdx).accepted_steps = out.stats.acceptedSteps;
        records(rIdx).rejected_steps = out.stats.rejectedSteps;
        records(rIdx).global_min_eig = min_cell_eig(out.P);
        fprintf('  Timed m=%d kd=%d tol=%.1e: med=%.3fs, err=%.3e\n', ...
            m, records(rIdx).krylov_dim, records(rIdx).tol, ...
            timing.median, relErr);
        if relErr <= targetErr && timing.median < bestMedian
            bestMedian = timing.median;
            bestIdx = rIdx;
            bestOut = out;
        end
    end

    assert(~isnan(bestIdx), 'No timed global candidate met %.1e at m=%d.', targetErr, m);
    records(bestIdx).selected = true;
    update_case_csv(root, m, records(bestIdx), bestOut);
end

sweepTbl = struct2table(records);
writetable(sweepTbl, fullfile(root, "03_Data", "sparse_nonnormal_global_sweep.csv"));
fprintf('Matched global sweep complete. Regenerating Table 1...\n');
assemble_sparse_nonnormal_results(root);
end

function update_case_csv(root, m, winner, out)
casePath = fullfile(root, "03_Data", "sparse_cases", ...
    sprintf("m%d_global_d1.csv", m));
row = readtable(casePath, 'TextType', 'string');
row.status = "completed";
row.cpu_median = winner.cpu_median;
row.cpu_minimum = winner.cpu_minimum;
row.cpu_maximum = winner.cpu_maximum;
row.cpu_samples = winner.cpu_samples;
row.relative_error = winner.relative_error;
row.error_kind = "cached_high_accuracy_global_reference";
row.matvecs = out.stats.matvecs;
row.accepted_steps = out.stats.acceptedSteps;
row.rejected_steps = out.stats.rejectedSteps;
row.storage_MiB = winner.storage_MiB;
row.selected_parameter = winner.tol;
row.selected_parameter_name = "tol";
row.action_tolerance = winner.tol;
row.krylov_dimension = winner.krylov_dim;
row.notes = sprintf("matched 1e-4 target sweep (kd=%d, tol=%.1e)", ...
    winner.krylov_dim, winner.tol);
writetable(row, casePath);
end

function text = serialize_samples(samples)
parts = arrayfun(@(value) sprintf('%.16g', value), samples(:)', ...
    'UniformOutput', false);
text = string(strjoin(parts, ';'));
end
