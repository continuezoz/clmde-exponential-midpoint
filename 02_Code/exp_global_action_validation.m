function exp_global_action_validation(root)
%EXP_GLOBAL_ACTION_VALIDATION Cross-validate two matrix-free global actions.

fprintf('Running global exponential-action cross-validation...\n');
sizes = [6 10 20 30];
seeds = [11 77 918];
generatorScales = [0.5 1 2 4];
T = 0.5;
opts = struct('tol', 1e-11, 'krylovDim', 30);
rows = struct([]);
idx = 0;

for m = sizes
    for seed = seeds
        for piScale = generatorScales
            prob = make_problem(m, 3, seed);
            prob.Pi = scale_generator(prob.Pi, piScale);
            [L, q] = build_vectorized_system(prob);
            d = size(L, 1);
            Aug = [L, q; zeros(1, d), 0];

            rng(seed + 1000 * m + round(100 * piScale));
            X = randn(d + 1, 2);
            Afun = @(flag, V) global_affine_expmv(flag, V, prob);
            errProduct = norm(Afun('notransp', X) - Aug * X, 'fro') / ...
                norm(Aug * X, 'fro');
            errAdjoint = norm(Afun('transp', X) - Aug' * X, 'fro') / ...
                norm(Aug' * X, 'fro');

            dense = solve_vectorized_expm(prob, T);
            standard = solve_expmv_global_action(prob, T);
            custom = solve_matrixfree_expm_action(prob, T, opts);

            idx = idx + 1;
            rows(idx).m = m;
            rows(idx).seed = seed;
            rows(idx).piScale = piScale;
            rows(idx).operatorError = errProduct;
            rows(idx).adjointError = errAdjoint;
            rows(idx).expmvDenseError = cell_error(standard.P, dense.P);
            rows(idx).arnoldiDenseError = cell_error(custom.P, dense.P);
            rows(idx).arnoldiExpmvError = cell_error(custom.P, standard.P);
        end
    end
end

Trows = struct2table(rows);
writetable(Trows, fullfile(root, '03_Data', 'global_action_validation.csv'));

maxOperator = max(Trows.operatorError);
maxAdjoint = max(Trows.adjointError);
maxExpmvDense = max(Trows.expmvDenseError);
maxArnoldiDense = max(Trows.arnoldiDenseError);
maxArnoldiExpmv = max(Trows.arnoldiExpmvError);
if max([maxOperator, maxAdjoint]) > 5e-13 || ...
        max([maxExpmvDense, maxArnoldiDense, maxArnoldiExpmv]) > 5e-8
    error('Global exponential-action cross-validation failed.');
end

fid = fopen(fullfile(root, '03_Data', 'global_action_validation_summary.tex'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, ['%d cases; max operator error %.3e; max adjoint error %.3e; ' ...
    'max expmv--dense error %.3e; max Arnoldi--dense error %.3e; ' ...
    'max Arnoldi--expmv error %.3e.\n'], height(Trows), maxOperator, ...
    maxAdjoint, maxExpmvDense, maxArnoldiDense, maxArnoldiExpmv);
end
