function exp_convergence(root)
%EXP_CONVERGENCE Verify first-order convergence.

fprintf('Running convergence experiment...\n');
prob = make_problem(5, 3, 11);
T = 0.6;
ref = solve_vectorized_expm(prob, T);
hlist = T ./ [8 16 32 64 128];
err = zeros(numel(hlist), 1);
ord = nan(numel(hlist), 1);

for k = 1:numel(hlist)
    sol = solve_proposed(prob, T, hlist(k));
    err(k) = cell_error(sol.P, ref.P);
    if k > 1
        ord(k) = log(err(k - 1) / err(k)) / log(2);
    end
end

fid = fopen(fullfile(root, '03_Data', 'convergence_table.tex'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '\\begin{tabular}{rcc}\\toprule\n');
fprintf(fid, 'Steps & Relative error & Observed order\\\\\\midrule\n');
for k = 1:numel(hlist)
    if isnan(ord(k))
        fprintf(fid, '%d & %.3e & --\\\\\n', round(T / hlist(k)), err(k));
    else
        fprintf(fid, '%d & %.3e & %.2f\\\\\n', round(T / hlist(k)), err(k), ord(k));
    end
end
fprintf(fid, '\\bottomrule\\end{tabular}\n');
end
