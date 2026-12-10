function run_all_experiments(root)
%RUN_ALL_EXPERIMENTS Generate all numerical results for the manuscript.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end
addpath(fullfile(root, '02_Code'));
if ~exist(fullfile(root, '03_Data'), 'dir'), mkdir(fullfile(root, '03_Data')); end
if ~exist(fullfile(root, '01_Paper', 'figures'), 'dir'), mkdir(fullfile(root, '01_Paper', 'figures')); end

write_environment(root);
exp_midpoint_convergence(root);
exp_positivity(root);
exp_midpoint_work_precision(root);
exp_efficiency(root);
exp_fullrank_summary(root);
exp_global_action_validation(root);
exp_nonnormal_stiff_convergence(root);
exp_lowrank_midpoint_convergence(root);
exp_lowrank_global_crossover(root);
% Aggregates cached per-case CSV files under 03_Data/sparse_cases/ (rerun
% individual 1D cases with benchmark_sparse_nonnormal_case if desired).
exp_sparse_nonnormal_matched_global(root);
exp_sparse_2d_strang_comparison(root);
exp_sparse_c2_comparison(root);
exp_splitting_comparison(root);
exp_control_application(root);
exp_pde_control_screening(root);
exp_pde_control_crosscheck(root);
write_release_manifest(root);

fprintf('All experiments finished. Results written under %s\n', root);
end
