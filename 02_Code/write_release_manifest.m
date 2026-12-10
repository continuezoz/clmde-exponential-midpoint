function write_release_manifest(root)
%WRITE_RELEASE_MANIFEST Record provenance for reported numerical artifacts.

if nargin < 1 || isempty(root)
    root = fileparts(fileparts(mfilename('fullpath')));
end

rows = {
    '03_Data/midpoint_convergence_raw.csv', 'exp_midpoint_convergence.m', 'm=10; N=3; seed=21; T=0.6; steps=8,16,32,64,128,256; Pi scales=0.5,1,2,4';
    '03_Data/midpoint_convergence_summary.tex', 'exp_midpoint_convergence.m', 'same as midpoint_convergence_raw.csv';
    '01_Paper/figures/midpoint_convergence.pdf', 'exp_midpoint_convergence.m', 'same as midpoint_convergence_raw.csv';
    '01_Paper/figures/positivity_trace.pdf', 'exp_positivity.m', 'm=8; N=3; seed=22; T=2; tau=0.4';
    '03_Data/midpoint_work_precision_raw.csv', 'exp_midpoint_work_precision.m', 'm=30; N=3; seed=11; T=0.6; Pi scale=2';
    '03_Data/efficiency_raw.csv', 'exp_efficiency.m', 'm=10,20,30,40,60; N=3; T=0.4; tau=0.01; Arnoldi max dimension=30';
    '03_Data/efficiency_table.tex', 'exp_efficiency.m', 'same as efficiency_raw.csv';
    '03_Data/memory_proxy.csv', 'exp_efficiency.m', 'selected entry-count proxies; same dimensions as efficiency_raw.csv';
    '01_Paper/figures/fullrank_summary.pdf', 'exp_fullrank_summary.m', 'combines midpoint_work_precision_raw.csv, efficiency_raw.csv, and memory_proxy.csv';
    '03_Data/global_action_validation.csv', 'exp_global_action_validation.m', 'm=6,10,20,30; N=3; seeds=11,77,918; Pi scales=0.5,1,2,4; tol=1e-11';
    '03_Data/global_action_validation_summary.tex', 'exp_global_action_validation.m', 'same as global_action_validation.csv';
    '03_Data/lowrank_midpoint_raw.csv', 'exp_lowrank_midpoint_convergence.m', 'm=80; N=3; seed=77; T=0.5; steps=8,16,32,64; Gauss order=3';
    '03_Data/lowrank_defect_sensitivity.csv', 'exp_lowrank_midpoint_convergence.m', 'compression-policy and sparse-action sensitivity; see CSV metadata columns';
    '01_Paper/figures/lowrank_midpoint_convergence.pdf', 'exp_lowrank_midpoint_convergence.m', 'same as lowrank_midpoint_raw.csv';
    '03_Data/structured_diffusion_work_precision.csv', 'exp_lowrank_global_crossover.m', 'm=100; N=3; T=0.2; low-rank steps and global tolerances recorded per row';
    '03_Data/lowrank_global_crossover_raw.csv', 'exp_lowrank_global_crossover.m', 'm=100,200,500,1000,2000,5000; N=3; T=0.2; tau=0.005; reltol=1e-9; Arnoldi dimensions=30';
    '03_Data/lowrank_global_crossover_table.tex', 'exp_lowrank_global_crossover.m', 'same as lowrank_global_crossover_raw.csv';
    '01_Paper/figures/lowrank_global_crossover.pdf', 'exp_lowrank_global_crossover.m', 'same as lowrank_global_crossover_raw.csv';
    '03_Data/structured_diffusion_m200_tol1e5_check.csv', 'exp_lowrank_global_crossover.m', 'm=200; N=3; T=0.2; global Arnoldi tol=1e-5 fairness check (relErr=2.75e-4 > 1e-4)';
    '03_Data/sparse_nonnormal_calibration.csv', 'calibrate_sparse_nonnormal_benchmark.m', 'm=100; N=3; T=0.08; target error=1e-4; selected safety target=8e-5';
    '03_Data/sparse_nonnormal_global_sweep.csv', 'exp_sparse_nonnormal_matched_global.m', 'm=200,500; N=3; T=0.08; matched 1e-4-target (tol, krylovDim) global Arnoldi sweep';
    '03_Data/sparse_nonnormal_raw.csv', 'assemble_sparse_nonnormal_results.m', '12 independently bounded sparse cases; completed, timeout, and failure statuses retained';
    '01_Paper/figures/sparse_nonnormal_scaling.pdf', 'assemble_sparse_nonnormal_results.m', 'completed timings plus explicit timeout annotations; no projected timing';
    '03_Data/sparse_2d_multimode_raw.csv', 'exp_sparse_2d_multimode.m', 'nx=15,20,30,45,70 (m=225..4900); N=6 tridiagonal Markov chain; T=0.08; tau=0.016; common target=1e-4';
    '03_Data/sparse_2d_multimode_table.tex', 'exp_sparse_2d_multimode.m', 'same as sparse_2d_multimode_raw.csv';
    '03_Data/sparse_2d_strang_comparison.csv', 'exp_sparse_2d_strang_comparison.m', 'nx=15,20,30,45,70 (m=225..4900); N=6; T=0.08; low-rank midpoint vs KDK/DKD Strang splittings';
    '03_Data/sparse_2d_stiff_strang_comparison.csv', 'exp_sparse_2d_strang_comparison.m', 'nx=20 (m=400); N=6; T=0.4; 4*Pi; fast reaction damping +400 and Q_i=0 on even modes i=2,4,6; steps=5,10,20,40';
    '03_Data/sparse_c2_comparison.csv', 'exp_sparse_c2_comparison.m', '1D m=500 (N=3, T=0.08) and 2D m=900 (N=6, T=0.08); midpoint (5.4) c2=1/2 vs. Heun (5.3) c2=1 under 1e-4 target';
    '03_Data/splitting_comparison.csv', 'exp_splitting_comparison.m', 'diffusion m=100 and two-mode gamma family; midpoint, Euler, KDK and DKD';
    '03_Data/nonnormal_stiff_convergence.csv', 'exp_nonnormal_stiff_convergence.m', 'm=2; N=2; T=1; defective nonnormal A_1(gamma) with gamma in [1,1e5]; steps=10..160';
    '01_Paper/figures/splitting_comparison.pdf', 'exp_splitting_comparison.m', 'same as splitting_comparison.csv';
    '03_Data/control_table.tex', 'exp_control_application.m', 'm=2; N=3; T=2; tau=0.01; three fixed gains';
    '03_Data/control_transition_table.tex', 'exp_control_application.m', 'same plant and gains as control_table.tex';
    '03_Data/control_transition_raw.csv', 'exp_control_application.m', 'same plant and gains as control_table.tex';
    '03_Data/pde_control_screening_raw.csv', 'exp_pde_control_screening.m', 'nx=25 (m=625); N=3; 2 actuators; 3 sensors; seed=314; 30 fixed-gain candidates';
    '03_Data/pde_control_sector_certificate.csv', 'exp_pde_control_screening.m', '90 closed-loop operators (30 candidates x 3 modes); symmetric lambda_max and exact sector angle theta';
    '03_Data/pde_control_screening_summary.csv', 'exp_pde_control_screening.m', 'same as pde_control_screening_raw.csv plus global Arnoldi validation and sector summary';
    '03_Data/pde_control_global_crosscheck.csv', 'exp_pde_control_crosscheck.m', 'nx=25 (m=625); N=3; 4-family 1e-8 global Arnoldi cross-check (aggressive-04, rand-01, balanced-03, mild-01)';
    '03_Data/pde_control_screening_table.tex', 'exp_pde_control_screening.m', 'same as pde_control_screening_raw.csv';
    '01_Paper/figures/control_screening.pdf', 'exp_pde_control_screening.m', 'same as pde_control_screening_raw.csv';
    };

manifest = fullfile(root, '03_Data', 'release_manifest.csv');
fid = fopen(manifest, 'w');
if fid < 0
    error('Could not open release manifest for writing.');
end
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, 'artifact,generating_script,key_parameters,generated_at,environment_record\n');
for k = 1:size(rows, 1)
    artifact = rows{k, 1};
    info = dir(fullfile(root, strrep(artifact, '/', filesep)));
    if isempty(info)
        generatedAt = 'missing';
    else
        stamp = datetime(info.datenum, 'ConvertFrom', 'datenum', ...
            'Format', 'yyyy-MM-dd''T''HH:mm:ss');
        generatedAt = char(stamp);
    end
    fprintf(fid, '%s,%s,%s,%s,%s\n', csv_field(artifact), ...
        csv_field(['02_Code/' rows{k, 2}]), csv_field(rows{k, 3}), ...
        csv_field(generatedAt), csv_field('03_Data/environment.txt'));
end
end

function value = csv_field(value)
value = char(string(value));
value = strrep(value, '"', '""');
value = ['"' value '"'];
end
