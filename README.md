# Positivity-Preserving Exponential Integrators and Low-Rank Factor Updates for Coupled Lyapunov Matrix Differential Equations

MATLAB code and benchmark datasets accompanying the manuscript:

> Ze Zhang, *Positivity-Preserving Exponential Integrators and Low-Rank Factor Updates for Coupled Lyapunov Matrix Differential Equations* (Harbin Institute of Technology).

## Repository Structure

- `02_Code/`: MATLAB implementations of the full-rank, sparse low-rank, and baseline solvers, unit tests, and experiment/plotting scripts:
  - **Full-rank solvers**: `solve_proposed_midpoint.m`, `solve_proposed_midpoint_adaptive.m`, `solve_proposed.m`, `solve_lyap_schur.m` (with automatic fallback to `lyap_integral_expm.m` for singular, ill-conditioned, or small-argument local Lyapunov operators), and vectorized reference `solve_vectorized_expm.m`.
  - **Sparse low-rank solvers**: `solve_sparse_lowrank_midpoint.m`, `solve_sparse_lowrank_euler.m`, `solve_sparse_lowrank_heun.m` (family `(5.3)`, `c2 = 1`), `solve_sparse_lowrank_strang.m`, `sparse_factor_trajectory_action.m`, and shared helpers in `02_Code/private/`.
  - **Global matrix-free baselines**: `solve_matrixfree_expm_action.m`, `solve_expmv_global_action.m`, `arnoldi_expm_action.m`, `global_affine_expmv.m`, `global_affine_matvec.m`.
  - **Unit tests**: `test_lowrank_scaling_primitives.m`, `test_submission_experiment_helpers.m`.
  - **Experiment and plotting drivers**: scripts corresponding to Sections 5.1–5.4 of the manuscript (listed below).
- `03_Data/`: Archived CSV outputs, LaTeX summary tables, environment metadata (`environment.txt`), release manifest (`release_manifest.csv`), and cached 1D sparse benchmark cases (`03_Data/sparse_cases/`).

## Requirements

- MATLAB (tested on MATLAB R2026b under 64-bit Windows 11; no GPU or external third-party toolboxes required).
- Run all commands from the repository root directory. Plotting scripts export vector PDFs and 300-dpi PNGs into `01_Paper/figures/` (automatically created if absent and ignored by Git).

## Quick Verification (Unit Tests)

```matlab
addpath('02_Code');
test_lowrank_scaling_primitives;
test_submission_experiment_helpers;
```

Or from a terminal:

```bash
matlab -batch "addpath('02_Code'); test_lowrank_scaling_primitives; test_submission_experiment_helpers"
```

## Reproducing Manuscript Results

### Fast Figure Regeneration from Archived CSVs

```matlab
addpath('02_Code');
exp_splitting_comparison(pwd, true);        % Figure 1
exp_lowrank_midpoint_convergence(pwd, true);% Figure 2
plot_pde_control_screening(pwd);            % Figure 3
```

### Targeted Section-by-Section Reproduction

| Manuscript Item | Driver Script (`02_Code/`) | Main Outputs (`03_Data/` / `01_Paper/figures/`) |
| :--- | :--- | :--- |
| Section 5.1, Figure 1 (Strang splitting vs. midpoint) | `exp_splitting_comparison(pwd)` | `splitting_comparison.csv`, `splitting_comparison.pdf` |
| Section 5.1 (2x2 defective nonnormal stiffness sweep) | `exp_nonnormal_stiff_convergence(pwd)` | `nonnormal_stiff_convergence.csv` |
| Section 5.2, Figure 2 (Low-rank convergence & defect sensitivity) | `exp_lowrank_midpoint_convergence(pwd)` | `lowrank_midpoint_raw.csv`, `lowrank_defect_sensitivity.csv`, `lowrank_midpoint_convergence.pdf` |
| Section 5.3, Table 1 (1D sparse nonnormal scaling) | `exp_sparse_nonnormal_matched_global(pwd)` + `assemble_sparse_nonnormal_results(pwd)` (reuses cached `03_Data/sparse_cases/*.csv` and `reference_*.mat`; for full from-scratch reproduction run `calibrate_sparse_nonnormal_benchmark`, generate `.mat` references, and invoke `benchmark_sparse_nonnormal_case` per case under the external `610` s timeout limit for `m=500` `expmv`) | `sparse_nonnormal_raw.csv`, `sparse_nonnormal_global_sweep.csv` |
| Section 5.3, Table 2 & Table 3 (2D 6-mode scaling & Strang comparison) | `exp_sparse_2d_strang_comparison(pwd)` | `sparse_2d_multimode_raw.csv`, `sparse_2d_strang_comparison.csv`, `sparse_2d_stiff_strang_comparison.csv` |
| Section 5.3 (`c2 = 1` vs. `c2 = 1/2` comparison) | `exp_sparse_c2_comparison(pwd)` | `sparse_c2_comparison.csv` |
| Section 5.4, Figure 3 (2D switched PDE gain screening & global cross-check) | `exp_pde_control_screening(pwd)`, `exp_pde_control_crosscheck(pwd)`, `plot_pde_control_screening(pwd)` | `pde_control_screening_raw.csv`, `pde_control_sector_certificate.csv`, `pde_control_global_crosscheck.csv`, `control_screening.pdf` |

### Full Experiment Suite

Note: `run_all_experiments` reuses cached per-case CSVs and `.mat` references in `03_Data/sparse_cases/` for Table 1 (rerunning the matched global sweep via `exp_sparse_nonnormal_matched_global`); to regenerate all Table 1 cases from scratch, run `calibrate_sparse_nonnormal_benchmark` and `benchmark_sparse_nonnormal_case` per case (applying an external `610` s case-process timeout for `m=500` `expmv`).

```matlab
addpath('02_Code');
run_all_experiments(pwd);
```

## License

This repository is released under the [MIT License](LICENSE).
