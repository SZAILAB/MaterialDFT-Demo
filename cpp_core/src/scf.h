#pragma once

#include "density_symmetry.h"
#include "pw_basis.h"
#include "types.h"

#include <functional>
#include <array>
#include <limits>
#include <string>
#include <vector>

namespace materialdft {

using NonlocalMatvecOp = std::function<void(
    const Complex* X, Complex* HX, int n_pw, int n_vec
)>;

using PawBuildOpsCallback = std::function<void(
    const std::vector<double>& v_eff_r_ev,
    int scf_iteration,
    std::vector<NonlocalMatvecOp>* h_nonlocal_ops_by_k,
    std::vector<NonlocalMatvecOp>* overlap_ops_by_k,
    double* dij_update_abs_max,
    double* dij_symmetry_max_abs,
    double* paw_dc_left_ha,
    double* paw_dc_right_ha
)>;

using PawAugmentationCallback = std::function<void(
    const std::vector<std::vector<Complex>>& eigenvectors_by_k_col_major,
    const std::vector<std::vector<double>>& occupations_by_k,
    const std::vector<double>& v_smooth_electro_r_ev,
    std::vector<double>* rho_aug_r,
    double* rho_aug_integral,
    double* rho_aug_abs_max,
    double* overlap_abs_max,
    double* rho_matrix_abs_max,
    double* onsite_total_ha,
    double* onsite_kin_ha,
    double* onsite_hartree_ha,
    double* onsite_xc_ha,
    double* onsite_rho_matrix_delta_norm
)>;

using PawOneCenterMixCallback = std::function<void(double alpha, std::vector<double>* rho_aug_r)>;
using PawOneCenterMixPackCallback = std::function<bool(
    std::vector<double>* previous_mixed,
    std::vector<double>* current_out
)>;
using PawOneCenterMixApplyCallback = std::function<void(
    double alpha,
    const std::vector<double>& mixed,
    std::vector<double>* rho_aug_r
)>;

struct ScfSettings {
    int n_electrons = 0;
    int n_ions = 0;
    int max_iter = 60;
    int nelmdl = 0;
    int nelmin = 2;
    double ediff_ha = 0.0;
    double rho_tol_inf = 1e-8;
    bool use_rho_tol_primary = false;
    double mix_beta = 0.5;
    int imix = -1;
    double amix = -1.0;
    double bmix = -1.0;
    bool use_anderson = false;
    int anderson_memory = 5;
    double anderson_regularization = 1e-10;
    std::string xc_functional = "NONE";
    double smearing_sigma_ha = 1e-3;
    int ismear = -1;
    std::array<int, 3> occupation_kpoint_grid{0, 0, 0};
    std::vector<int> occupation_full_to_reduced_kpoint;
    int ispin = 1;
    double initial_magnetization = 0.0;
    std::vector<double> initial_magmom_by_atom;
    std::string algo = "Normal";
    int istart = 0;
    int iniwav = 1;
    std::vector<int> random_seed;
    std::string random_generator = "default";
    double iniwav_random_kinetic_damping = 4.0;
    int nbands = 0;
    int nsim = 0;
    bool ldiag = true;
    double weimin = 0.0;
    int davidson_nrmm = 0;
    double davidson_deper = 0.0;
    double davidson_ebreak_ha = 0.0;
    bool dump_celtot_iter = false;
    int total_ranks = 1;
    bool ncore_explicit = false;
    bool kpar_explicit = false;
    bool npar_explicit = false;
    int ncore = 1;
    int kpar = 1;
    int npar = 1;
    std::vector<double> initial_rho_r;
    std::vector<double> initial_rho_up_r;
    std::vector<double> initial_rho_dn_r;
    std::vector<double> initial_paw_rho_aug_r;
    double initial_paw_rho_aug_integral = 0.0;
    double initial_paw_rho_aug_abs_max = 0.0;
    double initial_paw_rho_matrix_abs_max = 0.0;
    double initial_paw_onsite_total_ha = 0.0;
    double initial_paw_onsite_kin_ha = 0.0;
    double initial_paw_onsite_hartree_ha = 0.0;
    double initial_paw_onsite_xc_ha = 0.0;
    bool xc_potential_zero_mean_by_density = false;
    double oszicar_static_energy_shift_ha = 0.0;
    bool oszicar_use_smooth_pbe_xcenc = false;
    PawBuildOpsCallback paw_build_ops_callback;
    PawAugmentationCallback paw_augmentation_callback;
    PawOneCenterMixCallback paw_one_center_mix_callback;
    PawOneCenterMixPackCallback paw_one_center_mix_pack_callback;
    PawOneCenterMixApplyCallback paw_one_center_mix_apply_callback;
    bool paw_density_pair_mixing = false;
    std::vector<double> paw_one_center_mix_metric;
    double paw_overlap_residual_fallback_threshold = std::numeric_limits<double>::infinity();
    bool skip_scf = false;  // If true, skip SCF loop and return initial density only
    std::vector<DensitySymmetryOp> density_symmetry_ops;  // empty = no symmetrization
    std::vector<double> rho_core_r;  // Partial core correction density (NLCC) for XC; empty = no PCC
    double wall_time_limit_sec = 0.0;  // <=0 means no SCF wall-clock deadline
};

struct ParallelBandSettings {
    int total_ranks = 1;
    bool ncore_explicit = false;
    bool kpar_explicit = false;
    bool npar_explicit = false;
    int ncore = 1;
    int kpar = 1;
    int npar = 1;
};

struct NbandsSelection {
    int user_requested = 0;
    int vasp_base = 0;
    int parallel_divisor = 1;
    int parallel_adjusted = 0;
    int effective = 0;
    bool capacity_capped = false;
    int additional = 0;
};

int select_vasp_default_nbands(int n_electrons, int n_ions);
int adjust_nbands_for_parallelism(int nbands, const ParallelBandSettings& parallel_settings);
NbandsSelection compute_nbands_selection(
    int n_pw,
    int n_electrons,
    int n_ions,
    int user_nbands_setting,
    const ParallelBandSettings& parallel_settings = {}
);
int select_effective_nbands(int n_pw, int n_electrons, int n_ions, int user_nbands_setting);

struct ScfResult {
    bool converged = false;
    bool stopped_after_hamiltonian_assembly = false;
    std::string stop_reason = "other";
    int iterations = 0;
    double residual_inf = 0.0;
    double delta_e_ha = std::numeric_limits<double>::infinity();
    bool energy_converged = false;
    bool density_converged = false;
    double e_kin_ha = 0.0;
    // Stored in Hartree. v_ext/V_H sources are eV, divided by HA_TO_EV at computation.
    // Python output layer converts back to eV (× HA_TO_EV) when exporting _ev keys.
    double e_ext_ha = 0.0;
    double e_hartree_ha = 0.0;
    double e_xc_ha = 0.0;
    double e_nl_ha = 0.0;
    double e_vh_rho_ha = 0.0;
    double e_vxc_rho_ha = 0.0;
    double e_band_ha = 0.0;
    double e_band_raw_ha = 0.0;
    double e_band_xc_shift_ha = 0.0;
    double e_band_xc_shift_correction_ha = 0.0;
    double e_band_occupied_electron_sum = 0.0;
    double e_double_count_ha = 0.0;
    double e_total_band_dc_ha = 0.0;
    double e_energy_closure_diff_ha = 0.0;
    double e_ewald_ha = 0.0;
    double e_total_ha = 0.0;
    double e_entropy_ha = 0.0;
    double e_free_ha = 0.0;
    double fermi_level_ha = 0.0;
    double magnetization = 0.0;
    std::vector<double> eigenvalues_ha;
    std::vector<double> occupations;
    std::vector<std::vector<double>> eigenvalues_by_k_up_ha;
    std::vector<std::vector<double>> eigenvalues_by_k_dn_ha;
    std::vector<std::vector<double>> occupations_by_k_up;
    std::vector<std::vector<double>> occupations_by_k_dn;
    std::vector<std::vector<double>> raw_occupations_by_k_up;
    std::vector<std::vector<double>> raw_occupations_by_k_dn;
    std::vector<std::vector<double>> eigenvalues_by_k_ha;
    std::vector<std::vector<double>> occupations_by_k;
    std::vector<std::vector<double>> raw_occupations_by_k;
    std::vector<std::vector<std::vector<double>>> eigenvalues_history_by_k_ha;
    std::vector<std::vector<std::vector<double>>> raw_occupations_history_by_k;
    std::vector<std::vector<std::vector<double>>> eigenvalues_history_by_k_up_ha;
    std::vector<std::vector<std::vector<double>>> eigenvalues_history_by_k_dn_ha;
    std::vector<std::vector<std::vector<double>>> raw_occupations_history_by_k_up;
    std::vector<std::vector<std::vector<double>>> raw_occupations_history_by_k_dn;
    std::vector<std::vector<Complex>> eigenvectors_by_k_col_major;
    std::vector<std::vector<Complex>> eigenvectors_by_k_up_col_major;
    std::vector<std::vector<Complex>> eigenvectors_by_k_dn_col_major;
    std::vector<double> rho_up_r;
    std::vector<double> rho_dn_r;
    std::vector<double> rho_tilde_r;
    std::vector<double> rho_aug_r;
    std::vector<double> rho_density_input_snapshot_r;
    std::vector<double> rho_density_residual_r;
    std::vector<double> rho_density_residual_preconditioned_r;
    std::vector<double> rho_density_rebuilt_r;
    std::vector<double> rho_density_mixed_r;
    std::vector<double> rho_energy_r;
    std::vector<double> kpoint_weights_norm;
    std::vector<double> rho_r;
    std::vector<double> v_eff_r;
    std::vector<double> free_energy_history_ha;
    std::vector<double> e_band_raw_history_ha;
    std::vector<double> entropy_history_ha;
    std::vector<double> e_hartree_history_ha;
    std::vector<double> e_vh_rho_history_ha;
    std::vector<double> e_xc_history_ha;
    std::vector<double> e_vxc_rho_history_ha;
    std::vector<double> e_band_xc_shift_history_ha;
    std::vector<double> e_band_occupied_electron_sum_history;
    std::vector<int> potential_history_scf_steps;
    std::vector<int> potential_history_rebuilt;
    std::vector<std::vector<double>> v_eff_r_history_ev;
    std::vector<std::vector<double>> v_eff_wave_r_history_ev;
    std::vector<std::vector<double>> v_h_r_history_ev;
    std::vector<std::vector<double>> v_xc_r_history_ev;
    std::vector<std::vector<double>> rho_total_input_history;
    std::vector<std::vector<double>> rho_total_rebuilt_history;
    std::vector<std::vector<double>> rho_tilde_rebuilt_history;
    std::vector<std::vector<double>> rho_aug_rebuilt_history;
    std::vector<std::vector<double>> rho_total_mixed_history;
    std::vector<double> delta_e_history_ha;
    std::vector<double> residual_history_inf;
    std::vector<double> oszicar_eval_change_history_ha;
    std::vector<double> oszicar_eval_change_prev_occ_candidate_history_ha;
    std::vector<double> oszicar_eval_change_abs_candidate_history_ha;
    std::vector<double> oszicar_wave_rms_history_ha;
    std::vector<int> oszicar_has_density_rms_history;
    std::vector<double> oszicar_density_rms_history;
    std::vector<double> convergence_eval_change_abs_history_ha;
    std::vector<int> convergence_ediff_met_history;
    std::vector<int> convergence_mixing_gate_history;
    std::vector<int> convergence_nelmdl_gate_history;
    std::vector<int> convergence_nelmin_gate_history;
    std::vector<int> convergence_nelm_gate_history;
    std::vector<int> convergence_abort_without_conv_history;
    std::vector<int> ncg_history;
    std::string mixing_scheme = "linear";
    int anderson_steps = 0;
    int nelmdl = 0;
    int nelmin = 2;
    int nelmdl_delay_steps_requested = 0;
    int nelmdl_delay_steps_performed = 0;
    int imix = -1;
    double amix = 0.0;
    double bmix_ang_inv = 0.0;
    bool kerker_enabled = false;
    bool xc_used = false;
    std::string xc_functional;
    std::string eigensolver = "dense_lapack";
    int n_bands = 0;
    int nbands_vasp_base = 0;
    int nbands_parallel_adjusted = 0;
    int nbands_parallel_divisor = 1;
    int nbands_input = 0;
    bool nbands_capacity_capped = false;
    int nbands_additional = 0;
    double paw_onsite_hamiltonian_update_abs_max = 0.0;
    double paw_onsite_hamiltonian_symmetry_max_abs = 0.0;
    double paw_overlap_residual_max = 0.0;
    double paw_rho_aug_integral = 0.0;
    double paw_rho_aug_abs_max = 0.0;
    double paw_projector_overlap_abs_max = 0.0;
    double paw_rho_matrix_abs_max = 0.0;
    double paw_overlap_snorm_weighted_sum = 0.0;
    double paw_overlap_euclid_norm_weighted_sum = 0.0;
    double paw_overlap_snorm_weighted_delta = 0.0;
    double paw_overlap_snorm_max_abs_minus_one = 0.0;
    double paw_overlap_euclid_norm_max_abs_minus_one = 0.0;
    double paw_overlap_snorm_minus_euclid_max_abs = 0.0;
    double paw_onsite_energy_ha = 0.0;
    double paw_onsite_kinetic_ha = 0.0;
    double paw_onsite_hartree_ha = 0.0;
    double paw_onsite_xc_ha = 0.0;
    int paw_overlap_fallback_count = 0;
    std::vector<double> paw_onsite_hamiltonian_update_history_abs_max;
    std::vector<double> paw_overlap_residual_history;
    std::vector<double> paw_overlap_snorm_weighted_delta_history;
    std::vector<double> paw_overlap_snorm_max_abs_minus_one_history;
    std::vector<double> paw_overlap_snorm_minus_euclid_max_abs_history;
    std::vector<double> paw_rho_aug_integral_history;
    std::vector<double> paw_onsite_energy_history_ha;
    std::vector<int> paw_overlap_fallback_event_iterations;
    int density_symmetrization_requested = 0;
    int density_symmetrization_applied = 0;
    int density_symmetrization_skipped = 0;
    int density_mixed_symmetrization_applied = 0;
};

struct DensityFunctionalComponents {
    // Stored in Hartree (divided by HA_TO_EV at computation).
    double e_hartree_ha = 0.0;
    double e_vh_rho_ha = 0.0;
    double e_xc_ha = 0.0;
    double e_vxc_rho_ha = 0.0;
    double e_xc_shift_ha = 0.0;
};

DensityFunctionalComponents evaluate_density_functional_components_unpolarized(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_r,
    const std::string& xc_functional_label,
    bool xc_potential_zero_mean_by_density = false
);

ScfResult run_scf_gamma_hartree(
    const PlaneWaveBasis& pw,
    const std::vector<double>& v_ext_r_ev,
    const ScfSettings& settings,
    const std::vector<std::vector<Complex>>& h_nonlocal_by_k = {},
    const std::vector<NonlocalMatvecOp>& nonlocal_ops_by_k = {},
    const std::vector<NonlocalMatvecOp>& overlap_ops_by_k = {}
);

ScfResult run_scf_kpoints_hartree(
    const PlaneWaveBasis& pw,
    const std::vector<double>& v_ext_r_ev,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<double>& kpoint_weights,
    const ScfSettings& settings,
    const std::vector<std::vector<Complex>>& h_nonlocal_by_k = {},
    const std::vector<NonlocalMatvecOp>& nonlocal_ops_by_k = {},
    const std::vector<NonlocalMatvecOp>& overlap_ops_by_k = {},
    const std::vector<KPointPWMapping>& kpoint_pw_mappings = {}
);

ScfResult run_scf_kpoints_hartree_with_retry(
    const PlaneWaveBasis& pw,
    const std::vector<double>& v_ext_r_ev,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<double>& kpoint_weights,
    const ScfSettings& settings,
    const std::vector<std::vector<Complex>>& h_nonlocal_by_k,
    const std::vector<NonlocalMatvecOp>& nonlocal_ops_by_k,
    const std::vector<NonlocalMatvecOp>& overlap_ops_by_k = {},
    const std::vector<KPointPWMapping>& kpoint_pw_mappings = {},
    bool aggressive_retry = true,
    bool allow_retry = true,
    bool* used_retry_out = nullptr
);

} // namespace materialdft
