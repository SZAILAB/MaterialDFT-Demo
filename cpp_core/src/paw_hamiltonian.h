#pragma once

#include "potcar_parser.h"
#include "types.h"

#include <vector>

namespace materialdft {

struct PawHamiltonianDiagnostics {
    int n_projectors = 0;
    int n_active_waves = 0;
    int n_pw = 0;
    int n_bands = 0;
    int n_atoms_reference = 0;

    double etilde_ha = 0.0;
    double delta_e_kin_ha = 0.0;
    double delta_e_xc_ha = 0.0;
    double delta_e_hartree_ha = 0.0;
    double e1_ae_kin_ha = 0.0;
    double e1_ps_kin_ha = 0.0;
    double e1_ae_xc_ha = 0.0;
    double e1_ps_xc_ha = 0.0;
    double e1_ae_hartree_ha = 0.0;
    double e1_ps_hartree_ha = 0.0;
    double e1_ae_total_ha = 0.0;
    double e1_ps_total_ha = 0.0;
    double e1_delta_from_split_ha = 0.0;
    double t_ae_diag0_ha = 0.0;
    double t_ps_diag0_ha = 0.0;
    double v_h_ae_diag0_ha = 0.0;
    double v_h_ps_diag0_ha = 0.0;
    double v_xc_ae_diag0_ha = 0.0;
    double v_xc_ps_diag0_ha = 0.0;
    double e1_ae_single_ha = 0.0;
    double e1_ps_single_ha = 0.0;
    double one_center_single_ha = 0.0;
    bool rho_ij_synthetic = true;
    bool rho_ij_override_used = false;
    double rho_q_single = 0.0;
    double rho_ij_trace = 0.0;
    double rho_ij_diag0 = 0.0;
    double rho_ij_diag1 = 0.0;
    double one_center_correction_ha = 0.0;
    double e_ewald_ha = 0.0;
    double e_core_ha = 0.0;
    double e_total_ha = 0.0;
    double e_total_recomposed_ha = 0.0;
    double energy_balance_abs_error = 0.0;

    bool nlcc_applied = false;
    double rho_xc_integral_valence = 0.0;
    double rho_xc_integral_with_core = 0.0;
    double nlcc_delta_exc_ha = 0.0;

    double dij_update_abs_max = 0.0;
    double dij_symmetry_max_abs = 0.0;

    bool hamiltonian_apply_finite = false;
    double hamiltonian_apply_max_abs_err = 0.0;
    double hamiltonian_apply_rel_err = 0.0;

    bool forces_finite = false;
    double force_max_abs_ha_per_bohr = 0.0;
    double force_rms_ha_per_bohr = 0.0;
    double force_balance_abs_ha_per_bohr = 0.0;
    std::vector<Vec3d> model_forces_ha_per_bohr;
};

PawHamiltonianDiagnostics run_paw_hamiltonian_energy_diagnostic(
    const PotcarDataset& dataset,
    int n_atoms_reference = 2,
    const std::vector<std::vector<double>>* rho_ij_override = nullptr
);

} // namespace materialdft
