#include "module_output_io.h"

#include "types.h"
#include "pw_index.h"
#include "paw_one_center.h"
#include "module_py_utils.h"
#include "module_case_input.h"
#include "occupations.h"
#include "potential.h"
#include "oszicar_io.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <vector>

#include <pybind11/stl.h>

namespace materialdft {
using namespace pybind11::literals;

py::dict make_error_output(const std::string &type, const std::string &stage, const std::string &message) {
  py::dict err;
  err["type"] = type;
  err["stage"] = stage;
  err["message"] = message;

  py::dict out;
  out["status"] = "error";
  out["error"] = err;
  return out;
}

py::dict make_result(const py::dict& output, const py::dict& diagnostics, const py::dict& run_meta) {
  py::dict result;
  result["output"] = output;
  result["diagnostics"] = diagnostics;
  result["run_meta"] = run_meta;
  return result;
}

py::dict make_error_result(
    const std::string& type,
    const std::string& stage,
    const std::string& message,
    const py::dict& run_meta,
    const std::string& scf_stop_reason,
    int scf_steps
) {
  py::dict diagnostics;
  diagnostics["scf"] = py::dict(
      "steps"_a = scf_steps,
      "converged"_a = false,
      "stop_reason"_a = scf_stop_reason);
  diagnostics["ionic"] = py::dict("available"_a = false, "reason"_a = "mode_is_static");
  py::list errors;
  errors.append(py::dict("type"_a = type, "stage"_a = stage, "message"_a = message));
  diagnostics["errors"] = errors;
  return make_result(make_error_output(type, stage, message), diagnostics, run_meta);
}

OszicarWriteResult maybe_finalize_oszicar_from_scf(
    const ScfResult& scf,
    const std::vector<double>& oszicar_free_energy_history_ha,
    double final_free_energy_ha,
    double final_zero_temp_energy_ha,
    double final_summary_delta_ha) {
  OszicarWriteResult result;
  const auto path_opt = resolve_oszicar_path_from_env();
  if (!path_opt.has_value()) {
    return result;
  }
  result.attempted = true;
  try {
    const std::filesystem::path output_path = *path_opt;
    const auto& history = oszicar_free_energy_history_ha.empty()
        ? scf.free_energy_history_ha
        : oszicar_free_energy_history_ha;
    write_oszicar_from_histories(
        output_path,
        history,
        scf.e_band_raw_history_ha,
        scf.oszicar_eval_change_history_ha,
        scf.residual_history_inf,
        scf.oszicar_wave_rms_history_ha,
        scf.oszicar_has_density_rms_history,
        scf.oszicar_density_rms_history,
        scf.ncg_history,
        scf.iterations,
        final_free_energy_ha,
        final_zero_temp_energy_ha,
        final_summary_delta_ha);
    result.written = true;
    result.path = std::filesystem::absolute(output_path).string();
  } catch (const std::exception& exc) {
    result.error = exc.what();
  }
  return result;
}

ModuleStaticOutputPayload build_module_static_output_payload(const ModuleStaticOutputContext& ctx) {
  constexpr double STRESS_HA_PER_BOHR3_TO_KBAR = 29421.02648438959;
  const auto& pw = ctx.pw;
  const auto& scf = ctx.scf;
  const bool return_unconverged_static_step = ctx.return_unconverged_static_step;
  const auto& energy_summary = ctx.energy_summary;
    const auto& species_counts = energy_summary.species_counts;
    const auto& atom_count_by_species = energy_summary.atom_count_by_species;
    const auto& e_psp_correction_ha = energy_summary.e_psp_correction_ha;
    const auto& e_paw_psp_correction_candidate_ha = energy_summary.e_paw_psp_correction_candidate_ha;
    const auto& paw_has_any_pscenc = energy_summary.paw_has_any_pscenc;
    const auto& e_paw_alpha_z_from_potcar_raw_ha = energy_summary.e_paw_alpha_z_from_potcar_raw_ha;
    const auto& e_paw_alpha_z_from_local_q0_raw_ha = energy_summary.e_paw_alpha_z_from_local_q0_raw_ha;
    const auto& paw_alpha_z_raw_source = energy_summary.paw_alpha_z_raw_source;
    const auto& e_paw_alpha_z_raw_ha = energy_summary.e_paw_alpha_z_raw_ha;
    const auto& e_paw_eatom_sum_raw_ha = energy_summary.e_paw_eatom_sum_raw_ha;
    const auto& e_paw_kinetic_error_sum_raw_ha = energy_summary.e_paw_kinetic_error_sum_raw_ha;
    const auto& e_paw_eatom_sum_corrected_ha = energy_summary.e_paw_eatom_sum_corrected_ha;
    const auto& e_paw_dexc_sum_raw_ha = energy_summary.e_paw_dexc_sum_raw_ha;
    const auto& e_paw_onsite_hartree_ps_base_total_ha = energy_summary.e_paw_onsite_hartree_ps_base_total_ha;
    const auto& e_paw_onsite_hartree_comp_self_total_ha = energy_summary.e_paw_onsite_hartree_comp_self_total_ha;
    const auto& e_paw_onsite_hartree_comp_cross_total_ha = energy_summary.e_paw_onsite_hartree_comp_cross_total_ha;
    const auto& e_paw_onsite_hartree_comp_total_ha = energy_summary.e_paw_onsite_hartree_comp_total_ha;
    const auto& e_paw_onsite_hartree_comp_decomp_residual_sum_ha = energy_summary.e_paw_onsite_hartree_comp_decomp_residual_sum_ha;
    const auto& e_paw_onsite_hartree_comp_decomp_residual_max_ha = energy_summary.e_paw_onsite_hartree_comp_decomp_residual_max_ha;
    const auto& e_paw_onsite_ae_nuclear_total_ha = energy_summary.e_paw_onsite_ae_nuclear_total_ha;
    const auto& e_paw_onsite_ae_nuclear_ref_shift_total_ha = energy_summary.e_paw_onsite_ae_nuclear_ref_shift_total_ha;
    const auto& e_paw_onsite_ps_local_potential_base_total_ha = energy_summary.e_paw_onsite_ps_local_potential_base_total_ha;
    const auto& e_paw_onsite_ps_local_potential_comp_total_ha = energy_summary.e_paw_onsite_ps_local_potential_comp_total_ha;
    const auto& e_paw_onsite_ps_local_ref_shift_total_ha = energy_summary.e_paw_onsite_ps_local_ref_shift_total_ha;
    const auto& e_paw_onsite_ps_local_potential_total_ha = energy_summary.e_paw_onsite_ps_local_potential_total_ha;
    const auto& e_paw_onsite_smooth_electro_ps_base_total_ha = energy_summary.e_paw_onsite_smooth_electro_ps_base_total_ha;
    const auto& e_paw_onsite_smooth_electro_comp_total_ha = energy_summary.e_paw_onsite_smooth_electro_comp_total_ha;
    const auto& e_paw_onsite_smooth_electro_ps_total_total_ha = energy_summary.e_paw_onsite_smooth_electro_ps_total_total_ha;
    const auto& e_paw_onsite_smooth_electro_ae_total_ha = energy_summary.e_paw_onsite_smooth_electro_ae_total_ha;
    const auto& e_paw_onsite_ebar_compensation_total_ha = energy_summary.e_paw_onsite_ebar_compensation_total_ha;
    const auto& e_paw_onsite_comp_charge_total = energy_summary.e_paw_onsite_comp_charge_total;
    const auto& e_paw_onsite_comp_charge_minus_q_total = energy_summary.e_paw_onsite_comp_charge_minus_q_total;
    const auto& e_paw_runtime_hartree_ae_matrix_half_contraction_total_ha = energy_summary.e_paw_runtime_hartree_ae_matrix_half_contraction_total_ha;
    const auto& e_paw_runtime_hartree_ps_matrix_half_contraction_total_ha = energy_summary.e_paw_runtime_hartree_ps_matrix_half_contraction_total_ha;
    const auto& e_paw_runtime_hartree_delta_matrix_half_contraction_total_ha = energy_summary.e_paw_runtime_hartree_delta_matrix_half_contraction_total_ha;
    const auto& e_paw_onsite_hartree_core_shift_ae_total_ha = energy_summary.e_paw_onsite_hartree_core_shift_ae_total_ha;
    const auto& e_paw_onsite_hartree_core_shift_ps_total_ha = energy_summary.e_paw_onsite_hartree_core_shift_ps_total_ha;
    const auto& e_paw_onsite_hartree_core_shift_delta_ha = energy_summary.e_paw_onsite_hartree_core_shift_delta_ha;
    const auto& e_paw_onsite_xc_core_shift_ae_total_ha = energy_summary.e_paw_onsite_xc_core_shift_ae_total_ha;
    const auto& e_paw_onsite_xc_core_shift_ps_total_ha = energy_summary.e_paw_onsite_xc_core_shift_ps_total_ha;
    const auto& e_paw_onsite_xc_core_shift_delta_ha = energy_summary.e_paw_onsite_xc_core_shift_delta_ha;
    const auto& e_paw_onsite_xc_core_shift_applied_ha = energy_summary.e_paw_onsite_xc_core_shift_applied_ha;
    const auto& e_paw_alpha_z_ha = energy_summary.e_paw_alpha_z_ha;
    const auto& e_paw_kinetic_error_shift_ha = energy_summary.e_paw_kinetic_error_shift_ha;
    const auto& e_paw_eatom_shift_ha = energy_summary.e_paw_eatom_shift_ha;
    const auto& e_paw_dexc_shift_ha = energy_summary.e_paw_dexc_shift_ha;
    const auto& e_paw_bookkeeping_correction_ha = energy_summary.e_paw_bookkeeping_correction_ha;
    const auto& e_vh_rho_ev = energy_summary.e_vh_rho_ev;
    const auto& e_vxc_rho_ha = energy_summary.e_vxc_rho_ha;
    const auto& e_denc_like_ev = energy_summary.e_denc_like_ev;
    const auto& e_xcenc_like_ha = energy_summary.e_xcenc_like_ha;
    const auto& e_vxc_rho_unshifted_ha = energy_summary.e_vxc_rho_unshifted_ha;
    const auto& e_xcenc_unshifted_like_ha = energy_summary.e_xcenc_unshifted_like_ha;
    const auto& e_hartree_smooth_ev = energy_summary.e_hartree_smooth_ev;
    const auto& e_vh_rho_smooth_ev = energy_summary.e_vh_rho_smooth_ev;
    const auto& e_xc_smooth_ha = energy_summary.e_xc_smooth_ha;
    const auto& e_vxc_rho_smooth_ha = energy_summary.e_vxc_rho_smooth_ha;
    const auto& e_denc_smooth_like_ev = energy_summary.e_denc_smooth_like_ev;
    const auto& e_xcenc_smooth_like_ha = energy_summary.e_xcenc_smooth_like_ha;
    const auto& e_denc_aug_delta_ev = energy_summary.e_denc_aug_delta_ev;
    const auto& e_xcenc_aug_delta_ha = energy_summary.e_xcenc_aug_delta_ha;
    const auto& e_paw_outcar_pscenc_like_ha = energy_summary.e_paw_outcar_pscenc_like_ha;
    const auto& e_paw_outcar_tewen_core_core_offset_ha = energy_summary.e_paw_outcar_tewen_core_core_offset_ha;
    const auto& e_paw_outcar_tewen_like_ha = energy_summary.e_paw_outcar_tewen_like_ha;
    const auto& e_paw_outcar_denc_like_ha = energy_summary.e_paw_outcar_denc_like_ha;
    const auto& e_paw_outcar_denc_smooth_like_ha = energy_summary.e_paw_outcar_denc_smooth_like_ha;
    const auto& e_paw_outcar_pscenc_residual_ha = energy_summary.e_paw_outcar_pscenc_residual_ha;
    const auto& e_paw_outcar_tewen_residual_ha = energy_summary.e_paw_outcar_tewen_residual_ha;
    const auto& e_paw_outcar_denc_residual_ha = energy_summary.e_paw_outcar_denc_residual_ha;
    const auto& e_paw_outcar_denc_smooth_residual_ha = energy_summary.e_paw_outcar_denc_smooth_residual_ha;
    const auto& e_paw_onsite_ae_total_ha = energy_summary.e_paw_onsite_ae_total_ha;
    const auto& e_paw_onsite_ps_total_ha = energy_summary.e_paw_onsite_ps_total_ha;
    const auto& e_paw_onsite_double_counting_delta_legacy_ha = energy_summary.e_paw_onsite_double_counting_delta_legacy_ha;
    const auto& e_paw_onsite_kinetic_delta_ha = energy_summary.e_paw_onsite_kinetic_delta_ha;
    const auto& e_paw_onsite_ae_hartree_elec_total_ha = energy_summary.e_paw_onsite_ae_hartree_elec_total_ha;
    const auto& e_paw_onsite_ps_hartree_elec_total_ha = energy_summary.e_paw_onsite_ps_hartree_elec_total_ha;
    const auto& e_paw_onsite_hartree_elec_delta_ha = energy_summary.e_paw_onsite_hartree_elec_delta_ha;
    const auto& e_paw_onsite_xc_delta_ha = energy_summary.e_paw_onsite_xc_delta_ha;
    const auto& e_paw_onsite_double_counting_delta_ha = energy_summary.e_paw_onsite_double_counting_delta_ha;
    const auto& paw_runtime_onsite_terms_available = energy_summary.paw_runtime_onsite_terms_available;
    const auto& e_paw_runtime_occupancy_dc_terms = energy_summary.e_paw_runtime_occupancy_dc_terms;
    const auto& e_paw_outcar_dc_left_computed_ha = energy_summary.e_paw_outcar_dc_left_computed_ha;
    const auto& e_paw_outcar_dc_right_computed_ha = energy_summary.e_paw_outcar_dc_right_computed_ha;
    const auto& e_paw_outcar_dc_total_computed_ha = energy_summary.e_paw_outcar_dc_total_computed_ha;
    const auto& e_paw_outcar_dc_source = energy_summary.e_paw_outcar_dc_source;
    const auto& paw_outcar_xcenc_selection = energy_summary.paw_outcar_xcenc_selection;
    const auto& e_paw_outcar_xcenc_base_ha = energy_summary.e_paw_outcar_xcenc_base_ha;
    const auto& e_paw_outcar_xcenc_like_ha = energy_summary.e_paw_outcar_xcenc_like_ha;
    const auto& e_paw_outcar_paw_dc_like_ha = energy_summary.e_paw_outcar_paw_dc_like_ha;
    const auto& e_paw_onsite_nuclear_local_delta_ha = energy_summary.e_paw_onsite_nuclear_local_delta_ha;
    const auto& e_paw_onsite_nuclear_local_embedded_delta_ha = energy_summary.e_paw_onsite_nuclear_local_embedded_delta_ha;
    const auto& e_paw_onsite_correction_runtime_legacy_ha = energy_summary.e_paw_onsite_correction_runtime_legacy_ha;
    const auto& e_paw_onsite_correction_raw_ha = energy_summary.e_paw_onsite_correction_raw_ha;
    const auto& e_paw_onsite_correction_ha = energy_summary.e_paw_onsite_correction_ha;
    const auto& e_paw_onsite_channel_reconstruct_ha = energy_summary.e_paw_onsite_channel_reconstruct_ha;
    const auto& e_paw_onsite_channel_reconstruct_residual_ha = energy_summary.e_paw_onsite_channel_reconstruct_residual_ha;
    const auto& e_paw_onsite_hartree_split_residual_ha = energy_summary.e_paw_onsite_hartree_split_residual_ha;
    const auto& e_paw_onsite_e1_delta_from_split_ha = energy_summary.e_paw_onsite_e1_delta_from_split_ha;
    const auto& e_paw_onsite_e1_delta_runtime_raw_ha = energy_summary.e_paw_onsite_e1_delta_runtime_raw_ha;
    const auto& e_paw_onsite_e1_delta_closure_abs_ha = energy_summary.e_paw_onsite_e1_delta_closure_abs_ha;
    const auto& e_paw_onsite_minus_eatom_raw_ha = energy_summary.e_paw_onsite_minus_eatom_raw_ha;
    const auto& e_paw_onsite_minus_eatom_applied_ha = energy_summary.e_paw_onsite_minus_eatom_applied_ha;
    const auto& e_paw_onsite_plus_alpha_z_ha = energy_summary.e_paw_onsite_plus_alpha_z_ha;
    const auto& e_paw_eatom_sum_raw_ev = energy_summary.e_paw_eatom_sum_raw_ev;
    const auto& e_paw_kinetic_error_sum_raw_ev = energy_summary.e_paw_kinetic_error_sum_raw_ev;
    const auto& e_paw_eatom_sum_corrected_ev = energy_summary.e_paw_eatom_sum_corrected_ev;
    const auto& e_paw_onsite_double_counting_delta_ev = energy_summary.e_paw_onsite_double_counting_delta_ev;
    const auto& e_paw_onsite_ps_total_ev = energy_summary.e_paw_onsite_ps_total_ev;
    const auto& e_paw_onsite_ae_total_ev = energy_summary.e_paw_onsite_ae_total_ev;
    const auto& e_paw_outcar_xcenc_residual_ha = energy_summary.e_paw_outcar_xcenc_residual_ha;
    const auto& e_paw_outcar_paw_dc_residual_ha = energy_summary.e_paw_outcar_paw_dc_residual_ha;
    const auto& n_atoms_total = energy_summary.n_atoms_total;
    const auto& inv_atoms_total = energy_summary.inv_atoms_total;
    const auto& e_paw_onsite_per_atom_ha = energy_summary.e_paw_onsite_per_atom_ha;
    const auto& e_paw_eatom_sum_raw_per_atom_ha = energy_summary.e_paw_eatom_sum_raw_per_atom_ha;
    const auto& e_paw_kinetic_error_sum_raw_per_atom_ha = energy_summary.e_paw_kinetic_error_sum_raw_per_atom_ha;
    const auto& e_paw_eatom_sum_corrected_per_atom_ha = energy_summary.e_paw_eatom_sum_corrected_per_atom_ha;
    const auto& e_paw_onsite_minus_eatom_raw_per_atom_ha = energy_summary.e_paw_onsite_minus_eatom_raw_per_atom_ha;
    const auto& vasp_alpha_z_term_ha = energy_summary.vasp_alpha_z_term_ha;
    const auto& vasp_ewald_term_ha = energy_summary.vasp_ewald_term_ha;
    const auto& vasp_hartree_denc_term_ha = energy_summary.vasp_hartree_denc_term_ha;
    const auto& vasp_xcenc_term_ha = energy_summary.vasp_xcenc_term_ha;
    const auto& vasp_paw_dc_term_ha = energy_summary.vasp_paw_dc_term_ha;
    const auto& energy_total_outcar_terms_ha = energy_summary.energy_total_outcar_terms_ha;
    const auto& energy_total_density_path_ha = energy_summary.energy_total_density_path_ha;
    const auto& energy_total_band_dc_path_ha = energy_summary.energy_total_band_dc_path_ha;
    const auto& use_vasp_eigenvalue_free_energy_assembly = energy_summary.use_vasp_eigenvalue_free_energy_assembly;
    const auto& energy_total_path1_ha = energy_summary.energy_total_path1_ha;
    const auto& energy_total_path2_ha = energy_summary.energy_total_path2_ha;
    const auto& energy_total_free_ha = energy_summary.energy_total_free_ha;
    const auto& energy_total_components_sum_ha = energy_summary.energy_total_components_sum_ha;
    const auto& energy_component_sum_diff_ha = energy_summary.energy_component_sum_diff_ha;
    const auto& energy_closure_diff_ha = energy_summary.energy_closure_diff_ha;
    const auto& sigma0_entropy_divisor = energy_summary.sigma0_entropy_divisor;
    const auto& energy_sigma0_ha = energy_summary.energy_sigma0_ha;
    const auto& energy_total_ev = energy_summary.energy_total_ev;
    const auto& energy_free_ev = energy_summary.energy_free_ev;
    const auto& energy_sigma0_ev = energy_summary.energy_sigma0_ev;
  const int atom_count = ctx.atom_count;
  const int ispin = ctx.ispin;
  const int ismear = ctx.ismear;
  const double smearing_sigma_ha = ctx.smearing_sigma_ha;
  const auto& parsed_kpoints = ctx.parsed_kpoints;
  const auto& forces_ev_per_a = ctx.forces_ev_per_a;
  const auto& ewald = ctx.ewald;
  const bool paw_mode = ctx.paw_mode;
  const bool nonlocal_active = ctx.nonlocal_active;
  const auto& paw_datasets = ctx.paw_datasets;
  const auto& species_elements = ctx.species_elements;
  const auto& atom_frac_positions = ctx.atom_frac_positions;
  const auto& atom_species = ctx.atom_species;
  const auto& pseudos = ctx.pseudos;
  const auto& paw_species_radial_data = ctx.paw_species_radial_data;
  const auto& paw_qij_by_species = ctx.paw_qij_by_species;
  const auto& paw_d0_by_species = ctx.paw_d0_by_species;
  const auto& paw_qij_potcar_by_species = ctx.paw_qij_potcar_by_species;
  const auto& paw_last_dij_ref_channels_by_species = ctx.paw_last_dij_ref_channels_by_species;
  const auto& paw_last_dij_integral_channels_by_atom = ctx.paw_last_dij_integral_channels_by_atom;
  const auto& paw_last_onsite_hamiltonian_correction_channels_by_atom = ctx.paw_last_onsite_hamiltonian_correction_channels_by_atom;
  const auto& paw_last_dij_runtime_channels_by_atom = ctx.paw_last_dij_runtime_channels_by_atom;
  const auto& paw_last_dij_integral_by_atom = ctx.paw_last_dij_integral_by_atom;
  const auto& paw_last_dij_runtime_by_atom = ctx.paw_last_dij_runtime_by_atom;
  const auto& paw_onsite_hamiltonian_matrix_history_scf_steps =
      ctx.paw_onsite_hamiltonian_matrix_history_scf_steps;
  const auto& paw_onsite_hamiltonian_runtime_channels_by_atom_history =
      ctx.paw_onsite_hamiltonian_runtime_channels_by_atom_history;
  const auto& paw_onsite_hamiltonian_integral_channels_by_atom_history =
      ctx.paw_onsite_hamiltonian_integral_channels_by_atom_history;
  const auto& paw_onsite_hamiltonian_correction_channels_by_atom_history =
      ctx.paw_onsite_hamiltonian_correction_channels_by_atom_history;
  const bool return_density = ctx.return_density;
  const auto& initial_rho_soft_r = ctx.initial_rho_soft_r;
  const auto& rho_core_frozen_r = ctx.rho_core_frozen_r;
  const bool stress_available = ctx.stress_available;
  const auto& stress_breakdown = ctx.stress_breakdown;
  const auto& stress_nl_analytic_ha_per_bohr3 = ctx.stress_nl_analytic_ha_per_bohr3;
  const auto& pstress_offset_ha_per_bohr3 = ctx.pstress_offset_ha_per_bohr3;
  const bool gamma_only_forces = ctx.gamma_only_forces;
  const bool paw_nonlocal_force_stress_disabled = ctx.paw_nonlocal_force_stress_disabled;
  const bool paw_stress_fd_nonlocal_disabled = ctx.paw_stress_fd_nonlocal_disabled;
  const bool paw_stress_fd_pulay_disabled = ctx.paw_stress_fd_pulay_disabled;
  const bool paw_stress_fd_callbacks_cleared = ctx.paw_stress_fd_callbacks_cleared;
  const bool paw_stress_total_full_energy_override_applied = ctx.paw_stress_total_full_energy_override_applied;
  const bool force_fd_fallback_used = ctx.force_fd_fallback_used;
  const bool paw_force_fd_guard_triggered = ctx.paw_force_fd_guard_triggered;
  const bool compute_stress = ctx.compute_stress;
  const auto& paw_options = ctx.paw_options;
  const bool smooth_density_energy_components_available =
      ctx.smooth_density_energy_components_available;
  const double electron_count_final = ctx.electron_count_final;
  const auto& algo = ctx.algo;
  const double rho_min_value = ctx.rho_min_value;
  const double rho_max_value = ctx.rho_max_value;
  const auto& paw_last_dij_trace_d0_total = ctx.paw_last_dij_trace_d0_total;
  const auto& paw_last_dij_trace_runtime_total = ctx.paw_last_dij_trace_runtime_total;
  const auto& paw_last_dij_trace_delta_total = ctx.paw_last_dij_trace_delta_total;
  const auto& paw_last_dij_frob_d0_total = ctx.paw_last_dij_frob_d0_total;
  const auto& paw_last_dij_frob_runtime_total = ctx.paw_last_dij_frob_runtime_total;
  const auto& paw_last_dij_frob_delta_total = ctx.paw_last_dij_frob_delta_total;
  const auto& paw_last_dij_abs_max_runtime = ctx.paw_last_dij_abs_max_runtime;
  const auto& paw_last_dij_abs_max_delta = ctx.paw_last_dij_abs_max_delta;
  const auto& paw_last_dij_trace_d0_by_species = ctx.paw_last_dij_trace_d0_by_species;
  const auto& paw_last_dij_trace_runtime_by_species = ctx.paw_last_dij_trace_runtime_by_species;
  const auto& paw_last_dij_trace_delta_by_species = ctx.paw_last_dij_trace_delta_by_species;
  const auto& paw_last_dij_frob_delta_by_species = ctx.paw_last_dij_frob_delta_by_species;
  const auto& paw_last_dij_trace_runtime_history = ctx.paw_last_dij_trace_runtime_history;
  const auto& paw_last_dij_trace_delta_history = ctx.paw_last_dij_trace_delta_history;
  const auto& paw_last_dij_frob_delta_history = ctx.paw_last_dij_frob_delta_history;
  const auto& paw_last_dij_abs_max_delta_history = ctx.paw_last_dij_abs_max_delta_history;
  const auto& paw_last_onsite_ae_kinetic_ha = ctx.paw_last_onsite_ae_kinetic_ha;
  const auto& paw_last_onsite_ps_kinetic_ha = ctx.paw_last_onsite_ps_kinetic_ha;
  const auto& paw_last_onsite_ae_hartree_ha = ctx.paw_last_onsite_ae_hartree_ha;
  const auto& paw_last_onsite_ps_hartree_ha = ctx.paw_last_onsite_ps_hartree_ha;
  const auto& paw_last_onsite_ae_xc_ha = ctx.paw_last_onsite_ae_xc_ha;
  const auto& paw_last_onsite_ps_xc_ha = ctx.paw_last_onsite_ps_xc_ha;
  const auto& paw_last_onsite_atom_rho_trace = ctx.paw_last_onsite_atom_rho_trace;
  const auto& paw_last_onsite_atom_rho_trace_with_ref = ctx.paw_last_onsite_atom_rho_trace_with_ref;
  const auto& paw_last_onsite_atom_q_contract_raw = ctx.paw_last_onsite_atom_q_contract_raw;
  const auto& paw_last_onsite_atom_q_contract_total = ctx.paw_last_onsite_atom_q_contract_total;
  const double paw_exact_hartree_elec_delta_total_ha = ctx.paw_exact_hartree_elec_delta_total_ha;
  const double paw_exact_hartree_elec_base_delta_total_ha = ctx.paw_exact_hartree_elec_base_delta_total_ha;
  const double paw_runtime_hartree_matrix_contraction_raw_total_ha = ctx.paw_runtime_hartree_matrix_contraction_raw_total_ha;
  const double paw_runtime_hartree_matrix_contraction_with_ref_total_ha = ctx.paw_runtime_hartree_matrix_contraction_with_ref_total_ha;
  const double paw_runtime_hartree_matrix_half_contraction_raw_total_ha = ctx.paw_runtime_hartree_matrix_half_contraction_raw_total_ha;
  const double paw_runtime_hartree_matrix_half_contraction_with_ref_total_ha = ctx.paw_runtime_hartree_matrix_half_contraction_with_ref_total_ha;
  const double paw_runtime_hartree_scalar_lambda_q_total_ha = ctx.paw_runtime_hartree_scalar_lambda_q_total_ha;
  const double paw_runtime_nuclear_ae_matrix_contraction_total_ha = ctx.paw_runtime_nuclear_ae_matrix_contraction_total_ha;
  const double paw_runtime_local_ps_base_matrix_contraction_total_ha = ctx.paw_runtime_local_ps_base_matrix_contraction_total_ha;
  const double paw_runtime_local_ps_comp_matrix_contraction_total_ha = ctx.paw_runtime_local_ps_comp_matrix_contraction_total_ha;
  const double paw_runtime_local_ps_total_matrix_contraction_total_ha = ctx.paw_runtime_local_ps_total_matrix_contraction_total_ha;
  const int paw_runtime_hartree_matrix_available_atom_count = ctx.paw_runtime_hartree_matrix_available_atom_count;
  const std::size_t n_onsite_atoms = ctx.n_onsite_atoms;
  const auto& paw_last_atom_veff_stddev = ctx.paw_last_atom_veff_stddev;
  const auto& paw_last_aug_matrix_charge = ctx.paw_last_aug_matrix_charge;
  const auto& paw_last_aug_profile_charge = ctx.paw_last_aug_profile_charge;
  const auto& paw_last_aug_charge_closure_abs = ctx.paw_last_aug_charge_closure_abs;
  const auto& paw_last_one_center_symmetry_operation_count = ctx.paw_last_one_center_symmetry_operation_count;
  const auto& paw_last_one_center_symmetry_max_delta = ctx.paw_last_one_center_symmetry_max_delta;
  const bool stress_fd_use_pulay = ctx.stress_fd_use_pulay;
  const double pstress_kbar = ctx.pstress_kbar;
  const bool stress_nl_available = ctx.stress_nl_available;
    py::dict output;
    output["status"] = "ok";
    output["fft_size"] = py::make_tuple(pw.fft_size[0], pw.fft_size[1], pw.fft_size[2]);
    output["fft_size_soft"] = py::make_tuple(
        pw.fft_size_soft[0], pw.fft_size_soft[1], pw.fft_size_soft[2]);
    output["fft_size_fine"] = py::make_tuple(
        pw.fft_size_fine[0], pw.fft_size_fine[1], pw.fft_size_fine[2]);
    output["converged_electronic"] = scf.converged;
    output["electronic_stop_reason"] = contract_electronic_stop_reason(scf);
    if (return_unconverged_static_step) {
      output["stop_reason"] = scf.stop_reason;
      output["first_step_spectrum_only"] = false;
      output["first_step_spectrum_source"] = "native_scf_unconverged_full_energy";
    }
    output["energy_free_ev"] = energy_free_ev;
    output["energy_no_entropy_ev"] = energy_total_ev;
    output["energy_sigma0_ev"] = energy_sigma0_ev;
    output["energy_per_atom_ev"] = energy_sigma0_ev / static_cast<double>(atom_count);
    output["energy_per_atom_kind"] = "sigma0";
    output["free_energy_assembly"] = use_vasp_eigenvalue_free_energy_assembly
        ? "eigenvalue_sum_double_counting"
        : "density_component_sum";
    output["fermi_level_ha"] = scf.fermi_level_ha;
    output["electronic_entropy_ha"] = scf.e_entropy_ha;
    output["ismear"] = ismear;
    output["sigma_ha"] = smearing_sigma_ha;
    output["sigma_ev"] = smearing_sigma_ha * materialdft::HA_TO_EV;
    output["ispin"] = ispin;
    output["magnetization_mu_b"] = scf.magnetization;
    output["nbands"] = scf.n_bands;
    output["nbands_input"] = scf.nbands_input;
    output["nbands_vasp_base"] = scf.nbands_vasp_base;
    output["nbands_parallel_divisor"] = scf.nbands_parallel_divisor;
    output["nbands_parallel_adjusted"] = scf.nbands_parallel_adjusted;
    output["nbands_capacity_capped"] = scf.nbands_capacity_capped;
    output["nbands_additional"] = scf.nbands_additional;
    output["kpoints_frac"] = parsed_kpoints.frac;
    output["kpoint_weights"] = scf.kpoint_weights_norm;
    append_raw_spectrum_surface_output(output, scf, ispin);
    output["forces_ev_per_a"] = forces_ev_per_a;
    output["forces_semantics"] = "raw_physical_pre_constraint_projection";
    output["scf_steps"] = scf.iterations;

    if (paw_mode && paw_datasets.size() == species_elements.size()) {
      constexpr double COULOMB_EV_ANG = materialdft::HA_TO_EV * materialdft::BOHR_TO_ANG;
      constexpr double BOHR3_TO_ANG3 = materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG;
      const double omega_ang3 = pw.lattice.volume * BOHR3_TO_ANG3;
      const double inv_omega_ang3 = 1.0 / omega_ang3;
      const int nx = pw.fft_size[0];
      const int ny = pw.fft_size[1];
      const int nz = pw.fft_size[2];

      py::list v_ext_g_re_list;
      py::list v_ext_g_im_list;
      py::list v_ext_g_n1_list;
      py::list v_ext_g_n2_list;
      py::list v_ext_g_n3_list;
      py::list v_ext_g_gx_list;
      py::list v_ext_g_gy_list;
      py::list v_ext_g_gz_list;
      py::list v_ext_g_gnorm_list;

      for (int in3 = 0; in3 < nz; ++in3) {
        const int gn3 = materialdft::signed_miller_from_fft_index(in3, nz);
        for (int in2 = 0; in2 < ny; ++in2) {
          const int gn2 = materialdft::signed_miller_from_fft_index(in2, ny);
          for (int in1 = 0; in1 < nx; ++in1) {
            const int gn1 = materialdft::signed_miller_from_fft_index(in1, nx);
            const materialdft::Vec3i gvec{gn1, gn2, gn3};
            const materialdft::Vec3d gcart = materialdft::matvec(pw.lattice.G, gvec);
            const double gnorm_bohr = materialdft::norm(gcart);
            const double gnorm_ang = gnorm_bohr / materialdft::BOHR_TO_ANG;

            // Compute summed_kernel and structure factor for this G
            materialdft::Complex vext_g{0.0, 0.0};
            if (gnorm_bohr > 1e-14) {
              for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
                const int is = atom_species[ia];
                const auto& ds = paw_datasets[static_cast<std::size_t>(is)];
                const double ps_kernel =
                    (ds.local_potential.size() >= 2 && ds.local_potential_qmax_ang_inv > 0.0)
                    ? materialdft::interpolate_potcar_local_potential_q(ds, gnorm_bohr)
                    : 0.0;
                const double coulomb_kernel = 4.0 * materialdft::PI * COULOMB_EV_ANG / (gnorm_ang * gnorm_ang);
                const double summed = ps_kernel - ds.zval * coulomb_kernel;
                const auto& tau = atom_frac_positions[ia];
                const double phase = materialdft::TWO_PI * (
                    static_cast<double>(gn1) * tau[0]
                    + static_cast<double>(gn2) * tau[1]
                    + static_cast<double>(gn3) * tau[2]);
                vext_g += summed * materialdft::Complex(std::cos(phase), -std::sin(phase));
              }
              vext_g *= inv_omega_ang3;
            }

            const double gx_ang = gcart[0] / materialdft::BOHR_TO_ANG;
            const double gy_ang = gcart[1] / materialdft::BOHR_TO_ANG;
            const double gz_ang = gcart[2] / materialdft::BOHR_TO_ANG;
            v_ext_g_re_list.append(std::real(vext_g));
            v_ext_g_im_list.append(std::imag(vext_g));
            v_ext_g_n1_list.append(gn1);
            v_ext_g_n2_list.append(gn2);
            v_ext_g_n3_list.append(gn3);
            v_ext_g_gx_list.append(gx_ang);
            v_ext_g_gy_list.append(gy_ang);
            v_ext_g_gz_list.append(gz_ang);
            v_ext_g_gnorm_list.append(gnorm_ang);
          }
        }
      }
      output["v_ext_g_re_ev"] = v_ext_g_re_list;
      output["v_ext_g_im_ev"] = v_ext_g_im_list;
      output["v_ext_g_n1"] = v_ext_g_n1_list;
      output["v_ext_g_n2"] = v_ext_g_n2_list;
      output["v_ext_g_n3"] = v_ext_g_n3_list;
      output["v_ext_g_gx_ang"] = v_ext_g_gx_list;
      output["v_ext_g_gy_ang"] = v_ext_g_gy_list;
      output["v_ext_g_gz_ang"] = v_ext_g_gz_list;
      output["v_ext_g_gnorm_ang"] = v_ext_g_gnorm_list;
      output["v_ext_n_gvecs"] = nx * ny * nz;
      output["v_ext_fft_size"] = py::make_tuple(nx, ny, nz);
    }
    if (!scf.v_eff_r.empty()) {
      py::list v_eff_r_list;
      for (double v_eff : scf.v_eff_r) {
        v_eff_r_list.append(v_eff);
      }
      output["v_eff_r"] = v_eff_r_list;
    }
    auto real_grid_history_to_pylist =
        [&](const std::vector<std::vector<double>>& history) {
          py::list history_py;
          for (std::size_t ih = 0; ih < history.size(); ++ih) {
            const auto& values = history[ih];
            if (values.empty()) {
              continue;
            }
            py::dict item;
            const int scf_step =
                ih < scf.potential_history_scf_steps.size()
                    ? scf.potential_history_scf_steps[ih]
                    : static_cast<int>(ih + 1);
            const int rebuilt =
                ih < scf.potential_history_rebuilt.size()
                    ? scf.potential_history_rebuilt[ih]
                    : 1;
            py::list values_py;
            for (double value : values) {
              values_py.append(value);
            }
            item["scf_step"] = scf_step;
            item["rebuilt"] = rebuilt != 0;
            item["values"] = values_py;
            history_py.append(item);
          }
          return history_py;
        };
    if (!scf.potential_history_scf_steps.empty()) {
      py::list potential_steps_py;
      for (int value : scf.potential_history_scf_steps) {
        potential_steps_py.append(value);
      }
      output["potential_history_scf_steps"] = potential_steps_py;
    }
    if (!scf.potential_history_rebuilt.empty()) {
      py::list potential_rebuilt_py;
      for (int value : scf.potential_history_rebuilt) {
        potential_rebuilt_py.append(value);
      }
      output["potential_history_rebuilt"] = potential_rebuilt_py;
    }
    if (!scf.v_eff_r_history_ev.empty()) {
      output["v_eff_r_history_ev"] =
          real_grid_history_to_pylist(scf.v_eff_r_history_ev);
    }
    if (!scf.v_eff_wave_r_history_ev.empty()) {
      output["v_eff_wave_r_history_ev"] =
          real_grid_history_to_pylist(scf.v_eff_wave_r_history_ev);
    }
    if (!scf.v_h_r_history_ev.empty()) {
      output["v_h_r_history_ev"] =
          real_grid_history_to_pylist(scf.v_h_r_history_ev);
    }
    if (!scf.v_xc_r_history_ev.empty()) {
      output["v_xc_r_history_ev"] =
          real_grid_history_to_pylist(scf.v_xc_r_history_ev);
    }
    if (!scf.rho_total_input_history.empty()) {
      output["rho_total_input_history"] =
          real_grid_history_to_pylist(scf.rho_total_input_history);
    }
    if (!scf.rho_total_rebuilt_history.empty()) {
      output["rho_total_rebuilt_history"] =
          real_grid_history_to_pylist(scf.rho_total_rebuilt_history);
    }
    if (!scf.rho_tilde_rebuilt_history.empty()) {
      output["rho_tilde_rebuilt_history"] =
          real_grid_history_to_pylist(scf.rho_tilde_rebuilt_history);
    }
    if (!scf.rho_aug_rebuilt_history.empty()) {
      output["rho_aug_rebuilt_history"] =
          real_grid_history_to_pylist(scf.rho_aug_rebuilt_history);
    }
    if (!scf.rho_total_mixed_history.empty()) {
      output["rho_total_mixed_history"] =
          real_grid_history_to_pylist(scf.rho_total_mixed_history);
    }
    if (paw_mode && nonlocal_active) {
      auto matrix_to_pylist = [](const std::vector<std::vector<double>>& rows) {
        py::list out;
        for (const auto& row : rows) {
          py::list row_py;
          for (double value : row) {
            row_py.append(value);
          }
          out.append(row_py);
        }
        return out;
      };
      auto qij_from_species_targets = [&](std::size_t is) {
        if (is >= paw_qij_by_species.size()) {
          return std::vector<std::vector<double>>{};
        }
        return paw_qij_by_species[is];
      };
      auto expanded_projector_matrix_or_empty = [&](
          const std::vector<std::vector<double>>& matrix,
          std::size_t is,
          const char* context) {
        if (matrix.empty() || is >= paw_species_radial_data.size()) {
          return std::vector<std::vector<double>>{};
        }
        return expand_projector_matrix_to_channels(
            matrix,
            paw_species_radial_data[is],
            context);
      };

      py::dict paw_qij_by_element;
      py::dict paw_onsite_hamiltonian_ref_by_element;
      py::dict paw_onsite_hamiltonian_integral_by_element;
      py::dict paw_onsite_hamiltonian_correction_by_element;
      py::dict paw_onsite_hamiltonian_by_element;
      auto matrix_history_to_pylist =
          [&](const std::vector<std::vector<std::vector<std::vector<double>>>>&
                  history) {
            py::list history_py;
            for (std::size_t ih = 0; ih < history.size(); ++ih) {
              const auto& matrices_by_atom = history[ih];
              py::dict step_item;
              const int scf_step =
                  ih < paw_onsite_hamiltonian_matrix_history_scf_steps->size()
                      ? (*paw_onsite_hamiltonian_matrix_history_scf_steps)[ih]
                      : static_cast<int>(ih + 1);
              py::dict by_element;
              for (std::size_t is = 0; is < species_elements.size(); ++is) {
                const py::str element_key(species_elements[is]);
                py::list atom_entries;
                for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
                  if (atom_species[ia] != static_cast<int>(is)
                      || ia >= matrices_by_atom.size()
                      || matrices_by_atom[ia].empty()) {
                    continue;
                  }
                  py::dict item;
                  item["atom_index"] = static_cast<int>(ia);
                  item["matrix"] = matrix_to_pylist(matrices_by_atom[ia]);
                  atom_entries.append(item);
                }
                if (atom_entries.size() > 0) {
                  by_element[element_key] = atom_entries;
                }
              }
              if (by_element.size() == 0) {
                continue;
              }
              step_item["scf_step"] = scf_step;
              step_item["by_element"] = by_element;
              history_py.append(step_item);
            }
            return history_py;
          };
      for (std::size_t is = 0; is < species_elements.size(); ++is) {
        const py::str element_key(species_elements[is]);
        py::list qij_atom_entries;
        py::list dij_ref_atom_entries;
        py::list dij_integral_atom_entries;
        py::list onsite_hamiltonian_correction_atom_entries;
        py::list dij_atom_entries;
        const auto qij_matrix = qij_from_species_targets(is);
        for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
          if (atom_species[ia] != static_cast<int>(is)) {
            continue;
          }
          py::dict qij_item;
          qij_item["atom_index"] = static_cast<int>(ia);
          qij_item["matrix"] = matrix_to_pylist(
              expanded_projector_matrix_or_empty(
                  qij_matrix,
                  is,
                  "output: Qij channel expansion"));
          qij_atom_entries.append(qij_item);

          py::dict dij_ref_item;
          dij_ref_item["atom_index"] = static_cast<int>(ia);
          if (is < paw_last_dij_ref_channels_by_species->size()
              && !(*paw_last_dij_ref_channels_by_species)[is].empty()) {
            dij_ref_item["matrix"] =
                matrix_to_pylist((*paw_last_dij_ref_channels_by_species)[is]);
          } else if (is < paw_d0_by_species.size()) {
            dij_ref_item["matrix"] = matrix_to_pylist(
                expanded_projector_matrix_or_empty(
                    paw_d0_by_species[is],
                    is,
                    "output: D0 channel expansion"));
          } else {
            dij_ref_item["matrix"] = py::list();
          }
          dij_ref_atom_entries.append(dij_ref_item);

          py::dict dij_integral_item;
          dij_integral_item["atom_index"] = static_cast<int>(ia);
          if (ia < paw_last_dij_integral_channels_by_atom->size()
              && !(*paw_last_dij_integral_channels_by_atom)[ia].empty()) {
            dij_integral_item["matrix"] =
                matrix_to_pylist((*paw_last_dij_integral_channels_by_atom)[ia]);
          } else if (ia < paw_last_dij_integral_by_atom->size()
              && !(*paw_last_dij_integral_by_atom)[ia].empty()) {
            dij_integral_item["matrix"] = matrix_to_pylist(
                expanded_projector_matrix_or_empty(
                    (*paw_last_dij_integral_by_atom)[ia],
                    is,
                    "output: Dij integral channel expansion"));
          } else if (is < paw_d0_by_species.size()) {
            const int nchan = static_cast<int>(
                is < paw_species_radial_data.size()
                    ? paw_species_radial_data[is].channel_to_projector.size()
                    : paw_d0_by_species[is].size());
            dij_integral_item["matrix"] = matrix_to_pylist(
                make_zero_square_matrix(nchan, "output: zero Dij integral"));
          } else {
            dij_integral_item["matrix"] = py::list();
          }
          dij_integral_atom_entries.append(dij_integral_item);

          py::dict onsite_hamiltonian_correction_item;
          onsite_hamiltonian_correction_item["atom_index"] = static_cast<int>(ia);
          if (ia < paw_last_onsite_hamiltonian_correction_channels_by_atom->size()
              && !(*paw_last_onsite_hamiltonian_correction_channels_by_atom)[ia].empty()) {
            onsite_hamiltonian_correction_item["matrix"] =
                matrix_to_pylist((*paw_last_onsite_hamiltonian_correction_channels_by_atom)[ia]);
          } else if (is < paw_d0_by_species.size()) {
            const int nchan = static_cast<int>(
                is < paw_species_radial_data.size()
                    ? paw_species_radial_data[is].channel_to_projector.size()
                    : paw_d0_by_species[is].size());
            onsite_hamiltonian_correction_item["matrix"] = matrix_to_pylist(
                make_zero_square_matrix(nchan, "output: zero onsite Hamiltonian correction"));
          } else {
            onsite_hamiltonian_correction_item["matrix"] = py::list();
          }
          onsite_hamiltonian_correction_atom_entries.append(onsite_hamiltonian_correction_item);

          py::dict dij_item;
          dij_item["atom_index"] = static_cast<int>(ia);
          if (ia < paw_last_dij_runtime_channels_by_atom->size()
              && !(*paw_last_dij_runtime_channels_by_atom)[ia].empty()) {
            dij_item["matrix"] =
                matrix_to_pylist((*paw_last_dij_runtime_channels_by_atom)[ia]);
          } else if (ia < paw_last_dij_runtime_by_atom->size()
              && !(*paw_last_dij_runtime_by_atom)[ia].empty()) {
            dij_item["matrix"] = matrix_to_pylist(
                expanded_projector_matrix_or_empty(
                    (*paw_last_dij_runtime_by_atom)[ia],
                    is,
                    "output: Dij channel expansion"));
          } else if (is < paw_d0_by_species.size()) {
            dij_item["matrix"] = matrix_to_pylist(
                expanded_projector_matrix_or_empty(
                    paw_d0_by_species[is],
                    is,
                    "output: D0 fallback channel expansion"));
          } else {
            dij_item["matrix"] = py::list();
          }
          dij_atom_entries.append(dij_item);
        }
        paw_qij_by_element[element_key] = qij_atom_entries;
        paw_onsite_hamiltonian_ref_by_element[element_key] = dij_ref_atom_entries;
        paw_onsite_hamiltonian_integral_by_element[element_key] = dij_integral_atom_entries;
        paw_onsite_hamiltonian_correction_by_element[element_key] = onsite_hamiltonian_correction_atom_entries;
        paw_onsite_hamiltonian_by_element[element_key] = dij_atom_entries;
      }
      output["paw_qij_by_element"] = paw_qij_by_element;
      output["paw_qij_partial_wave_l0_diagnostic_by_element"] =
          build_paw_qij_partial_wave_l0_diagnostics_by_element(
              paw_datasets,
              pseudos,
              paw_qij_potcar_by_species,
              species_elements);
      output["paw_onsite_hamiltonian_ref_by_element"] = paw_onsite_hamiltonian_ref_by_element;
      output["paw_onsite_hamiltonian_integral_by_element"] = paw_onsite_hamiltonian_integral_by_element;
      output["paw_onsite_hamiltonian_correction_by_element"] = paw_onsite_hamiltonian_correction_by_element;
      output["paw_onsite_hamiltonian_by_element"] = paw_onsite_hamiltonian_by_element;
      if (!paw_onsite_hamiltonian_runtime_channels_by_atom_history->empty()) {
        output["paw_onsite_hamiltonian_by_element_history"] =
            matrix_history_to_pylist(*paw_onsite_hamiltonian_runtime_channels_by_atom_history);
      }
      if (!paw_onsite_hamiltonian_integral_channels_by_atom_history->empty()) {
        output["paw_onsite_hamiltonian_integral_by_element_history"] =
            matrix_history_to_pylist(*paw_onsite_hamiltonian_integral_channels_by_atom_history);
      }
      if (!paw_onsite_hamiltonian_correction_channels_by_atom_history->empty()) {
        output["paw_onsite_hamiltonian_correction_by_element_history"] =
            matrix_history_to_pylist(*paw_onsite_hamiltonian_correction_channels_by_atom_history);
      }
    }
    if (return_density) {
      py::list rho_r_list;
      py::list rho_tilde_r_list;
      py::list rho_aug_r_list;
      for (double rho : scf.rho_r) {
        rho_r_list.append(rho);
      }
      for (double rho : scf.rho_tilde_r) {
        rho_tilde_r_list.append(rho);
      }
      for (double rho : scf.rho_aug_r) {
        rho_aug_r_list.append(rho);
      }
      output["rho_r"] = rho_r_list;
      output["rho_tilde_r"] = rho_tilde_r_list;
      output["rho_aug_r"] = rho_aug_r_list;
      if (!scf.rho_density_input_snapshot_r.empty()) {
        py::list rho_density_input_snapshot_list;
        for (double rho : scf.rho_density_input_snapshot_r) {
          rho_density_input_snapshot_list.append(rho);
        }
        output["rho_density_input_snapshot_r"] = rho_density_input_snapshot_list;
      }
      if (!scf.rho_density_residual_r.empty()) {
        py::list rho_density_residual_list;
        for (double rho : scf.rho_density_residual_r) {
          rho_density_residual_list.append(rho);
        }
        output["rho_density_residual_r"] = rho_density_residual_list;
      }
      if (!scf.rho_density_residual_preconditioned_r.empty()) {
        py::list rho_density_residual_preconditioned_list;
        for (double rho : scf.rho_density_residual_preconditioned_r) {
          rho_density_residual_preconditioned_list.append(rho);
        }
        output["rho_density_residual_preconditioned_r"] =
            rho_density_residual_preconditioned_list;
      }
      if (!scf.rho_density_rebuilt_r.empty()) {
        py::list rho_density_rebuilt_list;
        for (double rho : scf.rho_density_rebuilt_r) {
          rho_density_rebuilt_list.append(rho);
        }
        output["rho_density_rebuilt_r"] = rho_density_rebuilt_list;
      }
      if (!scf.rho_density_mixed_r.empty()) {
        py::list rho_density_mixed_list;
        for (double rho : scf.rho_density_mixed_r) {
          rho_density_mixed_list.append(rho);
        }
        output["rho_density_mixed_r"] = rho_density_mixed_list;
      }
      if (!initial_rho_soft_r.empty()) {
        py::list rho_initial_soft_r_list;
        for (double rho : initial_rho_soft_r) {
          rho_initial_soft_r_list.append(rho);
        }
        output["rho_initial_soft_r"] = rho_initial_soft_r_list;
      }
      if (!rho_core_frozen_r.empty()) {
        py::list rho_core_frozen_r_list;
        for (double rho : rho_core_frozen_r) {
          rho_core_frozen_r_list.append(rho);
        }
        output["rho_core_frozen_r"] = rho_core_frozen_r_list;
      }
      if (ispin == 2) {
        py::list rho_up_list;
        py::list rho_dn_list;
        for (double rho : scf.rho_up_r) {
          rho_up_list.append(rho);
        }
        for (double rho : scf.rho_dn_r) {
          rho_dn_list.append(rho);
        }
        output["rho_up_r"] = rho_up_list;
        output["rho_dn_r"] = rho_dn_list;
      }
    }

    output["energy_components_ha"] = py::dict(
        "e_kin"_a = scf.e_kin_ha,
        "e_ext"_a = scf.e_ext_ha * materialdft::HA_TO_EV,
        "e_hartree"_a = scf.e_hartree_ha * materialdft::HA_TO_EV,
        "e_xc"_a = scf.e_xc_ha,
        "e_vh_rho"_a = e_vh_rho_ev,
        "e_vxc_rho"_a = e_vxc_rho_ha,
        "e_vxc_rho_unshifted"_a = e_vxc_rho_unshifted_ha,
        "e_denc_like"_a = e_denc_like_ev,
        "e_xcenc_like"_a = e_xcenc_like_ha,
        "e_xcenc_unshifted_like"_a = e_xcenc_unshifted_like_ha,
        "e_hartree_smooth"_a = e_hartree_smooth_ev,
        "e_vh_rho_smooth"_a = e_vh_rho_smooth_ev,
        "e_denc_smooth_like"_a = e_denc_smooth_like_ev,
        "e_xc_smooth"_a = e_xc_smooth_ha,
        "e_vxc_rho_smooth"_a = e_vxc_rho_smooth_ha,
        "e_xcenc_smooth_like"_a = e_xcenc_smooth_like_ha,
        "e_denc_aug_delta"_a = e_denc_aug_delta_ev,
        "e_xcenc_aug_delta"_a = e_xcenc_aug_delta_ha,
        "e_nonlocal"_a = scf.e_nl_ha,
        "e_ewald"_a = ewald.energy_ha,
        "e_psp_correction"_a = e_psp_correction_ha,
        "e_paw_psp_correction_candidate"_a = e_paw_psp_correction_candidate_ha,
        "e_paw_alpha_z_from_potcar_raw"_a = e_paw_alpha_z_from_potcar_raw_ha,
        "e_paw_alpha_z_from_local_q0_raw"_a = e_paw_alpha_z_from_local_q0_raw_ha,
        "e_paw_alpha_z_raw"_a = e_paw_alpha_z_raw_ha,
        "e_paw_alpha_z"_a = e_paw_alpha_z_ha,
        "paw_alpha_z_raw_source"_a = paw_alpha_z_raw_source,
        "e_paw_eatom_sum_raw"_a = e_paw_eatom_sum_raw_ha,
        "e_paw_eatom_sum_raw_ev"_a = e_paw_eatom_sum_raw_ev,
        "e_paw_kinetic_error_sum_raw"_a = e_paw_kinetic_error_sum_raw_ha,
        "e_paw_kinetic_error_sum_raw_ev"_a = e_paw_kinetic_error_sum_raw_ev,
        "e_paw_eatom_sum_corrected"_a = e_paw_eatom_sum_corrected_ha,
        "e_paw_eatom_sum_corrected_ev"_a = e_paw_eatom_sum_corrected_ev,
        "e_paw_kinetic_error_shift"_a = e_paw_kinetic_error_shift_ha,
        "e_paw_eatom_shift"_a = e_paw_eatom_shift_ha,
        "e_paw_dexc_sum_raw"_a = e_paw_dexc_sum_raw_ha,
        "e_paw_dexc_shift"_a = e_paw_dexc_shift_ha,
        "e_paw_onsite_hartree_core_shift_ae_total"_a = e_paw_onsite_hartree_core_shift_ae_total_ha,
        "e_paw_onsite_hartree_core_shift_ps_total"_a = e_paw_onsite_hartree_core_shift_ps_total_ha,
        "e_paw_onsite_hartree_core_shift_delta"_a = e_paw_onsite_hartree_core_shift_delta_ha,
        "e_paw_onsite_xc_core_shift_ae_total"_a = e_paw_onsite_xc_core_shift_ae_total_ha,
        "e_paw_onsite_xc_core_shift_ps_total"_a = e_paw_onsite_xc_core_shift_ps_total_ha,
        "e_paw_onsite_xc_core_shift_delta"_a = e_paw_onsite_xc_core_shift_delta_ha,
        "e_paw_onsite_xc_core_shift_applied"_a = e_paw_onsite_xc_core_shift_applied_ha,
        "e_paw_bookkeeping_correction"_a = e_paw_bookkeeping_correction_ha,
        "e_paw_onsite_correction_raw"_a = e_paw_onsite_correction_raw_ha,
        "e_paw_onsite_correction"_a = e_paw_onsite_correction_ha,
        "e_paw_onsite_minus_eatom_raw"_a = e_paw_onsite_minus_eatom_raw_ha,
        "e_paw_onsite_minus_eatom_applied"_a = e_paw_onsite_minus_eatom_applied_ha,
        "e_paw_onsite_plus_alpha_z"_a = e_paw_onsite_plus_alpha_z_ha,
        "e_paw_onsite_per_atom"_a = e_paw_onsite_per_atom_ha,
        "e_paw_eatom_sum_raw_per_atom"_a = e_paw_eatom_sum_raw_per_atom_ha,
        "e_paw_kinetic_error_sum_raw_per_atom"_a = e_paw_kinetic_error_sum_raw_per_atom_ha,
        "e_paw_eatom_sum_corrected_per_atom"_a = e_paw_eatom_sum_corrected_per_atom_ha,
        "e_paw_onsite_minus_eatom_raw_per_atom"_a = e_paw_onsite_minus_eatom_raw_per_atom_ha,
        "e_paw_onsite_kinetic"_a = scf.paw_onsite_kinetic_ha,
        "e_paw_onsite_hartree"_a = scf.paw_onsite_hartree_ha,
        "e_paw_onsite_xc"_a = scf.paw_onsite_xc_ha,
        "e_paw_onsite_ae_kinetic"_a = *paw_last_onsite_ae_kinetic_ha,
        "e_paw_onsite_ps_kinetic"_a = *paw_last_onsite_ps_kinetic_ha,
        "e_paw_onsite_ae_hartree"_a = *paw_last_onsite_ae_hartree_ha,
        "e_paw_onsite_ps_hartree_base"_a = e_paw_onsite_hartree_ps_base_total_ha,
        "e_paw_onsite_ps_hartree"_a = *paw_last_onsite_ps_hartree_ha,
        "e_paw_onsite_ae_nuclear"_a = e_paw_onsite_ae_nuclear_total_ha,
        "e_paw_onsite_ae_nuclear_ref_shift"_a = e_paw_onsite_ae_nuclear_ref_shift_total_ha,
        "e_paw_onsite_ps_local_potential_base"_a = e_paw_onsite_ps_local_potential_base_total_ha,
        "e_paw_onsite_ps_local_potential_comp"_a = e_paw_onsite_ps_local_potential_comp_total_ha,
        "e_paw_onsite_ps_local_ref_shift"_a = e_paw_onsite_ps_local_ref_shift_total_ha,
        "e_paw_onsite_ps_local_potential"_a = e_paw_onsite_ps_local_potential_total_ha,
        "e_paw_onsite_smooth_electro_ps_base"_a = e_paw_onsite_smooth_electro_ps_base_total_ha,
        "e_paw_onsite_smooth_electro_comp"_a = e_paw_onsite_smooth_electro_comp_total_ha,
        "e_paw_onsite_smooth_electro_ps_total"_a = e_paw_onsite_smooth_electro_ps_total_total_ha,
        "e_paw_onsite_smooth_electro_ae"_a = e_paw_onsite_smooth_electro_ae_total_ha,
        "e_paw_onsite_ae_hartree_elec"_a = e_paw_onsite_ae_hartree_elec_total_ha,
        "e_paw_onsite_ps_hartree_elec"_a = e_paw_onsite_ps_hartree_elec_total_ha,
        "e_paw_onsite_hartree_elec_delta"_a = e_paw_onsite_hartree_elec_delta_ha,
        "e_paw_onsite_nuclear_local_delta"_a = e_paw_onsite_nuclear_local_delta_ha,
        "e_paw_onsite_channel_reconstruct"_a = e_paw_onsite_channel_reconstruct_ha,
        "e_paw_onsite_channel_reconstruct_residual"_a = e_paw_onsite_channel_reconstruct_residual_ha,
        "e_paw_onsite_hartree_split_residual"_a = e_paw_onsite_hartree_split_residual_ha,
        "e_paw_onsite_ebar_compensation"_a = e_paw_onsite_ebar_compensation_total_ha,
        "e_paw_onsite_hartree_comp_self"_a = e_paw_onsite_hartree_comp_self_total_ha,
        "e_paw_onsite_hartree_comp_cross"_a = e_paw_onsite_hartree_comp_cross_total_ha,
        "e_paw_onsite_hartree_comp_total"_a = e_paw_onsite_hartree_comp_total_ha,
        "e_paw_onsite_hartree_comp_decomp_residual_sum"_a =
            e_paw_onsite_hartree_comp_decomp_residual_sum_ha,
        "e_paw_onsite_hartree_comp_decomp_residual_max"_a =
            e_paw_onsite_hartree_comp_decomp_residual_max_ha,
        "e_paw_onsite_ae_xc"_a = *paw_last_onsite_ae_xc_ha,
        "e_paw_onsite_ps_xc"_a = *paw_last_onsite_ps_xc_ha,
        "e_paw_onsite_comp_charge_total"_a = e_paw_onsite_comp_charge_total,
        "e_paw_onsite_comp_charge_minus_q_total"_a = e_paw_onsite_comp_charge_minus_q_total,
        "e_paw_outcar_pscenc_like"_a = e_paw_outcar_pscenc_like_ha,
        "e_paw_outcar_tewen_core_core_offset"_a = e_paw_outcar_tewen_core_core_offset_ha,
        "e_paw_outcar_tewen_like"_a = e_paw_outcar_tewen_like_ha,
        "e_paw_outcar_denc_like"_a = e_paw_outcar_denc_like_ha,
        "e_paw_outcar_denc_smooth_like"_a = e_paw_outcar_denc_smooth_like_ha,
        "e_paw_outcar_xcenc_base"_a = e_paw_outcar_xcenc_base_ha,
        "e_paw_outcar_xcenc_like"_a = e_paw_outcar_xcenc_like_ha,
        "e_paw_outcar_paw_dc_like"_a = e_paw_outcar_paw_dc_like_ha,
        "e_paw_outcar_paw_dc_left"_a = e_paw_outcar_dc_left_computed_ha,
        "e_paw_outcar_paw_dc_right"_a = e_paw_outcar_dc_right_computed_ha,
        "e_paw_outcar_pawaedc_core_xc_shift"_a =
            e_paw_runtime_occupancy_dc_terms.ae_core_xc_shift_ha,
        "e_paw_outcar_pawpsdc_matrix_energy"_a =
            e_paw_runtime_occupancy_dc_terms.ps_matrix_energy_ha,
        "e_paw_outcar_pawpsdc_matrix_band_expectation"_a =
            e_paw_runtime_occupancy_dc_terms.ps_matrix_band_expectation_ha,
        "e_paw_outcar_pawpsdc_matrix_scalar"_a =
            e_paw_runtime_occupancy_dc_terms.ps_matrix_scalar_pawpsdc_ha,
        "e_paw_outcar_pawpsdc_matrix_kinetic_energy"_a =
            e_paw_runtime_occupancy_dc_terms.ps_matrix_kinetic_energy_ha,
        "e_paw_outcar_pawpsdc_matrix_local_energy"_a =
            e_paw_runtime_occupancy_dc_terms.ps_matrix_local_energy_ha,
        "e_paw_outcar_pawpsdc_matrix_hartree_energy"_a =
            e_paw_runtime_occupancy_dc_terms.ps_matrix_hartree_energy_ha,
        "e_paw_outcar_pawpsdc_matrix_xc_energy"_a =
            e_paw_runtime_occupancy_dc_terms.ps_matrix_xc_energy_ha,
        "e_paw_outcar_pawpsdc_matrix_kinetic_expectation"_a =
            e_paw_runtime_occupancy_dc_terms.ps_matrix_kinetic_expectation_ha,
        "e_paw_outcar_pawpsdc_matrix_local_expectation"_a =
            e_paw_runtime_occupancy_dc_terms.ps_matrix_local_expectation_ha,
        "e_paw_outcar_pawpsdc_matrix_hartree_expectation"_a =
            e_paw_runtime_occupancy_dc_terms.ps_matrix_hartree_expectation_ha,
        "e_paw_outcar_pawpsdc_matrix_xc_expectation"_a =
            e_paw_runtime_occupancy_dc_terms.ps_matrix_xc_expectation_ha,
        "e_paw_outcar_paw_dc_source"_a = e_paw_outcar_dc_source,
        "e_paw_outcar_pscenc_residual"_a = e_paw_outcar_pscenc_residual_ha,
        "e_paw_outcar_tewen_residual"_a = e_paw_outcar_tewen_residual_ha,
        "e_paw_outcar_denc_residual"_a = e_paw_outcar_denc_residual_ha,
        "e_paw_outcar_denc_smooth_residual"_a = e_paw_outcar_denc_smooth_residual_ha,
        "e_paw_outcar_xcenc_residual"_a = e_paw_outcar_xcenc_residual_ha,
        "e_paw_outcar_paw_dc_residual"_a = e_paw_outcar_paw_dc_residual_ha,
        "e_paw_onsite_ae_total"_a =
            e_paw_onsite_ae_total_ha,
        "e_paw_onsite_ps_total"_a =
            e_paw_onsite_ps_total_ha,
        "e_paw_onsite_e1_delta_from_split"_a =
            e_paw_onsite_e1_delta_from_split_ha,
        "e_paw_onsite_e1_delta_runtime_raw"_a =
            e_paw_onsite_e1_delta_runtime_raw_ha,
        "e_paw_onsite_e1_delta_closure_abs"_a =
            e_paw_onsite_e1_delta_closure_abs_ha,
        "e_paw_onsite_correction_runtime_legacy"_a =
            e_paw_onsite_correction_runtime_legacy_ha,
        "e_paw_onsite_double_counting_delta"_a =
            e_paw_onsite_double_counting_delta_ha,
        "e_paw_onsite_double_counting_delta_legacy"_a =
            e_paw_onsite_double_counting_delta_legacy_ha,
        "e_paw_onsite_kinetic_delta"_a = e_paw_onsite_kinetic_delta_ha,
        "e_paw_onsite_xc_delta"_a = e_paw_onsite_xc_delta_ha,
        "e_paw_onsite_nuclear_local_embedded_delta"_a =
            e_paw_onsite_nuclear_local_embedded_delta_ha,
        "e_entropy"_a = scf.e_entropy_ha,
        "e_total_free"_a = energy_total_free_ha,
        "e_total_path1"_a = energy_total_path1_ha,
        "e_band_raw"_a = scf.e_band_raw_ha,
        "e_band_xc_shift"_a = scf.e_band_xc_shift_ha,
        "e_band_xc_shift_correction"_a = scf.e_band_xc_shift_correction_ha,
        "e_band_occupied_electron_sum"_a = scf.e_band_occupied_electron_sum,
        "e_band"_a = scf.e_band_ha,
        "e_double_count"_a = scf.e_double_count_ha,
        "e_total_path2"_a = energy_total_path2_ha,
        "e_total_components_sum"_a = energy_total_components_sum_ha,
        "e_component_sum_diff"_a = energy_component_sum_diff_ha,
        "e_closure_diff"_a = energy_closure_diff_ha
    );
    output["vasp_energy_terms_ev"] = py::dict(
        "source"_a = "computed_terms",
        "alpha_z_pscenc"_a = vasp_alpha_z_term_ha * materialdft::HA_TO_EV,
        "ewald_tewen"_a = vasp_ewald_term_ha * materialdft::HA_TO_EV,
        "hartree_denc"_a = vasp_hartree_denc_term_ha * materialdft::HA_TO_EV,
        "exchange_exhf"_a = 0.0,
        "xcenc"_a = vasp_xcenc_term_ha * materialdft::HA_TO_EV,
        "paw_double_counting_left"_a = e_paw_outcar_dc_left_computed_ha * materialdft::HA_TO_EV,
        "paw_double_counting_right"_a = e_paw_outcar_dc_right_computed_ha * materialdft::HA_TO_EV,
        "paw_double_counting_total"_a = vasp_paw_dc_term_ha * materialdft::HA_TO_EV,
        "entropy_t_s_eentro"_a = -scf.e_entropy_ha * materialdft::HA_TO_EV,
        "eigenvalues_ebands"_a = scf.e_band_raw_ha * materialdft::HA_TO_EV,
        "atomic_energy_eatom"_a = e_paw_eatom_shift_ha * materialdft::HA_TO_EV,
        "solvation_ediel_sol"_a = 0.0,
        "free_energy_toten"_a = energy_free_ev,
        "energy_without_entropy"_a = energy_total_ev,
        "energy_sigma0"_a = energy_sigma0_ev);
    auto mat3_to_py_rows = [](const materialdft::Mat3d& sigma, double scale) {
      py::list out;
      for (int row = 0; row < 3; ++row) {
        py::list sigma_row;
        for (int col = 0; col < 3; ++col) {
          sigma_row.append(sigma[col][row] * scale);
        }
        out.append(sigma_row);
      }
      return out;
    };
    if (stress_available) {
      const py::list stress_kbar = mat3_to_py_rows(stress_breakdown.total_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR);
      output["stress_kbar"] = stress_kbar;
      output["stress_convention"] = "positive_tensile_fd_dE_deps";
      output["stress_components_ha_per_bohr3"] = py::dict(
          "total"_a = mat3_to_py_rows(stress_breakdown.total_ha_per_bohr3, 1.0),
          "total_no_pulay"_a = mat3_to_py_rows(stress_breakdown.total_no_pulay_ha_per_bohr3, 1.0),
          "kinetic"_a = mat3_to_py_rows(stress_breakdown.kinetic_ha_per_bohr3, 1.0),
          "local"_a = mat3_to_py_rows(stress_breakdown.local_ha_per_bohr3, 1.0),
          "nonlocal"_a = mat3_to_py_rows(stress_breakdown.nonlocal_ha_per_bohr3, 1.0),
          "nonlocal_analytic_if_gamma"_a = mat3_to_py_rows(stress_nl_analytic_ha_per_bohr3, 1.0),
          "hartree"_a = mat3_to_py_rows(stress_breakdown.hartree_ha_per_bohr3, 1.0),
          "xc"_a = mat3_to_py_rows(stress_breakdown.xc_ha_per_bohr3, 1.0),
          "ewald"_a = mat3_to_py_rows(stress_breakdown.ewald_ha_per_bohr3, 1.0),
          "pulay"_a = mat3_to_py_rows(stress_breakdown.pulay_ha_per_bohr3, 1.0),
          "pstress_offset"_a = mat3_to_py_rows(pstress_offset_ha_per_bohr3, 1.0));
      output["stress_components_kbar"] = py::dict(
          "total"_a = mat3_to_py_rows(stress_breakdown.total_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR),
          "total_no_pulay"_a = mat3_to_py_rows(stress_breakdown.total_no_pulay_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR),
          "kinetic"_a = mat3_to_py_rows(stress_breakdown.kinetic_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR),
          "local"_a = mat3_to_py_rows(stress_breakdown.local_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR),
          "nonlocal"_a = mat3_to_py_rows(stress_breakdown.nonlocal_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR),
          "nonlocal_analytic_if_gamma"_a = mat3_to_py_rows(stress_nl_analytic_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR),
          "hartree"_a = mat3_to_py_rows(stress_breakdown.hartree_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR),
          "xc"_a = mat3_to_py_rows(stress_breakdown.xc_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR),
          "ewald"_a = mat3_to_py_rows(stress_breakdown.ewald_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR),
          "pulay"_a = mat3_to_py_rows(stress_breakdown.pulay_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR),
          "pstress_offset"_a = mat3_to_py_rows(pstress_offset_ha_per_bohr3, STRESS_HA_PER_BOHR3_TO_KBAR));
    }
    py::list warnings;
    if (nonlocal_active && !gamma_only_forces) {
      warnings.append(
          "non-local force/stress contributions are currently implemented for Gamma-only runs; "
          "F_NL and sigma_NL are set to zero for multi-k");
    }
    if (paw_nonlocal_force_stress_disabled) {
      warnings.append(
          "PAW nonlocal analytic force/stress terms are disabled by runtime protection mode.");
    }
    if (paw_stress_fd_nonlocal_disabled) {
      warnings.append(
          "stress finite-difference decomposition excludes nonlocal projector terms under "
          "runtime_policy.force_fd_local_only_protection_mode=true.");
    }
    if (paw_stress_fd_pulay_disabled) {
      warnings.append(
          "stress finite-difference decomposition omits Pulay correction under "
          "runtime_policy.force_fd_local_only_protection_mode=true.");
    }
    if (paw_stress_fd_callbacks_cleared && compute_stress) {
      warnings.append(
          "PAW stress finite-difference probes run with dynamic PAW callbacks disabled to keep "
          "strained-basis operator dimensions consistent.");
    }
    if (paw_stress_total_full_energy_override_applied) {
      warnings.append(
          "PAW total_no_pulay stress is overridden by full e_total_path1 finite differences on "
          "strained static probes; Pulay and component decomposition remain on the bounded FD path.");
    }
    if (force_fd_fallback_used) {
      warnings.append("forces are computed via finite-difference total-energy fallback in local-only mode");
    }
    if (paw_force_fd_guard_triggered) {
      warnings.append(
          "PAW force finite-difference guard triggered by elevated projector overlap diagnostics; "
          "forces were recomputed via local-only FD energy gradients.");
    }
    if (return_unconverged_static_step) {
      std::ostringstream warning;
      warning << "SCF not converged after " << scf.iterations
              << " iterations; writing unconverged static output";
      warnings.append(warning.str());
    }
    if (compute_stress && !stress_available) {
      warnings.append("stress calculation failed in cpp_core static path");
    } else if (!compute_stress) {
      warnings.append("stress calculation is not implemented in cpp_core static path");
    }
    if (paw_mode && paw_options.paw_runtime_experimental) {
      warnings.append(
          "PAW runtime is experimental: SCF includes iterative onsite-Hamiltonian updates, augmentation-density feedback, "
          "and overlap-operator generalized solve, but full production parity/force closure is still in progress.");
    }
    output["warnings"] = warnings;

    double paw_onsite_rho_trace_raw_total = 0.0;
    double paw_onsite_rho_trace_with_ref_total = 0.0;
    double paw_onsite_q_contract_raw_total = 0.0;
    double paw_onsite_q_contract_with_ref_total = 0.0;
    for (double value : *paw_last_onsite_atom_rho_trace) {
      paw_onsite_rho_trace_raw_total += value;
    }
    for (double value : *paw_last_onsite_atom_rho_trace_with_ref) {
      paw_onsite_rho_trace_with_ref_total += value;
    }
    for (double value : *paw_last_onsite_atom_q_contract_raw) {
      paw_onsite_q_contract_raw_total += value;
    }
    for (double value : *paw_last_onsite_atom_q_contract_total) {
      paw_onsite_q_contract_with_ref_total += value;
    }

    py::dict diagnostics;
    py::list occ_head;
    const int occ_show = std::min(12, static_cast<int>(scf.occupations.size()));
    for (int i = 0; i < occ_show; ++i) {
      occ_head.append(scf.occupations[static_cast<std::size_t>(i)]);
    }
    py::list eig_head;
    const int eig_show = std::min(12, static_cast<int>(scf.eigenvalues_ha.size()));
    for (int i = 0; i < eig_show; ++i) {
      eig_head.append(scf.eigenvalues_ha[static_cast<std::size_t>(i)]);
    }
    py::list eigvec_norm_head;
    if (!scf.eigenvectors_by_k_col_major.empty()) {
      const auto& eigvec_col_major = scf.eigenvectors_by_k_col_major[0];
      const int n_pw = pw.n_pw;
      const int n_bands = (n_pw > 0)
          ? static_cast<int>(eigvec_col_major.size()) / n_pw
          : 0;
      const int norm_show = std::min(8, n_bands);
      for (int band = 0; band < norm_show; ++band) {
        double norm2 = 0.0;
        for (int ig = 0; ig < n_pw; ++ig) {
          const auto& c = eigvec_col_major[static_cast<std::size_t>(ig + n_pw * band)];
          norm2 += std::norm(c);
        }
        eigvec_norm_head.append(norm2);
      }
    }
    py::list residual_history;
    for (double value : scf.residual_history_inf) {
      residual_history.append(value);
    }
    py::list free_energy_history;
    for (double value : scf.free_energy_history_ha) {
      free_energy_history.append(value);
    }
    py::list e_band_raw_history;
    for (double value : scf.e_band_raw_history_ha) {
      e_band_raw_history.append(value);
    }
    py::list entropy_history;
    for (double value : scf.entropy_history_ha) {
      entropy_history.append(value);
    }
    py::list delta_e_history;
    for (double value : scf.delta_e_history_ha) {
      delta_e_history.append(value);
    }
    py::list ncg_history;
    for (int value : scf.ncg_history) {
      ncg_history.append(value);
    }
    py::list oszicar_eval_change_history;
    for (double value : scf.oszicar_eval_change_history_ha) {
      oszicar_eval_change_history.append(value);
    }
    py::list oszicar_eval_change_prev_occ_candidate_history;
    for (double value : scf.oszicar_eval_change_prev_occ_candidate_history_ha) {
      oszicar_eval_change_prev_occ_candidate_history.append(value);
    }
    py::list oszicar_eval_change_abs_candidate_history;
    for (double value : scf.oszicar_eval_change_abs_candidate_history_ha) {
      oszicar_eval_change_abs_candidate_history.append(value);
    }
    py::list oszicar_wave_rms_history;
    for (double value : scf.oszicar_wave_rms_history_ha) {
      oszicar_wave_rms_history.append(value);
    }
    py::list oszicar_has_density_rms_history;
    for (int value : scf.oszicar_has_density_rms_history) {
      oszicar_has_density_rms_history.append(value);
    }
    py::list oszicar_density_rms_history;
    for (double value : scf.oszicar_density_rms_history) {
      oszicar_density_rms_history.append(value);
    }
    py::list convergence_eval_change_abs_history;
    for (double value : scf.convergence_eval_change_abs_history_ha) {
      convergence_eval_change_abs_history.append(value);
    }
    py::list convergence_ediff_met_history;
    for (int value : scf.convergence_ediff_met_history) {
      convergence_ediff_met_history.append(value);
    }
    py::list convergence_mixing_gate_history;
    for (int value : scf.convergence_mixing_gate_history) {
      convergence_mixing_gate_history.append(value);
    }
    py::list convergence_nelmdl_gate_history;
    for (int value : scf.convergence_nelmdl_gate_history) {
      convergence_nelmdl_gate_history.append(value);
    }
    py::list convergence_nelmin_gate_history;
    for (int value : scf.convergence_nelmin_gate_history) {
      convergence_nelmin_gate_history.append(value);
    }
    py::list convergence_nelm_gate_history;
    for (int value : scf.convergence_nelm_gate_history) {
      convergence_nelm_gate_history.append(value);
    }
    py::list convergence_abort_without_conv_history;
    for (int value : scf.convergence_abort_without_conv_history) {
      convergence_abort_without_conv_history.append(value);
    }
    diagnostics["scf"] = py::dict(
        "steps"_a = scf.iterations,
        "converged"_a = scf.converged,
        "stop_reason"_a = scf.stop_reason,
        "first_step_spectrum_only"_a = false,
        "residual_inf"_a = scf.residual_inf,
        "delta_e_ha"_a = scf.delta_e_ha,
        "energy_converged"_a = scf.energy_converged,
        "density_converged"_a = scf.density_converged,
        "free_energy_history_ha"_a = free_energy_history,
        "e_band_raw_history_ha"_a = e_band_raw_history,
        "entropy_history_ha"_a = entropy_history,
        "delta_e_history_ha"_a = delta_e_history,
        "residual_history_inf"_a = residual_history,
        "oszicar_eval_change_history_ha"_a = oszicar_eval_change_history,
        "oszicar_eval_change_prev_occ_candidate_history_ha"_a =
            oszicar_eval_change_prev_occ_candidate_history,
        "oszicar_eval_change_abs_candidate_history_ha"_a =
            oszicar_eval_change_abs_candidate_history,
        "oszicar_wave_rms_history_ha"_a = oszicar_wave_rms_history,
        "oszicar_has_density_rms_history"_a = oszicar_has_density_rms_history,
        "oszicar_density_rms_history"_a = oszicar_density_rms_history,
        "convergence_eval_change_abs_history_ha"_a = convergence_eval_change_abs_history,
        "convergence_ediff_met_history"_a = convergence_ediff_met_history,
        "convergence_mixing_gate_history"_a = convergence_mixing_gate_history,
        "convergence_nelmdl_gate_history"_a = convergence_nelmdl_gate_history,
        "convergence_nelmin_gate_history"_a = convergence_nelmin_gate_history,
        "convergence_nelm_gate_history"_a = convergence_nelm_gate_history,
        "convergence_abort_without_conv_history"_a = convergence_abort_without_conv_history,
        "ncg_history"_a = ncg_history,
        "mixing_scheme"_a = scf.mixing_scheme,
        "anderson_steps"_a = scf.anderson_steps,
        "nelmdl"_a = scf.nelmdl,
        "nelmin"_a = scf.nelmin,
        "nelmdl_delay_steps_requested"_a = scf.nelmdl_delay_steps_requested,
        "nelmdl_delay_steps_performed"_a = scf.nelmdl_delay_steps_performed,
        "imix"_a = scf.imix,
        "amix"_a = scf.amix,
        "bmix_ang_inv"_a = scf.bmix_ang_inv,
        "kerker_enabled"_a = scf.kerker_enabled,
        "algo"_a = algo,
        "eigensolver"_a = scf.eigensolver,
        "n_bands"_a = scf.n_bands,
        "rho_min"_a = rho_min_value,
        "rho_max"_a = rho_max_value,
        "electron_count"_a = electron_count_final,
        "fermi_level_ha"_a = scf.fermi_level_ha,
        "entropy_ha"_a = scf.e_entropy_ha,
        "ismear"_a = ismear,
        "smearing_method"_a = materialdft::smearing_name(ismear),
        "sigma_ha"_a = smearing_sigma_ha,
        "ispin"_a = ispin,
        "magnetization_mu_b"_a = scf.magnetization,
        "paw_onsite_hamiltonian_update_abs_max"_a = scf.paw_onsite_hamiltonian_update_abs_max,
        "paw_onsite_hamiltonian_symmetry_max_abs"_a = scf.paw_onsite_hamiltonian_symmetry_max_abs,
        "paw_overlap_residual_max"_a = scf.paw_overlap_residual_max,
        "paw_overlap_fallback_count"_a = scf.paw_overlap_fallback_count,
        "paw_rho_aug_integral"_a = scf.paw_rho_aug_integral,
        "paw_rho_aug_abs_max"_a = scf.paw_rho_aug_abs_max,
        "paw_projector_overlap_abs_max"_a = scf.paw_projector_overlap_abs_max,
        "paw_rho_matrix_abs_max"_a = scf.paw_rho_matrix_abs_max,
        "e_band_raw_ha"_a = scf.e_band_raw_ha,
        "e_band_xc_shift_ha"_a = scf.e_band_xc_shift_ha,
        "e_band_xc_shift_correction_ha"_a = scf.e_band_xc_shift_correction_ha,
        "e_band_occupied_electron_sum"_a = scf.e_band_occupied_electron_sum,
        "paw_overlap_snorm_weighted_sum"_a = scf.paw_overlap_snorm_weighted_sum,
        "paw_overlap_euclid_norm_weighted_sum"_a = scf.paw_overlap_euclid_norm_weighted_sum,
        "paw_overlap_snorm_weighted_delta"_a = scf.paw_overlap_snorm_weighted_delta,
        "paw_overlap_snorm_max_abs_minus_one"_a = scf.paw_overlap_snorm_max_abs_minus_one,
        "paw_overlap_euclid_norm_max_abs_minus_one"_a = scf.paw_overlap_euclid_norm_max_abs_minus_one,
        "paw_overlap_snorm_minus_euclid_max_abs"_a = scf.paw_overlap_snorm_minus_euclid_max_abs,
        "paw_onsite_hamiltonian_trace_d0_total_ha"_a = *paw_last_dij_trace_d0_total,
        "paw_onsite_hamiltonian_trace_runtime_total_ha"_a = *paw_last_dij_trace_runtime_total,
        "paw_onsite_hamiltonian_trace_delta_total_ha"_a = *paw_last_dij_trace_delta_total,
        "paw_onsite_hamiltonian_frob_d0_total_ha"_a = *paw_last_dij_frob_d0_total,
        "paw_onsite_hamiltonian_frob_runtime_total_ha"_a = *paw_last_dij_frob_runtime_total,
        "paw_onsite_hamiltonian_frob_delta_total_ha"_a = *paw_last_dij_frob_delta_total,
        "paw_onsite_hamiltonian_abs_max_runtime_ha"_a = *paw_last_dij_abs_max_runtime,
        "paw_onsite_hamiltonian_abs_max_delta_ha"_a = *paw_last_dij_abs_max_delta,
        "paw_onsite_energy_ha"_a = scf.paw_onsite_energy_ha,
        "paw_onsite_kinetic_ha"_a = scf.paw_onsite_kinetic_ha,
        "paw_onsite_hartree_ha"_a = scf.paw_onsite_hartree_ha,
        "paw_onsite_xc_ha"_a = scf.paw_onsite_xc_ha,
        "paw_onsite_ae_kinetic_ha"_a = *paw_last_onsite_ae_kinetic_ha,
        "paw_onsite_ps_kinetic_ha"_a = *paw_last_onsite_ps_kinetic_ha,
        "paw_onsite_ae_hartree_ha"_a = *paw_last_onsite_ae_hartree_ha,
        "paw_onsite_ps_hartree_base_ha"_a = e_paw_onsite_hartree_ps_base_total_ha,
        "paw_onsite_ps_hartree_ha"_a = *paw_last_onsite_ps_hartree_ha,
        "paw_onsite_ae_nuclear_ha"_a = e_paw_onsite_ae_nuclear_total_ha,
        "paw_onsite_ae_nuclear_ref_shift_ha"_a = e_paw_onsite_ae_nuclear_ref_shift_total_ha,
        "paw_onsite_ps_local_potential_base_ha"_a = e_paw_onsite_ps_local_potential_base_total_ha,
        "paw_onsite_ps_local_potential_comp_ha"_a = e_paw_onsite_ps_local_potential_comp_total_ha,
        "paw_onsite_ps_local_ref_shift_ha"_a = e_paw_onsite_ps_local_ref_shift_total_ha,
        "paw_onsite_ps_local_potential_ha"_a = e_paw_onsite_ps_local_potential_total_ha,
        "paw_onsite_smooth_electro_ps_base_ha"_a = e_paw_onsite_smooth_electro_ps_base_total_ha,
        "paw_onsite_smooth_electro_comp_ha"_a = e_paw_onsite_smooth_electro_comp_total_ha,
        "paw_onsite_smooth_electro_ps_total_ha"_a = e_paw_onsite_smooth_electro_ps_total_total_ha,
        "paw_onsite_smooth_electro_ae_ha"_a = e_paw_onsite_smooth_electro_ae_total_ha,
        "paw_psp_correction_candidate_ha"_a = e_paw_psp_correction_candidate_ha,
        "paw_onsite_ae_hartree_elec_ha"_a = e_paw_onsite_ae_hartree_elec_total_ha,
        "paw_onsite_ps_hartree_elec_ha"_a = e_paw_onsite_ps_hartree_elec_total_ha,
        "paw_onsite_hartree_elec_delta_ha"_a = e_paw_onsite_hartree_elec_delta_ha,
        "paw_onsite_nuclear_local_delta_ha"_a = e_paw_onsite_nuclear_local_delta_ha,
        "paw_onsite_channel_reconstruct_ha"_a = e_paw_onsite_channel_reconstruct_ha,
        "paw_onsite_channel_reconstruct_residual_ha"_a = e_paw_onsite_channel_reconstruct_residual_ha,
        "paw_onsite_hartree_split_residual_ha"_a = e_paw_onsite_hartree_split_residual_ha,
        "paw_onsite_ebar_compensation_ha"_a = e_paw_onsite_ebar_compensation_total_ha,
        "paw_onsite_hartree_comp_self_ha"_a = e_paw_onsite_hartree_comp_self_total_ha,
        "paw_onsite_hartree_comp_cross_ha"_a = e_paw_onsite_hartree_comp_cross_total_ha,
        "paw_onsite_hartree_comp_total_ha"_a = e_paw_onsite_hartree_comp_total_ha,
        "paw_onsite_hartree_comp_decomp_residual_sum_ha"_a =
            e_paw_onsite_hartree_comp_decomp_residual_sum_ha,
        "paw_onsite_hartree_comp_decomp_residual_max_ha"_a =
            e_paw_onsite_hartree_comp_decomp_residual_max_ha,
        "paw_onsite_ae_xc_ha"_a = *paw_last_onsite_ae_xc_ha,
        "paw_onsite_ps_xc_ha"_a = *paw_last_onsite_ps_xc_ha,
        "paw_onsite_comp_charge_total"_a = e_paw_onsite_comp_charge_total,
        "paw_onsite_comp_charge_minus_q_total"_a = e_paw_onsite_comp_charge_minus_q_total,
        "paw_onsite_rho_trace_raw_total"_a = paw_onsite_rho_trace_raw_total,
        "paw_onsite_rho_trace_with_ref_total"_a = paw_onsite_rho_trace_with_ref_total,
        "paw_onsite_q_contract_raw_total"_a = paw_onsite_q_contract_raw_total,
        "paw_onsite_q_contract_with_ref_total"_a = paw_onsite_q_contract_with_ref_total,
        "paw_exact_hartree_elec_delta_total_ha"_a = paw_exact_hartree_elec_delta_total_ha,
        "paw_exact_hartree_elec_base_delta_total_ha"_a =
            paw_exact_hartree_elec_base_delta_total_ha,
        "paw_runtime_hartree_matrix_contraction_raw_total_ha"_a =
            paw_runtime_hartree_matrix_contraction_raw_total_ha,
        "paw_runtime_hartree_matrix_contraction_with_ref_total_ha"_a =
            paw_runtime_hartree_matrix_contraction_with_ref_total_ha,
        "paw_runtime_hartree_matrix_half_contraction_raw_total_ha"_a =
            paw_runtime_hartree_matrix_half_contraction_raw_total_ha,
        "paw_runtime_hartree_matrix_half_contraction_with_ref_total_ha"_a =
            paw_runtime_hartree_matrix_half_contraction_with_ref_total_ha,
        "paw_runtime_hartree_scalar_lambda_q_total_ha"_a =
            paw_runtime_hartree_scalar_lambda_q_total_ha,
        "paw_runtime_nuclear_ae_matrix_contraction_total_ha"_a =
            paw_runtime_nuclear_ae_matrix_contraction_total_ha,
        "paw_runtime_local_ps_base_matrix_contraction_total_ha"_a =
            paw_runtime_local_ps_base_matrix_contraction_total_ha,
        "paw_runtime_local_ps_comp_matrix_contraction_total_ha"_a =
            paw_runtime_local_ps_comp_matrix_contraction_total_ha,
        "paw_runtime_local_ps_total_matrix_contraction_total_ha"_a =
            paw_runtime_local_ps_total_matrix_contraction_total_ha,
        "paw_runtime_hartree_ae_matrix_half_contraction_total_ha"_a =
            e_paw_runtime_hartree_ae_matrix_half_contraction_total_ha,
        "paw_runtime_hartree_ps_matrix_half_contraction_total_ha"_a =
            e_paw_runtime_hartree_ps_matrix_half_contraction_total_ha,
        "paw_runtime_hartree_delta_matrix_half_contraction_total_ha"_a =
            e_paw_runtime_hartree_delta_matrix_half_contraction_total_ha,
        "paw_runtime_hartree_matrix_available_atom_count"_a =
            paw_runtime_hartree_matrix_available_atom_count,
        "paw_runtime_hartree_matrix_available_for_all_atoms"_a =
            paw_runtime_hartree_matrix_available_atom_count == static_cast<int>(n_onsite_atoms),
        "paw_outcar_pscenc_like_ha"_a = e_paw_outcar_pscenc_like_ha,
        "paw_outcar_tewen_core_core_offset_ha"_a = e_paw_outcar_tewen_core_core_offset_ha,
        "paw_outcar_tewen_like_ha"_a = e_paw_outcar_tewen_like_ha,
        "paw_outcar_denc_like_ha"_a = e_paw_outcar_denc_like_ha,
        "paw_outcar_xcenc_like_ha"_a = e_paw_outcar_xcenc_like_ha,
        "paw_outcar_paw_dc_like_ha"_a = e_paw_outcar_paw_dc_like_ha,
        "paw_outcar_pscenc_residual_ha"_a = e_paw_outcar_pscenc_residual_ha,
        "paw_outcar_tewen_residual_ha"_a = e_paw_outcar_tewen_residual_ha,
        "paw_outcar_denc_residual_ha"_a = e_paw_outcar_denc_residual_ha,
        "paw_outcar_xcenc_residual_ha"_a = e_paw_outcar_xcenc_residual_ha,
        "paw_outcar_paw_dc_residual_ha"_a = e_paw_outcar_paw_dc_residual_ha,
        "paw_onsite_e1_delta_from_split_ha"_a = e_paw_onsite_e1_delta_from_split_ha,
        "paw_onsite_e1_delta_runtime_raw_ha"_a = e_paw_onsite_e1_delta_runtime_raw_ha,
        "paw_onsite_e1_delta_closure_abs_ha"_a = e_paw_onsite_e1_delta_closure_abs_ha,
        "paw_onsite_hartree_core_shift_ae_total_ha"_a = e_paw_onsite_hartree_core_shift_ae_total_ha,
        "paw_onsite_hartree_core_shift_ps_total_ha"_a = e_paw_onsite_hartree_core_shift_ps_total_ha,
        "paw_onsite_hartree_core_shift_delta_ha"_a = e_paw_onsite_hartree_core_shift_delta_ha,
        "paw_onsite_xc_core_shift_ae_total_ha"_a = e_paw_onsite_xc_core_shift_ae_total_ha,
        "paw_onsite_xc_core_shift_ps_total_ha"_a = e_paw_onsite_xc_core_shift_ps_total_ha,
        "paw_onsite_xc_core_shift_delta_ha"_a = e_paw_onsite_xc_core_shift_delta_ha,
        "paw_onsite_xc_core_shift_applied_ha"_a = e_paw_onsite_xc_core_shift_applied_ha,
        "paw_alpha_z_from_potcar_raw_ha"_a = e_paw_alpha_z_from_potcar_raw_ha,
        "paw_alpha_z_from_local_q0_raw_ha"_a = e_paw_alpha_z_from_local_q0_raw_ha,
        "paw_alpha_z_raw_ha"_a = e_paw_alpha_z_raw_ha,
        "paw_alpha_z_correction_ha"_a = e_paw_alpha_z_ha,
        "paw_alpha_z_raw_source"_a = paw_alpha_z_raw_source,
        "paw_eatom_sum_raw_ha"_a = e_paw_eatom_sum_raw_ha,
        "paw_eatom_sum_raw_ev"_a = e_paw_eatom_sum_raw_ev,
        "paw_kinetic_error_sum_raw_ha"_a = e_paw_kinetic_error_sum_raw_ha,
        "paw_kinetic_error_sum_raw_ev"_a = e_paw_kinetic_error_sum_raw_ev,
        "paw_eatom_sum_corrected_ha"_a = e_paw_eatom_sum_corrected_ha,
        "paw_eatom_sum_corrected_ev"_a = e_paw_eatom_sum_corrected_ev,
        "paw_kinetic_error_shift_ha"_a = e_paw_kinetic_error_shift_ha,
        "paw_eatom_shift_ha"_a = e_paw_eatom_shift_ha,
        "paw_onsite_minus_eatom_raw_ha"_a = e_paw_onsite_minus_eatom_raw_ha,
        "paw_onsite_minus_eatom_applied_ha"_a = e_paw_onsite_minus_eatom_applied_ha,
        "paw_onsite_plus_alpha_z_ha"_a = e_paw_onsite_plus_alpha_z_ha,
        "paw_onsite_double_counting_delta_ev"_a = e_paw_onsite_double_counting_delta_ev,
        "paw_onsite_double_counting_delta_legacy_ev"_a =
            e_paw_onsite_double_counting_delta_legacy_ha * materialdft::HA_TO_EV,
        "paw_onsite_correction_runtime_legacy_ha"_a =
            e_paw_onsite_correction_runtime_legacy_ha,
        "paw_onsite_kinetic_delta_ha"_a = e_paw_onsite_kinetic_delta_ha,
        "paw_onsite_xc_delta_ha"_a = e_paw_onsite_xc_delta_ha,
        "paw_onsite_nuclear_local_embedded_delta_ha"_a =
            e_paw_onsite_nuclear_local_embedded_delta_ha,
        "paw_onsite_per_atom_ha"_a = e_paw_onsite_per_atom_ha,
        "paw_eatom_sum_raw_per_atom_ha"_a = e_paw_eatom_sum_raw_per_atom_ha,
        "paw_kinetic_error_sum_raw_per_atom_ha"_a = e_paw_kinetic_error_sum_raw_per_atom_ha,
        "paw_eatom_sum_corrected_per_atom_ha"_a = e_paw_eatom_sum_corrected_per_atom_ha,
        "paw_onsite_minus_eatom_raw_per_atom_ha"_a = e_paw_onsite_minus_eatom_raw_per_atom_ha,
        "denc_like_ev"_a = e_denc_like_ev,
        "xcenc_like_ha"_a = e_xcenc_like_ha,
        "e_vxc_rho_unshifted_ha"_a = e_vxc_rho_unshifted_ha,
        "xcenc_unshifted_like_ha"_a = e_xcenc_unshifted_like_ha,
        "smooth_density_energy_components_available"_a = smooth_density_energy_components_available,
        "e_hartree_smooth_ev"_a = e_hartree_smooth_ev,
        "e_vh_rho_smooth_ev"_a = e_vh_rho_smooth_ev,
        "denc_smooth_like_ev"_a = e_denc_smooth_like_ev,
        "e_xc_smooth_ha"_a = e_xc_smooth_ha,
        "e_vxc_rho_smooth_ha"_a = e_vxc_rho_smooth_ha,
        "xcenc_smooth_like_ha"_a = e_xcenc_smooth_like_ha,
        "denc_aug_delta_ha"_a = e_denc_aug_delta_ev,
        "xcenc_aug_delta_ha"_a = e_xcenc_aug_delta_ha,
        "e_vh_rho_ev"_a = e_vh_rho_ev,
        "e_vxc_rho_ha"_a = e_vxc_rho_ha,
        "paw_outcar_denc_smooth_like_ha"_a = e_paw_outcar_denc_smooth_like_ha,
        "paw_outcar_denc_smooth_residual_ha"_a = e_paw_outcar_denc_smooth_residual_ha,
        "paw_radial_onsite_core_mode"_a = paw_options.paw_radial_onsite_core_mode,
        "paw_radial_onsite_core_density_mode"_a = paw_options.paw_radial_onsite_core_density_mode,
        "paw_onsite_nuclear_local_reference_normalization_mode"_a =
            paw_options.paw_onsite_nuclear_local_reference_normalization_mode,
        "paw_onsite_nuclear_local_reference_runtime_scaling_enabled"_a =
            paw_options.paw_onsite_nuclear_local_reference_runtime_scaling_enabled,
        "paw_bookkeeping_correction_ha"_a = e_paw_bookkeeping_correction_ha,
        "paw_atom_veff_stddev_last"_a = *paw_last_atom_veff_stddev,
        "paw_aug_matrix_charge_last"_a = *paw_last_aug_matrix_charge,
        "paw_aug_profile_charge_last"_a = *paw_last_aug_profile_charge,
        "paw_aug_charge_closure_abs_last"_a = *paw_last_aug_charge_closure_abs,
        "paw_one_center_symmetry_operation_count"_a =
            *paw_last_one_center_symmetry_operation_count,
        "paw_one_center_symmetry_applied"_a =
            *paw_last_one_center_symmetry_operation_count > 1,
        "paw_one_center_symmetry_max_delta"_a =
            *paw_last_one_center_symmetry_max_delta,
        "eigvec_norm2_head"_a = eigvec_norm_head,
        "eigenvalues_head_ha"_a = eig_head,
        "occupations_head"_a = occ_head);
    py::list paw_onsite_hamiltonian_update_history;
    for (double value : scf.paw_onsite_hamiltonian_update_history_abs_max) {
      paw_onsite_hamiltonian_update_history.append(value);
    }
    py::list paw_overlap_residual_history;
    for (double value : scf.paw_overlap_residual_history) {
      paw_overlap_residual_history.append(value);
    }
    py::list paw_overlap_snorm_weighted_delta_history;
    for (double value : scf.paw_overlap_snorm_weighted_delta_history) {
      paw_overlap_snorm_weighted_delta_history.append(value);
    }
    py::list paw_overlap_snorm_max_abs_minus_one_history;
    for (double value : scf.paw_overlap_snorm_max_abs_minus_one_history) {
      paw_overlap_snorm_max_abs_minus_one_history.append(value);
    }
    py::list paw_overlap_snorm_minus_euclid_max_abs_history;
    for (double value : scf.paw_overlap_snorm_minus_euclid_max_abs_history) {
      paw_overlap_snorm_minus_euclid_max_abs_history.append(value);
    }
    py::list paw_rho_aug_integral_history;
    for (double value : scf.paw_rho_aug_integral_history) {
      paw_rho_aug_integral_history.append(value);
    }
    py::list paw_onsite_hamiltonian_trace_d0_by_species;
    for (double value : *paw_last_dij_trace_d0_by_species) {
      paw_onsite_hamiltonian_trace_d0_by_species.append(value);
    }
    py::list paw_onsite_hamiltonian_trace_runtime_by_species;
    for (double value : *paw_last_dij_trace_runtime_by_species) {
      paw_onsite_hamiltonian_trace_runtime_by_species.append(value);
    }
    py::list paw_onsite_hamiltonian_trace_delta_by_species;
    for (double value : *paw_last_dij_trace_delta_by_species) {
      paw_onsite_hamiltonian_trace_delta_by_species.append(value);
    }
    py::list paw_onsite_hamiltonian_frob_delta_by_species;
    for (double value : *paw_last_dij_frob_delta_by_species) {
      paw_onsite_hamiltonian_frob_delta_by_species.append(value);
    }
    py::list paw_onsite_hamiltonian_trace_runtime_history;
    for (double value : *paw_last_dij_trace_runtime_history) {
      paw_onsite_hamiltonian_trace_runtime_history.append(value);
    }
    py::list paw_onsite_hamiltonian_trace_delta_history;
    for (double value : *paw_last_dij_trace_delta_history) {
      paw_onsite_hamiltonian_trace_delta_history.append(value);
    }
    py::list paw_onsite_hamiltonian_frob_delta_history;
    for (double value : *paw_last_dij_frob_delta_history) {
      paw_onsite_hamiltonian_frob_delta_history.append(value);
    }
    py::list paw_onsite_hamiltonian_abs_max_delta_history;
    for (double value : *paw_last_dij_abs_max_delta_history) {
      paw_onsite_hamiltonian_abs_max_delta_history.append(value);
    }
    py::list paw_onsite_energy_history;
    for (double value : scf.paw_onsite_energy_history_ha) {
      paw_onsite_energy_history.append(value);
    }
    py::list paw_overlap_fallback_iters;
    for (int iter : scf.paw_overlap_fallback_event_iterations) {
      paw_overlap_fallback_iters.append(iter);
    }
    py::dict scf_diag = py::cast<py::dict>(diagnostics["scf"]);
    scf_diag["paw_onsite_hamiltonian_update_history_abs_max"] = paw_onsite_hamiltonian_update_history;
    scf_diag["paw_overlap_residual_history"] = paw_overlap_residual_history;
    scf_diag["paw_overlap_snorm_weighted_delta_history"] = paw_overlap_snorm_weighted_delta_history;
    scf_diag["paw_overlap_snorm_max_abs_minus_one_history"] = paw_overlap_snorm_max_abs_minus_one_history;
    scf_diag["paw_overlap_snorm_minus_euclid_max_abs_history"] =
        paw_overlap_snorm_minus_euclid_max_abs_history;
    scf_diag["paw_rho_aug_integral_history"] = paw_rho_aug_integral_history;
    scf_diag["paw_onsite_hamiltonian_trace_d0_by_species_ha"] = paw_onsite_hamiltonian_trace_d0_by_species;
    scf_diag["paw_onsite_hamiltonian_trace_runtime_by_species_ha"] = paw_onsite_hamiltonian_trace_runtime_by_species;
    scf_diag["paw_onsite_hamiltonian_trace_delta_by_species_ha"] = paw_onsite_hamiltonian_trace_delta_by_species;
    scf_diag["paw_onsite_hamiltonian_frob_delta_by_species_ha"] = paw_onsite_hamiltonian_frob_delta_by_species;
    scf_diag["paw_onsite_hamiltonian_trace_runtime_history_ha"] = paw_onsite_hamiltonian_trace_runtime_history;
    scf_diag["paw_onsite_hamiltonian_trace_delta_history_ha"] = paw_onsite_hamiltonian_trace_delta_history;
    scf_diag["paw_onsite_hamiltonian_frob_delta_history_ha"] = paw_onsite_hamiltonian_frob_delta_history;
    scf_diag["paw_onsite_hamiltonian_abs_max_delta_history_ha"] = paw_onsite_hamiltonian_abs_max_delta_history;
    scf_diag["paw_onsite_energy_history_ha"] = paw_onsite_energy_history;
    scf_diag["paw_overlap_fallback_event_iterations"] = paw_overlap_fallback_iters;
    diagnostics["scf"] = scf_diag;
    diagnostics["ionic"] = py::dict("available"_a = false, "reason"_a = "mode_is_static");
    if (stress_available) {
      diagnostics["stress"] = py::dict(
          "available"_a = true,
          "method"_a = (stress_fd_use_pulay
              ? "finite_difference_component_decomposition_with_pulay"
              : "finite_difference_component_decomposition_no_pulay"),
          "total_method"_a = (paw_stress_total_full_energy_override_applied
              ? (stress_fd_use_pulay
                  ? "full_e_total_path1_no_pulay_plus_bounded_pulay"
                  : "full_e_total_path1_finite_difference")
              : "component_decomposition_total"),
          "total_override_applied"_a = paw_stress_total_full_energy_override_applied,
          "strain_delta"_a = 1e-3,
          "pulay_enabled"_a = stress_fd_use_pulay,
          "pulay_from_ecut_ratio"_a = (stress_fd_use_pulay ? 1.01 : 1.0),
          "pstress_kbar"_a = pstress_kbar,
          "ewald_component_available"_a = true,
          "nonlocal_component_available"_a = stress_nl_available,
          "nonlocal_component_method"_a = "fd_component_plus_analytic_gamma_crosscheck");
    } else {
      diagnostics["stress"] = py::dict(
          "available"_a = false,
          "reason"_a = (compute_stress ? "requested_but_failed" : "not_implemented"));
    }
    diagnostics["errors"] = py::list();


  return ModuleStaticOutputPayload{output, diagnostics};
}

}  // namespace materialdft
