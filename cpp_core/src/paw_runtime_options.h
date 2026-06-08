#pragma once

#include <filesystem>
#include <string>

#include <pybind11/pybind11.h>

namespace materialdft {
namespace py = pybind11;

struct PawRuntimeOptions {
  bool paw_runtime_experimental = false;
  bool paw_enable_dij_update = true;
  bool paw_enable_augmentation = true;
  bool paw_initial_reference_seed = false;
  bool paw_one_center_symmetrize_density_matrix = true;
  bool paw_onsite_hamiltonian_add_one_center_correction = false;
  bool paw_onsite_hamiltonian_add_one_center_correction_explicit = false;
  std::string paw_onsite_hamiltonian_one_center_term_mode = "off";
  bool paw_onsite_hamiltonian_one_center_term_mode_explicit = false;
  bool paw_enable_onsite_correction = true;
  double paw_onsite_reference_occupancy_scale = 0.0;
  bool paw_onsite_reference_occupancy_auto = false;
  double paw_onsite_reference_occupancy_auto_max = 0.2;
  bool paw_onsite_reference_occupancy_auto_explicit = false;
  bool paw_onsite_reference_occupancy_scale_explicit = false;
  bool paw_use_radial_onsite_energy_model = false;
  bool paw_xc_potential_zero_mean_by_density = true;
  std::string paw_radial_onsite_core_mode = "xc_only";
  std::string paw_radial_onsite_core_density_mode = "rho";
  bool paw_radial_onsite_hartree_include_core_ae = true;
  bool paw_radial_onsite_hartree_include_core_ps = true;
  bool paw_radial_onsite_hartree_ps_use_ae_core = false;
  bool paw_radial_onsite_hartree_ps_use_ae_core_explicit = false;
  bool paw_enable_overlap = true;
  double paw_overlap_residual_fallback_threshold = 50.0;
  bool paw_force_fd_on_overlap_fallback = true;
  double paw_force_fd_projector_overlap_threshold = 110.0;
  bool force_fd_local_only_protection_mode = false;
  bool energy_probe_only = false;
  bool paw_force_ispin1_profile = false;
  bool paw_runtime_magnetic_tag = false;
  bool paw_auto_disable_onsite_for_forced_ispin1_magnetic = false;
  bool paw_apply_alpha_z_correction = true;
  bool paw_apply_eatom_reference_shift = true;
  bool paw_apply_onsite_xc_core_shift_correction = false;
  std::string paw_pawaedc_core_xc_shift_source = "runtime_core_xc";
  bool paw_apply_onsite_nuclear_local_terms = false;
  bool paw_apply_onsite_ebar_compensation_term = false;
  bool paw_apply_onsite_ebar_compensation_term_explicit = false;
  bool paw_onsite_hamiltonian_use_runtime_hartree_matrix = false;
  bool paw_radial_onsite_local_subtract_z_over_r = true;
  double paw_potcar_energy_scale_to_ha = 1.0;
  bool paw_potcar_local_divide_by_r = false;
  bool paw_potcar_projector_divide_by_r = false;
  double paw_onsite_nuclear_local_reference_subtraction_scale = 0.0;
  std::string paw_onsite_nuclear_local_reference_normalization_mode = "diag_abs_linear";
  bool paw_onsite_nuclear_local_reference_runtime_scaling_enabled = false;
  bool paw_onsite_nuclear_local_reference_subtraction_scale_explicit = false;
  std::filesystem::path source_case_dir = {};
  bool has_source_case_dir = false;
  std::filesystem::path debug_core_dump_dir = {};
  bool debug_core_dump_enabled = false;
  bool debug_core_dump_dir_explicit = false;
  bool paw_enable_onsite_correction_requested = true;
  bool paw_onsite_auto_disabled_for_forced_ispin1_magnetic = false;
};

std::optional<py::dict> parse_paw_runtime_options(
    const py::dict& request,
    py::dict& run_meta,
    bool paw_mode,
    int ispin,
    PawRuntimeOptions* options);

}  // namespace materialdft
