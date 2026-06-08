#include "paw_runtime_options.h"

#include "module_case_input.h"
#include "module_output_io.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

#include <pybind11/stl.h>

namespace materialdft {

std::optional<py::dict> parse_paw_runtime_options(
    const py::dict& request,
    py::dict& run_meta,
    bool paw_mode,
    int ispin,
    PawRuntimeOptions* options
) {
  if (options == nullptr) {
    throw std::invalid_argument("parse_paw_runtime_options: null options pointer");
  }
  bool& paw_runtime_experimental = options->paw_runtime_experimental;
  bool& paw_enable_dij_update = options->paw_enable_dij_update;
  bool& paw_enable_augmentation = options->paw_enable_augmentation;
  bool& paw_initial_reference_seed = options->paw_initial_reference_seed;
  bool& paw_one_center_symmetrize_density_matrix = options->paw_one_center_symmetrize_density_matrix;
  bool& paw_onsite_hamiltonian_add_one_center_correction = options->paw_onsite_hamiltonian_add_one_center_correction;
  bool& paw_onsite_hamiltonian_add_one_center_correction_explicit = options->paw_onsite_hamiltonian_add_one_center_correction_explicit;
  std::string& paw_onsite_hamiltonian_one_center_term_mode = options->paw_onsite_hamiltonian_one_center_term_mode;
  bool& paw_onsite_hamiltonian_one_center_term_mode_explicit = options->paw_onsite_hamiltonian_one_center_term_mode_explicit;
  bool& paw_enable_onsite_correction = options->paw_enable_onsite_correction;
  double& paw_onsite_reference_occupancy_scale = options->paw_onsite_reference_occupancy_scale;
  bool& paw_onsite_reference_occupancy_auto = options->paw_onsite_reference_occupancy_auto;
  double& paw_onsite_reference_occupancy_auto_max = options->paw_onsite_reference_occupancy_auto_max;
  bool& paw_onsite_reference_occupancy_auto_explicit = options->paw_onsite_reference_occupancy_auto_explicit;
  bool& paw_onsite_reference_occupancy_scale_explicit = options->paw_onsite_reference_occupancy_scale_explicit;
  bool& paw_use_radial_onsite_energy_model = options->paw_use_radial_onsite_energy_model;
  bool& paw_xc_potential_zero_mean_by_density = options->paw_xc_potential_zero_mean_by_density;
  std::string& paw_radial_onsite_core_mode = options->paw_radial_onsite_core_mode;
  std::string& paw_radial_onsite_core_density_mode = options->paw_radial_onsite_core_density_mode;
  bool& paw_radial_onsite_hartree_include_core_ae = options->paw_radial_onsite_hartree_include_core_ae;
  bool& paw_radial_onsite_hartree_include_core_ps = options->paw_radial_onsite_hartree_include_core_ps;
  bool& paw_radial_onsite_hartree_ps_use_ae_core = options->paw_radial_onsite_hartree_ps_use_ae_core;
  bool& paw_radial_onsite_hartree_ps_use_ae_core_explicit = options->paw_radial_onsite_hartree_ps_use_ae_core_explicit;
  bool& paw_enable_overlap = options->paw_enable_overlap;
  double& paw_overlap_residual_fallback_threshold = options->paw_overlap_residual_fallback_threshold;
  bool& paw_force_fd_on_overlap_fallback = options->paw_force_fd_on_overlap_fallback;
  double& paw_force_fd_projector_overlap_threshold = options->paw_force_fd_projector_overlap_threshold;
  bool& force_fd_local_only_protection_mode = options->force_fd_local_only_protection_mode;
  bool& energy_probe_only = options->energy_probe_only;
  bool& paw_force_ispin1_profile = options->paw_force_ispin1_profile;
  bool& paw_runtime_magnetic_tag = options->paw_runtime_magnetic_tag;
  bool& paw_auto_disable_onsite_for_forced_ispin1_magnetic = options->paw_auto_disable_onsite_for_forced_ispin1_magnetic;
  bool& paw_apply_alpha_z_correction = options->paw_apply_alpha_z_correction;
  bool& paw_apply_eatom_reference_shift = options->paw_apply_eatom_reference_shift;
  bool& paw_apply_onsite_xc_core_shift_correction = options->paw_apply_onsite_xc_core_shift_correction;
  std::string& paw_pawaedc_core_xc_shift_source = options->paw_pawaedc_core_xc_shift_source;
  bool& paw_apply_onsite_nuclear_local_terms = options->paw_apply_onsite_nuclear_local_terms;
  bool& paw_apply_onsite_ebar_compensation_term = options->paw_apply_onsite_ebar_compensation_term;
  bool& paw_apply_onsite_ebar_compensation_term_explicit = options->paw_apply_onsite_ebar_compensation_term_explicit;
  bool& paw_onsite_hamiltonian_use_runtime_hartree_matrix = options->paw_onsite_hamiltonian_use_runtime_hartree_matrix;
  bool& paw_radial_onsite_local_subtract_z_over_r = options->paw_radial_onsite_local_subtract_z_over_r;
  double& paw_potcar_energy_scale_to_ha = options->paw_potcar_energy_scale_to_ha;
  bool& paw_potcar_local_divide_by_r = options->paw_potcar_local_divide_by_r;
  bool& paw_potcar_projector_divide_by_r = options->paw_potcar_projector_divide_by_r;
  double& paw_onsite_nuclear_local_reference_subtraction_scale = options->paw_onsite_nuclear_local_reference_subtraction_scale;
  std::string& paw_onsite_nuclear_local_reference_normalization_mode = options->paw_onsite_nuclear_local_reference_normalization_mode;
  bool& paw_onsite_nuclear_local_reference_runtime_scaling_enabled = options->paw_onsite_nuclear_local_reference_runtime_scaling_enabled;
  bool& paw_onsite_nuclear_local_reference_subtraction_scale_explicit = options->paw_onsite_nuclear_local_reference_subtraction_scale_explicit;
  std::filesystem::path& source_case_dir = options->source_case_dir;
  bool& has_source_case_dir = options->has_source_case_dir;
  std::filesystem::path& debug_core_dump_dir = options->debug_core_dump_dir;
  bool& debug_core_dump_enabled = options->debug_core_dump_enabled;
  bool& debug_core_dump_dir_explicit = options->debug_core_dump_dir_explicit;
  bool& paw_enable_onsite_correction_requested = options->paw_enable_onsite_correction_requested;
  bool& paw_onsite_auto_disabled_for_forced_ispin1_magnetic = options->paw_onsite_auto_disabled_for_forced_ispin1_magnetic;

if (paw_mode && request.contains("runtime_policy") && py::isinstance<py::dict>(request["runtime_policy"])) {
  const py::dict runtime_policy = py::cast<py::dict>(request["runtime_policy"]);
  if (runtime_policy.contains("source_case_dir") && py::isinstance<py::str>(runtime_policy["source_case_dir"])) {
    source_case_dir = std::filesystem::path(py::cast<std::string>(runtime_policy["source_case_dir"]));
    has_source_case_dir = !source_case_dir.empty();
  }
  if (runtime_policy.contains("debug_core_dump_dir")) {
    debug_core_dump_dir_explicit = true;
    if (!py::isinstance<py::str>(runtime_policy["debug_core_dump_dir"])) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.debug_core_dump_dir must be a string path",
          run_meta,
          "other",
          0);
    }
    debug_core_dump_dir = std::filesystem::path(
        py::cast<std::string>(runtime_policy["debug_core_dump_dir"]));
    debug_core_dump_enabled = !debug_core_dump_dir.empty();
  }
  if (runtime_policy.contains("paw_runtime_experimental")) {
    if (!py::isinstance<py::bool_>(runtime_policy["paw_runtime_experimental"])) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_runtime_experimental must be a boolean",
          run_meta,
          "other",
          0);
    }
    paw_runtime_experimental = py::cast<bool>(runtime_policy["paw_runtime_experimental"]);
  }
  auto parse_bool_flag = [&](const char* key, bool* dst) -> bool {
    if (!runtime_policy.contains(key)) {
      return true;
    }
    if (!py::isinstance<py::bool_>(runtime_policy[key])) {
      return false;
    }
    *dst = py::cast<bool>(runtime_policy[key]);
    return true;
  };
  if (!parse_bool_flag("paw_enable_dij_update", &paw_enable_dij_update)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_enable_dij_update must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag("paw_enable_augmentation", &paw_enable_augmentation)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_enable_augmentation must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag("paw_initial_reference_seed", &paw_initial_reference_seed)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_initial_reference_seed must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag(
          "paw_one_center_symmetrize_density_matrix",
          &paw_one_center_symmetrize_density_matrix)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_one_center_symmetrize_density_matrix must be a boolean",
        run_meta,
        "other",
        0);
  }
  paw_onsite_hamiltonian_add_one_center_correction_explicit =
      runtime_policy.contains("paw_onsite_hamiltonian_add_one_center_correction");
  if (!parse_bool_flag(
          "paw_onsite_hamiltonian_add_one_center_correction",
          &paw_onsite_hamiltonian_add_one_center_correction)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_onsite_hamiltonian_add_one_center_correction must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (runtime_policy.contains("paw_onsite_hamiltonian_one_center_term_mode")) {
    paw_onsite_hamiltonian_one_center_term_mode_explicit = true;
    if (!py::isinstance<py::str>(runtime_policy["paw_onsite_hamiltonian_one_center_term_mode"])) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_onsite_hamiltonian_one_center_term_mode must be a string",
          run_meta,
          "other",
          0);
    }
    paw_onsite_hamiltonian_one_center_term_mode =
        py::cast<std::string>(runtime_policy["paw_onsite_hamiltonian_one_center_term_mode"]);
    if (paw_onsite_hamiltonian_one_center_term_mode != "off"
        && paw_onsite_hamiltonian_one_center_term_mode != "full"
        && paw_onsite_hamiltonian_one_center_term_mode != "delta_t_only"
        && paw_onsite_hamiltonian_one_center_term_mode != "lambda_q_only") {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_onsite_hamiltonian_one_center_term_mode must be one of "
          "'off', 'full', 'delta_t_only', 'lambda_q_only'",
          run_meta,
          "other",
          0);
    }
  } else if (paw_onsite_hamiltonian_add_one_center_correction_explicit) {
    paw_onsite_hamiltonian_one_center_term_mode =
        paw_onsite_hamiltonian_add_one_center_correction ? "full" : "off";
  } else {
    paw_onsite_hamiltonian_one_center_term_mode = "lambda_q_only";
  }
  if (!parse_bool_flag("paw_enable_onsite_correction", &paw_enable_onsite_correction)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_enable_onsite_correction must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag(
          "paw_use_radial_onsite_energy_model",
          &paw_use_radial_onsite_energy_model)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_use_radial_onsite_energy_model must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag(
          "paw_xc_potential_zero_mean_by_density",
          &paw_xc_potential_zero_mean_by_density)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_xc_potential_zero_mean_by_density must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (runtime_policy.contains("paw_radial_onsite_core_mode")) {
    if (!py::isinstance<py::str>(runtime_policy["paw_radial_onsite_core_mode"])) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_radial_onsite_core_mode must be one of none|xc_only|hartree_only|hartree_and_xc",
          run_meta,
          "other",
          0);
    }
    const std::string core_mode =
        to_ascii_lower(py::cast<std::string>(runtime_policy["paw_radial_onsite_core_mode"]));
    if (core_mode != "none"
        && core_mode != "xc_only"
        && core_mode != "hartree_only"
        && core_mode != "hartree_and_xc") {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_radial_onsite_core_mode must be one of none|xc_only|hartree_only|hartree_and_xc",
          run_meta,
          "other",
          0);
    }
    paw_radial_onsite_core_mode = core_mode;
  }
  if (runtime_policy.contains("paw_radial_onsite_core_density_mode")) {
    if (!py::isinstance<py::str>(runtime_policy["paw_radial_onsite_core_density_mode"])) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_radial_onsite_core_density_mode must be one of rho|fourpi_r2_rho|y00_r2_rho|y00_r2_rho_ang",
          run_meta,
          "other",
          0);
    }
    const std::string density_mode = to_ascii_lower(
        py::cast<std::string>(runtime_policy["paw_radial_onsite_core_density_mode"]));
    if (density_mode != "rho" && density_mode != "fourpi_r2_rho"
        && density_mode != "y00_r2_rho"
        && density_mode != "y00_r2_rho_ang") {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_radial_onsite_core_density_mode must be one of rho|fourpi_r2_rho|y00_r2_rho|y00_r2_rho_ang",
          run_meta,
          "other",
          0);
    }
    paw_radial_onsite_core_density_mode = density_mode;
  }
  if (runtime_policy.contains("paw_pawaedc_core_xc_shift_source")) {
    if (!py::isinstance<py::str>(runtime_policy["paw_pawaedc_core_xc_shift_source"])) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_pawaedc_core_xc_shift_source must be one of runtime_core_xc|potcar_dexc|none",
          run_meta,
          "other",
          0);
    }
    const std::string shift_source = to_ascii_lower(
        py::cast<std::string>(runtime_policy["paw_pawaedc_core_xc_shift_source"]));
    if (shift_source != "runtime_core_xc"
        && shift_source != "potcar_dexc"
        && shift_source != "none") {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_pawaedc_core_xc_shift_source must be one of runtime_core_xc|potcar_dexc|none",
          run_meta,
          "other",
          0);
    }
    paw_pawaedc_core_xc_shift_source = shift_source;
  }
  if (!parse_bool_flag(
          "paw_radial_onsite_hartree_include_core_ae",
          &paw_radial_onsite_hartree_include_core_ae)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_radial_onsite_hartree_include_core_ae must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag(
          "paw_radial_onsite_hartree_include_core_ps",
          &paw_radial_onsite_hartree_include_core_ps)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_radial_onsite_hartree_include_core_ps must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (runtime_policy.contains("paw_radial_onsite_hartree_ps_use_ae_core")) {
    paw_radial_onsite_hartree_ps_use_ae_core_explicit = true;
    if (!py::isinstance<py::bool_>(runtime_policy["paw_radial_onsite_hartree_ps_use_ae_core"])) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_radial_onsite_hartree_ps_use_ae_core must be a boolean",
          run_meta,
          "other",
          0);
    }
    paw_radial_onsite_hartree_ps_use_ae_core =
        py::cast<bool>(runtime_policy["paw_radial_onsite_hartree_ps_use_ae_core"]);
  }
  if (runtime_policy.contains("paw_onsite_reference_occupancy_scale")) {
    paw_onsite_reference_occupancy_scale_explicit = true;
    const py::handle raw = runtime_policy["paw_onsite_reference_occupancy_scale"];
    if (!(py::isinstance<py::int_>(raw) || py::isinstance<py::float_>(raw))) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_onsite_reference_occupancy_scale must be a finite number",
          run_meta,
          "other",
          0);
    }
    paw_onsite_reference_occupancy_scale = py::cast<double>(raw);
    if (!std::isfinite(paw_onsite_reference_occupancy_scale)) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_onsite_reference_occupancy_scale must be a finite number",
          run_meta,
          "other",
          0);
    }
  }
  if (runtime_policy.contains("paw_onsite_reference_occupancy_auto")) {
    paw_onsite_reference_occupancy_auto_explicit = true;
    if (!py::isinstance<py::bool_>(runtime_policy["paw_onsite_reference_occupancy_auto"])) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_onsite_reference_occupancy_auto must be a boolean",
          run_meta,
          "other",
          0);
    }
    paw_onsite_reference_occupancy_auto =
        py::cast<bool>(runtime_policy["paw_onsite_reference_occupancy_auto"]);
  }
  if (runtime_policy.contains("paw_onsite_reference_occupancy_auto_max")) {
    const py::handle raw = runtime_policy["paw_onsite_reference_occupancy_auto_max"];
    if (!(py::isinstance<py::int_>(raw) || py::isinstance<py::float_>(raw))) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_onsite_reference_occupancy_auto_max must be a finite non-negative number",
          run_meta,
          "other",
          0);
    }
    paw_onsite_reference_occupancy_auto_max = py::cast<double>(raw);
    if (!std::isfinite(paw_onsite_reference_occupancy_auto_max)
        || paw_onsite_reference_occupancy_auto_max < 0.0) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_onsite_reference_occupancy_auto_max must be a finite non-negative number",
          run_meta,
          "other",
          0);
    }
  }
  if (!parse_bool_flag("paw_enable_overlap", &paw_enable_overlap)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_enable_overlap must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag("energy_probe_only", &energy_probe_only)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.energy_probe_only must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag(
          "paw_auto_disable_onsite_for_forced_ispin1_magnetic",
          &paw_auto_disable_onsite_for_forced_ispin1_magnetic)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_auto_disable_onsite_for_forced_ispin1_magnetic must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag("paw_apply_alpha_z_correction", &paw_apply_alpha_z_correction)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_apply_alpha_z_correction must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag("paw_apply_eatom_reference_shift", &paw_apply_eatom_reference_shift)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_apply_eatom_reference_shift must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag(
          "paw_apply_onsite_xc_core_shift_correction",
          &paw_apply_onsite_xc_core_shift_correction)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_apply_onsite_xc_core_shift_correction must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag(
          "paw_apply_onsite_nuclear_local_terms",
          &paw_apply_onsite_nuclear_local_terms)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_apply_onsite_nuclear_local_terms must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (runtime_policy.contains("paw_apply_onsite_ebar_compensation_term")) {
    if (!py::isinstance<py::bool_>(runtime_policy["paw_apply_onsite_ebar_compensation_term"])) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_apply_onsite_ebar_compensation_term must be a boolean",
          run_meta,
          "other",
          0);
    }
    paw_apply_onsite_ebar_compensation_term =
        py::cast<bool>(runtime_policy["paw_apply_onsite_ebar_compensation_term"]);
    paw_apply_onsite_ebar_compensation_term_explicit = true;
  }
  if (!parse_bool_flag(
          "paw_onsite_hamiltonian_use_runtime_hartree_matrix",
          &paw_onsite_hamiltonian_use_runtime_hartree_matrix)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_onsite_hamiltonian_use_runtime_hartree_matrix must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag(
          "paw_radial_onsite_local_subtract_z_over_r",
          &paw_radial_onsite_local_subtract_z_over_r)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_radial_onsite_local_subtract_z_over_r must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (runtime_policy.contains("paw_potcar_energy_scale_to_ha")) {
    const py::handle raw = runtime_policy["paw_potcar_energy_scale_to_ha"];
    if (!(py::isinstance<py::int_>(raw) || py::isinstance<py::float_>(raw))) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_potcar_energy_scale_to_ha must be a finite positive number",
          run_meta,
          "other",
          0);
    }
    paw_potcar_energy_scale_to_ha = py::cast<double>(raw);
    if (!std::isfinite(paw_potcar_energy_scale_to_ha)
        || paw_potcar_energy_scale_to_ha <= 0.0) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_potcar_energy_scale_to_ha must be a finite positive number",
          run_meta,
          "other",
          0);
    }
  }
  if (!parse_bool_flag(
          "paw_potcar_local_divide_by_r",
          &paw_potcar_local_divide_by_r)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_potcar_local_divide_by_r must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag(
          "paw_potcar_projector_divide_by_r",
          &paw_potcar_projector_divide_by_r)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_potcar_projector_divide_by_r must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (runtime_policy.contains("paw_onsite_nuclear_local_reference_subtraction_scale")) {
    paw_onsite_nuclear_local_reference_subtraction_scale_explicit = true;
    const py::handle raw =
        runtime_policy["paw_onsite_nuclear_local_reference_subtraction_scale"];
    if (!(py::isinstance<py::int_>(raw) || py::isinstance<py::float_>(raw))) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_onsite_nuclear_local_reference_subtraction_scale must be a finite number",
          run_meta,
          "other",
          0);
    }
    paw_onsite_nuclear_local_reference_subtraction_scale = py::cast<double>(raw);
    if (!std::isfinite(paw_onsite_nuclear_local_reference_subtraction_scale)) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_onsite_nuclear_local_reference_subtraction_scale must be a finite number",
          run_meta,
          "other",
          0);
    }
  }
  if (runtime_policy.contains("paw_onsite_nuclear_local_reference_normalization_mode")) {
    if (!py::isinstance<py::str>(
            runtime_policy["paw_onsite_nuclear_local_reference_normalization_mode"])) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_onsite_nuclear_local_reference_normalization_mode must be one of "
          "diag_abs_linear|diag_abs_sqrt|frobenius_lsq|frobenius_lsq_abs",
          run_meta,
          "other",
          0);
    }
    const std::string mode = to_ascii_lower(py::cast<std::string>(
        runtime_policy["paw_onsite_nuclear_local_reference_normalization_mode"]));
    if (mode != "diag_abs_linear"
        && mode != "diag_abs_sqrt"
        && mode != "frobenius_lsq"
        && mode != "frobenius_lsq_abs") {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_onsite_nuclear_local_reference_normalization_mode must be one of "
          "diag_abs_linear|diag_abs_sqrt|frobenius_lsq|frobenius_lsq_abs",
          run_meta,
          "other",
          0);
    }
    paw_onsite_nuclear_local_reference_normalization_mode = mode;
  }
  if (runtime_policy.contains("paw_overlap_residual_fallback_threshold")) {
    const py::handle raw = runtime_policy["paw_overlap_residual_fallback_threshold"];
    if (raw.is_none()) {
      paw_overlap_residual_fallback_threshold = 0.0;
    } else if (py::isinstance<py::int_>(raw) || py::isinstance<py::float_>(raw)) {
      paw_overlap_residual_fallback_threshold = py::cast<double>(raw);
      if (!std::isfinite(paw_overlap_residual_fallback_threshold)
          || paw_overlap_residual_fallback_threshold < 0.0) {
        return make_error_result(
            "INPUT_INVALID",
            "PREPARE",
            "runtime_policy.paw_overlap_residual_fallback_threshold must be a finite non-negative number",
            run_meta,
            "other",
            0);
      }
    } else {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_overlap_residual_fallback_threshold must be a finite non-negative number or null",
          run_meta,
          "other",
          0);
    }
  }
  if (!parse_bool_flag("paw_force_fd_on_overlap_fallback", &paw_force_fd_on_overlap_fallback)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.paw_force_fd_on_overlap_fallback must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (!parse_bool_flag(
          "force_fd_local_only_protection_mode",
          &force_fd_local_only_protection_mode)) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        "runtime_policy.force_fd_local_only_protection_mode must be a boolean",
        run_meta,
        "other",
        0);
  }
  if (runtime_policy.contains("paw_force_fd_projector_overlap_threshold")) {
    const py::handle raw = runtime_policy["paw_force_fd_projector_overlap_threshold"];
    if (raw.is_none()) {
      paw_force_fd_projector_overlap_threshold = 0.0;
    } else if (py::isinstance<py::int_>(raw) || py::isinstance<py::float_>(raw)) {
      paw_force_fd_projector_overlap_threshold = py::cast<double>(raw);
      if (!std::isfinite(paw_force_fd_projector_overlap_threshold)
          || paw_force_fd_projector_overlap_threshold < 0.0) {
        return make_error_result(
            "INPUT_INVALID",
            "PREPARE",
            "runtime_policy.paw_force_fd_projector_overlap_threshold must be a finite non-negative number",
            run_meta,
            "other",
            0);
      }
    } else {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "runtime_policy.paw_force_fd_projector_overlap_threshold must be a finite non-negative number or null",
          run_meta,
          "other",
          0);
    }
  }
  if (runtime_policy.contains("gate_profile")
      && py::isinstance<py::dict>(runtime_policy["gate_profile"])) {
    const py::dict gate_profile = py::cast<py::dict>(runtime_policy["gate_profile"]);
    if (gate_profile.contains("force_ispin1") && py::isinstance<py::bool_>(gate_profile["force_ispin1"])) {
      paw_force_ispin1_profile = py::cast<bool>(gate_profile["force_ispin1"]);
    }
  }
  if (runtime_policy.contains("tags") && py::isinstance<py::list>(runtime_policy["tags"])) {
    const py::list tags = py::cast<py::list>(runtime_policy["tags"]);
    for (py::handle raw_tag : tags) {
      if (!py::isinstance<py::str>(raw_tag)) {
        continue;
      }
      const std::string tag = to_ascii_lower(py::cast<std::string>(raw_tag));
      if (tag.find("magnetic") != std::string::npos) {
        paw_runtime_magnetic_tag = true;
        break;
      }
    }
  }
}
if (!debug_core_dump_enabled) {
  const char* debug_dump_env = std::getenv("MaterialDFT_DEBUG_CORE_DUMP_DIR");
  if (debug_dump_env != nullptr && debug_dump_env[0] != '\0') {
    debug_core_dump_dir = std::filesystem::path(debug_dump_env);
    debug_core_dump_enabled = !debug_core_dump_dir.empty();
  }
}
run_meta["debug_core_dump_enabled"] = debug_core_dump_enabled;
if (debug_core_dump_enabled) {
  run_meta["debug_core_dump_dir"] = debug_core_dump_dir.string();
  run_meta["debug_core_dump_dir_source"] =
      debug_core_dump_dir_explicit ? "runtime_policy" : "env";
} else {
  run_meta["debug_core_dump_dir_source"] = "disabled";
}
paw_enable_onsite_correction_requested = paw_enable_onsite_correction;
if (paw_onsite_reference_occupancy_scale_explicit) {
  // Fixed explicit scale takes precedence unless user explicitly re-enables auto mode.
  if (!paw_onsite_reference_occupancy_auto_explicit) {
    paw_onsite_reference_occupancy_auto = false;
  }
}
if (!paw_radial_onsite_hartree_ps_use_ae_core_explicit
    && paw_radial_onsite_core_mode == "hartree_and_xc") {
  // Cycle-6 default: PS-side Hartree core uses AE-derived proxy in coupled Hartree+XC mode.
  paw_radial_onsite_hartree_ps_use_ae_core = true;
}
if (!paw_onsite_nuclear_local_reference_subtraction_scale_explicit
    && paw_apply_onsite_nuclear_local_terms
    && paw_radial_onsite_core_mode == "hartree_and_xc") {
  // Cycle-7 default: activate one-center nuclear/local reference subtraction in coupled mode.
  paw_onsite_nuclear_local_reference_subtraction_scale = 1.0;
}
if (!paw_apply_onsite_ebar_compensation_term_explicit
    && paw_apply_onsite_nuclear_local_terms
    && paw_radial_onsite_core_mode == "hartree_and_xc") {
  // Cycle-12 default: include explicit compensation/background coupling in coupled mode.
  paw_apply_onsite_ebar_compensation_term = true;
}
paw_onsite_auto_disabled_for_forced_ispin1_magnetic =
    paw_auto_disable_onsite_for_forced_ispin1_magnetic
    && paw_enable_onsite_correction_requested
    && ispin == 1
    && paw_force_ispin1_profile
    && paw_runtime_magnetic_tag;
if (paw_onsite_auto_disabled_for_forced_ispin1_magnetic) {
  paw_enable_onsite_correction = false;
}


  return std::nullopt;
}

}  // namespace materialdft
