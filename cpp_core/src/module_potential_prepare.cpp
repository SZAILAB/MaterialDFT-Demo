#include "module_potential_prepare.h"

#include "module_output_io.h"
#include "module_potcar_io.h"
#include "paw_runtime.h"
#include "potcar_parser.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace materialdft {

std::optional<py::dict> prepare_case_potentials(
    const py::dict& request,
    py::dict& run_meta,
    const std::vector<std::string>& species_elements,
    bool paw_mode,
    double ecut_ev,
    const PawRuntimeOptions& paw_options,
    PreparedCasePotentials* out
) {
  if (out == nullptr) {
    throw std::invalid_argument("prepare_case_potentials: null output pointer");
  }
std::vector<materialdft::UpfPseudoData> pseudos;
pseudos.reserve(species_elements.size());
std::vector<materialdft::PotcarDataset> paw_datasets;
paw_datasets.reserve(species_elements.size());
py::dict projector_count_by_element;
py::dict paw_bridge_local_resample_by_element;
py::dict paw_bridge_projector_resample_count_by_element;
py::dict paw_bridge_local_grid_size_by_element;
py::dict paw_bridge_radial_grid_size_by_element;
py::dict paw_bridge_reciprocal_grid_size_by_element;
py::dict paw_bridge_reciprocal_q_step_ang_inv_by_element;
py::dict paw_bridge_reciprocal_q_step_bohr_inv_by_element;
py::dict paw_bridge_projector_radial_transform_scale_by_element;
py::dict paw_bridge_projector_diagnostics_by_element;
py::dict paw_bridge_local_source_rmax_bohr_by_element;
py::dict paw_bridge_local_had_leading_rmax_header_by_element;
py::dict paw_bridge_local_parse_mode_by_element;
bool paw_bridge_resample_any = false;

if (paw_mode) {
  run_meta["potential_mode"] = "PAW";
  run_meta["paw_runtime_experimental"] = paw_options.paw_runtime_experimental;
  run_meta["paw_enable_dij_update"] = paw_options.paw_enable_dij_update;
  run_meta["paw_enable_augmentation"] = paw_options.paw_enable_augmentation;
  run_meta["paw_initial_reference_seed"] = paw_options.paw_initial_reference_seed;
  run_meta["paw_onsite_hamiltonian_add_one_center_correction"] =
      paw_options.paw_onsite_hamiltonian_one_center_term_mode != "off";
  run_meta["paw_onsite_hamiltonian_one_center_term_mode"] = paw_options.paw_onsite_hamiltonian_one_center_term_mode;
  run_meta["paw_enable_onsite_correction_requested"] = paw_options.paw_enable_onsite_correction_requested;
  run_meta["paw_enable_onsite_correction"] = paw_options.paw_enable_onsite_correction;
  run_meta["paw_use_radial_onsite_energy_model"] = paw_options.paw_use_radial_onsite_energy_model;
  run_meta["paw_xc_potential_zero_mean_by_density"] = paw_options.paw_xc_potential_zero_mean_by_density;
  run_meta["paw_radial_onsite_core_mode"] = paw_options.paw_radial_onsite_core_mode;
  run_meta["paw_radial_onsite_core_density_mode"] = paw_options.paw_radial_onsite_core_density_mode;
  run_meta["paw_radial_onsite_hartree_include_core_ae"] =
      paw_options.paw_radial_onsite_hartree_include_core_ae;
  run_meta["paw_radial_onsite_hartree_include_core_ps"] =
      paw_options.paw_radial_onsite_hartree_include_core_ps;
  run_meta["paw_radial_onsite_hartree_ps_use_ae_core"] =
      paw_options.paw_radial_onsite_hartree_ps_use_ae_core;
  run_meta["paw_onsite_reference_occupancy_scale"] = paw_options.paw_onsite_reference_occupancy_scale;
  run_meta["paw_onsite_reference_occupancy_auto"] = paw_options.paw_onsite_reference_occupancy_auto;
  run_meta["paw_onsite_reference_occupancy_auto_max"] =
      paw_options.paw_onsite_reference_occupancy_auto_max;
  run_meta["paw_auto_disable_onsite_for_forced_ispin1_magnetic"] =
      paw_options.paw_auto_disable_onsite_for_forced_ispin1_magnetic;
  run_meta["paw_onsite_auto_disabled_for_forced_ispin1_magnetic"] =
      paw_options.paw_onsite_auto_disabled_for_forced_ispin1_magnetic;
  run_meta["paw_force_ispin1_profile"] = paw_options.paw_force_ispin1_profile;
  run_meta["paw_runtime_magnetic_tag"] = paw_options.paw_runtime_magnetic_tag;
  run_meta["paw_enable_overlap"] = paw_options.paw_enable_overlap;
  run_meta["paw_overlap_residual_fallback_threshold"] = paw_options.paw_overlap_residual_fallback_threshold;
  run_meta["paw_force_fd_on_overlap_fallback"] = paw_options.paw_force_fd_on_overlap_fallback;
  run_meta["paw_force_fd_projector_overlap_threshold"] = paw_options.paw_force_fd_projector_overlap_threshold;
  run_meta["paw_apply_alpha_z_correction"] = paw_options.paw_apply_alpha_z_correction;
  run_meta["paw_apply_eatom_reference_shift"] = paw_options.paw_apply_eatom_reference_shift;
  run_meta["paw_apply_onsite_xc_core_shift_correction"] =
      paw_options.paw_apply_onsite_xc_core_shift_correction;
  run_meta["paw_pawaedc_core_xc_shift_source"] = paw_options.paw_pawaedc_core_xc_shift_source;
  run_meta["paw_apply_onsite_nuclear_local_terms"] = paw_options.paw_apply_onsite_nuclear_local_terms;
  run_meta["paw_apply_onsite_ebar_compensation_term"] =
      paw_options.paw_apply_onsite_ebar_compensation_term;
  run_meta["paw_onsite_hamiltonian_use_runtime_hartree_matrix"] =
      paw_options.paw_onsite_hamiltonian_use_runtime_hartree_matrix;
  run_meta["paw_radial_onsite_local_subtract_z_over_r"] =
      paw_options.paw_radial_onsite_local_subtract_z_over_r;
  run_meta["paw_potcar_energy_scale_to_ha"] = paw_options.paw_potcar_energy_scale_to_ha;
  run_meta["paw_potcar_local_divide_by_r"] = paw_options.paw_potcar_local_divide_by_r;
  run_meta["paw_potcar_projector_divide_by_r"] = paw_options.paw_potcar_projector_divide_by_r;
  run_meta["paw_onsite_nuclear_local_reference_subtraction_scale"] =
      paw_options.paw_onsite_nuclear_local_reference_subtraction_scale;
  run_meta["paw_onsite_nuclear_local_reference_normalization_mode"] =
      paw_options.paw_onsite_nuclear_local_reference_normalization_mode;
  run_meta["paw_onsite_nuclear_local_reference_runtime_scaling_enabled"] =
      paw_options.paw_onsite_nuclear_local_reference_runtime_scaling_enabled;
  if (paw_options.has_source_case_dir) {
    run_meta["source_case_dir"] = paw_options.source_case_dir.string();
  }
  run_meta["paw_augmentation_profile_mode"] = "inactive";
  run_meta["paw_qij_profile_fallback_count"] = 0;
  run_meta["paw_potcar_bridge_mode"] = "upf_like_nonlocal_compatibility";
  run_meta["paw_potcar_bridge_one_center_source"] = "potcar_dataset_runtime";
  run_meta["paw_potcar_bridge_hamiltonian_projector_source"] = "potcar_reciprocal_block";
  run_meta["paw_potcar_bridge_reciprocal_q_step_bohr_inv"] =
      materialdft::POTCAR_PROJECTOR_RECIPROCAL_DQ_ANG_INV * materialdft::BOHR_TO_ANG;
  run_meta["paw_potcar_bridge_reciprocal_q_step_ang_inv"] =
      materialdft::POTCAR_PROJECTOR_RECIPROCAL_DQ_ANG_INV;
  run_meta["paw_potcar_bridge_reciprocal_q_step_source"] =
      "dataset_nonlocal_projector_qmax_or_fallback_0p2Ainv";
  py::dict potcar_by_element;
  py::dict paw_dataset_count_by_element;
  py::dict paw_titel_by_element;
  py::dict paw_zval_by_element;
  py::dict paw_pomass_by_element;
  py::dict paw_enmax_ev_by_element;
  py::dict paw_eatom_ev_by_element;
  py::dict paw_eatom_corrected_ev_by_element;
  py::dict paw_pscenc_ev_by_element;
  py::dict paw_dexc_ev_by_element;
  py::dict paw_has_kinetic_error_table_by_element;
  py::dict paw_kinetic_error_ndata_by_element;
  py::dict paw_kinetic_error_step_start_ev_by_element;
  py::dict paw_kinetic_error_step_factor_by_element;
  py::dict paw_kinetic_error_ev_by_element;
  py::dict paw_has_eatom_by_element;
  py::dict paw_has_pscenc_by_element;
  py::dict paw_has_dexc_by_element;
  py::dict paw_atomic_occupancies_count_by_element;
  int paw_lmdim_total = 0;
  int paw_irdmax = 0;
  std::vector<std::filesystem::path> potcar_paths;
  potcar_paths.reserve(species_elements.size());
  for (const auto& element : species_elements) {
    std::filesystem::path potcar_path;
    try {
      potcar_path = find_potcar_for_element(request, element);
    } catch (const std::exception& exc) {
      return make_error_result("POTENTIAL_MISSING", "PREPARE", exc.what(), run_meta, "other", 0);
    }
    try {
      const auto datasets = materialdft::parse_potcar(potcar_path.string());
      if (datasets.empty()) {
        return make_error_result(
            "POTENTIAL_MISSING",
            "PREPARE",
            "failed to parse POTCAR: no datasets found for element=" + element,
            run_meta,
            "other",
            0);
      }
      const auto& selected = select_potcar_dataset_for_element(datasets, element);
      const auto bridge_local_series = materialdft::prepare_potcar_local_potential_series(
          selected.local_potential,
          selected.radial_grid,
          "execute_case:prepare_potcar_bridge_local");
      const bool local_resample =
          bridge_local_series.values.size() != selected.radial_grid.size()
          || std::abs(bridge_local_series.r_max_bohr - selected.radial_grid.back()) > 1e-10;
      int projector_resample_count = 0;
      for (const auto& channel : selected.nonlocal_channels) {
        for (const auto& proj : channel.projector_real) {
          if (proj.size() != selected.radial_grid.size()) {
            ++projector_resample_count;
          }
        }
      }
      paw_bridge_local_resample_by_element[py::str(element)] = local_resample;
      paw_bridge_projector_resample_count_by_element[py::str(element)] = projector_resample_count;
      paw_bridge_local_grid_size_by_element[py::str(element)] =
          static_cast<int>(selected.local_potential.size());
      paw_bridge_radial_grid_size_by_element[py::str(element)] =
          static_cast<int>(selected.radial_grid.size());
      paw_bridge_local_source_rmax_bohr_by_element[py::str(element)] =
          bridge_local_series.r_max_bohr;
      paw_bridge_local_had_leading_rmax_header_by_element[py::str(element)] =
          bridge_local_series.had_leading_rmax_header;
      paw_bridge_local_parse_mode_by_element[py::str(element)] =
          bridge_local_series.parse_mode;
      paw_bridge_resample_any = paw_bridge_resample_any
          || local_resample
          || projector_resample_count > 0;
      materialdft::UpfPseudoData pseudo = materialdft::potcar_dataset_to_upf_like_pseudo(
          selected,
          element,
          &bridge_local_series,
          paw_options.paw_potcar_energy_scale_to_ha,
          paw_options.paw_potcar_projector_divide_by_r,
          paw_options.paw_potcar_local_divide_by_r);
      const double kinetic_error_ev = materialdft::interpolate_potcar_kinetic_error_ev(selected, ecut_ev);
      paw_dataset_count_by_element[py::str(element)] = static_cast<int>(datasets.size());
      paw_titel_by_element[py::str(element)] = selected.titel;
      paw_zval_by_element[py::str(element)] = selected.zval;
      paw_pomass_by_element[py::str(element)] = selected.mass_amu;
      paw_enmax_ev_by_element[py::str(element)] = selected.enmax_ev;
      paw_eatom_ev_by_element[py::str(element)] = selected.eatom_ev;
      paw_eatom_corrected_ev_by_element[py::str(element)] = selected.eatom_ev - kinetic_error_ev;
      paw_pscenc_ev_by_element[py::str(element)] = selected.pscenc_ev;
      paw_dexc_ev_by_element[py::str(element)] = selected.dexc_ev;
      paw_has_kinetic_error_table_by_element[py::str(element)] = selected.has_kinetic_error_table;
      paw_kinetic_error_ndata_by_element[py::str(element)] = selected.kinetic_error_ndata;
      paw_kinetic_error_step_start_ev_by_element[py::str(element)] =
          selected.kinetic_error_step_start_ev;
      paw_kinetic_error_step_factor_by_element[py::str(element)] =
          selected.kinetic_error_step_factor;
      paw_kinetic_error_ev_by_element[py::str(element)] = kinetic_error_ev;
      paw_has_eatom_by_element[py::str(element)] = selected.has_eatom;
      paw_has_pscenc_by_element[py::str(element)] = selected.has_pscenc;
      paw_has_dexc_by_element[py::str(element)] = selected.has_dexc;
      paw_atomic_occupancies_count_by_element[py::str(element)] =
          static_cast<int>(selected.atomic_occupancies.size());
      projector_count_by_element[py::str(element)] = pseudo.n_projectors;
      for (int l_value : pseudo.projector_l) {
        paw_lmdim_total += 2 * l_value + 1;
      }
      paw_irdmax = std::max(paw_irdmax, static_cast<int>(selected.augmentation_charges.size()));
      paw_bridge_reciprocal_grid_size_by_element[py::str(element)] =
          static_cast<int>(pseudo.projector_q_grid_bohr_inv.size());
      const double reciprocal_q_step_ang_inv =
          selected.nonlocal_projector_qmax_ang_inv > 0.0
              && !pseudo.projector_q_grid_bohr_inv.empty()
              ? selected.nonlocal_projector_qmax_ang_inv
                  / static_cast<double>(pseudo.projector_q_grid_bohr_inv.size())
              : materialdft::POTCAR_PROJECTOR_RECIPROCAL_DQ_ANG_INV;
      paw_bridge_reciprocal_q_step_ang_inv_by_element[py::str(element)] =
          reciprocal_q_step_ang_inv;
      paw_bridge_reciprocal_q_step_bohr_inv_by_element[py::str(element)] =
          reciprocal_q_step_ang_inv * materialdft::BOHR_TO_ANG;
      paw_bridge_projector_radial_transform_scale_by_element[py::str(element)] =
          pseudo.projector_radial_transform_scale;
      paw_bridge_projector_diagnostics_by_element[py::str(element)] =
          build_potcar_bridge_projector_diagnostics(pseudo);
      pseudos.push_back(std::move(pseudo));
      paw_datasets.push_back(selected);
    } catch (const std::exception& exc) {
      return make_error_result(
          "POTENTIAL_MISSING",
          "PREPARE",
          std::string("failed to parse POTCAR: ") + exc.what(),
          run_meta,
          "other",
          0);
    }
    potcar_by_element[py::str(element)] = potcar_path.string();
    potcar_paths.push_back(potcar_path);
  }
  run_meta["potcar_by_element"] = potcar_by_element;
  run_meta["paw_dataset_count_by_element"] = paw_dataset_count_by_element;
  run_meta["paw_titel_by_element"] = paw_titel_by_element;
  run_meta["paw_zval_by_element"] = paw_zval_by_element;
  run_meta["paw_pomass_by_element"] = paw_pomass_by_element;
  run_meta["paw_enmax_ev_by_element"] = paw_enmax_ev_by_element;
  run_meta["paw_eatom_ev_by_element"] = paw_eatom_ev_by_element;
  run_meta["paw_eatom_corrected_ev_by_element"] = paw_eatom_corrected_ev_by_element;
  run_meta["paw_pscenc_ev_by_element"] = paw_pscenc_ev_by_element;
  run_meta["paw_dexc_ev_by_element"] = paw_dexc_ev_by_element;
  run_meta["paw_has_kinetic_error_table_by_element"] = paw_has_kinetic_error_table_by_element;
  run_meta["paw_kinetic_error_ndata_by_element"] = paw_kinetic_error_ndata_by_element;
  run_meta["paw_kinetic_error_step_start_ev_by_element"] =
      paw_kinetic_error_step_start_ev_by_element;
  run_meta["paw_kinetic_error_step_factor_by_element"] =
      paw_kinetic_error_step_factor_by_element;
  run_meta["paw_kinetic_error_ev_by_element"] = paw_kinetic_error_ev_by_element;
  run_meta["paw_has_eatom_by_element"] = paw_has_eatom_by_element;
  run_meta["paw_has_pscenc_by_element"] = paw_has_pscenc_by_element;
  run_meta["paw_has_dexc_by_element"] = paw_has_dexc_by_element;
  run_meta["paw_atomic_occupancies_count_by_element"] = paw_atomic_occupancies_count_by_element;
  run_meta["paw_potcar_bridge_local_resample_by_element"] = paw_bridge_local_resample_by_element;
  run_meta["paw_potcar_bridge_projector_resample_count_by_element"] =
      paw_bridge_projector_resample_count_by_element;
  run_meta["paw_potcar_bridge_local_grid_size_by_element"] =
      paw_bridge_local_grid_size_by_element;
  run_meta["paw_potcar_bridge_radial_grid_size_by_element"] =
      paw_bridge_radial_grid_size_by_element;
  run_meta["paw_potcar_bridge_reciprocal_grid_size_by_element"] =
      paw_bridge_reciprocal_grid_size_by_element;
  run_meta["paw_potcar_bridge_reciprocal_q_step_ang_inv_by_element"] =
      paw_bridge_reciprocal_q_step_ang_inv_by_element;
  run_meta["paw_potcar_bridge_reciprocal_q_step_bohr_inv_by_element"] =
      paw_bridge_reciprocal_q_step_bohr_inv_by_element;
  run_meta["paw_potcar_bridge_projector_radial_transform_scale_by_element"] =
      paw_bridge_projector_radial_transform_scale_by_element;
  run_meta["paw_potcar_bridge_projector_diagnostics_by_element"] =
      paw_bridge_projector_diagnostics_by_element;
  run_meta["paw_potcar_bridge_local_source_rmax_bohr_by_element"] =
      paw_bridge_local_source_rmax_bohr_by_element;
  run_meta["paw_potcar_bridge_local_had_leading_rmax_header_by_element"] =
      paw_bridge_local_had_leading_rmax_header_by_element;
  run_meta["paw_potcar_bridge_local_parse_mode_by_element"] =
      paw_bridge_local_parse_mode_by_element;
  run_meta["paw_potcar_bridge_resample_any"] = paw_bridge_resample_any;
  run_meta["projector_count_by_element"] = projector_count_by_element;
  run_meta["lmdim"] = paw_lmdim_total;
  run_meta["irdmax"] = paw_irdmax;
  run_meta["n_species"] = static_cast<int>(species_elements.size());
  if (potcar_paths.size() == 1) {
    run_meta["potcar_path"] = potcar_paths[0].string();
  }
  run_meta["paw_runtime_mode"] = paw_options.paw_runtime_experimental
      ? "upf_like_from_potcar_experimental"
      : "upf_like_from_potcar";
} else {
  run_meta["potential_mode"] = "NC_PP";
  std::vector<std::filesystem::path> upf_paths;
  upf_paths.reserve(species_elements.size());
  py::dict upf_by_element;
  for (const auto& element : species_elements) {
    std::filesystem::path upf_path;
    try {
      upf_path = find_upf_for_element(request, element);
    } catch (const std::exception& exc) {
      return make_error_result("POTENTIAL_MISSING", "PREPARE", exc.what(), run_meta, "other", 0);
    }

    materialdft::UpfPseudoData pseudo;
    try {
      pseudo = materialdft::parse_upf_minimal(upf_path.string());
    } catch (const std::exception& exc) {
      return make_error_result(
          "POTENTIAL_MISSING",
          "PREPARE",
          std::string("failed to parse UPF: ") + exc.what(),
          run_meta,
          "other",
          0);
    }
    if (pseudo.element != element) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "UPF element mismatch: requested structure element does not match selected UPF",
          run_meta,
          "other",
          0);
    }
    upf_by_element[py::str(element)] = upf_path.string();
    projector_count_by_element[py::str(element)] = pseudo.n_projectors;
    upf_paths.push_back(upf_path);
    pseudos.push_back(std::move(pseudo));
  }
  run_meta["upf_by_element"] = upf_by_element;
  run_meta["projector_count_by_element"] = projector_count_by_element;
  run_meta["n_species"] = static_cast<int>(species_elements.size());
  if (upf_paths.size() == 1) {
    run_meta["upf_path"] = upf_paths[0].string();
  }
}

  out->pseudos = std::move(pseudos);
  out->paw_datasets = std::move(paw_datasets);
  return std::nullopt;
}

}  // namespace materialdft
