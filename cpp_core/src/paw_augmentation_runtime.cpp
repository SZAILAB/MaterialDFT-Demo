#include "paw_augmentation_runtime.h"

#include "paw_one_center.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace materialdft {
namespace {

std::vector<double> build_reference_projection_density_moments_for_static_base(
    const PawSpeciesRadialRuntimeData& species_data,
    const char* context) {
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  if (n_channels <= 0) {
    return {};
  }
  const auto reference_channels = expand_projector_matrix_to_channels(
      species_data.onsite_ref_rho_ij,
      species_data,
      context);
  std::vector<double> reference_flat(static_cast<std::size_t>(n_channels * n_channels), 0.0);
  for (int c = 0; c < n_channels; ++c) {
    for (int cp = 0; cp < n_channels; ++cp) {
      reference_flat[static_cast<std::size_t>(c * n_channels + cp)] =
          reference_channels[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)];
    }
  }
  return build_projection_density_moments_from_matrix(
      species_data,
      reference_flat,
      context);
}

std::vector<std::vector<double>> build_static_nonlocal_base_matrix(
    const std::vector<std::vector<double>>& setup_nonlocal_matrix,
    const PawSpeciesRadialRuntimeData& species_data,
    const std::string& xc_functional) {
  const int nproj = static_cast<int>(setup_nonlocal_matrix.size());
  auto static_base = setup_nonlocal_matrix;
  if (nproj <= 0 || species_data.channel_to_projector.empty()) {
    return static_base;
  }
  const auto reference_moments = build_reference_projection_density_moments_for_static_base(
      species_data,
      "PAW runtime setup: reference projection-density moments for static base");
  if (reference_moments.empty()) {
    return static_base;
  }
  const auto reference_correction_channels = build_nonlocal_hamiltonian_correction(
      species_data,
      reference_moments,
      xc_functional,
      "PAW runtime setup: reference onsite nonlocal Hamiltonian correction");
  const auto reference_correction_projector = projector_matrix_from_channel_coupling(
      reference_correction_channels,
      species_data,
      nproj,
      "PAW runtime setup: reference onsite correction projector matrix");
  if (static_cast<int>(reference_correction_projector.size()) != nproj) {
    throw std::runtime_error("PAW runtime setup: reference onsite correction row mismatch");
  }
  for (int i = 0; i < nproj; ++i) {
    if (static_cast<int>(static_base[static_cast<std::size_t>(i)].size()) != nproj
        || static_cast<int>(reference_correction_projector[static_cast<std::size_t>(i)].size()) != nproj) {
      throw std::runtime_error("PAW runtime setup: static base column mismatch");
    }
    for (int j = 0; j < nproj; ++j) {
      static_base[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] -=
          reference_correction_projector[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
    }
  }
  return static_base;
}

} // namespace

PawAugmentationRuntimeSetup prepare_paw_augmentation_runtime(
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<PotcarDataset>& paw_datasets,
    const std::vector<std::string>& species_elements,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const PlaneWaveBasis& pw,
    const std::vector<KPointPWMapping>& kpoint_pw_mappings,
    const std::vector<Vec3d>& kpoints_frac,
    double nonlocal_q_max,
    const PawRuntimeOptions& paw_options,
    const std::string& xc_functional,
    py::dict& run_meta,
    PawOverlapRuntimeSetup* overlap_runtime_out) {
  if (overlap_runtime_out == nullptr) {
    throw std::invalid_argument("prepare_paw_augmentation_runtime: null overlap output pointer");
  }

  PawAugmentationRuntimeSetup setup;
  setup.paw_d0_by_species.reserve(pseudos.size());
  setup.paw_qij_by_species.reserve(pseudos.size());
  setup.paw_qij_potcar_by_species.reserve(pseudos.size());
  setup.paw_species_radial_data.reserve(pseudos.size());
  setup.pseudo_qij = pseudos;

  int paw_qij_l0_replaced_entries = 0;
  int paw_qij_l0_nonzero_potcar_fallback_entries = 0;
  py::dict paw_qij_l0_fallback_reason_by_element;
  for (std::size_t is = 0; is < pseudos.size(); ++is) {
    const int nproj = pseudos[is].n_projectors;
    auto qij_potcar = parse_paw_qij_matrix_for_projectors(paw_datasets[is], nproj);
    auto qij = qij_potcar;
    try {
      const auto qij_l0_diag = compute_paw_qij_partial_wave_l0_diagnostic(
          paw_datasets[is],
          pseudos[is],
          qij_potcar);
      const int replaced =
          merge_paw_qij_partial_wave_l0_with_potcar_fallback(&qij, qij_l0_diag);
      paw_qij_l0_replaced_entries += replaced;
      paw_qij_l0_nonzero_potcar_fallback_entries +=
          count_paw_qij_nonzero_potcar_fallback_entries(qij_potcar, qij_l0_diag);
      if (replaced == 0) {
        const std::string element = is < species_elements.size()
            ? species_elements[is]
            : std::string("UNKNOWN");
        paw_qij_l0_fallback_reason_by_element[py::str(element)] =
            "no complete AE/PS partial-wave L0 entries available";
      }
    } catch (const std::exception& exc) {
      const std::string element = is < species_elements.size()
          ? species_elements[is]
          : std::string("UNKNOWN");
      paw_qij_l0_fallback_reason_by_element[py::str(element)] = exc.what();
    }

    std::vector<std::vector<double>> d0 = pseudos[is].dij;
    if (static_cast<int>(d0.size()) != nproj) {
      throw std::runtime_error("PAW runtime: D0 size mismatch with projector count");
    }
    for (int i = 0; i < nproj; ++i) {
      if (static_cast<int>(d0[static_cast<std::size_t>(i)].size()) != nproj
          || static_cast<int>(qij[static_cast<std::size_t>(i)].size()) != nproj) {
        throw std::runtime_error("PAW runtime: D0/Qij matrix must be square");
      }
    }

    const PawSpeciesRadialRuntimeData species_data = build_paw_species_radial_runtime_data(
        paw_datasets[is],
        pseudos[is],
        qij,
        paw_options.paw_radial_onsite_core_density_mode == "fourpi_r2_rho",
        paw_options.paw_radial_onsite_core_density_mode == "y00_r2_rho",
        paw_options.paw_radial_onsite_core_density_mode == "y00_r2_rho_ang",
        xc_functional,
        paw_options.paw_radial_onsite_local_subtract_z_over_r,
        paw_options.paw_radial_onsite_hartree_ps_use_ae_core);
    const auto static_nonlocal_base = build_static_nonlocal_base_matrix(
        d0,
        species_data,
        xc_functional);
    setup.paw_d0_by_species.push_back(static_nonlocal_base);
    setup.paw_qij_potcar_by_species.push_back(qij_potcar);
    setup.paw_qij_by_species.push_back(qij);
    setup.paw_qij_profile_fallback_count += species_data.fallback_profile_count;
    setup.paw_species_radial_data.push_back(species_data);
    setup.pseudo_qij[is].dij = qij;
  }

  run_meta["paw_qij_runtime_source"] =
      (paw_qij_l0_replaced_entries <= 0)
          ? "potcar_augmentation_charges_fallback"
          : ((paw_qij_l0_nonzero_potcar_fallback_entries > 0)
                 ? "ae_ps_partial_wave_l0_radial_moment_with_potcar_entry_fallback"
                 : "ae_ps_partial_wave_l0_radial_moment");
  run_meta["paw_qij_l0_replaced_entries"] = paw_qij_l0_replaced_entries;
  run_meta["paw_qij_l0_nonzero_potcar_fallback_entries"] =
      paw_qij_l0_nonzero_potcar_fallback_entries;
  if (py::len(paw_qij_l0_fallback_reason_by_element) != 0) {
    run_meta["paw_qij_l0_fallback_reason_by_element"] =
        paw_qij_l0_fallback_reason_by_element;
  }
  run_meta["paw_qij_l0_quadrature_mode"] =
      qij_l0_radial_quadrature_mode_name(qij_l0_radial_quadrature_mode_from_env());

  *overlap_runtime_out = prepare_paw_overlap_runtime(
      paw_options.paw_enable_overlap,
      nonlocal_q_max,
      pw,
      kpoint_pw_mappings,
      kpoints_frac,
      setup.pseudo_qij,
      atom_species,
      atom_frac_positions);

  setup.paw_species_atom_indices =
      build_species_atom_indices(atom_species, static_cast<int>(pseudos.size()));
  setup.paw_species_term_indices.reserve(pseudos.size());
  for (std::size_t is = 0; is < pseudos.size(); ++is) {
    if (!setup.paw_species_atom_indices[is].empty() && has_nonlocal_projectors(pseudos[is])) {
      setup.paw_species_term_indices.push_back(static_cast<int>(is));
    }
  }
  setup.paw_atom_radial_interp = build_paw_atom_radial_interpolation(
      pw, atom_frac_positions, atom_species, setup.paw_species_radial_data);

  run_meta["paw_augmentation_profile_mode"] = "dataset_partial_wave_qij";
  run_meta["paw_qij_profile_fallback_count"] = setup.paw_qij_profile_fallback_count;
  run_meta["paw_qij_partial_wave_l0_diagnostic_by_element"] =
      build_paw_qij_partial_wave_l0_diagnostics_by_element(
          paw_datasets,
          pseudos,
          setup.paw_qij_potcar_by_species,
          species_elements);

  py::dict paw_ref_charge_ae_by_element;
  py::dict paw_ref_charge_ps_by_element;
  py::dict paw_ref_charge_delta_by_element;
  py::dict paw_ref_q_contract_by_element;
  py::dict paw_ref_charge_delta_minus_q_by_element;
  py::dict paw_ref_ae_kinetic_ha_by_element;
  py::dict paw_ref_ps_kinetic_ha_by_element;
  py::dict paw_ref_ae_hartree_ha_by_element;
  py::dict paw_ref_ps_hartree_ha_by_element;
  py::dict paw_ref_ae_hartree_with_core_ha_by_element;
  py::dict paw_ref_ps_hartree_with_core_ha_by_element;
  py::dict paw_ref_ae_hartree_core_shift_ha_by_element;
  py::dict paw_ref_ps_hartree_core_shift_ha_by_element;
  py::dict paw_ref_ae_xc_ha_by_element;
  py::dict paw_ref_ps_xc_ha_by_element;
  py::dict paw_ref_ae_total_ha_by_element;
  py::dict paw_ref_ps_total_ha_by_element;
  py::dict paw_onsite_t_ae_diag0_ha_by_element;
  py::dict paw_onsite_t_ps_diag0_ha_by_element;
  py::dict paw_onsite_qij_diag0_by_element;
  py::dict paw_onsite_lambda_h_ae_by_element;
  py::dict paw_onsite_lambda_h_ps_by_element;
  py::dict paw_onsite_lambda_xc_ae_by_element;
  py::dict paw_onsite_lambda_xc_ps_by_element;
  py::dict paw_onsite_n_active_by_element;
  py::dict paw_core_ae_integral_4pir2_by_element;
  py::dict paw_core_ps_integral_4pir2_by_element;
  py::dict paw_core_ps_hartree_integral_4pir2_by_element;
  py::dict paw_core_ae_integral_raw_dr_by_element;
  py::dict paw_core_ps_integral_raw_dr_by_element;
  py::dict paw_core_ps_hartree_integral_raw_dr_by_element;
  py::dict paw_core_ps_hartree_source_by_element;
  py::dict paw_core_hartree_ae_ha_by_element;
  py::dict paw_core_hartree_ps_ha_by_element;
  py::dict paw_core_xc_ae_ha_by_element;
  py::dict paw_core_xc_ps_ha_by_element;
  py::dict paw_core_nuclear_ae_ha_by_element;
  py::dict paw_core_local_ps_ha_by_element;
  py::dict paw_nuclear_charge_by_element;
  py::dict paw_nuclear_charge_source_by_element;
  py::dict paw_local_potential_source_rmax_bohr_by_element;
  py::dict paw_local_potential_had_leading_rmax_header_by_element;
  py::dict paw_local_potential_parse_mode_by_element;
  py::dict paw_ref_nuclear_ae_no_core_ha_by_element;
  py::dict paw_ref_nuclear_ae_with_core_ha_by_element;
  py::dict paw_ref_local_ps_no_core_ha_by_element;
  py::dict paw_ref_local_ps_with_core_ha_by_element;
  py::dict paw_ref_nuclear_ae_no_core_matrix_contraction_ha_by_element;
  py::dict paw_ref_local_ps_base_no_core_matrix_contraction_ha_by_element;
  py::dict paw_ref_local_ps_comp_no_core_matrix_contraction_ha_by_element;
  py::dict paw_ref_local_ps_total_no_core_matrix_contraction_ha_by_element;
  for (std::size_t is = 0; is < setup.paw_species_radial_data.size(); ++is) {
    const auto& species_diag = setup.paw_species_radial_data[is];
    const py::str element_key(species_elements[is]);
    paw_ref_charge_ae_by_element[element_key] = species_diag.onsite_ref_charge_ae;
    paw_ref_charge_ps_by_element[element_key] = species_diag.onsite_ref_charge_ps;
    paw_ref_charge_delta_by_element[element_key] = species_diag.onsite_ref_charge_delta;
    paw_ref_q_contract_by_element[element_key] = species_diag.onsite_ref_q_contract;
    paw_ref_charge_delta_minus_q_by_element[element_key] =
        species_diag.onsite_ref_charge_delta_minus_q;
    paw_ref_ae_kinetic_ha_by_element[element_key] = species_diag.onsite_ref_kinetic_ae;
    paw_ref_ps_kinetic_ha_by_element[element_key] = species_diag.onsite_ref_kinetic_ps;
    paw_ref_ae_hartree_ha_by_element[element_key] = species_diag.onsite_ref_hartree_ae;
    paw_ref_ps_hartree_ha_by_element[element_key] = species_diag.onsite_ref_hartree_ps;
    paw_ref_ae_hartree_with_core_ha_by_element[element_key] =
        species_diag.onsite_ref_hartree_ae_with_core_ha;
    paw_ref_ps_hartree_with_core_ha_by_element[element_key] =
        species_diag.onsite_ref_hartree_ps_with_core_ha;
    paw_ref_ae_hartree_core_shift_ha_by_element[element_key] =
        species_diag.onsite_ref_hartree_ae_core_shift_ha;
    paw_ref_ps_hartree_core_shift_ha_by_element[element_key] =
        species_diag.onsite_ref_hartree_ps_core_shift_ha;
    paw_ref_ae_xc_ha_by_element[element_key] = species_diag.onsite_ref_xc_ae;
    paw_ref_ps_xc_ha_by_element[element_key] = species_diag.onsite_ref_xc_ps;
    paw_ref_ae_total_ha_by_element[element_key] =
        species_diag.onsite_ref_kinetic_ae
        + species_diag.onsite_ref_hartree_ae
        + species_diag.onsite_ref_xc_ae;
    paw_ref_ps_total_ha_by_element[element_key] =
        species_diag.onsite_ref_kinetic_ps
        + species_diag.onsite_ref_hartree_ps
        + species_diag.onsite_ref_xc_ps;
    paw_onsite_t_ae_diag0_ha_by_element[element_key] =
        (!species_diag.onsite_t_ae_ha.empty() && !species_diag.onsite_t_ae_ha[0].empty())
            ? species_diag.onsite_t_ae_ha[0][0]
            : 0.0;
    paw_onsite_t_ps_diag0_ha_by_element[element_key] =
        (!species_diag.onsite_t_ps_ha.empty() && !species_diag.onsite_t_ps_ha[0].empty())
            ? species_diag.onsite_t_ps_ha[0][0]
            : 0.0;
    paw_onsite_qij_diag0_by_element[element_key] =
        (!species_diag.onsite_qij.empty() && !species_diag.onsite_qij[0].empty())
            ? species_diag.onsite_qij[0][0]
            : 0.0;
    paw_onsite_lambda_h_ae_by_element[element_key] = species_diag.onsite_lambda_h_ae;
    paw_onsite_lambda_h_ps_by_element[element_key] = species_diag.onsite_lambda_h_ps;
    paw_onsite_lambda_xc_ae_by_element[element_key] = species_diag.onsite_lambda_xc_ae;
    paw_onsite_lambda_xc_ps_by_element[element_key] = species_diag.onsite_lambda_xc_ps;
    paw_onsite_n_active_by_element[element_key] = species_diag.onsite_n_active;
    paw_core_ae_integral_4pir2_by_element[element_key] =
        species_diag.onsite_core_ae_integral_4pir2;
    paw_core_ps_integral_4pir2_by_element[element_key] =
        species_diag.onsite_core_ps_integral_4pir2;
    paw_core_ps_hartree_integral_4pir2_by_element[element_key] =
        species_diag.onsite_core_ps_hartree_integral_4pir2;
    paw_core_ae_integral_raw_dr_by_element[element_key] =
        species_diag.onsite_core_ae_integral_raw_dr;
    paw_core_ps_integral_raw_dr_by_element[element_key] =
        species_diag.onsite_core_ps_integral_raw_dr;
    paw_core_ps_hartree_integral_raw_dr_by_element[element_key] =
        species_diag.onsite_core_ps_hartree_integral_raw_dr;
    paw_core_ps_hartree_source_by_element[element_key] =
        species_diag.onsite_core_ps_hartree_source;
    paw_core_hartree_ae_ha_by_element[element_key] = species_diag.onsite_core_hartree_ae_ha;
    paw_core_hartree_ps_ha_by_element[element_key] = species_diag.onsite_core_hartree_ps_ha;
    paw_core_xc_ae_ha_by_element[element_key] = species_diag.onsite_core_xc_ae_ha;
    paw_core_xc_ps_ha_by_element[element_key] = species_diag.onsite_core_xc_ps_ha;
    paw_core_nuclear_ae_ha_by_element[element_key] = species_diag.onsite_core_nuclear_ae_ha;
    paw_core_local_ps_ha_by_element[element_key] = species_diag.onsite_core_local_ps_ha;
    paw_nuclear_charge_by_element[element_key] = species_diag.onsite_nuclear_charge;
    paw_nuclear_charge_source_by_element[element_key] = species_diag.onsite_nuclear_charge_source;
    paw_local_potential_source_rmax_bohr_by_element[element_key] =
        species_diag.onsite_local_potential_source_rmax_bohr;
    paw_local_potential_had_leading_rmax_header_by_element[element_key] =
        species_diag.onsite_local_potential_had_leading_rmax_header;
    paw_local_potential_parse_mode_by_element[element_key] =
        species_diag.onsite_local_potential_parse_mode;
    paw_ref_nuclear_ae_no_core_ha_by_element[element_key] =
        species_diag.onsite_ref_nuclear_ae_no_core_ha;
    paw_ref_nuclear_ae_with_core_ha_by_element[element_key] =
        species_diag.onsite_ref_nuclear_ae_with_core_ha;
    paw_ref_local_ps_no_core_ha_by_element[element_key] =
        species_diag.onsite_ref_local_ps_no_core_ha;
    paw_ref_local_ps_with_core_ha_by_element[element_key] =
        species_diag.onsite_ref_local_ps_with_core_ha;
    paw_ref_nuclear_ae_no_core_matrix_contraction_ha_by_element[element_key] =
        species_diag.onsite_ref_nuclear_ae_no_core_matrix_contraction_ha;
    paw_ref_local_ps_base_no_core_matrix_contraction_ha_by_element[element_key] =
        species_diag.onsite_ref_local_ps_base_no_core_matrix_contraction_ha;
    paw_ref_local_ps_comp_no_core_matrix_contraction_ha_by_element[element_key] =
        species_diag.onsite_ref_local_ps_comp_no_core_matrix_contraction_ha;
    paw_ref_local_ps_total_no_core_matrix_contraction_ha_by_element[element_key] =
        species_diag.onsite_ref_local_ps_total_no_core_matrix_contraction_ha;
  }

  run_meta["paw_ref_charge_ae_by_element"] = paw_ref_charge_ae_by_element;
  run_meta["paw_ref_charge_ps_by_element"] = paw_ref_charge_ps_by_element;
  run_meta["paw_ref_charge_delta_by_element"] = paw_ref_charge_delta_by_element;
  run_meta["paw_ref_q_contract_by_element"] = paw_ref_q_contract_by_element;
  run_meta["paw_ref_charge_delta_minus_q_by_element"] = paw_ref_charge_delta_minus_q_by_element;
  run_meta["paw_ref_ae_kinetic_ha_by_element"] = paw_ref_ae_kinetic_ha_by_element;
  run_meta["paw_ref_ps_kinetic_ha_by_element"] = paw_ref_ps_kinetic_ha_by_element;
  run_meta["paw_ref_ae_hartree_ha_by_element"] = paw_ref_ae_hartree_ha_by_element;
  run_meta["paw_ref_ps_hartree_ha_by_element"] = paw_ref_ps_hartree_ha_by_element;
  run_meta["paw_ref_ae_hartree_with_core_ha_by_element"] =
      paw_ref_ae_hartree_with_core_ha_by_element;
  run_meta["paw_ref_ps_hartree_with_core_ha_by_element"] =
      paw_ref_ps_hartree_with_core_ha_by_element;
  run_meta["paw_ref_ae_hartree_core_shift_ha_by_element"] =
      paw_ref_ae_hartree_core_shift_ha_by_element;
  run_meta["paw_ref_ps_hartree_core_shift_ha_by_element"] =
      paw_ref_ps_hartree_core_shift_ha_by_element;
  run_meta["paw_ref_ae_xc_ha_by_element"] = paw_ref_ae_xc_ha_by_element;
  run_meta["paw_ref_ps_xc_ha_by_element"] = paw_ref_ps_xc_ha_by_element;
  run_meta["paw_ref_ae_total_ha_by_element"] = paw_ref_ae_total_ha_by_element;
  run_meta["paw_ref_ps_total_ha_by_element"] = paw_ref_ps_total_ha_by_element;
  run_meta["paw_onsite_t_ae_diag0_ha_by_element"] = paw_onsite_t_ae_diag0_ha_by_element;
  run_meta["paw_onsite_t_ps_diag0_ha_by_element"] = paw_onsite_t_ps_diag0_ha_by_element;
  run_meta["paw_onsite_qij_diag0_by_element"] = paw_onsite_qij_diag0_by_element;
  run_meta["paw_onsite_lambda_h_ae_by_element"] = paw_onsite_lambda_h_ae_by_element;
  run_meta["paw_onsite_lambda_h_ps_by_element"] = paw_onsite_lambda_h_ps_by_element;
  run_meta["paw_onsite_lambda_xc_ae_by_element"] = paw_onsite_lambda_xc_ae_by_element;
  run_meta["paw_onsite_lambda_xc_ps_by_element"] = paw_onsite_lambda_xc_ps_by_element;
  run_meta["paw_onsite_n_active_by_element"] = paw_onsite_n_active_by_element;
  run_meta["paw_core_ae_integral_4pir2_by_element"] = paw_core_ae_integral_4pir2_by_element;
  run_meta["paw_core_ps_integral_4pir2_by_element"] = paw_core_ps_integral_4pir2_by_element;
  run_meta["paw_core_ps_hartree_integral_4pir2_by_element"] =
      paw_core_ps_hartree_integral_4pir2_by_element;
  run_meta["paw_core_ae_integral_raw_dr_by_element"] = paw_core_ae_integral_raw_dr_by_element;
  run_meta["paw_core_ps_integral_raw_dr_by_element"] = paw_core_ps_integral_raw_dr_by_element;
  run_meta["paw_core_ps_hartree_integral_raw_dr_by_element"] =
      paw_core_ps_hartree_integral_raw_dr_by_element;
  run_meta["paw_core_ps_hartree_source_by_element"] = paw_core_ps_hartree_source_by_element;
  run_meta["paw_core_hartree_ae_ha_by_element"] = paw_core_hartree_ae_ha_by_element;
  run_meta["paw_core_hartree_ps_ha_by_element"] = paw_core_hartree_ps_ha_by_element;
  run_meta["paw_core_xc_ae_ha_by_element"] = paw_core_xc_ae_ha_by_element;
  run_meta["paw_core_xc_ps_ha_by_element"] = paw_core_xc_ps_ha_by_element;
  run_meta["paw_core_nuclear_ae_ha_by_element"] = paw_core_nuclear_ae_ha_by_element;
  run_meta["paw_core_local_ps_ha_by_element"] = paw_core_local_ps_ha_by_element;
  run_meta["paw_nuclear_charge_by_element"] = paw_nuclear_charge_by_element;
  run_meta["paw_nuclear_charge_source_by_element"] = paw_nuclear_charge_source_by_element;
  run_meta["paw_local_potential_source_rmax_bohr_by_element"] =
      paw_local_potential_source_rmax_bohr_by_element;
  run_meta["paw_local_potential_had_leading_rmax_header_by_element"] =
      paw_local_potential_had_leading_rmax_header_by_element;
  run_meta["paw_local_potential_parse_mode_by_element"] =
      paw_local_potential_parse_mode_by_element;
  run_meta["paw_ref_nuclear_ae_no_core_ha_by_element"] =
      paw_ref_nuclear_ae_no_core_ha_by_element;
  run_meta["paw_ref_nuclear_ae_with_core_ha_by_element"] =
      paw_ref_nuclear_ae_with_core_ha_by_element;
  run_meta["paw_ref_local_ps_no_core_ha_by_element"] = paw_ref_local_ps_no_core_ha_by_element;
  run_meta["paw_ref_local_ps_with_core_ha_by_element"] =
      paw_ref_local_ps_with_core_ha_by_element;
  run_meta["paw_ref_nuclear_ae_no_core_matrix_contraction_ha_by_element"] =
      paw_ref_nuclear_ae_no_core_matrix_contraction_ha_by_element;
  run_meta["paw_ref_local_ps_base_no_core_matrix_contraction_ha_by_element"] =
      paw_ref_local_ps_base_no_core_matrix_contraction_ha_by_element;
  run_meta["paw_ref_local_ps_comp_no_core_matrix_contraction_ha_by_element"] =
      paw_ref_local_ps_comp_no_core_matrix_contraction_ha_by_element;
  run_meta["paw_ref_local_ps_total_no_core_matrix_contraction_ha_by_element"] =
      paw_ref_local_ps_total_no_core_matrix_contraction_ha_by_element;

  setup.paw_q_op_data_by_k.reserve(kpoints_frac.size());
  for (std::size_t ik = 0; ik < kpoints_frac.size(); ++ik) {
    const auto pw_k = build_kpoint_pw_basis(pw, kpoint_pw_mappings[ik]);
    auto q_data = build_nonlocal_hamiltonian_operator_data_multi_species(
        pw_k,
        setup.pseudo_qij,
        atom_species,
        atom_frac_positions,
        kpoints_frac[ik],
        overlap_runtime_out->overlap_nonlocal_caches);
    q_data.prefactor = 1.0;
    setup.paw_q_op_data_by_k.push_back(
        std::make_shared<NonLocalHamiltonianOperatorData>(std::move(q_data)));
  }
  return setup;
}

PawAugmentationCallback make_paw_augmentation_callback(
    PawAugmentationRuntimeConfig config,
    PawAugmentationRuntimeState state) {
  auto previous_rho_matrix_flat = std::make_shared<std::vector<std::vector<double>>>();
  return [config = std::move(config),
          state = std::move(state),
          previous_rho_matrix_flat = std::move(previous_rho_matrix_flat)](
      const std::vector<std::vector<materialdft::Complex>>& eigenvectors_by_k_col_major,
      const std::vector<std::vector<double>>& occupations_by_k,
      const std::vector<double>& v_smooth_electro_r_ev,
      std::vector<double>* rho_aug_r_out,
      double* rho_aug_integral_out,
      double* rho_aug_abs_max_out,
      double* overlap_abs_max_out,
      double* rho_matrix_abs_max_out,
      double* onsite_total_ha_out,
      double* onsite_kin_ha_out,
      double* onsite_hartree_ha_out,
      double* onsite_xc_ha_out,
      double* onsite_rho_matrix_delta_norm_out) {
    const auto& q_op_data_capture = config.q_op_data_capture;
    const auto& paw_qij_capture = config.paw_qij_capture;
    const auto& paw_species_radial_capture = config.paw_species_radial_capture;
    const auto& atom_species_capture = config.atom_species_capture;
    const auto& atom_interp_capture = config.atom_interp_capture;
    const auto& species_atom_indices_capture = config.species_atom_indices_capture;
    const auto& paw_species_term_indices = config.paw_species_term_indices;
    const double dv_capture = config.dv_capture;
    const bool paw_enable_augmentation_capture = config.paw_enable_augmentation_capture;
    const bool paw_enable_onsite_correction_capture = config.paw_enable_onsite_correction_capture;
    const bool paw_use_radial_onsite_energy_model_capture =
        config.paw_use_radial_onsite_energy_model_capture;
    const bool paw_onsite_hamiltonian_use_runtime_hartree_matrix_aug_capture =
        config.paw_onsite_hamiltonian_use_runtime_hartree_matrix_aug_capture;
    const bool paw_apply_onsite_nuclear_local_terms_capture =
        config.paw_apply_onsite_nuclear_local_terms_capture;
    const bool paw_apply_onsite_ebar_compensation_term_capture =
        config.paw_apply_onsite_ebar_compensation_term_capture;
    const bool paw_radial_onsite_hartree_include_core_ae_capture =
        config.paw_radial_onsite_hartree_include_core_ae_capture;
    const bool paw_radial_onsite_hartree_include_core_ps_capture =
        config.paw_radial_onsite_hartree_include_core_ps_capture;
    const auto& paw_radial_onsite_core_mode_capture = config.paw_radial_onsite_core_mode_capture;
    const auto& xc_functional_capture = config.xc_functional_capture;
    const bool paw_one_center_symmetrize_density_matrix_capture =
        config.paw_one_center_symmetrize_density_matrix_capture;
    const auto& paw_one_center_symmetry_ops_capture = config.paw_one_center_symmetry_ops_capture;
    const double paw_onsite_reference_occupancy_scale_capture =
        config.paw_onsite_reference_occupancy_scale_capture;
    const bool paw_onsite_reference_occupancy_auto_capture =
        config.paw_onsite_reference_occupancy_auto_capture;
    const double paw_onsite_reference_occupancy_auto_max_capture =
        config.paw_onsite_reference_occupancy_auto_max_capture;
    const double paw_onsite_nuclear_local_reference_subtraction_scale_capture =
        config.paw_onsite_nuclear_local_reference_subtraction_scale_capture;
    (void)paw_one_center_symmetrize_density_matrix_capture;

    const auto& paw_last_aug_matrix_charge = state.paw_last_aug_matrix_charge;
    const auto& paw_last_aug_profile_charge = state.paw_last_aug_profile_charge;
    const auto& paw_last_aug_charge_closure_abs = state.paw_last_aug_charge_closure_abs;
    const auto& paw_last_one_center_symmetry_operation_count =
        state.paw_last_one_center_symmetry_operation_count;
    const auto& paw_last_one_center_symmetry_max_delta =
        state.paw_last_one_center_symmetry_max_delta;
    const auto& paw_last_onsite_ae_kinetic_ha = state.paw_last_onsite_ae_kinetic_ha;
    const auto& paw_last_onsite_ps_kinetic_ha = state.paw_last_onsite_ps_kinetic_ha;
    const auto& paw_last_onsite_ae_hartree_ha = state.paw_last_onsite_ae_hartree_ha;
    const auto& paw_last_onsite_ps_hartree_ha = state.paw_last_onsite_ps_hartree_ha;
    const auto& paw_last_onsite_ae_nuclear_ha = state.paw_last_onsite_ae_nuclear_ha;
    const auto& paw_last_onsite_ps_local_potential_ha = state.paw_last_onsite_ps_local_potential_ha;
    const auto& paw_last_onsite_ae_xc_ha = state.paw_last_onsite_ae_xc_ha;
    const auto& paw_last_onsite_ps_xc_ha = state.paw_last_onsite_ps_xc_ha;
    const auto& paw_last_onsite_atom_ae_kinetic_ha = state.paw_last_onsite_atom_ae_kinetic_ha;
    const auto& paw_last_onsite_atom_ps_kinetic_ha = state.paw_last_onsite_atom_ps_kinetic_ha;
    const auto& paw_last_onsite_atom_ae_hartree_ha = state.paw_last_onsite_atom_ae_hartree_ha;
    const auto& paw_last_onsite_atom_ps_hartree_base_ha =
        state.paw_last_onsite_atom_ps_hartree_base_ha;
    const auto& paw_last_onsite_atom_ps_hartree_ha = state.paw_last_onsite_atom_ps_hartree_ha;
    const auto& paw_last_onsite_atom_hartree_comp_self_ha =
        state.paw_last_onsite_atom_hartree_comp_self_ha;
    const auto& paw_last_onsite_atom_hartree_comp_cross_ha =
        state.paw_last_onsite_atom_hartree_comp_cross_ha;
    const auto& paw_last_onsite_atom_hartree_comp_total_ha =
        state.paw_last_onsite_atom_hartree_comp_total_ha;
    const auto& paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha =
        state.paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha;
    const auto& paw_last_onsite_atom_ae_nuclear_ha = state.paw_last_onsite_atom_ae_nuclear_ha;
    const auto& paw_last_onsite_atom_ae_nuclear_ref_shift_ha =
        state.paw_last_onsite_atom_ae_nuclear_ref_shift_ha;
    const auto& paw_last_onsite_atom_ps_local_potential_base_ha =
        state.paw_last_onsite_atom_ps_local_potential_base_ha;
    const auto& paw_last_onsite_atom_ps_local_potential_comp_ha =
        state.paw_last_onsite_atom_ps_local_potential_comp_ha;
    const auto& paw_last_onsite_atom_ps_local_ref_shift_ha =
        state.paw_last_onsite_atom_ps_local_ref_shift_ha;
    const auto& paw_last_onsite_atom_ps_local_potential_ha =
        state.paw_last_onsite_atom_ps_local_potential_ha;
    const auto& paw_last_onsite_atom_smooth_electro_ps_base_ha =
        state.paw_last_onsite_atom_smooth_electro_ps_base_ha;
    const auto& paw_last_onsite_atom_smooth_electro_comp_ha =
        state.paw_last_onsite_atom_smooth_electro_comp_ha;
    const auto& paw_last_onsite_atom_smooth_electro_ps_total_ha =
        state.paw_last_onsite_atom_smooth_electro_ps_total_ha;
    const auto& paw_last_onsite_atom_smooth_electro_ae_ha =
        state.paw_last_onsite_atom_smooth_electro_ae_ha;
    const auto& paw_last_onsite_atom_ae_xc_ha = state.paw_last_onsite_atom_ae_xc_ha;
    const auto& paw_last_onsite_atom_ps_xc_ha = state.paw_last_onsite_atom_ps_xc_ha;
    const auto& paw_last_onsite_atom_valence_charge_ae =
        state.paw_last_onsite_atom_valence_charge_ae;
    const auto& paw_last_onsite_atom_valence_charge_ps =
        state.paw_last_onsite_atom_valence_charge_ps;
    const auto& paw_last_onsite_atom_charge_delta = state.paw_last_onsite_atom_charge_delta;
    const auto& paw_last_onsite_atom_comp_charge = state.paw_last_onsite_atom_comp_charge;
    const auto& paw_last_onsite_atom_comp_charge_minus_q =
        state.paw_last_onsite_atom_comp_charge_minus_q;
    const auto& paw_last_onsite_atom_q_contract_total = state.paw_last_onsite_atom_q_contract_total;
    const auto& paw_last_onsite_atom_q_contract_active =
        state.paw_last_onsite_atom_q_contract_active;
    const auto& paw_last_onsite_atom_q_contract_raw = state.paw_last_onsite_atom_q_contract_raw;
    const auto& paw_last_onsite_atom_q_contract_reference_contrib =
        state.paw_last_onsite_atom_q_contract_reference_contrib;
    const auto& paw_last_onsite_atom_q_contract_active_raw =
        state.paw_last_onsite_atom_q_contract_active_raw;
    const auto& paw_last_onsite_atom_q_contract_active_reference_contrib =
        state.paw_last_onsite_atom_q_contract_active_reference_contrib;
    const auto& paw_last_onsite_atom_charge_delta_minus_q =
        state.paw_last_onsite_atom_charge_delta_minus_q;
    const auto& paw_last_onsite_atom_rho_diag0 = state.paw_last_onsite_atom_rho_diag0;
    const auto& paw_last_onsite_atom_rho_trace = state.paw_last_onsite_atom_rho_trace;
    const auto& paw_last_onsite_atom_rho_trace_with_ref =
        state.paw_last_onsite_atom_rho_trace_with_ref;
    const auto& paw_last_onsite_atom_rho_trace_reference_contrib =
        state.paw_last_onsite_atom_rho_trace_reference_contrib;
    const auto& paw_last_onsite_atom_nproj = state.paw_last_onsite_atom_nproj;
    const auto& paw_last_onsite_atom_n_active = state.paw_last_onsite_atom_n_active;
    const auto& paw_last_onsite_atom_rho_matrix_flat = state.paw_last_onsite_atom_rho_matrix_flat;
    const auto& paw_last_onsite_atom_rho_matrix_with_ref_flat =
        state.paw_last_onsite_atom_rho_matrix_with_ref_flat;
    const auto& paw_last_onsite_atom_rho_channel_flat = state.paw_last_onsite_atom_rho_channel_flat;
    const auto& paw_last_onsite_atom_rho_channel_with_ref_flat =
        state.paw_last_onsite_atom_rho_channel_with_ref_flat;
    const auto& paw_last_onsite_atom_rho_lm_flat = state.paw_last_onsite_atom_rho_lm_flat;
    const auto& paw_last_onsite_atom_rho_lm_with_ref_flat =
        state.paw_last_onsite_atom_rho_lm_with_ref_flat;
    const auto& paw_last_one_center_occupancy_source =
        state.paw_last_one_center_occupancy_source;
    const auto& paw_last_one_center_occupancy_generation =
        state.paw_last_one_center_occupancy_generation;
    const auto& paw_last_onsite_atom_hartree_core_shift_ae =
        state.paw_last_onsite_atom_hartree_core_shift_ae;
    const auto& paw_last_onsite_atom_hartree_core_shift_ps =
        state.paw_last_onsite_atom_hartree_core_shift_ps;
    const auto& paw_last_onsite_atom_xc_core_shift_ae = state.paw_last_onsite_atom_xc_core_shift_ae;
    const auto& paw_last_onsite_atom_xc_core_shift_ps = state.paw_last_onsite_atom_xc_core_shift_ps;
    const auto& paw_last_onsite_atom_ref_norm_ratio = state.paw_last_onsite_atom_ref_norm_ratio;
    const auto& paw_last_onsite_atom_ref_norm_scale = state.paw_last_onsite_atom_ref_norm_scale;
    const auto& paw_last_onsite_atom_occ_ref_scale = state.paw_last_onsite_atom_occ_ref_scale;
    const auto& paw_last_onsite_atom_ebar_compensation_ha =
        state.paw_last_onsite_atom_ebar_compensation_ha;
    const auto& paw_last_runtime_hartree_matrix_by_species =
        state.paw_last_runtime_hartree_matrix_by_species;
    const auto& paw_last_runtime_hartree_trace_by_species =
        state.paw_last_runtime_hartree_trace_by_species;
    const auto& paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom =
        state.paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom;
    const auto& paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom =
        state.paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom;
    const auto& paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom =
        state.paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom;
    const auto& paw_last_runtime_nuclear_ae_matrix_contraction_by_atom =
        state.paw_last_runtime_nuclear_ae_matrix_contraction_by_atom;
    const auto& paw_last_runtime_local_ps_base_matrix_contraction_by_atom =
        state.paw_last_runtime_local_ps_base_matrix_contraction_by_atom;
    const auto& paw_last_runtime_local_ps_comp_matrix_contraction_by_atom =
        state.paw_last_runtime_local_ps_comp_matrix_contraction_by_atom;
    const auto& paw_last_runtime_local_ps_total_matrix_contraction_by_atom =
        state.paw_last_runtime_local_ps_total_matrix_contraction_by_atom;

if (!rho_aug_r_out || !rho_aug_integral_out || !rho_aug_abs_max_out
    || !overlap_abs_max_out || !rho_matrix_abs_max_out
    || !onsite_total_ha_out || !onsite_kin_ha_out
    || !onsite_hartree_ha_out || !onsite_xc_ha_out
    || !onsite_rho_matrix_delta_norm_out) {
  throw std::invalid_argument("PAW augmentation callback: null output pointer");
}
if (v_smooth_electro_r_ev.empty()) {
  throw std::invalid_argument(
      "PAW augmentation callback: empty smooth electrostatic potential");
}
if (eigenvectors_by_k_col_major.size() != q_op_data_capture.size()
    || occupations_by_k.size() != q_op_data_capture.size()) {
  throw std::invalid_argument(
      "PAW augmentation callback: k-point container size mismatch");
}
const std::size_t n_atoms = atom_interp_capture.size();
if (n_atoms == 0) {
  throw std::invalid_argument("PAW augmentation callback: empty atom table");
}
if (previous_rho_matrix_flat->size() != n_atoms) {
  previous_rho_matrix_flat->assign(n_atoms, std::vector<double>{});
}
const int n_grid = atom_interp_capture.front().n_grid_total;
if (static_cast<int>(v_smooth_electro_r_ev.size()) != n_grid) {
  throw std::invalid_argument(
      "PAW augmentation callback: smooth electrostatic potential size mismatch");
}
rho_aug_r_out->assign(static_cast<std::size_t>(n_grid), 0.0);
*rho_aug_integral_out = 0.0;
*rho_aug_abs_max_out = 0.0;
*overlap_abs_max_out = 0.0;
*rho_matrix_abs_max_out = 0.0;
*onsite_total_ha_out = 0.0;
*onsite_kin_ha_out = 0.0;
*onsite_hartree_ha_out = 0.0;
*onsite_xc_ha_out = 0.0;
*onsite_rho_matrix_delta_norm_out = 0.0;
*paw_last_aug_matrix_charge = 0.0;
*paw_last_aug_profile_charge = 0.0;
*paw_last_aug_charge_closure_abs = 0.0;
*paw_last_one_center_symmetry_operation_count = 0;
*paw_last_one_center_symmetry_max_delta = 0.0;
*paw_last_onsite_ae_kinetic_ha = 0.0;
*paw_last_onsite_ps_kinetic_ha = 0.0;
*paw_last_onsite_ae_hartree_ha = 0.0;
*paw_last_onsite_ps_hartree_ha = 0.0;
*paw_last_onsite_ae_nuclear_ha = 0.0;
*paw_last_onsite_ps_local_potential_ha = 0.0;
*paw_last_onsite_ae_xc_ha = 0.0;
*paw_last_onsite_ps_xc_ha = 0.0;
paw_last_onsite_atom_ae_kinetic_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ps_kinetic_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ae_hartree_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ps_hartree_base_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ps_hartree_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_hartree_comp_self_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_hartree_comp_cross_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_hartree_comp_total_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ae_nuclear_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ae_nuclear_ref_shift_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ps_local_potential_base_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ps_local_potential_comp_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ps_local_ref_shift_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ps_local_potential_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_smooth_electro_ps_base_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_smooth_electro_comp_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_smooth_electro_ps_total_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_smooth_electro_ae_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ae_xc_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_ps_xc_ha->assign(n_atoms, 0.0);
paw_last_onsite_atom_valence_charge_ae->assign(n_atoms, 0.0);
paw_last_onsite_atom_valence_charge_ps->assign(n_atoms, 0.0);
paw_last_onsite_atom_charge_delta->assign(n_atoms, 0.0);
paw_last_onsite_atom_comp_charge->assign(n_atoms, 0.0);
paw_last_onsite_atom_comp_charge_minus_q->assign(n_atoms, 0.0);
paw_last_onsite_atom_q_contract_total->assign(n_atoms, 0.0);
paw_last_onsite_atom_q_contract_active->assign(n_atoms, 0.0);
paw_last_onsite_atom_q_contract_raw->assign(n_atoms, 0.0);
paw_last_onsite_atom_q_contract_reference_contrib->assign(n_atoms, 0.0);
paw_last_onsite_atom_q_contract_active_raw->assign(n_atoms, 0.0);
paw_last_onsite_atom_q_contract_active_reference_contrib->assign(n_atoms, 0.0);
paw_last_onsite_atom_charge_delta_minus_q->assign(n_atoms, 0.0);
paw_last_onsite_atom_rho_diag0->assign(n_atoms, 0.0);
paw_last_onsite_atom_rho_trace->assign(n_atoms, 0.0);
paw_last_onsite_atom_rho_trace_with_ref->assign(n_atoms, 0.0);
paw_last_onsite_atom_rho_trace_reference_contrib->assign(n_atoms, 0.0);
paw_last_onsite_atom_nproj->assign(n_atoms, 0);
paw_last_onsite_atom_n_active->assign(n_atoms, 0);
paw_last_onsite_atom_rho_matrix_flat->assign(n_atoms, std::vector<double>{});
paw_last_onsite_atom_rho_matrix_with_ref_flat->assign(n_atoms, std::vector<double>{});
paw_last_onsite_atom_rho_channel_flat->assign(n_atoms, std::vector<double>{});
paw_last_onsite_atom_rho_channel_with_ref_flat->assign(n_atoms, std::vector<double>{});
paw_last_onsite_atom_rho_lm_flat->assign(n_atoms, std::vector<double>{});
paw_last_onsite_atom_rho_lm_with_ref_flat->assign(n_atoms, std::vector<double>{});
*paw_last_one_center_occupancy_source = "unavailable";
*paw_last_one_center_occupancy_generation = 0;
paw_last_onsite_atom_hartree_core_shift_ae->assign(n_atoms, 0.0);
paw_last_onsite_atom_hartree_core_shift_ps->assign(n_atoms, 0.0);
paw_last_onsite_atom_xc_core_shift_ae->assign(n_atoms, 0.0);
paw_last_onsite_atom_xc_core_shift_ps->assign(n_atoms, 0.0);
paw_last_onsite_atom_ref_norm_ratio->assign(n_atoms, 1.0);
paw_last_onsite_atom_ref_norm_scale->assign(n_atoms, 0.0);
paw_last_onsite_atom_occ_ref_scale->assign(
    n_atoms, paw_onsite_reference_occupancy_scale_capture);
paw_last_onsite_atom_ebar_compensation_ha->assign(n_atoms, 0.0);
paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom->assign(n_atoms, 0.0);
paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom->assign(n_atoms, 0.0);
paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom->assign(n_atoms, 0.0);
paw_last_runtime_nuclear_ae_matrix_contraction_by_atom->assign(n_atoms, 0.0);
paw_last_runtime_local_ps_base_matrix_contraction_by_atom->assign(n_atoms, 0.0);
paw_last_runtime_local_ps_comp_matrix_contraction_by_atom->assign(n_atoms, 0.0);
paw_last_runtime_local_ps_total_matrix_contraction_by_atom->assign(n_atoms, 0.0);
std::vector<std::vector<std::vector<double>>> species_runtime_hartree_matrix_sum;
std::vector<int> species_runtime_hartree_count;
if (paw_onsite_hamiltonian_use_runtime_hartree_matrix_aug_capture) {
  species_runtime_hartree_matrix_sum.reserve(paw_species_radial_capture.size());
  species_runtime_hartree_count.assign(paw_species_radial_capture.size(), 0);
  for (const auto& species_data : paw_species_radial_capture) {
    species_runtime_hartree_matrix_sum.push_back(
        make_zero_square_matrix(
            static_cast<int>(species_data.qij_radial_profiles.size()),
            "PAW augmentation callback: runtime_hartree_matrix_sum"));
  }
  paw_last_runtime_hartree_trace_by_species->assign(
      paw_species_radial_capture.size(), 0.0);
} else {
  paw_last_runtime_hartree_matrix_by_species->clear();
  paw_last_runtime_hartree_trace_by_species->clear();
}
if (!paw_enable_augmentation_capture) {
  return;
}

std::vector<std::vector<double>> atom_rho_proj(n_atoms);
std::vector<std::vector<double>> atom_rho_channel(n_atoms);
for (std::size_t ia = 0; ia < n_atoms; ++ia) {
  const int is = atom_species_capture[ia];
  if (is < 0 || is >= static_cast<int>(paw_species_radial_capture.size())) {
    throw std::runtime_error("PAW augmentation callback: atom species index out of range");
  }
  const auto& species_data = paw_species_radial_capture[static_cast<std::size_t>(is)];
  const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  atom_rho_proj[ia].assign(static_cast<std::size_t>(nproj * nproj), 0.0);
  atom_rho_channel[ia].assign(static_cast<std::size_t>(n_channels * n_channels), 0.0);
}

for (std::size_t ik = 0; ik < q_op_data_capture.size(); ++ik) {
  const auto& op_data = *q_op_data_capture[ik];
  const int n_pw = op_data.n_pw;
  const auto& eigvec = eigenvectors_by_k_col_major[ik];
  const auto& occ_k = occupations_by_k[ik];
  const int n_bands = static_cast<int>(occ_k.size());
  if (static_cast<int>(eigvec.size()) != n_pw * n_bands) {
    throw std::invalid_argument(
        "PAW augmentation callback: eigenvector matrix size mismatch");
  }
  for (int band = 0; band < n_bands; ++band) {
    const double occ = occ_k[static_cast<std::size_t>(band)];
    if (occ == 0.0) {
      continue;
    }
    const materialdft::Complex* psi =
        eigvec.data() + static_cast<std::ptrdiff_t>(n_pw) * band;
    for (std::size_t term_idx = 0; term_idx < op_data.species_terms.size(); ++term_idx) {
      if (term_idx >= paw_species_term_indices.size()) {
        throw std::runtime_error("PAW augmentation callback: species term index out of range");
      }
      const int is_int = paw_species_term_indices[term_idx];
      if (is_int < 0
          || is_int >= static_cast<int>(species_atom_indices_capture.size())
          || is_int >= static_cast<int>(paw_species_radial_capture.size())) {
        throw std::runtime_error("PAW augmentation callback: species index out of range");
      }
      const std::size_t is = static_cast<std::size_t>(is_int);
      const auto& term = op_data.species_terms[term_idx];
      const int n_channels = static_cast<int>(term.beta_channels.size());
      if (n_channels == 0) {
        continue;
      }
      const auto& species_data = paw_species_radial_capture[is];
      if (static_cast<int>(species_data.channel_to_projector.size()) != n_channels
          || static_cast<int>(species_data.channel_to_m.size()) != n_channels) {
        throw std::runtime_error(
            "PAW augmentation callback: channel mapping size mismatch");
      }
      if (term.phase_minus_by_atom.size() != species_atom_indices_capture[is].size()) {
        throw std::runtime_error(
            "PAW augmentation callback: phase/atom table mismatch");
      }
      std::vector<materialdft::Complex> overlaps(
          static_cast<std::size_t>(n_channels),
          materialdft::Complex{0.0, 0.0});
      for (std::size_t ia_local = 0; ia_local < term.phase_minus_by_atom.size(); ++ia_local) {
        for (int c = 0; c < n_channels; ++c) {
          materialdft::Complex sum{0.0, 0.0};
          const auto& beta_c = term.beta_channels[static_cast<std::size_t>(c)];
          for (int ig = 0; ig < n_pw; ++ig) {
            const materialdft::Complex proj =
                beta_c[static_cast<std::size_t>(ig)]
                * term.phase_minus_by_atom[ia_local][static_cast<std::size_t>(ig)];
            sum += std::conj(proj) * psi[static_cast<std::size_t>(ig)];
          }
          overlaps[static_cast<std::size_t>(c)] = sum;
          *overlap_abs_max_out = std::max(*overlap_abs_max_out, std::abs(sum));
        }
        const int ia_global = species_atom_indices_capture[is][ia_local];
        if (ia_global < 0 || ia_global >= static_cast<int>(atom_rho_proj.size())) {
          throw std::runtime_error("PAW augmentation callback: atom index out of range");
        }
        auto& rho_proj = atom_rho_proj[static_cast<std::size_t>(ia_global)];
        auto& rho_channel = atom_rho_channel[static_cast<std::size_t>(ia_global)];
        const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
        if (static_cast<int>(rho_proj.size()) != nproj * nproj) {
          throw std::runtime_error("PAW augmentation callback: rho_ij size mismatch");
        }
        if (static_cast<int>(rho_channel.size()) != n_channels * n_channels) {
          throw std::runtime_error("PAW augmentation callback: channel rho_ij size mismatch");
        }
        for (int c = 0; c < n_channels; ++c) {
          const int ip = species_data.channel_to_projector[static_cast<std::size_t>(c)];
          const int m = species_data.channel_to_m[static_cast<std::size_t>(c)];
          const materialdft::Complex zc = overlaps[static_cast<std::size_t>(c)];
          for (int cp = 0; cp < n_channels; ++cp) {
            const int jp = species_data.channel_to_projector[static_cast<std::size_t>(cp)];
            const double contrib = occ * op_data.prefactor
                * std::real(std::conj(zc) * overlaps[static_cast<std::size_t>(cp)]);
            rho_channel[static_cast<std::size_t>(c * n_channels + cp)] += contrib;
            if (species_data.projector_l[static_cast<std::size_t>(ip)]
                != species_data.projector_l[static_cast<std::size_t>(jp)]
                || m != species_data.channel_to_m[static_cast<std::size_t>(cp)]) {
              continue;
            }
            rho_proj[static_cast<std::size_t>(ip * nproj + jp)] += contrib;
          }
        }
      }
    }
  }
}

*paw_last_one_center_symmetry_operation_count =
    paw_one_center_symmetrize_density_matrix_capture
        ? static_cast<int>(paw_one_center_symmetry_ops_capture.size())
        : 0;
*paw_last_one_center_symmetry_max_delta = 0.0;
if (paw_one_center_symmetry_ops_capture.size() > 1) {
  *paw_last_one_center_symmetry_max_delta =
      symmetrize_paw_one_center_density_matrices_inplace(
          atom_rho_channel,
          atom_rho_proj,
          atom_species_capture,
          paw_species_radial_capture,
          paw_one_center_symmetry_ops_capture);
}

double matrix_charge = 0.0;
double profile_charge = 0.0;
double onsite_kinetic = 0.0;
double onsite_hartree = 0.0;
double onsite_xc = 0.0;
double onsite_kinetic_ae = 0.0;
double onsite_kinetic_ps = 0.0;
double onsite_hartree_ae = 0.0;
double onsite_hartree_ps = 0.0;
double onsite_nuclear_ae = 0.0;
double onsite_local_ps = 0.0;
double onsite_xc_ae = 0.0;
double onsite_xc_ps = 0.0;
for (std::size_t ia = 0; ia < n_atoms; ++ia) {
  const int is = atom_species_capture[ia];
  const auto& species_data = paw_species_radial_capture[static_cast<std::size_t>(is)];
  const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
  const int nr = static_cast<int>(species_data.radial_grid_bohr.size());
  const auto& rho_proj = atom_rho_proj[ia];
  const auto& rho_channel_flat = atom_rho_channel[ia];
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  bool can_eval_radial_density = paw_enable_onsite_correction_capture
      && n_active > 0
      && static_cast<int>(species_data.onsite_phi_ae.size()) >= n_active
      && static_cast<int>(species_data.onsite_phi_ps.size()) >= n_active;
  if (can_eval_radial_density) {
    for (int iw = 0; iw < n_active; ++iw) {
      if (static_cast<int>(species_data.onsite_phi_ae[static_cast<std::size_t>(iw)].size()) != nr
          || static_cast<int>(species_data.onsite_phi_ps[static_cast<std::size_t>(iw)].size()) != nr) {
        can_eval_radial_density = false;
        break;
      }
    }
  }
  const bool can_eval_radial_onsite_energy =
      can_eval_radial_density && paw_use_radial_onsite_energy_model_capture;
  auto rho_proj_active = can_eval_radial_density
      ? make_zero_square_matrix(n_active, "PAW augmentation callback: rho_proj_active")
      : std::vector<std::vector<double>>{};
  double atom_rho_trace_with_ref = 0.0;
  double atom_rho_trace_reference_contrib = 0.0;
  double atom_q_contract_raw = 0.0;
  double atom_q_contract_total = 0.0;
  double atom_q_contract_reference_contrib = 0.0;
  double atom_q_contract_active_raw = 0.0;
  double atom_q_contract_active = 0.0;
  double atom_q_contract_active_reference_contrib = 0.0;
  double atom_kinetic_ae = 0.0;
  double atom_kinetic_ps = 0.0;
  double atom_kinetic = 0.0;
  double atom_hartree_ae = 0.0;
  double atom_hartree_ps = 0.0;
  double atom_hartree_ps_base = 0.0;
  double atom_hartree_comp_self = 0.0;
  double atom_hartree_comp_cross = 0.0;
  double atom_hartree_comp_total = 0.0;
  double atom_hartree_comp_decomp_residual = 0.0;
  double atom_nuclear_ae = 0.0;
  double atom_nuclear_ae_ref_shift = 0.0;
  double atom_local_ps = 0.0;
  double atom_local_ps_base = 0.0;
  double atom_local_ps_comp = 0.0;
  double atom_local_ps_ref_shift = 0.0;
  double atom_smooth_electro_ps_base = 0.0;
  double atom_smooth_electro_comp = 0.0;
  double atom_smooth_electro_ps_total = 0.0;
  double atom_smooth_electro_ae = 0.0;
  double atom_hartree = 0.0;
  double atom_xc_ae = 0.0;
  double atom_xc_ps = 0.0;
  double atom_xc = 0.0;
  double atom_ebar_comp = 0.0;
  double atom_comp_charge = 0.0;
  double atom_rho_diag0 = 0.0;
  double atom_rho_trace = 0.0;
  double atom_occ_ref_scale = paw_onsite_reference_occupancy_scale_capture;
  if (paw_enable_onsite_correction_capture && paw_onsite_reference_occupancy_auto_capture) {
    double atom_q_contract_raw = 0.0;
    for (int i = 0; i < nproj; ++i) {
      for (int j = 0; j < nproj; ++j) {
        const double coeff = rho_proj[static_cast<std::size_t>(i * nproj + j)];
        atom_q_contract_raw += coeff
            * species_data.onsite_qij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      }
    }
    if (std::abs(species_data.onsite_ref_q_contract) > 1e-12) {
      const double scale_raw = -atom_q_contract_raw / species_data.onsite_ref_q_contract;
      if (std::isfinite(scale_raw)) {
        atom_occ_ref_scale = std::clamp(
            scale_raw,
            0.0,
            std::max(0.0, paw_onsite_reference_occupancy_auto_max_capture));
      }
    }
  }
  std::vector<double> radial_profile(static_cast<std::size_t>(nr), 0.0);
  std::vector<double> radial_profile_onsite(static_cast<std::size_t>(nr), 0.0);
  for (int i = 0; i < nproj; ++i) {
    for (int j = 0; j < nproj; ++j) {
      const double coeff = rho_proj[static_cast<std::size_t>(i * nproj + j)];
      double coeff_onsite = coeff;
      if (paw_enable_onsite_correction_capture) {
        coeff_onsite =
            coeff + atom_occ_ref_scale
                        * species_data.onsite_ref_rho_ij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      }
      // Keep augmentation-density and one-center terms on the same rho_ij path.
      const double coeff_aug =
          paw_enable_onsite_correction_capture ? coeff_onsite : coeff;
      if (i == 0 && j == 0) {
        atom_rho_diag0 = coeff;
      }
      if (i == j) {
        atom_rho_trace += coeff;
        atom_rho_trace_with_ref += coeff_onsite;
        atom_rho_trace_reference_contrib += coeff_onsite - coeff;
      }
      *rho_matrix_abs_max_out = std::max(*rho_matrix_abs_max_out, std::abs(coeff));
      matrix_charge += coeff_aug
          * paw_qij_capture[static_cast<std::size_t>(is)][static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      const auto& q_profile =
          species_data.qij_radial_profiles[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      if (paw_enable_onsite_correction_capture) {
        atom_kinetic_ae += coeff_onsite
            * species_data.onsite_t_ae_ha[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        atom_kinetic_ps += coeff_onsite
            * species_data.onsite_t_ps_ha[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        atom_kinetic += coeff_onsite
            * species_data.onsite_delta_t_ha[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        const double qij_ij =
            species_data.onsite_qij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        atom_q_contract_raw += coeff * qij_ij;
        atom_q_contract_total += coeff_onsite * qij_ij;
        atom_q_contract_reference_contrib += (coeff_onsite - coeff) * qij_ij;
        if (can_eval_radial_density && i < n_active && j < n_active) {
          rho_proj_active[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] += coeff_onsite;
          atom_q_contract_active_raw += coeff * qij_ij;
          atom_q_contract_active += coeff_onsite * qij_ij;
          atom_q_contract_active_reference_contrib += (coeff_onsite - coeff) * qij_ij;
        }
        if (coeff_onsite != 0.0 && can_eval_radial_density && i < n_active && j < n_active) {
          for (int ir = 0; ir < nr; ++ir) {
            radial_profile_onsite[static_cast<std::size_t>(ir)] +=
                coeff_onsite * q_profile[static_cast<std::size_t>(ir)];
          }
        }
      }
      if (coeff_aug == 0.0) {
        continue;
      }
      for (int ir = 0; ir < nr; ++ir) {
        radial_profile[static_cast<std::size_t>(ir)] +=
            coeff_aug * q_profile[static_cast<std::size_t>(ir)];
      }
    }
  }
  (*paw_last_onsite_atom_rho_diag0)[ia] = atom_rho_diag0;
  (*paw_last_onsite_atom_rho_trace)[ia] = atom_rho_trace;
  (*paw_last_onsite_atom_nproj)[ia] = nproj;
  (*paw_last_onsite_atom_n_active)[ia] = n_active;
  (*paw_last_onsite_atom_occ_ref_scale)[ia] = atom_occ_ref_scale;
  (*paw_last_onsite_atom_rho_trace_with_ref)[ia] = atom_rho_trace_with_ref;
  (*paw_last_onsite_atom_rho_trace_reference_contrib)[ia] =
      atom_rho_trace_reference_contrib;
  (*paw_last_onsite_atom_rho_matrix_flat)[ia] = rho_proj;
  const auto& previous_rho_proj = (*previous_rho_matrix_flat)[ia];
  if (previous_rho_proj.size() == rho_proj.size()) {
    for (std::size_t idx = 0; idx < rho_proj.size(); ++idx) {
      const double delta = rho_proj[idx] - previous_rho_proj[idx];
      *onsite_rho_matrix_delta_norm_out += delta * delta;
    }
  }
  (*previous_rho_matrix_flat)[ia] = rho_proj;
  std::vector<double> rho_proj_with_ref = rho_proj;
  if (paw_enable_onsite_correction_capture) {
    for (int i = 0; i < nproj; ++i) {
      for (int j = 0; j < nproj; ++j) {
        rho_proj_with_ref[static_cast<std::size_t>(i * nproj + j)] +=
            atom_occ_ref_scale
            * species_data.onsite_ref_rho_ij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      }
    }
  }
  (*paw_last_onsite_atom_rho_matrix_with_ref_flat)[ia] = std::move(rho_proj_with_ref);
  std::vector<double> rho_channel_with_ref = rho_channel_flat;
  (*paw_last_onsite_atom_rho_channel_flat)[ia] = rho_channel_flat;
  if (paw_enable_onsite_correction_capture && !rho_channel_with_ref.empty()) {
    const auto rho_ref_channel = expand_projector_matrix_to_channels(
        species_data.onsite_ref_rho_ij,
        species_data,
        "PAW augmentation callback: reference occupancy channel expansion");
    const int n_channels = static_cast<int>(rho_ref_channel.size());
    if (static_cast<int>(rho_channel_with_ref.size()) < n_channels * n_channels) {
      throw std::runtime_error(
          "PAW augmentation callback: channel rho_ij with-ref size mismatch");
    }
    for (int c = 0; c < n_channels; ++c) {
      for (int cp = 0; cp < n_channels; ++cp) {
          rho_channel_with_ref[static_cast<std::size_t>(c * n_channels + cp)] +=
            atom_occ_ref_scale
            * rho_ref_channel[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)];
      }
    }
  }
  (*paw_last_onsite_atom_rho_channel_with_ref_flat)[ia] = rho_channel_with_ref;
  if (!rho_channel_flat.empty()) {
    (*paw_last_onsite_atom_rho_lm_flat)[ia] =
        build_projection_density_moments_from_matrix(
            species_data,
            rho_channel_flat,
            "PAW augmentation callback: runtime projection-density moments");
  }
  if (!rho_channel_with_ref.empty()) {
    (*paw_last_onsite_atom_rho_lm_with_ref_flat)[ia] =
        build_projection_density_moments_from_matrix(
            species_data,
            rho_channel_with_ref,
            "PAW augmentation callback: runtime projection-density moments with reference");
  }
  // Cycle-13 authoritative convention: reference nuclear/local subtraction is
  // computed from POTCAR radial reference densities alone (no runtime rho_ij scaling).
  // A fixed 1/(4*pi) factor keeps reference occupancy -> rho(r) conversion on
  // the same radial-density convention used by the one-center integrals.
  const double atom_ref_norm_ratio = 1.0;
  const double atom_ref_norm_scale =
      paw_onsite_nuclear_local_reference_subtraction_scale_capture
      / (4.0 * materialdft::PI);
  (*paw_last_onsite_atom_ref_norm_ratio)[ia] = atom_ref_norm_ratio;
  (*paw_last_onsite_atom_ref_norm_scale)[ia] = atom_ref_norm_scale;
  profile_charge += deposit_compensation_channel_density_to_grid(
      rho_channel_with_ref,
      species_data,
      atom_interp_capture[ia],
      dv_capture,
      rho_aug_r_out);
  if (paw_enable_onsite_correction_capture) {
    if (can_eval_radial_density) {
      const auto rho_ae = build_density_from_partial_waves(
          species_data.radial_grid_bohr,
          rho_proj_active,
          species_data.onsite_phi_ae,
          &species_data.projector_l,
          n_active);
      const auto rho_ps = build_density_from_partial_waves(
          species_data.radial_grid_bohr,
          rho_proj_active,
          species_data.onsite_phi_ps,
          &species_data.projector_l,
          n_active);
      const double atom_charge_ae = radial_integral_4pi(
          species_data.radial_grid_bohr,
          rho_ae,
          "PAW augmentation callback: atom_charge_ae");
      const double atom_charge_ps = radial_integral_4pi(
          species_data.radial_grid_bohr,
          rho_ps,
          "PAW augmentation callback: atom_charge_ps");
      const double atom_charge_delta = atom_charge_ae - atom_charge_ps;
      (*paw_last_onsite_atom_valence_charge_ae)[ia] = atom_charge_ae;
      (*paw_last_onsite_atom_valence_charge_ps)[ia] = atom_charge_ps;
      (*paw_last_onsite_atom_charge_delta)[ia] = atom_charge_delta;
      (*paw_last_onsite_atom_q_contract_raw)[ia] = atom_q_contract_raw;
      (*paw_last_onsite_atom_q_contract_total)[ia] = atom_q_contract_total;
      (*paw_last_onsite_atom_q_contract_reference_contrib)[ia] =
          atom_q_contract_reference_contrib;
      (*paw_last_onsite_atom_q_contract_active_raw)[ia] = atom_q_contract_active_raw;
      (*paw_last_onsite_atom_q_contract_active)[ia] = atom_q_contract_active;
      (*paw_last_onsite_atom_q_contract_active_reference_contrib)[ia] =
          atom_q_contract_active_reference_contrib;
      (*paw_last_onsite_atom_charge_delta_minus_q)[ia] =
          atom_charge_delta - atom_q_contract_total;
      atom_comp_charge = radial_integral_4pi(
          species_data.radial_grid_bohr,
          radial_profile_onsite,
          "PAW augmentation callback: atom_comp_charge");
      (*paw_last_onsite_atom_comp_charge)[ia] = atom_comp_charge;
      (*paw_last_onsite_atom_comp_charge_minus_q)[ia] =
          atom_comp_charge - atom_q_contract_total;
      if (can_eval_radial_onsite_energy) {
        const bool include_core_in_hartree_mode =
            paw_radial_onsite_core_mode_capture == "hartree_only"
            || paw_radial_onsite_core_mode_capture == "hartree_and_xc";
        const bool include_core_in_hartree_ae =
            include_core_in_hartree_mode
            && paw_radial_onsite_hartree_include_core_ae_capture;
        const bool include_core_in_hartree_ps =
            include_core_in_hartree_mode
            && paw_radial_onsite_hartree_include_core_ps_capture;
        const bool include_core_in_xc =
            paw_radial_onsite_core_mode_capture == "xc_only"
            || paw_radial_onsite_core_mode_capture == "hartree_and_xc";
        const double core_hartree_ae_shift_ha =
            include_core_in_hartree_ae ? species_data.onsite_core_hartree_ae_ha : 0.0;
        const double core_hartree_ps_shift_ha =
            include_core_in_hartree_ps ? species_data.onsite_core_hartree_ps_ha : 0.0;
        const double core_xc_ae_shift_ha =
            include_core_in_xc ? species_data.onsite_core_xc_ae_ha : 0.0;
        const double core_xc_ps_shift_ha =
            include_core_in_xc ? species_data.onsite_core_xc_ps_ha : 0.0;
        const double core_nuclear_ae_shift_ha =
            include_core_in_hartree_ae ? species_data.onsite_core_nuclear_ae_ha : 0.0;
        const double core_local_ps_shift_ha =
            include_core_in_hartree_ps ? species_data.onsite_core_local_ps_ha : 0.0;
        const double atom_h_ae_val = hartree_energy_spherical(species_data.radial_grid_bohr, rho_ae);
        const double atom_h_ps_val = hartree_energy_spherical(species_data.radial_grid_bohr, rho_ps);
        double atom_h_ae_full = atom_h_ae_val;
        std::vector<double> rho_ae_h_base = rho_ae;
        std::vector<double> rho_ps_h_base = rho_ps;
        double comp_density_abs_max = 0.0;
        for (double value : radial_profile_onsite) {
          comp_density_abs_max = std::max(comp_density_abs_max, std::abs(value));
        }
        if (include_core_in_hartree_ae) {
          if (species_data.onsite_core_ae.size() == rho_ae_h_base.size()) {
            for (std::size_t ir = 0; ir < rho_ae_h_base.size(); ++ir) {
              rho_ae_h_base[ir] += species_data.onsite_core_ae[ir];
            }
          }
        }
        if (include_core_in_hartree_ps) {
          if (species_data.onsite_core_ps_hartree.size() == rho_ps_h_base.size()) {
            for (std::size_t ir = 0; ir < rho_ps_h_base.size(); ++ir) {
              rho_ps_h_base[ir] += species_data.onsite_core_ps_hartree[ir];
            }
          }
        }
        if (paw_onsite_hamiltonian_use_runtime_hartree_matrix_aug_capture
            && is >= 0
            && static_cast<std::size_t>(is) < species_runtime_hartree_matrix_sum.size()) {
          const auto v_h_ae_base = hartree_potential_spherical(
              species_data.radial_grid_bohr, rho_ae_h_base);
          const auto v_h_ps_base = hartree_potential_spherical(
              species_data.radial_grid_bohr, rho_ps_h_base);
          const auto hartree_ae_matrix = build_potential_matrix_from_partial_waves(
              species_data.radial_grid_bohr,
              v_h_ae_base,
              species_data.onsite_phi_ae,
              species_data.projector_l,
              n_active,
              "PAW augmentation callback: runtime_hartree_ae_matrix");
          const auto hartree_ps_matrix = build_potential_matrix_from_partial_waves(
              species_data.radial_grid_bohr,
              v_h_ps_base,
              species_data.onsite_phi_ps,
              species_data.projector_l,
              n_active,
              "PAW augmentation callback: runtime_hartree_ps_matrix");
          const double atom_hartree_ae_matrix_half =
              0.5 * contraction_ij(
                        rho_proj_active,
                        hartree_ae_matrix,
                        "PAW augmentation callback: runtime_hartree_ae_matrix_half");
          const double atom_hartree_ps_matrix_half =
              0.5 * contraction_ij(
                        rho_proj_active,
                        hartree_ps_matrix,
                        "PAW augmentation callback: runtime_hartree_ps_matrix_half");
          (*paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom)[ia] =
              atom_hartree_ae_matrix_half;
          (*paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom)[ia] =
              atom_hartree_ps_matrix_half;
          (*paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom)[ia] =
              atom_hartree_ae_matrix_half - atom_hartree_ps_matrix_half;
          auto& species_runtime_hartree =
              species_runtime_hartree_matrix_sum[static_cast<std::size_t>(is)];
          double species_runtime_hartree_trace = 0.0;
          for (int i = 0; i < n_active; ++i) {
            for (int j = 0; j < n_active; ++j) {
              const double value =
                  hartree_ae_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                  - hartree_ps_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
              species_runtime_hartree[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] += value;
              if (i == j) {
                species_runtime_hartree_trace += value;
              }
            }
          }
          (*paw_last_runtime_hartree_trace_by_species)[static_cast<std::size_t>(is)] +=
              species_runtime_hartree_trace;
          species_runtime_hartree_count[static_cast<std::size_t>(is)] += 1;
        }
        if (include_core_in_hartree_ae) {
          atom_h_ae_full =
              hartree_energy_spherical(species_data.radial_grid_bohr, rho_ae_h_base)
              - core_hartree_ae_shift_ha;
        }
        atom_hartree_ps_base =
            hartree_energy_spherical(species_data.radial_grid_bohr, rho_ps_h_base)
            - core_hartree_ps_shift_ha;
        double atom_h_ps_full = atom_hartree_ps_base;
        if (comp_density_abs_max > 1e-14) {
          atom_hartree_comp_self =
              hartree_energy_spherical(species_data.radial_grid_bohr, radial_profile_onsite);
          std::vector<double> rho_ps_h_with_comp = rho_ps_h_base;
          for (std::size_t ir = 0; ir < rho_ps_h_with_comp.size(); ++ir) {
            rho_ps_h_with_comp[ir] += radial_profile_onsite[ir];
          }
          atom_h_ps_full = hartree_energy_spherical(
              species_data.radial_grid_bohr, rho_ps_h_with_comp)
              - core_hartree_ps_shift_ha;
          atom_hartree_comp_cross =
              atom_h_ps_full - atom_hartree_ps_base - atom_hartree_comp_self;
        }
        atom_hartree_comp_total = atom_hartree_comp_self + atom_hartree_comp_cross;
        atom_hartree_comp_decomp_residual = std::abs(
            atom_h_ps_full - (atom_hartree_ps_base + atom_hartree_comp_total));
        std::vector<double> v_smooth_atom_radial;
        if (!v_smooth_electro_r_ev.empty()) {
          v_smooth_atom_radial = spherical_average_field_on_radial_grid(
              v_smooth_electro_r_ev,
              atom_interp_capture[ia],
              species_data.radial_grid_bohr);
          if (v_smooth_atom_radial.size() != species_data.radial_grid_bohr.size()) {
            throw std::runtime_error(
                "PAW augmentation callback: smooth potential/radial profile size mismatch");
          }
          atom_smooth_electro_ae = radial_integral_4pi_product(
              species_data.radial_grid_bohr,
              rho_ae_h_base,
              v_smooth_atom_radial,
              "PAW augmentation callback: atom_smooth_electro_ae");
        }
        if (paw_apply_onsite_ebar_compensation_term_capture
            && comp_density_abs_max > 1e-14) {
          atom_ebar_comp = radial_integral_4pi_product(
              species_data.radial_grid_bohr,
              radial_profile_onsite,
              v_smooth_atom_radial,
              "PAW augmentation callback: atom_ebar_comp");
          atom_hartree_ps += atom_ebar_comp;
          atom_hartree -= atom_ebar_comp;
        }
        atom_nuclear_ae = nuclear_attraction_energy_spherical(
            species_data.radial_grid_bohr,
            rho_ae_h_base,
            species_data.onsite_nuclear_charge,
            "PAW augmentation callback: atom_nuclear_ae");
        atom_nuclear_ae -= core_nuclear_ae_shift_ha;
        if (!species_data.onsite_local_potential_ha.empty()) {
          std::vector<double> rho_ps_local_base = rho_ps;
          if (include_core_in_hartree_ps
              && species_data.onsite_core_ps.size() == rho_ps_local_base.size()) {
            for (std::size_t ir = 0; ir < rho_ps_local_base.size(); ++ir) {
              rho_ps_local_base[ir] += species_data.onsite_core_ps[ir];
            }
          }
          if (species_data.onsite_local_potential_ha.size() != rho_ps_local_base.size()) {
            throw std::runtime_error(
                "PAW augmentation callback: local potential/radial density size mismatch");
          }
          atom_local_ps_base = local_potential_energy_spherical(
              species_data.radial_grid_bohr,
              rho_ps_local_base,
              species_data.onsite_local_potential_ha,
              "PAW augmentation callback: atom_local_ps_base");
          if (!v_smooth_atom_radial.empty()) {
            atom_smooth_electro_ps_base = radial_integral_4pi_product(
                species_data.radial_grid_bohr,
                rho_ps_local_base,
                v_smooth_atom_radial,
                "PAW augmentation callback: atom_smooth_electro_ps_base");
          }
          atom_local_ps_base -= core_local_ps_shift_ha;
          atom_local_ps = atom_local_ps_base;
          if (comp_density_abs_max > 1e-14) {
            std::vector<double> rho_ps_local = rho_ps_local_base;
            for (std::size_t ir = 0; ir < rho_ps_local.size(); ++ir) {
              rho_ps_local[ir] += radial_profile_onsite[ir];
            }
            atom_local_ps = local_potential_energy_spherical(
                species_data.radial_grid_bohr,
                rho_ps_local,
                species_data.onsite_local_potential_ha,
                "PAW augmentation callback: atom_local_ps");
            if (!v_smooth_atom_radial.empty()) {
              atom_smooth_electro_ps_total = radial_integral_4pi_product(
                  species_data.radial_grid_bohr,
                  rho_ps_local,
                  v_smooth_atom_radial,
                  "PAW augmentation callback: atom_smooth_electro_ps_total");
            }
            atom_local_ps -= core_local_ps_shift_ha;
            atom_local_ps_comp = atom_local_ps - atom_local_ps_base;
            atom_smooth_electro_comp =
                atom_smooth_electro_ps_total - atom_smooth_electro_ps_base;
          } else {
            atom_smooth_electro_ps_total = atom_smooth_electro_ps_base;
          }
        } else {
          atom_smooth_electro_ps_total = atom_smooth_electro_ps_base;
        }
        // Keep reference subtraction on the same core-offset convention as
        // runtime channels: if runtime removes static core-only constants,
        // reference terms must remove the same offsets before scaling.
        const double ref_nuclear_ae = (
            include_core_in_hartree_ae
                ? species_data.onsite_ref_nuclear_ae_with_core_ha
                : species_data.onsite_ref_nuclear_ae_no_core_ha)
            - core_nuclear_ae_shift_ha;
        const double ref_local_ps = (
            include_core_in_hartree_ps
                ? species_data.onsite_ref_local_ps_with_core_ha
                : species_data.onsite_ref_local_ps_no_core_ha)
            - core_local_ps_shift_ha;
        atom_nuclear_ae_ref_shift =
            atom_ref_norm_scale * ref_nuclear_ae;
        atom_local_ps_ref_shift =
            atom_ref_norm_scale * ref_local_ps;
        atom_nuclear_ae -= atom_nuclear_ae_ref_shift;
        atom_local_ps -= atom_local_ps_ref_shift;
        const double atom_xc_ae_val =
            xc_energy_spherical(species_data.radial_grid_bohr, rho_ae, xc_functional_capture);
        const double atom_xc_ps_val =
            xc_energy_spherical(species_data.radial_grid_bohr, rho_ps, xc_functional_capture);
        std::vector<double> rho_ae_xc = rho_ae;
        std::vector<double> rho_ps_xc = rho_ps;
        if (include_core_in_xc) {
          if (species_data.onsite_core_ae.size() == rho_ae_xc.size()) {
            for (std::size_t ir = 0; ir < rho_ae_xc.size(); ++ir) {
              rho_ae_xc[ir] += species_data.onsite_core_ae[ir];
            }
          }
          if (species_data.onsite_core_ps.size() == rho_ps_xc.size()) {
            for (std::size_t ir = 0; ir < rho_ps_xc.size(); ++ir) {
              rho_ps_xc[ir] += species_data.onsite_core_ps[ir];
            }
          }
        }
        if (comp_density_abs_max > 1e-14) {
          for (std::size_t ir = 0; ir < rho_ps_xc.size(); ++ir) {
            rho_ps_xc[ir] += radial_profile_onsite[ir];
          }
        }
        const double atom_xc_ae_full =
            xc_energy_spherical(
                species_data.radial_grid_bohr,
                rho_ae_xc,
                xc_functional_capture)
            - core_xc_ae_shift_ha;
        const double atom_xc_ps_full =
            xc_energy_spherical(
                species_data.radial_grid_bohr,
                rho_ps_xc,
                xc_functional_capture)
            - core_xc_ps_shift_ha;
        (*paw_last_onsite_atom_hartree_core_shift_ae)[ia] = atom_h_ae_full - atom_h_ae_val;
        (*paw_last_onsite_atom_hartree_core_shift_ps)[ia] =
            atom_hartree_ps_base - atom_h_ps_val;
        (*paw_last_onsite_atom_xc_core_shift_ae)[ia] =
            atom_xc_ae_full - atom_xc_ae_val;
        (*paw_last_onsite_atom_xc_core_shift_ps)[ia] =
            atom_xc_ps_full - atom_xc_ps_val;
        atom_hartree_ae += atom_h_ae_full;
        atom_hartree_ps += atom_h_ps_full;
        atom_hartree += atom_h_ae_full - atom_h_ps_full;
        atom_xc_ae += atom_xc_ae_full;
        atom_xc_ps += atom_xc_ps_full;
        atom_xc += atom_xc_ae_full - atom_xc_ps_full;
        if (n_active < nproj) {
          const double q_residual = atom_q_contract_total - atom_q_contract_active;
          atom_hartree_ae += species_data.onsite_lambda_h_ae * q_residual;
          atom_hartree_ps_base += species_data.onsite_lambda_h_ps * q_residual;
          atom_hartree_ps += species_data.onsite_lambda_h_ps * q_residual;
          atom_hartree += species_data.onsite_lambda_h * q_residual;
          atom_xc_ae += species_data.onsite_lambda_xc_ae * q_residual;
          atom_xc_ps += species_data.onsite_lambda_xc_ps * q_residual;
          atom_xc += species_data.onsite_lambda_xc * q_residual;
        }
        atom_hartree_comp_decomp_residual = std::abs(
            atom_hartree_ps - (atom_hartree_ps_base + atom_hartree_comp_total));
        if (paw_apply_onsite_nuclear_local_terms_capture) {
          atom_hartree_ae += atom_nuclear_ae;
          atom_hartree_ps += atom_local_ps;
          atom_hartree += atom_nuclear_ae - atom_local_ps;
        }
      } else {
        atom_hartree_ae += species_data.onsite_lambda_h_ae * atom_q_contract_total;
        atom_hartree_ps += species_data.onsite_lambda_h_ps * atom_q_contract_total;
        atom_hartree_ps_base = atom_hartree_ps;
        atom_hartree += species_data.onsite_lambda_h * atom_q_contract_total;
        atom_xc_ae += species_data.onsite_lambda_xc_ae * atom_q_contract_total;
        atom_xc_ps += species_data.onsite_lambda_xc_ps * atom_q_contract_total;
        atom_xc += species_data.onsite_lambda_xc * atom_q_contract_total;
      }
    } else {
      atom_hartree_ae += species_data.onsite_lambda_h_ae * atom_q_contract_total;
      atom_hartree_ps += species_data.onsite_lambda_h_ps * atom_q_contract_total;
      atom_hartree_ps_base = atom_hartree_ps;
      atom_hartree += species_data.onsite_lambda_h * atom_q_contract_total;
      atom_xc_ae += species_data.onsite_lambda_xc_ae * atom_q_contract_total;
      atom_xc_ps += species_data.onsite_lambda_xc_ps * atom_q_contract_total;
      atom_xc += species_data.onsite_lambda_xc * atom_q_contract_total;
    }
  }
  if (paw_enable_onsite_correction_capture) {
    (*paw_last_onsite_atom_ae_kinetic_ha)[ia] = atom_kinetic_ae;
    (*paw_last_onsite_atom_ps_kinetic_ha)[ia] = atom_kinetic_ps;
    (*paw_last_onsite_atom_ae_hartree_ha)[ia] = atom_hartree_ae;
    (*paw_last_onsite_atom_ps_hartree_base_ha)[ia] = atom_hartree_ps_base;
    (*paw_last_onsite_atom_ps_hartree_ha)[ia] = atom_hartree_ps;
    (*paw_last_onsite_atom_hartree_comp_self_ha)[ia] = atom_hartree_comp_self;
    (*paw_last_onsite_atom_hartree_comp_cross_ha)[ia] = atom_hartree_comp_cross;
    (*paw_last_onsite_atom_hartree_comp_total_ha)[ia] = atom_hartree_comp_total;
    (*paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha)[ia] =
        atom_hartree_comp_decomp_residual;
    (*paw_last_onsite_atom_ae_nuclear_ha)[ia] = atom_nuclear_ae;
    (*paw_last_onsite_atom_ae_nuclear_ref_shift_ha)[ia] = atom_nuclear_ae_ref_shift;
    (*paw_last_onsite_atom_ps_local_potential_base_ha)[ia] = atom_local_ps_base;
    (*paw_last_onsite_atom_ps_local_potential_comp_ha)[ia] = atom_local_ps_comp;
    (*paw_last_onsite_atom_ps_local_ref_shift_ha)[ia] = atom_local_ps_ref_shift;
    (*paw_last_onsite_atom_ps_local_potential_ha)[ia] = atom_local_ps;
    (*paw_last_onsite_atom_smooth_electro_ps_base_ha)[ia] = atom_smooth_electro_ps_base;
    (*paw_last_onsite_atom_smooth_electro_comp_ha)[ia] = atom_smooth_electro_comp;
    (*paw_last_onsite_atom_smooth_electro_ps_total_ha)[ia] = atom_smooth_electro_ps_total;
    (*paw_last_onsite_atom_smooth_electro_ae_ha)[ia] = atom_smooth_electro_ae;
    (*paw_last_onsite_atom_ebar_compensation_ha)[ia] = atom_ebar_comp;
    (*paw_last_onsite_atom_ae_xc_ha)[ia] = atom_xc_ae;
    (*paw_last_onsite_atom_ps_xc_ha)[ia] = atom_xc_ps;
    onsite_kinetic_ae += atom_kinetic_ae;
    onsite_kinetic_ps += atom_kinetic_ps;
    onsite_kinetic += atom_kinetic;
    onsite_hartree_ae += atom_hartree_ae;
    onsite_hartree_ps += atom_hartree_ps;
    onsite_nuclear_ae += atom_nuclear_ae;
    onsite_local_ps += atom_local_ps;
    onsite_hartree += atom_hartree;
    onsite_xc_ae += atom_xc_ae;
    onsite_xc_ps += atom_xc_ps;
    onsite_xc += atom_xc;
  }
}

if (paw_onsite_hamiltonian_use_runtime_hartree_matrix_aug_capture) {
  paw_last_runtime_hartree_matrix_by_species->assign(
      species_runtime_hartree_matrix_sum.begin(),
      species_runtime_hartree_matrix_sum.end());
  for (std::size_t is = 0; is < species_runtime_hartree_matrix_sum.size(); ++is) {
    const int count = species_runtime_hartree_count[is];
    if (count <= 0) {
      (*paw_last_runtime_hartree_trace_by_species)[is] = 0.0;
      continue;
    }
    const double inv_count = 1.0 / static_cast<double>(count);
    auto& matrix = (*paw_last_runtime_hartree_matrix_by_species)[is];
    double trace = 0.0;
    for (std::size_t i = 0; i < matrix.size(); ++i) {
      for (std::size_t j = 0; j < matrix[i].size(); ++j) {
        matrix[i][j] *= inv_count;
        if (i == j) {
          trace += matrix[i][j];
        }
      }
    }
    (*paw_last_runtime_hartree_trace_by_species)[is] = trace;
  }
}

double aug_integral = 0.0;
double aug_abs_max = 0.0;
for (int ir = 0; ir < n_grid; ++ir) {
  const double rho = (*rho_aug_r_out)[static_cast<std::size_t>(ir)];
  aug_integral += rho * dv_capture;
  aug_abs_max = std::max(aug_abs_max, std::abs(rho));
}
*rho_aug_integral_out = aug_integral;
*rho_aug_abs_max_out = aug_abs_max;
*paw_last_aug_matrix_charge = matrix_charge;
*paw_last_aug_profile_charge = profile_charge;
*paw_last_aug_charge_closure_abs = std::abs(aug_integral - profile_charge);
*paw_last_onsite_ae_kinetic_ha = onsite_kinetic_ae;
*paw_last_onsite_ps_kinetic_ha = onsite_kinetic_ps;
*paw_last_onsite_ae_hartree_ha = onsite_hartree_ae;
*paw_last_onsite_ps_hartree_ha = onsite_hartree_ps;
*paw_last_onsite_ae_nuclear_ha = onsite_nuclear_ae;
*paw_last_onsite_ps_local_potential_ha = onsite_local_ps;
*paw_last_onsite_ae_xc_ha = onsite_xc_ae;
*paw_last_onsite_ps_xc_ha = onsite_xc_ps;
*paw_last_one_center_occupancy_source =
    "runtime_augmentation_one_center_occupancy";
*paw_last_one_center_occupancy_generation =
    std::max(1, *paw_last_one_center_occupancy_generation + 1);
*onsite_kin_ha_out = onsite_kinetic;
*onsite_hartree_ha_out = onsite_hartree;
*onsite_xc_ha_out = onsite_xc;
*onsite_total_ha_out = onsite_kinetic + onsite_hartree + onsite_xc;
*onsite_rho_matrix_delta_norm_out =
    std::sqrt(std::max(0.0, *onsite_rho_matrix_delta_norm_out));
  };
}

}  // namespace materialdft
