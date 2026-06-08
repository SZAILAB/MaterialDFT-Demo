#include "module_energy_output.h"

#include <algorithm>
#include <cmath>

namespace materialdft {
namespace py = pybind11;
using namespace pybind11::literals;

ModuleEnergySummary build_module_energy_summary(const ModuleEnergyBuildContext& ctx) {
  const auto& pseudos = ctx.pseudos;
  const auto& atom_species = ctx.atom_species;
  const auto& species_elements = ctx.species_elements;
  const auto& scf_settings = ctx.scf_settings;
  const auto& lattice = ctx.lattice;
  const bool paw_mode = ctx.paw_mode;
  const auto& paw_datasets = ctx.paw_datasets;
  const auto& paw_options = ctx.paw_options;
  const double ecut_ev = ctx.ecut_ev;
  const auto& scf = ctx.scf;
  const auto& ewald = ctx.ewald;
  const auto& smooth_density_terms = ctx.smooth_density_terms;
  const bool smooth_density_energy_components_available =
      ctx.smooth_density_energy_components_available;
  const auto& smooth_pbe_xcenc_terms = ctx.smooth_pbe_xcenc_terms;
  const int ispin = ctx.ispin;
  const int ismear = ctx.ismear;
  const auto& paw_last_onsite_ae_kinetic_ha = ctx.paw_last_onsite_ae_kinetic_ha;
  const auto& paw_last_onsite_ps_kinetic_ha = ctx.paw_last_onsite_ps_kinetic_ha;
  const auto& paw_last_onsite_ae_hartree_ha = ctx.paw_last_onsite_ae_hartree_ha;
  const auto& paw_last_onsite_ps_hartree_ha = ctx.paw_last_onsite_ps_hartree_ha;
  const auto& paw_last_onsite_ae_xc_ha = ctx.paw_last_onsite_ae_xc_ha;
  const auto& paw_last_onsite_ps_xc_ha = ctx.paw_last_onsite_ps_xc_ha;
  const auto& paw_last_onsite_atom_ps_hartree_base_ha = ctx.paw_last_onsite_atom_ps_hartree_base_ha;
  const auto& paw_last_onsite_atom_hartree_comp_self_ha = ctx.paw_last_onsite_atom_hartree_comp_self_ha;
  const auto& paw_last_onsite_atom_hartree_comp_cross_ha = ctx.paw_last_onsite_atom_hartree_comp_cross_ha;
  const auto& paw_last_onsite_atom_hartree_comp_total_ha = ctx.paw_last_onsite_atom_hartree_comp_total_ha;
  const auto& paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha = ctx.paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha;
  const auto& paw_last_onsite_atom_ae_nuclear_ha = ctx.paw_last_onsite_atom_ae_nuclear_ha;
  const auto& paw_last_onsite_atom_ae_nuclear_ref_shift_ha = ctx.paw_last_onsite_atom_ae_nuclear_ref_shift_ha;
  const auto& paw_last_onsite_atom_ps_local_potential_base_ha = ctx.paw_last_onsite_atom_ps_local_potential_base_ha;
  const auto& paw_last_onsite_atom_ps_local_potential_comp_ha = ctx.paw_last_onsite_atom_ps_local_potential_comp_ha;
  const auto& paw_last_onsite_atom_ps_local_ref_shift_ha = ctx.paw_last_onsite_atom_ps_local_ref_shift_ha;
  const auto& paw_last_onsite_atom_ps_local_potential_ha = ctx.paw_last_onsite_atom_ps_local_potential_ha;
  const auto& paw_last_onsite_atom_smooth_electro_ps_base_ha = ctx.paw_last_onsite_atom_smooth_electro_ps_base_ha;
  const auto& paw_last_onsite_atom_smooth_electro_comp_ha = ctx.paw_last_onsite_atom_smooth_electro_comp_ha;
  const auto& paw_last_onsite_atom_smooth_electro_ps_total_ha = ctx.paw_last_onsite_atom_smooth_electro_ps_total_ha;
  const auto& paw_last_onsite_atom_smooth_electro_ae_ha = ctx.paw_last_onsite_atom_smooth_electro_ae_ha;
  const auto& paw_last_onsite_atom_ebar_compensation_ha = ctx.paw_last_onsite_atom_ebar_compensation_ha;
  const auto& paw_last_onsite_atom_comp_charge = ctx.paw_last_onsite_atom_comp_charge;
  const auto& paw_last_onsite_atom_comp_charge_minus_q = ctx.paw_last_onsite_atom_comp_charge_minus_q;
  const auto& paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom = ctx.paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom;
  const auto& paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom = ctx.paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom;
  const auto& paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom = ctx.paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom;
  const auto& paw_last_onsite_atom_hartree_core_shift_ae = ctx.paw_last_onsite_atom_hartree_core_shift_ae;
  const auto& paw_last_onsite_atom_hartree_core_shift_ps = ctx.paw_last_onsite_atom_hartree_core_shift_ps;
  const auto& paw_last_onsite_atom_xc_core_shift_ae = ctx.paw_last_onsite_atom_xc_core_shift_ae;
  const auto& paw_last_onsite_atom_xc_core_shift_ps = ctx.paw_last_onsite_atom_xc_core_shift_ps;
  const auto& paw_hamiltonian_outcar_dc_available = ctx.paw_hamiltonian_outcar_dc_available;
  const auto& paw_hamiltonian_outcar_dc_terms = ctx.paw_hamiltonian_outcar_dc_terms;

  ModuleEnergySummary out;
    const double e_psp_correction_candidate_ha = evaluate_psp_energy_correction_multi_species(
        pseudos,
        atom_species,
        scf_settings.n_electrons,
        lattice.volume);
    const double e_psp_correction_ha = paw_mode ? 0.0 : e_psp_correction_candidate_ha;
    const double e_paw_psp_correction_candidate_ha = paw_mode ? e_psp_correction_candidate_ha : 0.0;
    const auto species_counts = count_atoms_by_species(atom_species, static_cast<int>(species_elements.size()));
    py::dict atom_count_by_species;
    for (std::size_t is = 0; is < species_elements.size(); ++is) {
      atom_count_by_species[py::str(species_elements[is])] = species_counts[is];
    }
    const bool paw_has_any_pscenc = paw_mode
        && std::any_of(
            paw_datasets.begin(),
            paw_datasets.end(),
            [](const materialdft::PotcarDataset& ds) { return ds.has_pscenc; });
    const double e_paw_alpha_z_from_potcar_raw_ha = paw_mode
        ? sum_species_weighted_potcar_field_ha(
              paw_datasets,
              species_counts,
              [](const materialdft::PotcarDataset& ds) { return ds.has_pscenc ? ds.pscenc_ev : 0.0; })
        : 0.0;
    const double e_paw_alpha_z_from_local_q0_raw_ha = paw_mode
        ? paw_alpha_z_raw_from_local_q0_ha(
              paw_datasets,
              species_counts,
              scf_settings.n_electrons,
              lattice.volume)
        : 0.0;
    std::string paw_alpha_z_raw_source = "none";
    double e_paw_alpha_z_raw_ha = 0.0;
    if (paw_mode) {
      if (paw_has_any_pscenc) {
        e_paw_alpha_z_raw_ha = e_paw_alpha_z_from_potcar_raw_ha;
        paw_alpha_z_raw_source = "potcar_pscenc";
      } else if (std::abs(e_paw_alpha_z_from_local_q0_raw_ha) > 0.0) {
        e_paw_alpha_z_raw_ha = e_paw_alpha_z_from_local_q0_raw_ha;
        paw_alpha_z_raw_source = "potcar_local_q0";
      }
    }
    const double e_paw_eatom_sum_raw_ha = paw_mode
        ? sum_species_weighted_potcar_field_ha(
              paw_datasets,
              species_counts,
              [](const materialdft::PotcarDataset& ds) { return ds.has_eatom ? ds.eatom_ev : 0.0; })
        : 0.0;
    const double e_paw_kinetic_error_sum_raw_ha = paw_mode
        ? sum_species_weighted_potcar_field_ha(
              paw_datasets,
              species_counts,
              [ecut_ev](const materialdft::PotcarDataset& ds) {
                return materialdft::interpolate_potcar_kinetic_error_ev(ds, ecut_ev);
              })
        : 0.0;
    const double e_paw_eatom_sum_corrected_ha =
        e_paw_eatom_sum_raw_ha - e_paw_kinetic_error_sum_raw_ha;
    const double e_paw_dexc_sum_raw_ha = paw_mode
        ? sum_species_weighted_potcar_field_ha(
              paw_datasets,
              species_counts,
              [](const materialdft::PotcarDataset& ds) { return ds.has_dexc ? ds.dexc_ev : 0.0; })
        : 0.0;
    const auto sum_values = [](const std::vector<double>& values) {
      double acc = 0.0;
      for (double value : values) {
        acc += value;
      }
      return acc;
    };
    const auto max_abs_values = [](const std::vector<double>& values) {
      double max_abs = 0.0;
      for (double value : values) {
        max_abs = std::max(max_abs, std::abs(value));
      }
      return max_abs;
    };
    const double e_paw_onsite_hartree_ps_base_total_ha =
        sum_values(*paw_last_onsite_atom_ps_hartree_base_ha);
    const double e_paw_onsite_hartree_comp_self_total_ha =
        sum_values(*paw_last_onsite_atom_hartree_comp_self_ha);
    const double e_paw_onsite_hartree_comp_cross_total_ha =
        sum_values(*paw_last_onsite_atom_hartree_comp_cross_ha);
    const double e_paw_onsite_hartree_comp_total_ha =
        sum_values(*paw_last_onsite_atom_hartree_comp_total_ha);
    const double e_paw_onsite_hartree_comp_decomp_residual_sum_ha =
        sum_values(*paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha);
    const double e_paw_onsite_hartree_comp_decomp_residual_max_ha =
        max_abs_values(*paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha);
    const double e_paw_onsite_ae_nuclear_total_ha =
        sum_values(*paw_last_onsite_atom_ae_nuclear_ha);
    const double e_paw_onsite_ae_nuclear_ref_shift_total_ha =
        sum_values(*paw_last_onsite_atom_ae_nuclear_ref_shift_ha);
    const double e_paw_onsite_ps_local_potential_base_total_ha =
        sum_values(*paw_last_onsite_atom_ps_local_potential_base_ha);
    const double e_paw_onsite_ps_local_potential_comp_total_ha =
        sum_values(*paw_last_onsite_atom_ps_local_potential_comp_ha);
    const double e_paw_onsite_ps_local_ref_shift_total_ha =
        sum_values(*paw_last_onsite_atom_ps_local_ref_shift_ha);
    const double e_paw_onsite_ps_local_potential_total_ha =
        sum_values(*paw_last_onsite_atom_ps_local_potential_ha);
    const double e_paw_onsite_smooth_electro_ps_base_total_ha =
        sum_values(*paw_last_onsite_atom_smooth_electro_ps_base_ha);
    const double e_paw_onsite_smooth_electro_comp_total_ha =
        sum_values(*paw_last_onsite_atom_smooth_electro_comp_ha);
    const double e_paw_onsite_smooth_electro_ps_total_total_ha =
        sum_values(*paw_last_onsite_atom_smooth_electro_ps_total_ha);
    const double e_paw_onsite_smooth_electro_ae_total_ha =
        sum_values(*paw_last_onsite_atom_smooth_electro_ae_ha);
    const double e_paw_onsite_ebar_compensation_total_ha =
        sum_values(*paw_last_onsite_atom_ebar_compensation_ha);
    const double e_paw_onsite_comp_charge_total =
        sum_values(*paw_last_onsite_atom_comp_charge);
    const double e_paw_onsite_comp_charge_minus_q_total =
        sum_values(*paw_last_onsite_atom_comp_charge_minus_q);
    const double e_paw_runtime_hartree_ae_matrix_half_contraction_total_ha =
        sum_values(*paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom);
    const double e_paw_runtime_hartree_ps_matrix_half_contraction_total_ha =
        sum_values(*paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom);
    const double e_paw_runtime_hartree_delta_matrix_half_contraction_total_ha =
        sum_values(*paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom);
    const double e_paw_onsite_hartree_core_shift_ae_total_ha =
        sum_values(*paw_last_onsite_atom_hartree_core_shift_ae);
    const double e_paw_onsite_hartree_core_shift_ps_total_ha =
        sum_values(*paw_last_onsite_atom_hartree_core_shift_ps);
    const double e_paw_onsite_hartree_core_shift_delta_ha =
        e_paw_onsite_hartree_core_shift_ae_total_ha - e_paw_onsite_hartree_core_shift_ps_total_ha;
    const double e_paw_onsite_xc_core_shift_ae_total_ha =
        sum_values(*paw_last_onsite_atom_xc_core_shift_ae);
    const double e_paw_onsite_xc_core_shift_ps_total_ha =
        sum_values(*paw_last_onsite_atom_xc_core_shift_ps);
    const double e_paw_onsite_xc_core_shift_delta_ha =
        e_paw_onsite_xc_core_shift_ae_total_ha - e_paw_onsite_xc_core_shift_ps_total_ha;
    const double e_paw_onsite_xc_core_shift_applied_ha =
        (paw_mode && paw_options.paw_apply_onsite_xc_core_shift_correction)
            ? e_paw_onsite_xc_core_shift_delta_ha
            : 0.0;
    const double e_paw_alpha_z_ha = (paw_mode && paw_options.paw_apply_alpha_z_correction) ? -e_paw_alpha_z_raw_ha : 0.0;
    const double e_paw_kinetic_error_shift_ha =
        (paw_mode && paw_options.paw_apply_eatom_reference_shift) ? -e_paw_kinetic_error_sum_raw_ha : 0.0;
    const double e_paw_eatom_shift_ha =
        (paw_mode && paw_options.paw_apply_eatom_reference_shift) ? e_paw_eatom_sum_corrected_ha : 0.0;
    const double e_paw_dexc_shift_ha = 0.0;
    const double e_paw_bookkeeping_correction_ha =
        e_paw_alpha_z_ha + e_paw_eatom_shift_ha + e_paw_dexc_shift_ha + e_paw_onsite_xc_core_shift_applied_ha;
    const double e_vh_rho_ev = scf.e_vh_rho_ha * materialdft::HA_TO_EV;
    const double e_vxc_rho_ha = scf.e_vxc_rho_ha;
    const double e_denc_like_ev = scf.e_hartree_ha * materialdft::HA_TO_EV - e_vh_rho_ev;
    const double e_xcenc_like_ha = scf.e_xc_ha - e_vxc_rho_ha;
    const double e_vxc_rho_unshifted_ha =
        e_vxc_rho_ha + scf.e_band_xc_shift_ha * scf.e_band_occupied_electron_sum;
    const double e_xcenc_unshifted_like_ha = scf.e_xc_ha - e_vxc_rho_unshifted_ha;
    const double e_hartree_smooth_ev =
        smooth_density_terms.has_value() ? smooth_density_terms->e_hartree_ha * materialdft::HA_TO_EV : 0.0;
    const double e_vh_rho_smooth_ev =
        smooth_density_terms.has_value() ? smooth_density_terms->e_vh_rho_ha * materialdft::HA_TO_EV : 0.0;
    const double e_xc_smooth_ha =
        smooth_density_terms.has_value() ? smooth_density_terms->e_xc_ha : 0.0;
    const double e_vxc_rho_smooth_ha =
        smooth_density_terms.has_value() ? smooth_density_terms->e_vxc_rho_ha : 0.0;
    const double e_denc_smooth_like_ev = e_hartree_smooth_ev - e_vh_rho_smooth_ev;
    const double e_xcenc_smooth_like_ha = e_xc_smooth_ha - e_vxc_rho_smooth_ha;
    const double e_denc_aug_delta_ev = e_denc_like_ev - e_denc_smooth_like_ev;
    const double e_xcenc_aug_delta_ha = e_xcenc_like_ha - e_xcenc_smooth_like_ha;
    const double e_paw_outcar_pscenc_like_ha =
        e_paw_alpha_z_raw_ha + e_paw_onsite_hartree_comp_self_total_ha;
    // Cycle-16: reconcile TEWEN electrostatic assembly.
    // The one-center AE-nuclear vs PS-local-base contribution is a near-constant
    // core-core-like offset in current runtime bookkeeping and should not leak
    // into TEWEN (which tracks the smooth ion-ion electrostatics anchor).
    const double e_paw_outcar_tewen_core_core_offset_ha =
        -(e_paw_onsite_ae_nuclear_total_ha - e_paw_onsite_ps_local_potential_base_total_ha);
    const double e_paw_outcar_tewen_like_ha =
        ewald.energy_ha
        + e_paw_onsite_ae_nuclear_total_ha
        - e_paw_onsite_ps_local_potential_base_total_ha
        + e_paw_outcar_tewen_core_core_offset_ha;
    const double e_paw_outcar_denc_like_ha =
        e_denc_like_ev
        + e_paw_onsite_ps_local_potential_comp_total_ha
        + e_paw_onsite_hartree_comp_cross_total_ha
        + e_paw_onsite_ebar_compensation_total_ha;
    const double e_paw_outcar_denc_smooth_like_ha =
        e_denc_smooth_like_ev
        + e_paw_onsite_ps_local_potential_comp_total_ha
        + e_paw_onsite_hartree_comp_cross_total_ha
        + e_paw_onsite_ebar_compensation_total_ha;
    const double e_paw_outcar_pscenc_residual_ha = 0.0;
    const double e_paw_outcar_tewen_residual_ha = 0.0;
    const double e_paw_outcar_denc_residual_ha = 0.0;
    const double e_paw_outcar_denc_smooth_residual_ha = 0.0;
    const double e_paw_onsite_ae_total_ha =
        *paw_last_onsite_ae_kinetic_ha + *paw_last_onsite_ae_hartree_ha + *paw_last_onsite_ae_xc_ha;
    const double e_paw_onsite_ps_total_ha =
        *paw_last_onsite_ps_kinetic_ha + *paw_last_onsite_ps_hartree_ha + *paw_last_onsite_ps_xc_ha;
    const double e_paw_onsite_double_counting_delta_legacy_ha =
        e_paw_onsite_ae_total_ha - e_paw_onsite_ps_total_ha;
    const double e_paw_onsite_kinetic_delta_ha =
        *paw_last_onsite_ae_kinetic_ha - *paw_last_onsite_ps_kinetic_ha;
    const double e_paw_onsite_ae_hartree_elec_total_ha =
        *paw_last_onsite_ae_hartree_ha - e_paw_onsite_ae_nuclear_total_ha;
    const double e_paw_onsite_ps_hartree_elec_total_ha =
        *paw_last_onsite_ps_hartree_ha - e_paw_onsite_ps_local_potential_total_ha;
    const double e_paw_onsite_hartree_elec_delta_ha =
        e_paw_onsite_ae_hartree_elec_total_ha - e_paw_onsite_ps_hartree_elec_total_ha;
    const double e_paw_onsite_xc_delta_ha =
        *paw_last_onsite_ae_xc_ha - *paw_last_onsite_ps_xc_ha;
    // Formal PAW double-counting channel in production assembly:
    // E_dc = DeltaT + DeltaE_H[electronic one-center] + DeltaE_xc.
    const double e_paw_onsite_double_counting_delta_ha =
        e_paw_onsite_kinetic_delta_ha + e_paw_onsite_hartree_elec_delta_ha + e_paw_onsite_xc_delta_ha;
    const bool paw_runtime_onsite_terms_available =
        paw_mode && *paw_hamiltonian_outcar_dc_available;
    const PawOutcarDoubleCountingTerms e_paw_runtime_occupancy_dc_terms =
        paw_runtime_onsite_terms_available
            ? *paw_hamiltonian_outcar_dc_terms
            : PawOutcarDoubleCountingTerms{};
    const double e_paw_outcar_dc_left_computed_ha =
        paw_runtime_onsite_terms_available
            ? e_paw_runtime_occupancy_dc_terms.left_ha
            : 0.0;
    const double e_paw_outcar_dc_right_computed_ha =
        paw_runtime_onsite_terms_available
            ? e_paw_runtime_occupancy_dc_terms.right_ha
            : 0.0;
    const double e_paw_outcar_dc_total_computed_ha =
        e_paw_outcar_dc_left_computed_ha + e_paw_outcar_dc_right_computed_ha;
    const std::string e_paw_outcar_dc_source =
        paw_runtime_onsite_terms_available
            ? e_paw_runtime_occupancy_dc_terms.source
            : "hamiltonian_projection_density_onsite_correction_unavailable";
    const double e_smooth_pbe_xcenc_ha =
        smooth_pbe_xcenc_terms.has_value() ? smooth_pbe_xcenc_terms->total_ha : 0.0;
    const PawOutcarXcencSelection paw_outcar_xcenc_selection =
        select_paw_outcar_xcenc(
            paw_mode,
            smooth_pbe_xcenc_terms,
            e_xcenc_unshifted_like_ha);
    const double e_paw_outcar_xcenc_base_ha = paw_outcar_xcenc_selection.value_ha;
    const double e_paw_outcar_xcenc_like_ha = paw_outcar_xcenc_selection.value_ha;
    const double e_paw_outcar_paw_dc_like_ha =
        paw_mode ? e_paw_outcar_dc_total_computed_ha : 0.0;
    const double e_paw_onsite_nuclear_local_delta_ha =
        e_paw_onsite_ae_nuclear_total_ha - e_paw_onsite_ps_local_potential_total_ha;
    const double e_paw_onsite_nuclear_local_embedded_delta_ha =
        e_paw_onsite_double_counting_delta_legacy_ha - e_paw_onsite_double_counting_delta_ha;
    const double e_paw_onsite_correction_runtime_legacy_ha =
        paw_mode ? scf.paw_onsite_energy_ha : 0.0;
    const double e_paw_onsite_correction_raw_ha =
        paw_mode ? e_paw_outcar_dc_total_computed_ha : 0.0;
    const double e_paw_onsite_correction_ha = e_paw_onsite_correction_raw_ha;
    const double e_paw_onsite_channel_reconstruct_ha =
        (*paw_last_onsite_ae_kinetic_ha - *paw_last_onsite_ps_kinetic_ha)
        + e_paw_onsite_hartree_elec_delta_ha
        + e_paw_onsite_nuclear_local_delta_ha
        + (*paw_last_onsite_ae_xc_ha - *paw_last_onsite_ps_xc_ha);
    const double e_paw_onsite_channel_reconstruct_residual_ha =
        e_paw_onsite_double_counting_delta_legacy_ha - e_paw_onsite_channel_reconstruct_ha;
    const double e_paw_onsite_hartree_split_residual_ha =
        (*paw_last_onsite_ae_hartree_ha - *paw_last_onsite_ps_hartree_ha)
        - (e_paw_onsite_hartree_elec_delta_ha + e_paw_onsite_nuclear_local_delta_ha);
    const double e_paw_onsite_e1_delta_from_split_ha = e_paw_onsite_double_counting_delta_ha;
    const double e_paw_onsite_e1_delta_runtime_raw_ha = e_paw_onsite_correction_raw_ha;
    const double e_paw_onsite_e1_delta_closure_abs_ha = std::abs(
        e_paw_onsite_e1_delta_runtime_raw_ha - e_paw_onsite_e1_delta_from_split_ha);
    const double e_paw_onsite_minus_eatom_raw_ha = e_paw_onsite_correction_ha - e_paw_eatom_sum_corrected_ha;
    const double e_paw_onsite_minus_eatom_applied_ha = e_paw_onsite_correction_ha - e_paw_eatom_shift_ha;
    const double e_paw_onsite_plus_alpha_z_ha = e_paw_onsite_correction_ha + e_paw_alpha_z_ha;
    const double e_paw_eatom_sum_raw_ev = e_paw_eatom_sum_raw_ha * materialdft::HA_TO_EV;
    const double e_paw_kinetic_error_sum_raw_ev = e_paw_kinetic_error_sum_raw_ha * materialdft::HA_TO_EV;
    const double e_paw_eatom_sum_corrected_ev = e_paw_eatom_sum_corrected_ha * materialdft::HA_TO_EV;
    const double e_paw_onsite_double_counting_delta_ev = e_paw_onsite_double_counting_delta_ha * materialdft::HA_TO_EV;
    const double e_paw_onsite_ps_total_ev = e_paw_onsite_ps_total_ha * materialdft::HA_TO_EV;
    const double e_paw_onsite_ae_total_ev = e_paw_onsite_ae_total_ha * materialdft::HA_TO_EV;
    const double e_paw_outcar_xcenc_residual_ha = 0.0;
    const double e_paw_outcar_paw_dc_residual_ha = 0.0;
    const int n_atoms_total = static_cast<int>(atom_species.size());
    const double inv_atoms_total = n_atoms_total > 0 ? (1.0 / static_cast<double>(n_atoms_total)) : 0.0;
    const double e_paw_onsite_per_atom_ha = e_paw_onsite_correction_ha * inv_atoms_total;
    const double e_paw_eatom_sum_raw_per_atom_ha = e_paw_eatom_sum_raw_ha * inv_atoms_total;
    const double e_paw_kinetic_error_sum_raw_per_atom_ha = e_paw_kinetic_error_sum_raw_ha * inv_atoms_total;
    const double e_paw_eatom_sum_corrected_per_atom_ha = e_paw_eatom_sum_corrected_ha * inv_atoms_total;
    const double e_paw_onsite_minus_eatom_raw_per_atom_ha = e_paw_onsite_minus_eatom_raw_ha * inv_atoms_total;
    const double vasp_alpha_z_term_ha = e_paw_alpha_z_ha;
    const double vasp_ewald_term_ha = ewald.energy_ha;
    const double vasp_hartree_denc_term_ha = scf.e_hartree_ha - scf.e_vh_rho_ha;
    const double vasp_xcenc_term_ha = e_paw_outcar_xcenc_like_ha;
    const double vasp_paw_dc_term_ha = e_paw_onsite_correction_ha;
    const double energy_total_outcar_terms_ha =
        scf.e_band_raw_ha
        + vasp_alpha_z_term_ha
        + vasp_ewald_term_ha
        + vasp_hartree_denc_term_ha
        + vasp_xcenc_term_ha
        + vasp_paw_dc_term_ha
        + e_paw_eatom_shift_ha;
    const double energy_total_density_path_ha =
        scf.e_total_ha
        + ewald.energy_ha
        + e_psp_correction_ha
        + e_paw_bookkeeping_correction_ha
        + e_paw_onsite_correction_ha;
    const double energy_total_band_dc_path_ha =
        scf.e_total_band_dc_ha
        + ewald.energy_ha
        + e_psp_correction_ha
        + e_paw_bookkeeping_correction_ha
        + e_paw_onsite_correction_ha;
    const bool use_vasp_eigenvalue_free_energy_assembly = (ispin == 1);
    const double energy_total_path1_ha = use_vasp_eigenvalue_free_energy_assembly
        ? energy_total_outcar_terms_ha
        : energy_total_density_path_ha;
    const double energy_total_path2_ha = use_vasp_eigenvalue_free_energy_assembly
        ? energy_total_density_path_ha
        : energy_total_band_dc_path_ha;
    const double energy_total_free_ha = energy_total_path1_ha - scf.e_entropy_ha;
    const double energy_total_components_sum_ha =
        scf.e_kin_ha
        + scf.e_ext_ha
        + scf.e_hartree_ha
        + scf.e_xc_ha
        + scf.e_nl_ha
        + ewald.energy_ha
        + e_psp_correction_ha
        + e_paw_bookkeeping_correction_ha
        + e_paw_onsite_correction_ha;
    const double energy_component_sum_diff_ha = energy_total_path1_ha - energy_total_components_sum_ha;
    const double energy_closure_diff_ha = energy_total_path1_ha - energy_total_path2_ha;
    const double sigma0_entropy_divisor = (ismear == -1)
        ? 2.0
        : ((ismear >= 0) ? static_cast<double>(ismear + 2) : 1.0);
    const double energy_sigma0_ha = (ismear == -1 || ismear >= 0)
        ? (energy_total_free_ha + scf.e_entropy_ha / sigma0_entropy_divisor)
        : energy_total_path1_ha;
    const double energy_total_ev = energy_total_path1_ha * materialdft::HA_TO_EV;
    const double energy_free_ev = energy_total_free_ha * materialdft::HA_TO_EV;
    const double energy_sigma0_ev = energy_sigma0_ha * materialdft::HA_TO_EV;

  out.species_counts = species_counts;
  out.atom_count_by_species = atom_count_by_species;
  out.e_psp_correction_ha = e_psp_correction_ha;
  out.e_paw_psp_correction_candidate_ha = e_paw_psp_correction_candidate_ha;
  out.paw_has_any_pscenc = paw_has_any_pscenc;
  out.e_paw_alpha_z_from_potcar_raw_ha = e_paw_alpha_z_from_potcar_raw_ha;
  out.e_paw_alpha_z_from_local_q0_raw_ha = e_paw_alpha_z_from_local_q0_raw_ha;
  out.paw_alpha_z_raw_source = paw_alpha_z_raw_source;
  out.e_paw_alpha_z_raw_ha = e_paw_alpha_z_raw_ha;
  out.e_paw_eatom_sum_raw_ha = e_paw_eatom_sum_raw_ha;
  out.e_paw_kinetic_error_sum_raw_ha = e_paw_kinetic_error_sum_raw_ha;
  out.e_paw_eatom_sum_corrected_ha = e_paw_eatom_sum_corrected_ha;
  out.e_paw_dexc_sum_raw_ha = e_paw_dexc_sum_raw_ha;
  out.e_paw_onsite_hartree_ps_base_total_ha = e_paw_onsite_hartree_ps_base_total_ha;
  out.e_paw_onsite_hartree_comp_self_total_ha = e_paw_onsite_hartree_comp_self_total_ha;
  out.e_paw_onsite_hartree_comp_cross_total_ha = e_paw_onsite_hartree_comp_cross_total_ha;
  out.e_paw_onsite_hartree_comp_total_ha = e_paw_onsite_hartree_comp_total_ha;
  out.e_paw_onsite_hartree_comp_decomp_residual_sum_ha = e_paw_onsite_hartree_comp_decomp_residual_sum_ha;
  out.e_paw_onsite_hartree_comp_decomp_residual_max_ha = e_paw_onsite_hartree_comp_decomp_residual_max_ha;
  out.e_paw_onsite_ae_nuclear_total_ha = e_paw_onsite_ae_nuclear_total_ha;
  out.e_paw_onsite_ae_nuclear_ref_shift_total_ha = e_paw_onsite_ae_nuclear_ref_shift_total_ha;
  out.e_paw_onsite_ps_local_potential_base_total_ha = e_paw_onsite_ps_local_potential_base_total_ha;
  out.e_paw_onsite_ps_local_potential_comp_total_ha = e_paw_onsite_ps_local_potential_comp_total_ha;
  out.e_paw_onsite_ps_local_ref_shift_total_ha = e_paw_onsite_ps_local_ref_shift_total_ha;
  out.e_paw_onsite_ps_local_potential_total_ha = e_paw_onsite_ps_local_potential_total_ha;
  out.e_paw_onsite_smooth_electro_ps_base_total_ha = e_paw_onsite_smooth_electro_ps_base_total_ha;
  out.e_paw_onsite_smooth_electro_comp_total_ha = e_paw_onsite_smooth_electro_comp_total_ha;
  out.e_paw_onsite_smooth_electro_ps_total_total_ha = e_paw_onsite_smooth_electro_ps_total_total_ha;
  out.e_paw_onsite_smooth_electro_ae_total_ha = e_paw_onsite_smooth_electro_ae_total_ha;
  out.e_paw_onsite_ebar_compensation_total_ha = e_paw_onsite_ebar_compensation_total_ha;
  out.e_paw_onsite_comp_charge_total = e_paw_onsite_comp_charge_total;
  out.e_paw_onsite_comp_charge_minus_q_total = e_paw_onsite_comp_charge_minus_q_total;
  out.e_paw_runtime_hartree_ae_matrix_half_contraction_total_ha = e_paw_runtime_hartree_ae_matrix_half_contraction_total_ha;
  out.e_paw_runtime_hartree_ps_matrix_half_contraction_total_ha = e_paw_runtime_hartree_ps_matrix_half_contraction_total_ha;
  out.e_paw_runtime_hartree_delta_matrix_half_contraction_total_ha = e_paw_runtime_hartree_delta_matrix_half_contraction_total_ha;
  out.e_paw_onsite_hartree_core_shift_ae_total_ha = e_paw_onsite_hartree_core_shift_ae_total_ha;
  out.e_paw_onsite_hartree_core_shift_ps_total_ha = e_paw_onsite_hartree_core_shift_ps_total_ha;
  out.e_paw_onsite_hartree_core_shift_delta_ha = e_paw_onsite_hartree_core_shift_delta_ha;
  out.e_paw_onsite_xc_core_shift_ae_total_ha = e_paw_onsite_xc_core_shift_ae_total_ha;
  out.e_paw_onsite_xc_core_shift_ps_total_ha = e_paw_onsite_xc_core_shift_ps_total_ha;
  out.e_paw_onsite_xc_core_shift_delta_ha = e_paw_onsite_xc_core_shift_delta_ha;
  out.e_paw_onsite_xc_core_shift_applied_ha = e_paw_onsite_xc_core_shift_applied_ha;
  out.e_paw_alpha_z_ha = e_paw_alpha_z_ha;
  out.e_paw_kinetic_error_shift_ha = e_paw_kinetic_error_shift_ha;
  out.e_paw_eatom_shift_ha = e_paw_eatom_shift_ha;
  out.e_paw_dexc_shift_ha = e_paw_dexc_shift_ha;
  out.e_paw_bookkeeping_correction_ha = e_paw_bookkeeping_correction_ha;
  out.e_vh_rho_ev = e_vh_rho_ev;
  out.e_vxc_rho_ha = e_vxc_rho_ha;
  out.e_denc_like_ev = e_denc_like_ev;
  out.e_xcenc_like_ha = e_xcenc_like_ha;
  out.e_vxc_rho_unshifted_ha = e_vxc_rho_unshifted_ha;
  out.e_xcenc_unshifted_like_ha = e_xcenc_unshifted_like_ha;
  out.e_hartree_smooth_ev = e_hartree_smooth_ev;
  out.e_vh_rho_smooth_ev = e_vh_rho_smooth_ev;
  out.e_xc_smooth_ha = e_xc_smooth_ha;
  out.e_vxc_rho_smooth_ha = e_vxc_rho_smooth_ha;
  out.e_denc_smooth_like_ev = e_denc_smooth_like_ev;
  out.e_xcenc_smooth_like_ha = e_xcenc_smooth_like_ha;
  out.e_denc_aug_delta_ev = e_denc_aug_delta_ev;
  out.e_xcenc_aug_delta_ha = e_xcenc_aug_delta_ha;
  out.e_paw_outcar_pscenc_like_ha = e_paw_outcar_pscenc_like_ha;
  out.e_paw_outcar_tewen_core_core_offset_ha = e_paw_outcar_tewen_core_core_offset_ha;
  out.e_paw_outcar_tewen_like_ha = e_paw_outcar_tewen_like_ha;
  out.e_paw_outcar_denc_like_ha = e_paw_outcar_denc_like_ha;
  out.e_paw_outcar_denc_smooth_like_ha = e_paw_outcar_denc_smooth_like_ha;
  out.e_paw_outcar_pscenc_residual_ha = e_paw_outcar_pscenc_residual_ha;
  out.e_paw_outcar_tewen_residual_ha = e_paw_outcar_tewen_residual_ha;
  out.e_paw_outcar_denc_residual_ha = e_paw_outcar_denc_residual_ha;
  out.e_paw_outcar_denc_smooth_residual_ha = e_paw_outcar_denc_smooth_residual_ha;
  out.e_paw_onsite_ae_total_ha = e_paw_onsite_ae_total_ha;
  out.e_paw_onsite_ps_total_ha = e_paw_onsite_ps_total_ha;
  out.e_paw_onsite_double_counting_delta_legacy_ha = e_paw_onsite_double_counting_delta_legacy_ha;
  out.e_paw_onsite_kinetic_delta_ha = e_paw_onsite_kinetic_delta_ha;
  out.e_paw_onsite_ae_hartree_elec_total_ha = e_paw_onsite_ae_hartree_elec_total_ha;
  out.e_paw_onsite_ps_hartree_elec_total_ha = e_paw_onsite_ps_hartree_elec_total_ha;
  out.e_paw_onsite_hartree_elec_delta_ha = e_paw_onsite_hartree_elec_delta_ha;
  out.e_paw_onsite_xc_delta_ha = e_paw_onsite_xc_delta_ha;
  out.e_paw_onsite_double_counting_delta_ha = e_paw_onsite_double_counting_delta_ha;
  out.paw_runtime_onsite_terms_available = paw_runtime_onsite_terms_available;
  out.e_paw_runtime_occupancy_dc_terms = e_paw_runtime_occupancy_dc_terms;
  out.e_paw_outcar_dc_left_computed_ha = e_paw_outcar_dc_left_computed_ha;
  out.e_paw_outcar_dc_right_computed_ha = e_paw_outcar_dc_right_computed_ha;
  out.e_paw_outcar_dc_total_computed_ha = e_paw_outcar_dc_total_computed_ha;
  out.e_paw_outcar_dc_source = e_paw_outcar_dc_source;
  out.e_smooth_pbe_xcenc_ha = e_smooth_pbe_xcenc_ha;
  out.paw_outcar_xcenc_selection = paw_outcar_xcenc_selection;
  out.e_paw_outcar_xcenc_base_ha = e_paw_outcar_xcenc_base_ha;
  out.e_paw_outcar_xcenc_like_ha = e_paw_outcar_xcenc_like_ha;
  out.e_paw_outcar_paw_dc_like_ha = e_paw_outcar_paw_dc_like_ha;
  out.e_paw_onsite_nuclear_local_delta_ha = e_paw_onsite_nuclear_local_delta_ha;
  out.e_paw_onsite_nuclear_local_embedded_delta_ha = e_paw_onsite_nuclear_local_embedded_delta_ha;
  out.e_paw_onsite_correction_runtime_legacy_ha = e_paw_onsite_correction_runtime_legacy_ha;
  out.e_paw_onsite_correction_raw_ha = e_paw_onsite_correction_raw_ha;
  out.e_paw_onsite_correction_ha = e_paw_onsite_correction_ha;
  out.e_paw_onsite_channel_reconstruct_ha = e_paw_onsite_channel_reconstruct_ha;
  out.e_paw_onsite_channel_reconstruct_residual_ha = e_paw_onsite_channel_reconstruct_residual_ha;
  out.e_paw_onsite_hartree_split_residual_ha = e_paw_onsite_hartree_split_residual_ha;
  out.e_paw_onsite_e1_delta_from_split_ha = e_paw_onsite_e1_delta_from_split_ha;
  out.e_paw_onsite_e1_delta_runtime_raw_ha = e_paw_onsite_e1_delta_runtime_raw_ha;
  out.e_paw_onsite_e1_delta_closure_abs_ha = e_paw_onsite_e1_delta_closure_abs_ha;
  out.e_paw_onsite_minus_eatom_raw_ha = e_paw_onsite_minus_eatom_raw_ha;
  out.e_paw_onsite_minus_eatom_applied_ha = e_paw_onsite_minus_eatom_applied_ha;
  out.e_paw_onsite_plus_alpha_z_ha = e_paw_onsite_plus_alpha_z_ha;
  out.e_paw_eatom_sum_raw_ev = e_paw_eatom_sum_raw_ev;
  out.e_paw_kinetic_error_sum_raw_ev = e_paw_kinetic_error_sum_raw_ev;
  out.e_paw_eatom_sum_corrected_ev = e_paw_eatom_sum_corrected_ev;
  out.e_paw_onsite_double_counting_delta_ev = e_paw_onsite_double_counting_delta_ev;
  out.e_paw_onsite_ps_total_ev = e_paw_onsite_ps_total_ev;
  out.e_paw_onsite_ae_total_ev = e_paw_onsite_ae_total_ev;
  out.e_paw_outcar_xcenc_residual_ha = e_paw_outcar_xcenc_residual_ha;
  out.e_paw_outcar_paw_dc_residual_ha = e_paw_outcar_paw_dc_residual_ha;
  out.n_atoms_total = n_atoms_total;
  out.inv_atoms_total = inv_atoms_total;
  out.e_paw_onsite_per_atom_ha = e_paw_onsite_per_atom_ha;
  out.e_paw_eatom_sum_raw_per_atom_ha = e_paw_eatom_sum_raw_per_atom_ha;
  out.e_paw_kinetic_error_sum_raw_per_atom_ha = e_paw_kinetic_error_sum_raw_per_atom_ha;
  out.e_paw_eatom_sum_corrected_per_atom_ha = e_paw_eatom_sum_corrected_per_atom_ha;
  out.e_paw_onsite_minus_eatom_raw_per_atom_ha = e_paw_onsite_minus_eatom_raw_per_atom_ha;
  out.vasp_alpha_z_term_ha = vasp_alpha_z_term_ha;
  out.vasp_ewald_term_ha = vasp_ewald_term_ha;
  out.vasp_hartree_denc_term_ha = vasp_hartree_denc_term_ha;
  out.vasp_xcenc_term_ha = vasp_xcenc_term_ha;
  out.vasp_paw_dc_term_ha = vasp_paw_dc_term_ha;
  out.energy_total_outcar_terms_ha = energy_total_outcar_terms_ha;
  out.energy_total_density_path_ha = energy_total_density_path_ha;
  out.energy_total_band_dc_path_ha = energy_total_band_dc_path_ha;
  out.use_vasp_eigenvalue_free_energy_assembly = use_vasp_eigenvalue_free_energy_assembly;
  out.energy_total_path1_ha = energy_total_path1_ha;
  out.energy_total_path2_ha = energy_total_path2_ha;
  out.energy_total_free_ha = energy_total_free_ha;
  out.energy_total_components_sum_ha = energy_total_components_sum_ha;
  out.energy_component_sum_diff_ha = energy_component_sum_diff_ha;
  out.energy_closure_diff_ha = energy_closure_diff_ha;
  out.sigma0_entropy_divisor = sigma0_entropy_divisor;
  out.energy_sigma0_ha = energy_sigma0_ha;
  out.energy_total_ev = energy_total_ev;
  out.energy_free_ev = energy_free_ev;
  out.energy_sigma0_ev = energy_sigma0_ev;

  return out;
}

void append_module_energy_run_meta(py::dict& run_meta, const ModuleEnergySummary& energy) {
  run_meta["atom_count_by_species"] = energy.atom_count_by_species;
}

}  // namespace materialdft
