#pragma once

#include "ewald.h"
#include "lattice.h"
#include "module_case_input.h"
#include "paw_energy_terms.h"
#include "paw_one_center.h"
#include "paw_runtime_options.h"
#include "potcar_parser.h"
#include "pseudo_upf.h"
#include "scf.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>

namespace materialdft {
namespace py = pybind11;

struct ModuleEnergyBuildContext {
  const std::vector<UpfPseudoData>& pseudos;
  const std::vector<int>& atom_species;
  const std::vector<std::string>& species_elements;
  const ScfSettings& scf_settings;
  const Lattice& lattice;
  bool paw_mode = false;
  const std::vector<PotcarDataset>& paw_datasets;
  const PawRuntimeOptions& paw_options;
  double ecut_ev = 0.0;
  const ScfResult& scf;
  const EwaldResult& ewald;
  const std::optional<DensityFunctionalComponents>& smooth_density_terms;
  bool smooth_density_energy_components_available = false;
  const std::optional<SmoothPbeXcencComponents>& smooth_pbe_xcenc_terms;
  int ispin = 1;
  int ismear = 0;
  const std::shared_ptr<double>& paw_last_onsite_ae_kinetic_ha;
  const std::shared_ptr<double>& paw_last_onsite_ps_kinetic_ha;
  const std::shared_ptr<double>& paw_last_onsite_ae_hartree_ha;
  const std::shared_ptr<double>& paw_last_onsite_ps_hartree_ha;
  const std::shared_ptr<double>& paw_last_onsite_ae_xc_ha;
  const std::shared_ptr<double>& paw_last_onsite_ps_xc_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_ps_hartree_base_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_hartree_comp_self_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_hartree_comp_cross_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_hartree_comp_total_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_ae_nuclear_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_ae_nuclear_ref_shift_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_ps_local_potential_base_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_ps_local_potential_comp_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_ps_local_ref_shift_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_ps_local_potential_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_smooth_electro_ps_base_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_smooth_electro_comp_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_smooth_electro_ps_total_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_smooth_electro_ae_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_ebar_compensation_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_comp_charge;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_comp_charge_minus_q;
  const std::shared_ptr<std::vector<double>>& paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom;
  const std::shared_ptr<std::vector<double>>& paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom;
  const std::shared_ptr<std::vector<double>>& paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_hartree_core_shift_ae;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_hartree_core_shift_ps;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_xc_core_shift_ae;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_xc_core_shift_ps;
  const std::shared_ptr<bool>& paw_hamiltonian_outcar_dc_available;
  const std::shared_ptr<PawOutcarDoubleCountingTerms>& paw_hamiltonian_outcar_dc_terms;
};

struct ModuleEnergySummary {
  std::vector<int> species_counts;
  py::dict atom_count_by_species;
  double e_psp_correction_ha{};
  double e_paw_psp_correction_candidate_ha{};
  bool paw_has_any_pscenc{};
  double e_paw_alpha_z_from_potcar_raw_ha{};
  double e_paw_alpha_z_from_local_q0_raw_ha{};
  std::string paw_alpha_z_raw_source;
  double e_paw_alpha_z_raw_ha{};
  double e_paw_eatom_sum_raw_ha{};
  double e_paw_kinetic_error_sum_raw_ha{};
  double e_paw_eatom_sum_corrected_ha{};
  double e_paw_dexc_sum_raw_ha{};
  double e_paw_onsite_hartree_ps_base_total_ha{};
  double e_paw_onsite_hartree_comp_self_total_ha{};
  double e_paw_onsite_hartree_comp_cross_total_ha{};
  double e_paw_onsite_hartree_comp_total_ha{};
  double e_paw_onsite_hartree_comp_decomp_residual_sum_ha{};
  double e_paw_onsite_hartree_comp_decomp_residual_max_ha{};
  double e_paw_onsite_ae_nuclear_total_ha{};
  double e_paw_onsite_ae_nuclear_ref_shift_total_ha{};
  double e_paw_onsite_ps_local_potential_base_total_ha{};
  double e_paw_onsite_ps_local_potential_comp_total_ha{};
  double e_paw_onsite_ps_local_ref_shift_total_ha{};
  double e_paw_onsite_ps_local_potential_total_ha{};
  double e_paw_onsite_smooth_electro_ps_base_total_ha{};
  double e_paw_onsite_smooth_electro_comp_total_ha{};
  double e_paw_onsite_smooth_electro_ps_total_total_ha{};
  double e_paw_onsite_smooth_electro_ae_total_ha{};
  double e_paw_onsite_ebar_compensation_total_ha{};
  double e_paw_onsite_comp_charge_total{};
  double e_paw_onsite_comp_charge_minus_q_total{};
  double e_paw_runtime_hartree_ae_matrix_half_contraction_total_ha{};
  double e_paw_runtime_hartree_ps_matrix_half_contraction_total_ha{};
  double e_paw_runtime_hartree_delta_matrix_half_contraction_total_ha{};
  double e_paw_onsite_hartree_core_shift_ae_total_ha{};
  double e_paw_onsite_hartree_core_shift_ps_total_ha{};
  double e_paw_onsite_hartree_core_shift_delta_ha{};
  double e_paw_onsite_xc_core_shift_ae_total_ha{};
  double e_paw_onsite_xc_core_shift_ps_total_ha{};
  double e_paw_onsite_xc_core_shift_delta_ha{};
  double e_paw_onsite_xc_core_shift_applied_ha{};
  double e_paw_alpha_z_ha{};
  double e_paw_kinetic_error_shift_ha{};
  double e_paw_eatom_shift_ha{};
  double e_paw_dexc_shift_ha{};
  double e_paw_bookkeeping_correction_ha{};
  double e_vh_rho_ev{};
  double e_vxc_rho_ha{};
  double e_denc_like_ev{};
  double e_xcenc_like_ha{};
  double e_vxc_rho_unshifted_ha{};
  double e_xcenc_unshifted_like_ha{};
  double e_hartree_smooth_ev{};
  double e_vh_rho_smooth_ev{};
  double e_xc_smooth_ha{};
  double e_vxc_rho_smooth_ha{};
  double e_denc_smooth_like_ev{};
  double e_xcenc_smooth_like_ha{};
  double e_denc_aug_delta_ev{};
  double e_xcenc_aug_delta_ha{};
  double e_paw_outcar_pscenc_like_ha{};
  double e_paw_outcar_tewen_core_core_offset_ha{};
  double e_paw_outcar_tewen_like_ha{};
  double e_paw_outcar_denc_like_ha{};
  double e_paw_outcar_denc_smooth_like_ha{};
  double e_paw_outcar_pscenc_residual_ha{};
  double e_paw_outcar_tewen_residual_ha{};
  double e_paw_outcar_denc_residual_ha{};
  double e_paw_outcar_denc_smooth_residual_ha{};
  double e_paw_onsite_ae_total_ha{};
  double e_paw_onsite_ps_total_ha{};
  double e_paw_onsite_double_counting_delta_legacy_ha{};
  double e_paw_onsite_kinetic_delta_ha{};
  double e_paw_onsite_ae_hartree_elec_total_ha{};
  double e_paw_onsite_ps_hartree_elec_total_ha{};
  double e_paw_onsite_hartree_elec_delta_ha{};
  double e_paw_onsite_xc_delta_ha{};
  double e_paw_onsite_double_counting_delta_ha{};
  bool paw_runtime_onsite_terms_available{};
  PawOutcarDoubleCountingTerms e_paw_runtime_occupancy_dc_terms;
  double e_paw_outcar_dc_left_computed_ha{};
  double e_paw_outcar_dc_right_computed_ha{};
  double e_paw_outcar_dc_total_computed_ha{};
  std::string e_paw_outcar_dc_source;
  double e_smooth_pbe_xcenc_ha{};
  PawOutcarXcencSelection paw_outcar_xcenc_selection;
  double e_paw_outcar_xcenc_base_ha{};
  double e_paw_outcar_xcenc_like_ha{};
  double e_paw_outcar_paw_dc_like_ha{};
  double e_paw_onsite_nuclear_local_delta_ha{};
  double e_paw_onsite_nuclear_local_embedded_delta_ha{};
  double e_paw_onsite_correction_runtime_legacy_ha{};
  double e_paw_onsite_correction_raw_ha{};
  double e_paw_onsite_correction_ha{};
  double e_paw_onsite_channel_reconstruct_ha{};
  double e_paw_onsite_channel_reconstruct_residual_ha{};
  double e_paw_onsite_hartree_split_residual_ha{};
  double e_paw_onsite_e1_delta_from_split_ha{};
  double e_paw_onsite_e1_delta_runtime_raw_ha{};
  double e_paw_onsite_e1_delta_closure_abs_ha{};
  double e_paw_onsite_minus_eatom_raw_ha{};
  double e_paw_onsite_minus_eatom_applied_ha{};
  double e_paw_onsite_plus_alpha_z_ha{};
  double e_paw_eatom_sum_raw_ev{};
  double e_paw_kinetic_error_sum_raw_ev{};
  double e_paw_eatom_sum_corrected_ev{};
  double e_paw_onsite_double_counting_delta_ev{};
  double e_paw_onsite_ps_total_ev{};
  double e_paw_onsite_ae_total_ev{};
  double e_paw_outcar_xcenc_residual_ha{};
  double e_paw_outcar_paw_dc_residual_ha{};
  int n_atoms_total{};
  double inv_atoms_total{};
  double e_paw_onsite_per_atom_ha{};
  double e_paw_eatom_sum_raw_per_atom_ha{};
  double e_paw_kinetic_error_sum_raw_per_atom_ha{};
  double e_paw_eatom_sum_corrected_per_atom_ha{};
  double e_paw_onsite_minus_eatom_raw_per_atom_ha{};
  double vasp_alpha_z_term_ha{};
  double vasp_ewald_term_ha{};
  double vasp_hartree_denc_term_ha{};
  double vasp_xcenc_term_ha{};
  double vasp_paw_dc_term_ha{};
  double energy_total_outcar_terms_ha{};
  double energy_total_density_path_ha{};
  double energy_total_band_dc_path_ha{};
  bool use_vasp_eigenvalue_free_energy_assembly{};
  double energy_total_path1_ha{};
  double energy_total_path2_ha{};
  double energy_total_free_ha{};
  double energy_total_components_sum_ha{};
  double energy_component_sum_diff_ha{};
  double energy_closure_diff_ha{};
  double sigma0_entropy_divisor{};
  double energy_sigma0_ha{};
  double energy_total_ev{};
  double energy_free_ev{};
  double energy_sigma0_ev{};
};

ModuleEnergySummary build_module_energy_summary(const ModuleEnergyBuildContext& ctx);
void append_module_energy_run_meta(py::dict& run_meta, const ModuleEnergySummary& energy);

}  // namespace materialdft
