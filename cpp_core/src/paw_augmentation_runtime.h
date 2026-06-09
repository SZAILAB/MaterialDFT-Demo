#pragma once

#include "nonlocal.h"
#include "paw_overlap_runtime.h"
#include "paw_runtime.h"
#include "paw_runtime_options.h"
#include "paw_scf_runtime_types.h"
#include "scf.h"
#include "symmetry.h"

#include <memory>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>

namespace materialdft {
namespace py = pybind11;

struct PawAugmentationRuntimeSetup {
  PawRuntimeMatrixList paw_d0_by_species;
  PawRuntimeMatrixList paw_qij_by_species;
  PawRuntimeMatrixList paw_qij_potcar_by_species;
  std::vector<PawSpeciesRadialRuntimeData> paw_species_radial_data;
  std::vector<PawAtomRadialInterpolation> paw_atom_radial_interp;
  std::vector<std::vector<int>> paw_species_atom_indices;
  std::vector<int> paw_species_term_indices;
  std::vector<std::shared_ptr<NonLocalHamiltonianOperatorData>> paw_q_op_data_by_k;
  std::vector<UpfPseudoData> pseudo_qij;
  int paw_qij_profile_fallback_count = 0;
};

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
    PawOverlapRuntimeSetup* overlap_runtime_out);

struct PawAugmentationRuntimeConfig {
  std::vector<std::shared_ptr<NonLocalHamiltonianOperatorData>> q_op_data_capture;
  PawRuntimeMatrixList paw_qij_capture;
  std::vector<PawSpeciesRadialRuntimeData> paw_species_radial_capture;
  std::vector<int> atom_species_capture;
  std::vector<PawAtomRadialInterpolation> atom_interp_capture;
  std::vector<std::vector<int>> species_atom_indices_capture;
  std::vector<int> paw_species_term_indices;
  double dv_capture = 0.0;
  bool paw_enable_augmentation_capture = true;
  bool paw_enable_onsite_correction_capture = true;
  bool paw_use_radial_onsite_energy_model_capture = false;
  bool paw_onsite_hamiltonian_use_runtime_hartree_matrix_aug_capture = false;
  bool paw_apply_onsite_nuclear_local_terms_capture = false;
  bool paw_apply_onsite_ebar_compensation_term_capture = false;
  bool paw_radial_onsite_hartree_include_core_ae_capture = false;
  bool paw_radial_onsite_hartree_include_core_ps_capture = false;
  std::string paw_radial_onsite_core_mode_capture;
  std::string xc_functional_capture;
  bool paw_one_center_symmetrize_density_matrix_capture = false;
  std::vector<SymmetryOperation> paw_one_center_symmetry_ops_capture;
  double paw_onsite_reference_occupancy_scale_capture = 1.0;
  bool paw_onsite_reference_occupancy_auto_capture = false;
  double paw_onsite_reference_occupancy_auto_max_capture = 0.0;
  double paw_onsite_nuclear_local_reference_subtraction_scale_capture = 0.0;
};

struct PawAugmentationRuntimeState {
  std::shared_ptr<double> paw_last_aug_matrix_charge;
  std::shared_ptr<double> paw_last_aug_profile_charge;
  std::shared_ptr<double> paw_last_aug_charge_closure_abs;
  std::shared_ptr<int> paw_last_one_center_symmetry_operation_count;
  std::shared_ptr<double> paw_last_one_center_symmetry_max_delta;
  std::shared_ptr<double> paw_last_onsite_ae_kinetic_ha;
  std::shared_ptr<double> paw_last_onsite_ps_kinetic_ha;
  std::shared_ptr<double> paw_last_onsite_ae_hartree_ha;
  std::shared_ptr<double> paw_last_onsite_ps_hartree_ha;
  std::shared_ptr<double> paw_last_onsite_ae_nuclear_ha;
  std::shared_ptr<double> paw_last_onsite_ps_local_potential_ha;
  std::shared_ptr<double> paw_last_onsite_ae_xc_ha;
  std::shared_ptr<double> paw_last_onsite_ps_xc_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ae_kinetic_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ps_kinetic_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ae_hartree_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ps_hartree_base_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ps_hartree_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_hartree_comp_self_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_hartree_comp_cross_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_hartree_comp_total_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ae_nuclear_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ae_nuclear_ref_shift_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ps_local_potential_base_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ps_local_potential_comp_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ps_local_ref_shift_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ps_local_potential_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_smooth_electro_ps_base_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_smooth_electro_comp_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_smooth_electro_ps_total_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_smooth_electro_ae_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ae_xc_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ps_xc_ha;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_valence_charge_ae;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_valence_charge_ps;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_charge_delta;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_comp_charge;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_comp_charge_minus_q;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_q_contract_total;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_q_contract_active;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_q_contract_raw;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_q_contract_reference_contrib;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_q_contract_active_raw;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_q_contract_active_reference_contrib;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_charge_delta_minus_q;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_rho_diag0;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_rho_trace;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_rho_trace_with_ref;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_rho_trace_reference_contrib;
  std::shared_ptr<std::vector<int>> paw_last_onsite_atom_nproj;
  std::shared_ptr<std::vector<int>> paw_last_onsite_atom_n_active;
  std::shared_ptr<std::vector<std::vector<double>>> paw_last_onsite_atom_rho_matrix_flat;
  std::shared_ptr<std::vector<std::vector<double>>> paw_last_onsite_atom_rho_matrix_with_ref_flat;
  std::shared_ptr<std::vector<std::vector<double>>> paw_last_onsite_atom_rho_channel_flat;
  std::shared_ptr<std::vector<std::vector<double>>> paw_last_onsite_atom_rho_channel_with_ref_flat;
  std::shared_ptr<std::vector<std::vector<double>>> paw_last_onsite_atom_rho_lm_flat;
  std::shared_ptr<std::vector<std::vector<double>>> paw_last_onsite_atom_rho_lm_with_ref_flat;
  std::shared_ptr<std::string> paw_last_one_center_occupancy_source;
  std::shared_ptr<int> paw_last_one_center_occupancy_generation;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_hartree_core_shift_ae;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_hartree_core_shift_ps;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_xc_core_shift_ae;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_xc_core_shift_ps;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ref_norm_ratio;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ref_norm_scale;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_occ_ref_scale;
  std::shared_ptr<std::vector<double>> paw_last_onsite_atom_ebar_compensation_ha;
  std::shared_ptr<PawRuntimeMatrixList> paw_last_runtime_hartree_matrix_by_species;
  std::shared_ptr<std::vector<double>> paw_last_runtime_hartree_trace_by_species;
  std::shared_ptr<std::vector<double>> paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom;
  std::shared_ptr<std::vector<double>> paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom;
  std::shared_ptr<std::vector<double>> paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom;
  std::shared_ptr<std::vector<double>> paw_last_runtime_nuclear_ae_matrix_contraction_by_atom;
  std::shared_ptr<std::vector<double>> paw_last_runtime_local_ps_base_matrix_contraction_by_atom;
  std::shared_ptr<std::vector<double>> paw_last_runtime_local_ps_comp_matrix_contraction_by_atom;
  std::shared_ptr<std::vector<double>> paw_last_runtime_local_ps_total_matrix_contraction_by_atom;
};

PawAugmentationCallback make_paw_augmentation_callback(
    PawAugmentationRuntimeConfig config,
    PawAugmentationRuntimeState state);

}  // namespace materialdft
