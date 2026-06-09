#pragma once

#include "nonlocal.h"
#include "paw_energy_terms.h"
#include "paw_runtime.h"
#include "paw_scf_runtime_types.h"
#include "scf.h"

#include <memory>
#include <string>
#include <vector>

namespace materialdft {

struct PawOnsiteHamiltonianRuntimeConfig {
  std::vector<UpfPseudoData> base_pseudos;
  PawRuntimeMatrixList paw_d0_capture;
  std::vector<PawSpeciesRadialRuntimeData> paw_species_radial_capture;
  std::vector<NonlocalMatvecOp> paw_overlap_ops_capture;
  PlaneWaveBasis pw_capture;
  std::vector<KPointPWMapping> kpoint_pw_mappings_capture;
  std::vector<int> atom_species_capture;
  std::vector<Vec3d> atom_pos_capture;
  std::vector<PawAtomRadialInterpolation> atom_interp_capture;
  std::vector<std::vector<int>> species_atom_indices_capture;
  std::vector<Vec3d> kpoints_capture;
  std::vector<NonLocalFormFactorCache> h_caches_capture;
  std::vector<double> initial_rho_r_capture;
  std::string xc_functional_buildops_capture;
  std::string pawaedc_core_xc_shift_source_buildops_capture;
  bool paw_enable_dij_update_capture = true;
  bool paw_enable_overlap_capture = true;
};

struct PawOnsiteHamiltonianRuntimeState {
  std::shared_ptr<double> paw_last_atom_veff_stddev;
  std::shared_ptr<double> paw_last_dij_trace_d0_total;
  std::shared_ptr<double> paw_last_dij_trace_runtime_total;
  std::shared_ptr<double> paw_last_dij_trace_delta_total;
  std::shared_ptr<double> paw_last_dij_frob_d0_total;
  std::shared_ptr<double> paw_last_dij_frob_runtime_total;
  std::shared_ptr<double> paw_last_dij_frob_delta_total;
  std::shared_ptr<double> paw_last_dij_abs_max_runtime;
  std::shared_ptr<double> paw_last_dij_abs_max_delta;
  std::shared_ptr<std::vector<double>> paw_last_dij_trace_d0_by_species;
  std::shared_ptr<std::vector<double>> paw_last_dij_trace_runtime_by_species;
  std::shared_ptr<std::vector<double>> paw_last_dij_trace_delta_by_species;
  std::shared_ptr<std::vector<double>> paw_last_dij_frob_delta_by_species;
  std::shared_ptr<std::vector<double>> paw_last_dij_trace_runtime_history;
  std::shared_ptr<std::vector<double>> paw_last_dij_trace_delta_history;
  std::shared_ptr<std::vector<double>> paw_last_dij_frob_delta_history;
  std::shared_ptr<std::vector<double>> paw_last_dij_abs_max_delta_history;
  std::shared_ptr<PawRuntimeMatrixList> paw_last_dij_runtime_by_species;
  std::shared_ptr<PawRuntimeMatrixList> paw_last_dij_runtime_by_atom;
  std::shared_ptr<PawRuntimeMatrixList> paw_last_dij_integral_by_atom;
  std::shared_ptr<PawRuntimeMatrixList> paw_last_dij_runtime_channels_by_atom;
  std::shared_ptr<PawRuntimeMatrixList> paw_last_dij_integral_channels_by_atom;
  std::shared_ptr<PawRuntimeMatrixList> paw_last_onsite_hamiltonian_correction_channels_by_atom;
  std::shared_ptr<PawRuntimeMatrixList> paw_last_dij_ref_channels_by_species;
  std::shared_ptr<std::vector<int>> paw_onsite_hamiltonian_matrix_history_scf_steps;
  std::shared_ptr<PawRuntimeMatrixHistory> paw_onsite_hamiltonian_runtime_channels_by_atom_history;
  std::shared_ptr<PawRuntimeMatrixHistory> paw_onsite_hamiltonian_integral_channels_by_atom_history;
  std::shared_ptr<PawRuntimeMatrixHistory> paw_onsite_hamiltonian_correction_channels_by_atom_history;
  std::shared_ptr<std::vector<std::vector<double>>> paw_last_onsite_atom_rho_matrix_with_ref_flat;
  std::shared_ptr<std::vector<std::vector<double>>> paw_last_onsite_atom_rho_channel_with_ref_flat;
  std::shared_ptr<std::vector<std::vector<double>>> paw_last_onsite_atom_rho_lm_with_ref_flat;
  std::shared_ptr<std::string> paw_last_one_center_occupancy_source;
  std::shared_ptr<int> paw_last_one_center_occupancy_generation;
  std::shared_ptr<std::vector<std::vector<double>>> paw_hamiltonian_atom_rho_matrix_with_ref_flat;
  std::shared_ptr<std::vector<std::vector<double>>> paw_hamiltonian_atom_rho_channel_with_ref_flat;
  std::shared_ptr<std::vector<std::vector<double>>> paw_hamiltonian_atom_rho_lm_with_ref_flat;
  std::shared_ptr<PawOutcarDoubleCountingTerms> paw_hamiltonian_outcar_dc_terms;
  std::shared_ptr<bool> paw_hamiltonian_outcar_dc_available;
  std::shared_ptr<std::string> paw_hamiltonian_outcar_dc_occupancy_source;
  std::shared_ptr<std::vector<double>> paw_hamiltonian_outcar_dc_left_history;
  std::shared_ptr<std::vector<double>> paw_hamiltonian_outcar_dc_right_history;
};

PawBuildOpsCallback make_paw_onsite_hamiltonian_build_ops_callback(
    PawOnsiteHamiltonianRuntimeConfig config,
    PawOnsiteHamiltonianRuntimeState state);

}  // namespace materialdft
