#pragma once

#include "scf.h"
#include "ewald.h"
#include "kpoints.h"
#include "module_energy_output.h"
#include "paw_energy_terms.h"
#include "paw_runtime_options.h"
#include "potcar_parser.h"
#include "pseudo_upf.h"
#include "pw_basis.h"
#include <filesystem>
#include <cstddef>
#include <memory>
#include <optional>
#include <vector>
#include <string>

#include <pybind11/pybind11.h>

namespace materialdft {
namespace py = pybind11;

py::dict make_error_output(const std::string& type, const std::string& stage, const std::string& message);
py::dict make_result(const py::dict& output, const py::dict& diagnostics, const py::dict& run_meta);
py::dict make_error_result(
    const std::string& type,
    const std::string& stage,
    const std::string& message,
    const py::dict& run_meta,
    const std::string& scf_stop_reason = "other",
    int scf_steps = 0);

struct OszicarWriteResult {
  bool attempted = false;
  bool written = false;
  std::string path;
  std::string error;
};

std::optional<std::filesystem::path> resolve_oszicar_path_from_env();
OszicarWriteResult maybe_finalize_oszicar_from_scf(
    const ScfResult& scf,
    const std::vector<double>& oszicar_free_energy_history_ha,
    double final_free_energy_ha,
    double final_zero_temp_energy_ha,
    double final_summary_delta_ha);

struct ModuleStaticOutputContext {
  const PlaneWaveBasis& pw;
  const ScfResult& scf;
  bool return_unconverged_static_step = false;
  const ModuleEnergySummary& energy_summary;
  int atom_count = 0;
  int ispin = 1;
  int ismear = 0;
  double smearing_sigma_ha = 0.0;
  const ParsedKpoints& parsed_kpoints;
  const py::list& forces_ev_per_a;
  const EwaldResult& ewald;
  bool paw_mode = false;
  bool nonlocal_active = false;
  const std::vector<PotcarDataset>& paw_datasets;
  const std::vector<std::string>& species_elements;
  const std::vector<Vec3d>& atom_frac_positions;
  const std::vector<int>& atom_species;
  const std::vector<UpfPseudoData>& pseudos;
  const std::vector<PawSpeciesRadialRuntimeData>& paw_species_radial_data;
  const std::vector<std::vector<std::vector<double>>>& paw_qij_by_species;
  const std::vector<std::vector<std::vector<double>>>& paw_d0_by_species;
  const std::vector<std::vector<std::vector<double>>>& paw_qij_potcar_by_species;
  const std::shared_ptr<std::vector<std::vector<std::vector<double>>>>& paw_last_dij_ref_channels_by_species;
  const std::shared_ptr<std::vector<std::vector<std::vector<double>>>>& paw_last_dij_integral_channels_by_atom;
  const std::shared_ptr<std::vector<std::vector<std::vector<double>>>>& paw_last_onsite_hamiltonian_correction_channels_by_atom;
  const std::shared_ptr<std::vector<std::vector<std::vector<double>>>>& paw_last_dij_runtime_channels_by_atom;
  const std::shared_ptr<std::vector<std::vector<std::vector<double>>>>& paw_last_dij_integral_by_atom;
  const std::shared_ptr<std::vector<std::vector<std::vector<double>>>>& paw_last_dij_runtime_by_atom;
  const std::shared_ptr<std::vector<int>>& paw_onsite_hamiltonian_matrix_history_scf_steps;
  const std::shared_ptr<std::vector<std::vector<std::vector<std::vector<double>>>>>&
      paw_onsite_hamiltonian_runtime_channels_by_atom_history;
  const std::shared_ptr<std::vector<std::vector<std::vector<std::vector<double>>>>>&
      paw_onsite_hamiltonian_integral_channels_by_atom_history;
  const std::shared_ptr<std::vector<std::vector<std::vector<std::vector<double>>>>>&
      paw_onsite_hamiltonian_correction_channels_by_atom_history;
  bool return_density = false;
  const std::vector<double>& initial_rho_soft_r;
  const std::vector<double>& rho_core_frozen_r;
  bool stress_available = false;
  const StressBreakdown& stress_breakdown;
  const Mat3d& stress_nl_analytic_ha_per_bohr3;
  const Mat3d& pstress_offset_ha_per_bohr3;
  bool gamma_only_forces = false;
  bool paw_nonlocal_force_stress_disabled = false;
  bool paw_stress_fd_nonlocal_disabled = false;
  bool paw_stress_fd_pulay_disabled = false;
  bool paw_stress_fd_callbacks_cleared = false;
  bool paw_stress_total_full_energy_override_applied = false;
  bool force_fd_fallback_used = false;
  bool paw_force_fd_guard_triggered = false;
  bool compute_stress = false;
  const PawRuntimeOptions& paw_options;
  bool smooth_density_energy_components_available = false;
  double electron_count_final = 0.0;
  const std::string& algo;
  double rho_min_value = 0.0;
  double rho_max_value = 0.0;
  const std::shared_ptr<double>& paw_last_dij_trace_d0_total;
  const std::shared_ptr<double>& paw_last_dij_trace_runtime_total;
  const std::shared_ptr<double>& paw_last_dij_trace_delta_total;
  const std::shared_ptr<double>& paw_last_dij_frob_d0_total;
  const std::shared_ptr<double>& paw_last_dij_frob_runtime_total;
  const std::shared_ptr<double>& paw_last_dij_frob_delta_total;
  const std::shared_ptr<double>& paw_last_dij_abs_max_runtime;
  const std::shared_ptr<double>& paw_last_dij_abs_max_delta;
  const std::shared_ptr<std::vector<double>>& paw_last_dij_trace_d0_by_species;
  const std::shared_ptr<std::vector<double>>& paw_last_dij_trace_runtime_by_species;
  const std::shared_ptr<std::vector<double>>& paw_last_dij_trace_delta_by_species;
  const std::shared_ptr<std::vector<double>>& paw_last_dij_frob_delta_by_species;
  const std::shared_ptr<std::vector<double>>& paw_last_dij_trace_runtime_history;
  const std::shared_ptr<std::vector<double>>& paw_last_dij_trace_delta_history;
  const std::shared_ptr<std::vector<double>>& paw_last_dij_frob_delta_history;
  const std::shared_ptr<std::vector<double>>& paw_last_dij_abs_max_delta_history;
  const std::shared_ptr<double>& paw_last_onsite_ae_kinetic_ha;
  const std::shared_ptr<double>& paw_last_onsite_ps_kinetic_ha;
  const std::shared_ptr<double>& paw_last_onsite_ae_hartree_ha;
  const std::shared_ptr<double>& paw_last_onsite_ps_hartree_ha;
  const std::shared_ptr<double>& paw_last_onsite_ae_xc_ha;
  const std::shared_ptr<double>& paw_last_onsite_ps_xc_ha;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_rho_trace;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_rho_trace_with_ref;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_q_contract_raw;
  const std::shared_ptr<std::vector<double>>& paw_last_onsite_atom_q_contract_total;
  double paw_exact_hartree_elec_delta_total_ha = 0.0;
  double paw_exact_hartree_elec_base_delta_total_ha = 0.0;
  double paw_runtime_hartree_matrix_contraction_raw_total_ha = 0.0;
  double paw_runtime_hartree_matrix_contraction_with_ref_total_ha = 0.0;
  double paw_runtime_hartree_matrix_half_contraction_raw_total_ha = 0.0;
  double paw_runtime_hartree_matrix_half_contraction_with_ref_total_ha = 0.0;
  double paw_runtime_hartree_scalar_lambda_q_total_ha = 0.0;
  double paw_runtime_nuclear_ae_matrix_contraction_total_ha = 0.0;
  double paw_runtime_local_ps_base_matrix_contraction_total_ha = 0.0;
  double paw_runtime_local_ps_comp_matrix_contraction_total_ha = 0.0;
  double paw_runtime_local_ps_total_matrix_contraction_total_ha = 0.0;
  int paw_runtime_hartree_matrix_available_atom_count = 0;
  std::size_t n_onsite_atoms = 0;
  const std::shared_ptr<double>& paw_last_atom_veff_stddev;
  const std::shared_ptr<double>& paw_last_aug_matrix_charge;
  const std::shared_ptr<double>& paw_last_aug_profile_charge;
  const std::shared_ptr<double>& paw_last_aug_charge_closure_abs;
  const std::shared_ptr<int>& paw_last_one_center_symmetry_operation_count;
  const std::shared_ptr<double>& paw_last_one_center_symmetry_max_delta;
  bool stress_fd_use_pulay = false;
  double pstress_kbar = 0.0;
  bool stress_nl_available = false;
};

struct ModuleStaticOutputPayload {
  py::dict output;
  py::dict diagnostics;
};

ModuleStaticOutputPayload build_module_static_output_payload(const ModuleStaticOutputContext& ctx);

}  // namespace materialdft
