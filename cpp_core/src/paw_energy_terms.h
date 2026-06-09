#pragma once

#include "module_case_types.h"
#include "paw_runtime.h"
#include "potcar_parser.h"
#include "pseudo_upf.h"
#include "scf.h"

#include <functional>
#include <string>
#include <vector>

namespace materialdft {

struct PawOutcarDoubleCountingTerms {
  double left_ha = 0.0;
  double right_ha = 0.0;
  double total_ha = 0.0;
  double ae_energy_ha = 0.0;
  double ae_core_xc_shift_ha = 0.0;
  double ps_energy_ha = 0.0;
  double ps_matrix_energy_ha = 0.0;
  double ps_matrix_band_expectation_ha = 0.0;
  double ps_matrix_scalar_pawpsdc_ha = 0.0;
  double ps_matrix_kinetic_energy_ha = 0.0;
  double ps_matrix_local_energy_ha = 0.0;
  double ps_matrix_hartree_energy_ha = 0.0;
  double ps_matrix_xc_energy_ha = 0.0;
  double ps_matrix_kinetic_expectation_ha = 0.0;
  double ps_matrix_local_expectation_ha = 0.0;
  double ps_matrix_hartree_expectation_ha = 0.0;
  double ps_matrix_xc_expectation_ha = 0.0;
  double band_expectation_ha = 0.0;
  std::string source = "zero";
};

struct PawEnergyDoubleCountingFormulaDiagnostics {
  double smooth_energy_ha = 0.0;
  double ae_one_center_ha = 0.0;
  double ps_one_center_ha = 0.0;
  double smooth_plus_ae_minus_ps_ha = 0.0;
  double smooth_decomposition_residual_abs = 0.0;
  double band_sum_ha = 0.0;
  double double_counting_ha = 0.0;
  double band_sum_minus_dc_ha = 0.0;
  double band_sum_dc_residual_abs = 0.0;
  double assembled_ae_dc_ha = 0.0;
  double assembled_ps_dc_ha = 0.0;
  double assembled_total_dc_ha = 0.0;
  double assembled_total_residual_abs = 0.0;
  double core_shift_ha = 0.0;
  double core_shift_residual_abs = 0.0;
};

struct EnergyBreakdown {
  double e_kin_ha = 0.0;
  double e_ext_ha = 0.0;
  double e_hartree_ha = 0.0;
  double e_xc_ha = 0.0;
  double e_nonlocal_ha = 0.0;
  double e_ewald_ha = 0.0;
  double e_psp_correction_ha = 0.0;
  double e_entropy_ha = 0.0;
  double e_total_no_entropy_ha = 0.0;
  double e_total_free_ha = 0.0;
  double fermi_level_ha = 0.0;
};

Mat3d zero_mat3();

Mat3d apply_infinitesimal_strain(
    const Mat3d& r_bohr,
    int alpha_row,
    int beta_col,
    double strain_delta);

struct StressBreakdownNoPulay {
  Mat3d kinetic_ha_per_bohr3 = zero_mat3();
  Mat3d local_ha_per_bohr3 = zero_mat3();
  Mat3d hartree_ha_per_bohr3 = zero_mat3();
  Mat3d xc_ha_per_bohr3 = zero_mat3();
  Mat3d nonlocal_ha_per_bohr3 = zero_mat3();
  Mat3d ewald_ha_per_bohr3 = zero_mat3();
  Mat3d total_ha_per_bohr3 = zero_mat3();
};

struct StressBreakdown {
  Mat3d kinetic_ha_per_bohr3 = zero_mat3();
  Mat3d local_ha_per_bohr3 = zero_mat3();
  Mat3d hartree_ha_per_bohr3 = zero_mat3();
  Mat3d xc_ha_per_bohr3 = zero_mat3();
  Mat3d nonlocal_ha_per_bohr3 = zero_mat3();
  Mat3d ewald_ha_per_bohr3 = zero_mat3();
  Mat3d pulay_ha_per_bohr3 = zero_mat3();
  Mat3d total_no_pulay_ha_per_bohr3 = zero_mat3();
  Mat3d total_ha_per_bohr3 = zero_mat3();
};

std::vector<Vec3d> compute_local_forces_gamma_multi_species(
    const PlaneWaveBasis& pw,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<double>& rho_r);

double evaluate_psp_energy_correction_multi_species(
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    int n_electrons,
    double unit_cell_volume_bohr3);

double evaluate_psp_energy_correction_single_species(
    const UpfPseudoData& pseudo,
    int atom_count,
    int n_electrons,
    double unit_cell_volume_bohr3);

double sum_species_weighted_potcar_field_ha(
    const std::vector<PotcarDataset>& paw_datasets,
    const std::vector<int>& species_counts,
    const std::function<double(const PotcarDataset&)>& field_ev);

double paw_alpha_z_raw_from_local_q0_ha(
    const std::vector<PotcarDataset>& paw_datasets,
    const std::vector<int>& species_counts,
    int n_electrons,
    double unit_cell_volume_bohr3);

PawOutcarDoubleCountingTerms paw_reference_occupancy_outcar_dc_terms_ha(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_radial_data,
    const std::vector<int>& species_counts,
    const std::string& xc_functional);

PawOutcarDoubleCountingTerms paw_runtime_occupancy_outcar_dc_terms_ha(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_radial_data,
    const std::vector<int>& atom_species,
    const std::vector<std::vector<double>>& atom_rho_matrix_with_ref_flat,
    const std::string& xc_functional,
    const std::string& pawaedc_core_xc_shift_source);

PawOutcarDoubleCountingTerms paw_runtime_channel_occupancy_outcar_dc_terms_ha(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_radial_data,
    const std::vector<int>& atom_species,
    const std::vector<std::vector<double>>& atom_rho_channel_with_ref_flat,
    const std::string& xc_functional,
    const std::string& pawaedc_core_xc_shift_source);

PawOutcarDoubleCountingTerms paw_runtime_onsite_energy_correction_terms_ha(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_radial_data,
    const std::vector<int>& atom_species,
    const std::vector<std::vector<double>>& atom_projection_density_moments,
    const std::string& xc_functional,
    const std::string& pawaedc_core_xc_shift_source);

PawEnergyDoubleCountingFormulaDiagnostics run_paw_energy_double_counting_formula_diagnostic();

EnergyBreakdown evaluate_energy_breakdown_multi_species(
    const Lattice& lattice,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const ScfSettings& scf_settings,
    double ecut_ha,
    bool use_nonlocal);

double evaluate_total_energy_multi_species(
    const Lattice& lattice,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const ScfSettings& scf_settings,
    double ecut_ha,
    bool use_nonlocal);

std::vector<Vec3d> compute_total_forces_fd_multi_species(
    const Lattice& lattice,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const ScfSettings& scf_settings,
    double ecut_ha,
    bool use_nonlocal,
    double delta_frac);

StressBreakdownNoPulay compute_stress_breakdown_fd_no_pulay(
    const Lattice& lattice,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const ScfSettings& scf_settings,
    double ecut_ha,
    bool use_nonlocal,
    double strain_delta);

StressBreakdown compute_stress_breakdown_fd_with_pulay(
    const Lattice& lattice,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const ScfSettings& scf_settings,
    double ecut_ha,
    bool use_nonlocal,
    double strain_delta);

} // namespace materialdft
