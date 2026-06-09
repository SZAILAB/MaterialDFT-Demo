#pragma once

#include "paw_runtime.h"
#include "potcar_parser.h"
#include "pseudo_upf.h"
#include "pw_basis.h"
#include "symmetry.h"

#include <optional>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>

namespace materialdft {

enum class QijL0RadialQuadratureMode {
  LogTrapezoid,
  LogRabSum,
  LogRabSimpson,
};

struct PawQijPartialWaveL0Diagnostic {
  int n_projectors = 0;
  int n_waves_used = 0;
  int n_compared = 0;
  std::string quadrature_mode;
  double abs_max = 0.0;
  double mean_abs = 0.0;
  double rms = 0.0;
  double diag_abs_max = 0.0;
  double offdiag_abs_max = 0.0;
  double potcar_abs_max = 0.0;
  double partial_wave_l0_abs_max = 0.0;
  std::vector<std::vector<double>> partial_wave_l0;
  std::vector<std::vector<double>> potcar_qij_same_l;
  std::vector<std::vector<double>> partial_wave_l0_minus_potcar_same_l;
  std::vector<std::vector<int>> compared_mask;
};

struct PawOneCenterDoubleCountingTerms {
  double ae_dc_ha = 0.0;
  double ps_dc_ha = 0.0;
};

struct PawPseudoOneCenterMatrixDoubleCountingTerms {
  double pawpsdc_ha = 0.0;
  double scalar_pawpsdc_ha = 0.0;
  double energy_ha = 0.0;
  double band_expectation_ha = 0.0;
  double kinetic_energy_ha = 0.0;
  double local_energy_ha = 0.0;
  double hartree_energy_ha = 0.0;
  double xc_energy_ha = 0.0;
  double kinetic_expectation_ha = 0.0;
  double local_expectation_ha = 0.0;
  double hartree_expectation_ha = 0.0;
  double xc_expectation_ha = 0.0;
};

struct PawOnsiteEnergyCorrectionRecord {
  double ae_correction_ha = 0.0;
  double ps_correction_ha = 0.0;
  double total_correction_ha = 0.0;
  double energy_accounting_ae_correction_ha = 0.0;
  double energy_accounting_ps_correction_ha = 0.0;
  double energy_accounting_total_correction_ha = 0.0;
  double energy_accounting_ps_energy_ha = 0.0;
  double energy_accounting_ps_potential_expectation_ha = 0.0;
  double energy_accounting_ps_scalar_correction_ha = 0.0;
  double energy_accounting_ps_hartree_energy_ha = 0.0;
  double energy_accounting_ps_xc_energy_ha = 0.0;
  double energy_accounting_ps_hartree_expectation_ha = 0.0;
  double energy_accounting_ps_xc_potential_expectation_ha = 0.0;
  double ps_energy_ha = 0.0;
  double ps_potential_expectation_ha = 0.0;
  double ps_hartree_energy_ha = 0.0;
  double ps_xc_energy_ha = 0.0;
  double ps_xc_potential_expectation_ha = 0.0;
};

struct PawOnsiteCorrectionFunctional {
  std::vector<std::vector<double>> nonlocal_hamiltonian_correction;
  PawOnsiteEnergyCorrectionRecord onsite_energy_correction;
};

struct SmoothPbeXcencComponents {
  double e_xc_total_ha = 0.0;
  double vxc_valence_expectation_ha = 0.0;
  double total_ha = 0.0;
  double vxc_abs_max_ha = 0.0;
  double integral_valence_electrons = 0.0;
  double integral_core_electrons = 0.0;
};

struct SmoothPbeGridXcEvaluation {
  std::vector<double> eps_xc_ha;
  std::vector<double> v_xc_ha;
  std::string functional_name;
};

struct PawOutcarXcencSelection {
  double value_ha = 0.0;
  std::string source;
};

std::vector<double> resample_by_index_linear(const std::vector<double>& src, std::size_t target_size);
std::vector<std::vector<double>> parse_paw_qij_matrix_for_projectors(
    const PotcarDataset& ds,
    int n_projectors);
double matrix_symmetry_max_abs(const std::vector<std::vector<double>>& m);
std::vector<std::vector<int>> build_species_atom_indices(
    const std::vector<int>& atom_species,
    int n_species);
std::vector<int> count_atoms_by_species(const std::vector<int>& atom_species, int n_species);

double trapezoid_segment_contribution(double y_left, double y_right, double dx);
std::string qij_l0_radial_quadrature_mode_name(QijL0RadialQuadratureMode mode);
QijL0RadialQuadratureMode qij_l0_radial_quadrature_mode_from_env();
double radial_integral_4pi(
    const std::vector<double>& r_bohr,
    const std::vector<double>& f_r,
    const char* context);
double radial_integral_4pi_product(
    const std::vector<double>& r_bohr,
    const std::vector<double>& a_r,
    const std::vector<double>& b_r,
    const char* context);
double nuclear_attraction_energy_spherical(
    const std::vector<double>& r_bohr,
    const std::vector<double>& rho_r,
    double z_nuclear,
    const char* context);
double local_potential_energy_spherical(
    const std::vector<double>& r_bohr,
    const std::vector<double>& rho_r,
    const std::vector<double>& v_local_r_ha,
    const char* context);
std::vector<std::vector<double>> make_zero_square_matrix(int n, const char* context);
double contraction_ij(
    const std::vector<std::vector<double>>& rho_ij,
    const std::vector<std::vector<double>>& m_ij,
    const char* context);
std::vector<double> clip_nonnegative_density(const std::vector<double>& rho);
std::vector<double> build_density_from_partial_waves(
    const std::vector<double>& r_bohr,
    const std::vector<std::vector<double>>& rho_ij,
    const std::vector<std::vector<double>>& partial_waves,
    const std::vector<int>* projector_l,
    int n_active);
std::vector<double> hartree_potential_spherical(
    const std::vector<double>& r_bohr,
    const std::vector<double>& rho_r);
double hartree_energy_spherical(
    const std::vector<double>& r_bohr,
    const std::vector<double>& rho_r);
std::vector<std::vector<double>> build_potential_matrix_from_partial_waves(
    const std::vector<double>& r_bohr,
    const std::vector<double>& potential_r,
    const std::vector<std::vector<double>>& partial_waves,
    const std::vector<int>& projector_l,
    int n_active,
    const char* context);
double contraction_flat_square_with_square(
    const std::vector<double>& flat,
    const std::vector<std::vector<double>>& matrix,
    int n,
    const char* context);
double xc_energy_spherical(
    const std::vector<double>& r,
    const std::vector<double>& rho,
    const std::string& functional);
std::vector<std::vector<double>> build_reference_rho_ij(
    const std::vector<std::vector<double>>& onsite_ref_rho,
    int n_active);
std::vector<std::vector<double>> build_channel_l0_projector_rho_ij(
    const std::vector<std::vector<double>>& rho_ij,
    const std::vector<int>& projector_l,
    int n_active,
    const char* context);
std::vector<int> allowed_multipole_l_values(int l_a, int l_b);
double radial_moment_from_delta_wave_profile(
    const std::vector<double>& r_bohr,
    const std::vector<double>& delta_profile,
    int L,
    const char* context);

PawQijPartialWaveL0Diagnostic compute_paw_qij_partial_wave_l0_diagnostic(
    const PotcarDataset& dataset,
    const UpfPseudoData& pseudo,
    const std::vector<std::vector<double>>& potcar_qij);
pybind11::dict paw_qij_partial_wave_l0_diagnostic_to_pydict(
    const PawQijPartialWaveL0Diagnostic& diag);
int merge_paw_qij_partial_wave_l0_with_potcar_fallback(
    std::vector<std::vector<double>>* qij,
    const PawQijPartialWaveL0Diagnostic& diag);
int count_paw_qij_nonzero_potcar_fallback_entries(
    const std::vector<std::vector<double>>& qij_potcar,
    const PawQijPartialWaveL0Diagnostic& diag);
pybind11::dict build_paw_qij_partial_wave_l0_diagnostics_by_element(
    const std::vector<PotcarDataset>& datasets,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<std::vector<std::vector<double>>>& qij_by_species,
    const std::vector<std::string>& elements);

double symmetrize_paw_one_center_density_matrices_inplace(
    std::vector<std::vector<double>>& atom_rho_channel,
    std::vector<std::vector<double>>& atom_rho_proj,
    const std::vector<int>& atom_species,
    const std::vector<PawSpeciesRadialRuntimeData>& species_data_by_species,
    const std::vector<SymmetryOperation>& operations);
std::vector<std::vector<double>> integrate_paw_onsite_hamiltonian_channels_on_fft_grid(
    const std::vector<double>& field_r,
    const PawAtomRadialInterpolation& atom_table,
    const PawSpeciesRadialRuntimeData& species_data,
    double dv);
PawSpeciesRadialRuntimeData build_paw_species_radial_runtime_data(
    const PotcarDataset& dataset,
    const UpfPseudoData& pseudo,
    const std::vector<std::vector<double>>& qij,
    bool core_density_is_4pir2rho,
    bool core_density_is_y00_r2rho,
    bool core_density_is_y00_r2rho_ang,
    const std::string& xc_functional,
    bool local_subtract_z_over_r,
    bool hartree_ps_use_ae_core);
std::vector<double> build_compensation_profile_from_rho_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<double>>& rho_ij,
    int n_active,
    const char* context);
std::vector<double> build_compensation_profile_from_rho_matrix(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_data,
    const std::vector<int>& atom_species,
    const std::vector<std::vector<double>>& rho_ij_by_atom);
std::vector<std::vector<double>> build_paw_one_center_total_from_rho_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<double>>& rho_projector,
    const std::string& xc_functional);
PawPseudoOneCenterMatrixDoubleCountingTerms build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<double>>& rho_projector,
    const std::string& xc_functional);
PawOutcarXcencSelection select_paw_outcar_xcenc(
    bool paw_mode,
    const std::optional<SmoothPbeXcencComponents>& smooth_pbe_xcenc_terms,
    double libxc_unshifted_like_ha);
SmoothPbeXcencComponents smooth_pbe_xcenc_unpolarized(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_valence_accounting_bohr_r,
    const std::vector<double>& rho_core_bohr_r,
    const char* context);
SmoothPbeGridXcEvaluation smooth_pbe_xc_unpolarized_grid(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_total_bohr_r,
    const char* context);
PawOneCenterDoubleCountingTerms build_paw_one_center_double_counting_terms_from_rho_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<double>>& rho_projector,
    const std::string& xc_functional);
PawPseudoOneCenterMatrixDoubleCountingTerms build_paw_channel_one_center_dc_terms(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& rho_channel_flat,
    const std::string& xc_functional,
    PawOneCenterDoubleCountingTerms* ae_terms_out);
int onsite_density_moment_carrier_size(const PawSpeciesRadialRuntimeData& species_data);
std::vector<double> build_projection_density_moments_from_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_matrix_flat,
    const char* context);
std::vector<std::vector<double>> build_onsite_density_moments(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::vector<std::vector<double>>& partial_waves,
    bool include_compensation,
    const std::vector<double>* spherical_core,
    const char* context);
PawOnsiteEnergyCorrectionRecord build_onsite_energy_correction(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::string& xc_functional);
std::vector<std::vector<double>> build_nonlocal_hamiltonian_correction(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::string& xc_functional,
    const char* context);
std::vector<std::vector<double>> build_nonlocal_hamiltonian_correction_from_projection_density_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_matrix_flat,
    const std::string& xc_functional,
    const char* context);
PawOnsiteCorrectionFunctional build_onsite_paw_correction_functional(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::string& xc_functional,
    const char* context);

std::vector<std::vector<double>> build_paw_one_center_correction_from_rho_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<double>>& rho_projector,
    const std::string& xc_functional);
std::vector<std::vector<double>> build_paw_one_center_correction_from_density_target(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& rho_target_ps_comp,
    const std::string& xc_functional);

} // namespace materialdft
