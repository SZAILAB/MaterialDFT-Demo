#pragma once

#include "paw_runtime.h"
#include "potcar_parser.h"
#include "pw_basis.h"

#include <string>
#include <vector>

namespace materialdft {

struct PawInitialReferenceSeed {
  std::vector<double> rho_aug_r;
  double rho_aug_integral = 0.0;
  double rho_aug_abs_max = 0.0;
  double rho_matrix_abs_max = 0.0;
  double aug_matrix_charge = 0.0;
  double aug_profile_charge = 0.0;
  double aug_charge_closure_abs = 0.0;
  double ae_kinetic_ha = 0.0;
  double ps_kinetic_ha = 0.0;
  double ae_hartree_ha = 0.0;
  double ps_hartree_ha = 0.0;
  double ae_xc_ha = 0.0;
  double ps_xc_ha = 0.0;
  double onsite_kinetic_ha = 0.0;
  double onsite_hartree_ha = 0.0;
  double onsite_xc_ha = 0.0;
  double onsite_total_ha = 0.0;
  std::vector<double> atom_ae_kinetic_ha;
  std::vector<double> atom_ps_kinetic_ha;
  std::vector<double> atom_ae_hartree_ha;
  std::vector<double> atom_ps_hartree_ha;
  std::vector<double> atom_ae_xc_ha;
  std::vector<double> atom_ps_xc_ha;
  std::vector<double> atom_q_contract_total;
  std::vector<double> atom_comp_charge;
  std::vector<std::vector<double>> atom_rho_matrix_with_ref_flat;
  std::vector<std::vector<double>> atom_rho_channel_with_ref_flat;
};

struct SpinDensitySeedResult {
  std::vector<double> rho_total_r;
  std::vector<double> rho_up_r;
  std::vector<double> rho_dn_r;
  std::string localization_source = "none";
  std::string localization_warning;
  double localization_lambda = 0.0;
};

struct PawInitialAtomicDensityFormulaDiagnostics {
  int n_atoms = 0;
  int n_projectors = 0;
  double atomic_superposition_integral = 0.0;
  double atomic_superposition_expected_integral = 0.0;
  double atomic_superposition_integral_abs = 0.0;
  double atomic_superposition_linearity_abs = 0.0;
  double reference_density_symmetry_abs = 0.0;
  double reference_matrix_charge = 0.0;
  double reference_matrix_charge_formula_abs = 0.0;
  double augmentation_charge_closure_abs = 0.0;
  double onsite_energy_split_abs = 0.0;
};

std::vector<double> build_paw_frozen_core_density(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_data,
    const std::vector<PawAtomRadialInterpolation>& paw_atom_interp,
    std::vector<double>* species_core_charges_out,
    std::vector<std::string>* species_core_sources_out);

PawInitialReferenceSeed build_paw_initial_reference_seed(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_data,
    const std::vector<PawAtomRadialInterpolation>& paw_atom_interp,
    const std::vector<int>& atom_species,
    double dv);

PawInitialReferenceSeed build_paw_initial_atomic_density_state(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_data,
    const std::vector<PawAtomRadialInterpolation>& paw_atom_interp,
    const std::vector<int>& atom_species,
    double dv);

std::vector<double> build_potcar_core_partial_reciprocal_density(
    const PlaneWaveBasis& pw,
    const std::vector<PotcarDataset>& species_datasets,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<int>& atom_species,
    std::vector<double>* species_reference_charges_out,
    std::vector<double>* species_qmax_out,
    std::vector<Complex>* rho_g_out = nullptr);

std::vector<double> build_uniform_density_profile(
    int n_grid,
    double target_electrons,
    double volume);

std::vector<double> sanitize_density_profile(
    const std::vector<double>& rho_r,
    double target_electrons,
    double volume);

std::vector<double> build_weighted_potcar_atomic_profile_field(
    const PlaneWaveBasis& pw,
    const std::vector<PotcarDataset>& species_datasets,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<int>& atom_species,
    const std::vector<double>& atom_weights);

std::vector<double> build_weighted_periodic_gaussian_profile_field(
    const PlaneWaveBasis& pw,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<double>& atom_weights);

SpinDensitySeedResult build_spin_seeded_initial_densities(
    const PlaneWaveBasis& pw,
    const std::vector<double>& rho_total_input_r,
    double target_electrons,
    double target_magnetization,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<int>& atom_species,
    const std::vector<double>& magmom_by_atom,
    const std::vector<PotcarDataset>* species_datasets);

PawInitialAtomicDensityFormulaDiagnostics run_paw_initial_atomic_density_formula_diagnostic();

} // namespace materialdft
