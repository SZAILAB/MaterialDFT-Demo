#pragma once

#include "potcar_parser.h"
#include "pseudo_upf.h"
#include "pw_basis.h"
#include "nonlocal.h"
#include "scf.h"

#include <functional>
#include <string>
#include <vector>

namespace materialdft {

inline constexpr double POTCAR_PROJECTOR_RECIPROCAL_DQ_ANG_INV = 0.2;

struct PreparedUniformRadialSeries {
  std::vector<double> values;
  double r_max_bohr = 0.0;
  bool had_leading_rmax_header = false;
  std::string parse_mode = "empty";
};

struct PawSpeciesRadialRuntimeData {
  struct MultipoleAngularTerm {
    int L = 0;
    int M = 0;
    double coeff = 0.0;
  };
  std::vector<double> radial_grid_bohr;
  std::vector<std::vector<std::vector<double>>> qij_radial_profiles;
  std::vector<std::vector<std::vector<double>>> one_center_qij_radial_profiles;
  std::vector<std::vector<double>> compensation_profiles_by_l;
  std::vector<std::vector<double>> one_center_compensation_profiles_by_l;
  std::vector<std::vector<double>> compensation_profile_second_derivatives_by_l;
  std::vector<std::vector<std::vector<double>>> qij_multipole_moments;
  std::vector<std::vector<std::vector<MultipoleAngularTerm>>> channel_multipole_terms;
  std::vector<std::vector<std::vector<double>>> dij_delta_wave_profiles;
  double compensation_radius_bohr = 0.0;
  int multipole_lmax = 0;
  std::vector<int> projector_l;
  std::vector<int> channel_to_projector;
  std::vector<int> channel_to_m;
  std::vector<std::vector<double>> onsite_delta_t_ha;
  std::vector<std::vector<double>> onsite_t_ae_ha;
  std::vector<std::vector<double>> onsite_t_ps_ha;
  std::vector<std::vector<double>> onsite_qij;
  std::vector<std::vector<double>> onsite_ref_rho_ij;
  std::vector<std::vector<double>> onsite_correction_ha;
  std::vector<std::vector<double>> onsite_phi_ae;
  std::vector<std::vector<double>> onsite_phi_ps;
  std::vector<double> onsite_core_ae;
  std::vector<double> onsite_core_ps;
  std::vector<double> onsite_core_ps_hartree;
  std::string onsite_core_ps_hartree_source = "core_charge_pseudized";
  std::vector<double> onsite_local_potential_ha;
  double onsite_local_potential_source_rmax_bohr = 0.0;
  bool onsite_local_potential_had_leading_rmax_header = false;
  std::string onsite_local_potential_parse_mode = "unknown";
  double onsite_nuclear_charge = 0.0;
  std::string onsite_nuclear_charge_source = "unknown";
  double onsite_ref_nuclear_ae_no_core_ha = 0.0;
  double onsite_ref_nuclear_ae_with_core_ha = 0.0;
  double onsite_ref_local_ps_no_core_ha = 0.0;
  double onsite_ref_local_ps_with_core_ha = 0.0;
  std::vector<std::vector<double>> onsite_nuclear_ae_matrix_no_core_ha;
  std::vector<std::vector<double>> onsite_local_ps_base_matrix_no_core_ha;
  std::vector<std::vector<double>> onsite_local_ps_comp_matrix_no_core_ha;
  std::vector<std::vector<double>> onsite_local_ps_total_matrix_no_core_ha;
  double onsite_ref_nuclear_ae_no_core_matrix_contraction_ha = 0.0;
  double onsite_ref_local_ps_base_no_core_matrix_contraction_ha = 0.0;
  double onsite_ref_local_ps_comp_no_core_matrix_contraction_ha = 0.0;
  double onsite_ref_local_ps_total_no_core_matrix_contraction_ha = 0.0;
  double onsite_ref_charge_ae = 0.0;
  double onsite_ref_charge_ps = 0.0;
  double onsite_ref_charge_delta = 0.0;
  double onsite_ref_q_contract = 0.0;
  double onsite_ref_charge_delta_minus_q = 0.0;
  double onsite_ref_kinetic_ae = 0.0;
  double onsite_ref_kinetic_ps = 0.0;
  double onsite_ref_hartree_ae = 0.0;
  double onsite_ref_hartree_ps = 0.0;
  double onsite_ref_hartree_ae_with_core_ha = 0.0;
  double onsite_ref_hartree_ps_with_core_ha = 0.0;
  double onsite_ref_hartree_ae_core_shift_ha = 0.0;
  double onsite_ref_hartree_ps_core_shift_ha = 0.0;
  double onsite_ref_xc_ae = 0.0;
  double onsite_ref_xc_ps = 0.0;
  double onsite_core_ae_integral_4pir2 = 0.0;
  double onsite_core_ps_integral_4pir2 = 0.0;
  double onsite_core_ps_hartree_integral_4pir2 = 0.0;
  double onsite_core_ae_integral_raw_dr = 0.0;
  double onsite_core_ps_integral_raw_dr = 0.0;
  double onsite_core_ps_hartree_integral_raw_dr = 0.0;
  double onsite_core_hartree_ae_ha = 0.0;
  double onsite_core_hartree_ps_ha = 0.0;
  double onsite_core_xc_ae_ha = 0.0;
  double onsite_core_xc_ps_ha = 0.0;
  double onsite_dexc_ha = 0.0;
  double onsite_core_nuclear_ae_ha = 0.0;
  double onsite_core_local_ps_ha = 0.0;
  int onsite_n_active = 0;
  double onsite_lambda_h = 0.0;
  double onsite_lambda_h_ae = 0.0;
  double onsite_lambda_h_ps = 0.0;
  double onsite_lambda_xc = 0.0;
  double onsite_lambda_xc_ae = 0.0;
  double onsite_lambda_xc_ps = 0.0;
  int fallback_profile_count = 0;
};

struct PawAtomRadialInterpolation {
  int species = -1;
  int n_grid_total = 0;
  std::vector<int> grid_indices;
  std::vector<int> radial_lo;
  std::vector<double> radial_t;
  std::vector<double> radial_r_bohr;
  std::vector<Vec3d> unit_vectors;
};

std::vector<double> resample_uniform_source_to_target(
    const std::vector<double>& source,
    const std::vector<double>& target_r,
    double source_r_max,
    const char* context);

std::vector<double> resample_uniform_compact_support_to_target(
    const std::vector<double>& source,
    const std::vector<double>& target_r,
    double source_r_max,
    const char* context);

double radial_overlap_common_grid(
    const std::vector<double>& r,
    const std::vector<double>& lhs,
    const std::vector<double>& rhs,
    const char* context);

PreparedUniformRadialSeries prepare_potcar_local_potential_series(
    const std::vector<double>& raw_values,
    const std::vector<double>& target_r,
    const char* context);

UpfPseudoData potcar_dataset_to_upf_like_pseudo(
    const PotcarDataset& ds,
    const std::string& element,
    const PreparedUniformRadialSeries* prepared_local_potential,
    double energy_scale_to_ha,
    bool projector_divide_by_r,
    bool local_potential_divide_by_r);

std::vector<std::vector<double>> expand_projector_matrix_to_channels(
    const std::vector<std::vector<double>>& projector_matrix,
    const PawSpeciesRadialRuntimeData& species_data,
    const char* context);

std::vector<std::vector<double>> projector_matrix_from_channel_coupling(
    const std::vector<std::vector<double>>& channel_matrix,
    const PawSpeciesRadialRuntimeData& species_data,
    int nproj,
    const char* context);

std::vector<PawAtomRadialInterpolation> build_paw_atom_radial_interpolation(
    const PlaneWaveBasis& pw,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<int>& atom_species,
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_data);

std::vector<double> spherical_average_field_on_radial_grid(
    const std::vector<double>& field_r,
    const PawAtomRadialInterpolation& atom_table,
    const std::vector<double>& radial_grid);

double integrate_radial_profile_against_field_on_grid(
    const std::vector<double>& field_r,
    const std::vector<double>& radial_profile,
    const PawAtomRadialInterpolation& atom_table,
    double dv);

void deposit_radial_profile_to_grid(
    const std::vector<double>& radial_profile,
    const PawAtomRadialInterpolation& atom_table,
    std::vector<double>* rho_out);

double real_spherical_harmonic_runtime(int l, int m, const Vec3d& rhat);

double interpolated_radial_profile_value(
    const std::vector<double>& radial_profile,
    int lo,
    double t);

std::vector<double> build_natural_cubic_second_derivatives(
    const std::vector<double>& radial_grid,
    const std::vector<double>& radial_profile);

double evaluate_runtime_compensation_shape(
    const PawSpeciesRadialRuntimeData& species_data,
    int L,
    int radial_lo,
    double radial_t,
    double r_bohr);

double deposit_compensation_channel_density_to_grid(
    const std::vector<double>& channel_matrix_flat,
    const PawSpeciesRadialRuntimeData& species_data,
    const PawAtomRadialInterpolation& atom_table,
    double dv,
    std::vector<double>* rho_out);

using NonlocalOperatorDumpCallback = std::function<void(
    int ik,
    const PlaneWaveBasis& pw_k,
    const Vec3d& kpoint_frac,
    const NonLocalHamiltonianOperatorData& op_data
)>;

using NonlocalMatvecDumpCallback = std::function<void(
    int ik,
    int call_index,
    const NonLocalHamiltonianOperatorData& op_data,
    const Complex* x_col_major,
    const Complex* hx_col_major,
    int n_pw,
    int n_vec
)>;

std::vector<NonLocalFormFactorCache> build_nonlocal_form_factor_caches_for_pseudos(
    const std::vector<UpfPseudoData>& pseudos,
    double q_max_bohr_inv,
    int q_grid_size = 8192,
    double q_max_scale = 1.05);

std::vector<NonlocalMatvecOp> build_nonlocal_matvec_ops_multi_species(
    const PlaneWaveBasis& pw,
    const std::vector<KPointPWMapping>& kpoint_pw_mappings,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<NonLocalFormFactorCache>& caches,
    double op_prefactor,
    const NonlocalOperatorDumpCallback& dump_operator = {},
    const NonlocalMatvecDumpCallback& dump_matvec = {});

} // namespace materialdft
