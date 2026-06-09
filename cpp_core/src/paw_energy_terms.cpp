#include "paw_energy_terms.h"

#include "ewald.h"
#include "fft3d.h"
#include "hamiltonian.h"
#include "kpoints.h"
#include "module_py_utils.h"
#include "nonlocal.h"
#include "paw_one_center.h"
#include "potential.h"
#include "pw_index.h"
#include "scf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <exception>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace materialdft {
namespace {

std::string to_ascii_upper_local(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return value;
}

std::string electronic_convergence_metric_label(const ScfSettings& settings) {
  return (settings.ediff_ha > 0.0 && !settings.use_rho_tol_primary)
      ? "ediff"
      : "rho_tol_inf";
}

double max_q_for_pw_and_kpoints(const PlaneWaveBasis& pw, const std::vector<Vec3d>& kpoints_frac) {
  double q_max = 0.0;
  for (const auto& k_frac : kpoints_frac) {
    const Vec3d k_cart = matvec(pw.lattice.G, k_frac);
    for (const auto& g_int : pw.gvecs) {
      const Vec3d g_cart = matvec(pw.lattice.G, g_int);
      const Vec3d gk{g_cart[0] + k_cart[0], g_cart[1] + k_cart[1], g_cart[2] + k_cart[2]};
      q_max = std::max(q_max, std::sqrt(norm2(gk)));
    }
  }
  return q_max;
}

double paw_total_energy_smooth_plus_ae_minus_ps(
    double smooth_energy_ha,
    double ae_one_center_ha,
    double ps_one_center_ha
) {
  return smooth_energy_ha + ae_one_center_ha - ps_one_center_ha;
}

double paw_total_energy_band_sum_minus_double_counting(
    double band_sum_ha,
    double double_counting_ha
) {
  return band_sum_ha - double_counting_ha;
}

double shifted_ae_double_counting_energy(
    double ae_dc_ha,
    double ae_core_xc_shift_ha
) {
  return ae_dc_ha - ae_core_xc_shift_ha;
}

PawOutcarDoubleCountingTerms assemble_paw_double_counting_terms(
    double ae_dc_ha,
    double ps_dc_ha,
    double ae_core_xc_shift_ha,
    double band_expectation_ha,
    const std::string& source
) {
  PawOutcarDoubleCountingTerms out;
  out.ae_energy_ha = shifted_ae_double_counting_energy(ae_dc_ha, ae_core_xc_shift_ha);
  out.ae_core_xc_shift_ha = -ae_core_xc_shift_ha;
  out.ps_energy_ha = ps_dc_ha;
  out.band_expectation_ha = band_expectation_ha;
  out.total_ha = out.ae_energy_ha + out.ps_energy_ha;
  out.left_ha = out.ps_energy_ha;
  out.right_ha = out.ae_energy_ha;
  out.source = source;
  return out;
}

void accumulate_paw_double_counting_terms(
    PawOutcarDoubleCountingTerms* out,
    const PawOutcarDoubleCountingTerms& atom_terms
) {
  if (out == nullptr) {
    throw std::invalid_argument("accumulate_paw_double_counting_terms: null output");
  }
  out->ae_energy_ha += atom_terms.ae_energy_ha;
  out->ae_core_xc_shift_ha += atom_terms.ae_core_xc_shift_ha;
  out->ps_energy_ha += atom_terms.ps_energy_ha;
  out->band_expectation_ha += atom_terms.band_expectation_ha;
}

void finalize_paw_double_counting_terms(
    PawOutcarDoubleCountingTerms* out,
    const std::string& source
) {
  if (out == nullptr) {
    throw std::invalid_argument("finalize_paw_double_counting_terms: null output");
  }
  out->total_ha = out->ae_energy_ha + out->ps_energy_ha;
  out->left_ha = out->ps_energy_ha;
  out->right_ha = out->ae_energy_ha;
  out->source = source;
}

} // namespace

std::vector<materialdft::Vec3d> compute_local_forces_gamma_multi_species(
    const materialdft::PlaneWaveBasis& pw,
    const std::vector<materialdft::UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const std::vector<double>& rho_r
) {
  const int nx = pw.fft_size[0];
  const int ny = pw.fft_size[1];
  const int nz = pw.fft_size[2];
  const int n_grid = nx * ny * nz;
  if (static_cast<int>(rho_r.size()) != n_grid) {
    throw std::invalid_argument("compute_local_forces_gamma_multi_species: rho_r size mismatch with FFT grid");
  }
  if (atom_species.size() != atom_frac_positions.size()) {
    throw std::invalid_argument("compute_local_forces_gamma_multi_species: atom_species size mismatch");
  }
  if (pseudos.empty()) {
    throw std::invalid_argument("compute_local_forces_gamma_multi_species: pseudos must not be empty");
  }

  materialdft::FFT3D fft(nx, ny, nz);
  std::vector<materialdft::Complex> rho_c(static_cast<std::size_t>(n_grid), materialdft::Complex{0.0, 0.0});
  std::vector<materialdft::Complex> rho_g_full(static_cast<std::size_t>(n_grid), materialdft::Complex{0.0, 0.0});
  for (int i = 0; i < n_grid; ++i) {
    rho_c[static_cast<std::size_t>(i)] = materialdft::Complex{rho_r[static_cast<std::size_t>(i)], 0.0};
  }
  fft.forward(rho_c.data(), rho_g_full.data());

  const auto g_to_flat = materialdft::make_g_to_flat_map(pw.gvecs, nx, ny, nz);
  std::vector<std::vector<materialdft::Complex>> v_atom_g_by_species;
  v_atom_g_by_species.reserve(pseudos.size());
  for (const auto& pseudo : pseudos) {
    v_atom_g_by_species.push_back(
        materialdft::local_potential_g_single_species(
            pseudo,
            pw.lattice,
            pw.gvecs,
            std::vector<materialdft::Vec3d>{materialdft::Vec3d{0.0, 0.0, 0.0}}
        )
    );
  }

  std::vector<materialdft::Vec3d> forces(atom_frac_positions.size(), materialdft::Vec3d{0.0, 0.0, 0.0});
  const materialdft::Complex imag_unit{0.0, 1.0};
  // Discrete Fourier convention in this code path:
  //   rho(G) = sum_r rho(r) * exp(-i G·r)
  //   V_ext(r) = (1/Omega) * sum_G V_ext(G) * exp(+i G·r)
  // yields F_local prefactor 1/N (N = FFT grid size), not Omega/N^2.
  const double prefactor = 1.0 / static_cast<double>(n_grid);

  for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
    materialdft::Complex force_x{0.0, 0.0};
    materialdft::Complex force_y{0.0, 0.0};
    materialdft::Complex force_z{0.0, 0.0};
    const auto& tau = atom_frac_positions[ia];

    for (std::size_t ig = 0; ig < pw.gvecs.size(); ++ig) {
      const auto it = g_to_flat.find(pw.gvecs[ig]);
      if (it == g_to_flat.end()) {
        throw std::runtime_error("compute_local_forces_gamma_multi_species: missing G index map entry");
      }
      const materialdft::Complex rho_g = rho_g_full[static_cast<std::size_t>(it->second)];
      const materialdft::Vec3d gcart = materialdft::matvec(pw.lattice.G, pw.gvecs[ig]);
      if (materialdft::norm2(gcart) <= 1e-16) {
        continue;
      }
      const double phase = materialdft::TWO_PI * (
          static_cast<double>(pw.gvecs[ig][0]) * tau[0]
          + static_cast<double>(pw.gvecs[ig][1]) * tau[1]
          + static_cast<double>(pw.gvecs[ig][2]) * tau[2]
      );
      const materialdft::Complex phase_factor{std::cos(phase), -std::sin(phase)};
      const int species = atom_species[ia];
      if (species < 0 || species >= static_cast<int>(v_atom_g_by_species.size())) {
        throw std::runtime_error("compute_local_forces_gamma_multi_species: atom species index out of range");
      }
      const materialdft::Complex coeff =
          std::conj(rho_g) * v_atom_g_by_species[static_cast<std::size_t>(species)][ig] * phase_factor * imag_unit;
      force_x += coeff * gcart[0];
      force_y += coeff * gcart[1];
      force_z += coeff * gcart[2];
    }

    forces[ia][0] = prefactor * std::real(force_x);
    forces[ia][1] = prefactor * std::real(force_y);
    forces[ia][2] = prefactor * std::real(force_z);
  }

  return forces;
}

materialdft::Mat3d apply_infinitesimal_strain(
    const materialdft::Mat3d& r_bohr,
    int alpha_row,
    int beta_col,
    double strain_delta
) {
  materialdft::Mat3d strained = r_bohr;
  for (int col = 0; col < 3; ++col) {
    strained[col][alpha_row] += strain_delta * r_bohr[col][beta_col];
  }
  return strained;
}

// Formula: f_psp(r) = r * (r * V_loc(r) + Z_val)
// Example input: r=2.0 bohr, V_loc=-1.0 Ha, Z_val=3.0
// Example output: f_psp(r)=2.0
double psp_correction_integrand_value(
    double r_bohr,
    double v_local_ha,
    double z_valence
) {
  return r_bohr * (r_bohr * v_local_ha + z_valence);
}

// Formula: E_atom_corr = 4*pi * int f_psp(r) dr
// Example input: radial_integral=0.5
// Example output: E_atom_corr=6.2831853072 Ha
double psp_correction_per_atom_from_integral(double radial_integral) {
  return 4.0 * materialdft::PI * radial_integral;
}

// Formula: E_corr = E_cell_corr * N_e / Omega
// Example input: E_cell_corr=12.0 Ha, N_e=8, Omega=96 bohr^3
// Example output: E_corr=1.0 Ha
double psp_correction_scaled_by_electron_density(
    double correction_per_cell,
    int n_electrons,
    double unit_cell_volume_bohr3
) {
  return correction_per_cell * static_cast<double>(n_electrons) / unit_cell_volume_bohr3;
}

double evaluate_psp_energy_correction_multi_species(
    const std::vector<materialdft::UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    int n_electrons,
    double unit_cell_volume_bohr3
) {
  if (atom_species.empty()) {
    throw std::invalid_argument("evaluate_psp_energy_correction_multi_species: atom_species must not be empty");
  }
  if (pseudos.empty()) {
    throw std::invalid_argument("evaluate_psp_energy_correction_multi_species: pseudos must not be empty");
  }
  if (n_electrons <= 0) {
    throw std::invalid_argument("evaluate_psp_energy_correction_multi_species: n_electrons must be positive");
  }
  if (unit_cell_volume_bohr3 <= 0.0) {
    throw std::invalid_argument(
        "evaluate_psp_energy_correction_multi_species: unit cell volume must be positive");
  }

  const int n_species = static_cast<int>(pseudos.size());
  std::vector<int> species_counts(static_cast<std::size_t>(n_species), 0);
  for (int species : atom_species) {
    if (species < 0 || species >= n_species) {
      throw std::invalid_argument(
          "evaluate_psp_energy_correction_multi_species: atom species index out of range");
    }
    species_counts[static_cast<std::size_t>(species)] += 1;
  }

  double correction_per_cell = 0.0;
  for (std::size_t is = 0; is < pseudos.size(); ++is) {
    const auto& pseudo = pseudos[is];
    if (pseudo.radial_grid_bohr.size() != pseudo.local_potential_ha.size()) {
      throw std::invalid_argument(
          "evaluate_psp_energy_correction_multi_species: radial/local potential size mismatch");
    }
    if (pseudo.radial_grid_bohr.size() < 2) {
      throw std::invalid_argument(
          "evaluate_psp_energy_correction_multi_species: at least two radial points are required");
    }

    double integral = 0.0;
    for (std::size_t i = 0; i + 1 < pseudo.radial_grid_bohr.size(); ++i) {
      const double r0 = pseudo.radial_grid_bohr[i];
      const double r1 = pseudo.radial_grid_bohr[i + 1];
      if (r1 < r0) {
        throw std::invalid_argument(
            "evaluate_psp_energy_correction_multi_species: radial grid must be non-decreasing");
      }
      const double dr = r1 - r0;
      const double f0 = psp_correction_integrand_value(r0, pseudo.local_potential_ha[i], pseudo.z_valence);
      const double f1 = psp_correction_integrand_value(r1, pseudo.local_potential_ha[i + 1], pseudo.z_valence);
      integral += trapezoid_segment_contribution(f0, f1, dr);
    }
    const double correction_per_atom = psp_correction_per_atom_from_integral(integral);
    correction_per_cell += correction_per_atom * static_cast<double>(species_counts[is]);
  }

  return psp_correction_scaled_by_electron_density(
      correction_per_cell,
      n_electrons,
      unit_cell_volume_bohr3);
}

double evaluate_psp_energy_correction_single_species(
    const materialdft::UpfPseudoData& pseudo,
    int atom_count,
    int n_electrons,
    double unit_cell_volume_bohr3
) {
  if (atom_count <= 0) {
    throw std::invalid_argument("evaluate_psp_energy_correction_single_species: atom_count must be positive");
  }
  std::vector<materialdft::UpfPseudoData> pseudos{pseudo};
  std::vector<int> atom_species(static_cast<std::size_t>(atom_count), 0);
  return evaluate_psp_energy_correction_multi_species(
      pseudos,
      atom_species,
      n_electrons,
      unit_cell_volume_bohr3
  );
}

double sum_species_weighted_potcar_field_ha(
    const std::vector<materialdft::PotcarDataset>& paw_datasets,
    const std::vector<int>& species_counts,
    const std::function<double(const materialdft::PotcarDataset&)>& field_ev
) {
  if (paw_datasets.size() != species_counts.size()) {
    throw std::invalid_argument("sum_species_weighted_potcar_field_ha: species size mismatch");
  }
  double total_ha = 0.0;
  for (std::size_t is = 0; is < paw_datasets.size(); ++is) {
    const int count = species_counts[is];
    if (count < 0) {
      throw std::invalid_argument("sum_species_weighted_potcar_field_ha: negative species count");
    }
    total_ha += static_cast<double>(count) * field_ev(paw_datasets[is]) * materialdft::EV_TO_HA;
  }
  return total_ha;
}

double paw_alpha_z_raw_from_local_q0_ha(
    const std::vector<materialdft::PotcarDataset>& paw_datasets,
    const std::vector<int>& species_counts,
    int n_electrons,
    double unit_cell_volume_bohr3
) {
  if (paw_datasets.size() != species_counts.size()) {
    throw std::invalid_argument("paw_alpha_z_raw_from_local_q0_ha: species size mismatch");
  }
  if (n_electrons < 0 || !(unit_cell_volume_bohr3 > 0.0)) {
    throw std::invalid_argument("paw_alpha_z_raw_from_local_q0_ha: invalid electrons or volume");
  }

  const double bohr3_to_ang3 =
      materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG;
  const double omega_ang3 = unit_cell_volume_bohr3 * bohr3_to_ang3;
  double kernel_sum_ev_ang3 = 0.0;
  for (std::size_t is = 0; is < paw_datasets.size(); ++is) {
    const int count = species_counts[is];
    if (count < 0) {
      throw std::invalid_argument("paw_alpha_z_raw_from_local_q0_ha: negative species count");
    }
    if (!paw_datasets[is].local_potential.empty()) {
      kernel_sum_ev_ang3 += static_cast<double>(count) * paw_datasets[is].local_potential.front();
    }
  }

  const double pscenc_ev = static_cast<double>(n_electrons) * kernel_sum_ev_ang3 / omega_ang3;
  return -pscenc_ev * materialdft::EV_TO_HA;
}

PawOutcarDoubleCountingTerms paw_reference_occupancy_outcar_dc_terms_ha(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_radial_data,
    const std::vector<int>& species_counts,
    const std::string& xc_functional
) {
  if (paw_species_radial_data.size() != species_counts.size()) {
    throw std::invalid_argument(
        "paw_reference_occupancy_outcar_dc_terms_ha: species size mismatch");
  }
  PawOutcarDoubleCountingTerms out;
  const double radial_average_norm = 1.0 / std::sqrt(4.0 * materialdft::PI);
  for (std::size_t is = 0; is < paw_species_radial_data.size(); ++is) {
    const int count = species_counts[is];
    if (count < 0) {
      throw std::invalid_argument(
          "paw_reference_occupancy_outcar_dc_terms_ha: negative species count");
    }
    if (count == 0) {
      continue;
    }
    const auto& species_data = paw_species_radial_data[is];
    const int n_active = std::max(0, species_data.onsite_n_active);
    if (n_active > 0) {
      const auto rho_reference = build_reference_rho_ij(
          species_data.onsite_ref_rho_ij,
          n_active);
      const auto dc_terms = build_paw_one_center_double_counting_terms_from_rho_matrix(
          species_data,
          rho_reference,
          xc_functional);
      out.ae_energy_ha += static_cast<double>(count) * dc_terms.ae_dc_ha * radial_average_norm;
      out.ps_energy_ha -= static_cast<double>(count) * dc_terms.ps_dc_ha * radial_average_norm;
      const auto total_matrix = build_paw_one_center_total_from_rho_matrix(
          species_data,
          rho_reference,
          xc_functional);
      out.band_expectation_ha +=
          static_cast<double>(count)
          * contraction_ij(
                rho_reference,
                total_matrix,
                "paw_reference_occupancy_outcar_dc_terms_ha:band_expectation")
          * radial_average_norm;
    }
  }
  out.total_ha = out.ae_energy_ha + out.ps_energy_ha;
  out.left_ha = out.ps_energy_ha;
  out.right_ha = out.ae_energy_ha;
  out.source = "potcar_reference_occupancy_radial_pawpsdc_pawaedc_eq48";
  return out;
}

PawOutcarDoubleCountingTerms paw_runtime_occupancy_outcar_dc_terms_ha(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_radial_data,
    const std::vector<int>& atom_species,
    const std::vector<std::vector<double>>& atom_rho_matrix_with_ref_flat,
    const std::string& xc_functional,
    const std::string& pawaedc_core_xc_shift_source
) {
  if (atom_species.size() != atom_rho_matrix_with_ref_flat.size()) {
    throw std::invalid_argument(
        "paw_runtime_occupancy_outcar_dc_terms_ha: atom/rho size mismatch");
  }
  PawOutcarDoubleCountingTerms out;
  for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || is >= static_cast<int>(paw_species_radial_data.size())) {
      throw std::invalid_argument(
          "paw_runtime_occupancy_outcar_dc_terms_ha: species index out of range");
    }
    const auto& species_data = paw_species_radial_data[static_cast<std::size_t>(is)];
    const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
    const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
    if (n_active <= 0) {
      continue;
    }
    const auto& rho_flat = atom_rho_matrix_with_ref_flat[ia];
    if (static_cast<int>(rho_flat.size()) < nproj * nproj) {
      throw std::invalid_argument(
          "paw_runtime_occupancy_outcar_dc_terms_ha: rho matrix size mismatch");
    }
    auto rho_matrix = make_zero_square_matrix(
        n_active,
        "paw_runtime_occupancy_outcar_dc_terms_ha:rho_matrix");
    for (int i = 0; i < n_active; ++i) {
      for (int j = 0; j < n_active; ++j) {
        rho_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
            rho_flat[static_cast<std::size_t>(i * nproj + j)];
      }
    }
    const auto dc_terms = build_paw_one_center_double_counting_terms_from_rho_matrix(
        species_data,
        build_channel_l0_projector_rho_ij(
            rho_matrix,
            species_data.projector_l,
            n_active,
            "paw_runtime_occupancy_outcar_dc_terms_ha:rho_matrix_channel_l0"),
        xc_functional);
    const auto ps_matrix_terms = build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix(
        species_data,
        rho_matrix,
        xc_functional);
    double ae_core_xc_shift_ha = species_data.onsite_core_xc_ae_ha;
    if (pawaedc_core_xc_shift_source == "potcar_dexc") {
      ae_core_xc_shift_ha = species_data.onsite_dexc_ha;
    } else if (pawaedc_core_xc_shift_source == "none") {
      ae_core_xc_shift_ha = 0.0;
    }
    const auto atom_dc = assemble_paw_double_counting_terms(
        dc_terms.ae_dc_ha,
        -dc_terms.ps_dc_ha,
        ae_core_xc_shift_ha,
        0.0,
        "runtime_projection_occupancy_matrix_pawpsdc_radial_pawaedc_eq48:atom");
    accumulate_paw_double_counting_terms(&out, atom_dc);
    // OUTCAR's PAW double-counting left term is the pseudo one-center
    // double-counting correction from Eq. 48.  The matrix PAWPSDC
    // band-expectation diagnostic is kept below, but it is not the printed
    // left term.
    out.ps_matrix_energy_ha += ps_matrix_terms.energy_ha;
    out.ps_matrix_band_expectation_ha += ps_matrix_terms.band_expectation_ha;
    out.ps_matrix_scalar_pawpsdc_ha += ps_matrix_terms.scalar_pawpsdc_ha;
    out.ps_matrix_kinetic_energy_ha += ps_matrix_terms.kinetic_energy_ha;
    out.ps_matrix_local_energy_ha += ps_matrix_terms.local_energy_ha;
    out.ps_matrix_hartree_energy_ha += ps_matrix_terms.hartree_energy_ha;
    out.ps_matrix_xc_energy_ha += ps_matrix_terms.xc_energy_ha;
    out.ps_matrix_kinetic_expectation_ha += ps_matrix_terms.kinetic_expectation_ha;
    out.ps_matrix_local_expectation_ha += ps_matrix_terms.local_expectation_ha;
    out.ps_matrix_hartree_expectation_ha += ps_matrix_terms.hartree_expectation_ha;
    out.ps_matrix_xc_expectation_ha += ps_matrix_terms.xc_expectation_ha;
    const auto total_matrix = build_paw_one_center_total_from_rho_matrix(
        species_data,
        rho_matrix,
        xc_functional);
    out.band_expectation_ha += contraction_ij(
        rho_matrix,
        total_matrix,
        "paw_runtime_occupancy_outcar_dc_terms_ha:band_expectation");
  }
  finalize_paw_double_counting_terms(
      &out,
      "runtime_projection_occupancy_matrix_pawpsdc_radial_pawaedc_eq48");
  return out;
}

PawOutcarDoubleCountingTerms paw_runtime_channel_occupancy_outcar_dc_terms_ha(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_radial_data,
    const std::vector<int>& atom_species,
    const std::vector<std::vector<double>>& atom_rho_channel_with_ref_flat,
    const std::string& xc_functional,
    const std::string& pawaedc_core_xc_shift_source
) {
  if (atom_species.size() != atom_rho_channel_with_ref_flat.size()) {
    throw std::invalid_argument(
        "paw_runtime_channel_occupancy_outcar_dc_terms_ha: atom/rho size mismatch");
  }
  PawOutcarDoubleCountingTerms out;
  for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || is >= static_cast<int>(paw_species_radial_data.size())) {
      throw std::invalid_argument(
          "paw_runtime_channel_occupancy_outcar_dc_terms_ha: species index out of range");
    }
    const auto& species_data = paw_species_radial_data[static_cast<std::size_t>(is)];
    const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
    if (n_channels <= 0) {
      continue;
    }
    const auto& rho_flat = atom_rho_channel_with_ref_flat[ia];
    if (static_cast<int>(rho_flat.size()) < n_channels * n_channels) {
      throw std::invalid_argument(
          "paw_runtime_channel_occupancy_outcar_dc_terms_ha: channel rho matrix size mismatch");
    }
    PawOneCenterDoubleCountingTerms ae_terms;
    const auto ps_terms = build_paw_channel_one_center_dc_terms(
        species_data,
        rho_flat,
        xc_functional,
        &ae_terms);
    double ae_core_xc_shift_ha = species_data.onsite_core_xc_ae_ha;
    if (pawaedc_core_xc_shift_source == "potcar_dexc") {
      ae_core_xc_shift_ha = species_data.onsite_dexc_ha;
    } else if (pawaedc_core_xc_shift_source == "none") {
      ae_core_xc_shift_ha = 0.0;
    }
    const auto atom_dc = assemble_paw_double_counting_terms(
        ae_terms.ae_dc_ha,
        ps_terms.pawpsdc_ha,
        ae_core_xc_shift_ha,
        ps_terms.band_expectation_ha,
        "runtime_channel_projection_density_onsite_correction:atom");
    accumulate_paw_double_counting_terms(&out, atom_dc);
    out.ps_matrix_energy_ha += ps_terms.energy_ha;
    out.ps_matrix_band_expectation_ha += ps_terms.band_expectation_ha;
    out.ps_matrix_scalar_pawpsdc_ha += ps_terms.scalar_pawpsdc_ha;
    out.ps_matrix_hartree_energy_ha += ps_terms.hartree_energy_ha;
    out.ps_matrix_xc_energy_ha += ps_terms.xc_energy_ha;
    out.ps_matrix_hartree_expectation_ha += ps_terms.hartree_expectation_ha;
    out.ps_matrix_xc_expectation_ha += ps_terms.xc_expectation_ha;
  }
  finalize_paw_double_counting_terms(
      &out,
      "runtime_channel_projection_density_onsite_correction");
  return out;
}

PawOutcarDoubleCountingTerms paw_runtime_onsite_energy_correction_terms_ha(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_radial_data,
    const std::vector<int>& atom_species,
    const std::vector<std::vector<double>>& atom_projection_density_moments,
    const std::string& xc_functional,
    const std::string& pawaedc_core_xc_shift_source
) {
  if (atom_species.size() != atom_projection_density_moments.size()) {
    throw std::invalid_argument(
        "paw_runtime_onsite_energy_correction_terms_ha: atom/moment size mismatch");
  }
  PawOutcarDoubleCountingTerms out;
  for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || is >= static_cast<int>(paw_species_radial_data.size())) {
      throw std::invalid_argument(
          "paw_runtime_onsite_energy_correction_terms_ha: species index out of range");
    }
    const auto& species_data = paw_species_radial_data[static_cast<std::size_t>(is)];
    const int expected_moment_size = onsite_density_moment_carrier_size(species_data);
    if (expected_moment_size <= 0) {
      continue;
    }
    const auto& projection_density_moments = atom_projection_density_moments[ia];
    if (static_cast<int>(projection_density_moments.size()) < expected_moment_size) {
      throw std::invalid_argument(
          "paw_runtime_onsite_energy_correction_terms_ha: projection-density moment size mismatch");
    }
    const auto correction = build_onsite_energy_correction(
        species_data,
        projection_density_moments,
        xc_functional);
    double ae_core_xc_shift_ha = species_data.onsite_core_xc_ae_ha;
    if (pawaedc_core_xc_shift_source == "potcar_dexc") {
      ae_core_xc_shift_ha = species_data.onsite_dexc_ha;
    } else if (pawaedc_core_xc_shift_source == "none") {
      ae_core_xc_shift_ha = 0.0;
    }
    const auto atom_dc = assemble_paw_double_counting_terms(
        correction.energy_accounting_ae_correction_ha,
        -correction.energy_accounting_ps_correction_ha,
        ae_core_xc_shift_ha,
        correction.energy_accounting_ps_potential_expectation_ha,
        "runtime_onsite_energy_correction:atom");
    accumulate_paw_double_counting_terms(&out, atom_dc);
    out.ps_matrix_energy_ha += correction.energy_accounting_ps_energy_ha;
    out.ps_matrix_band_expectation_ha +=
        correction.energy_accounting_ps_potential_expectation_ha;
    out.ps_matrix_scalar_pawpsdc_ha +=
        correction.energy_accounting_ps_scalar_correction_ha;
    out.ps_matrix_hartree_energy_ha +=
        correction.energy_accounting_ps_hartree_energy_ha;
    out.ps_matrix_xc_energy_ha +=
        correction.energy_accounting_ps_xc_energy_ha;
    out.ps_matrix_hartree_expectation_ha +=
        correction.energy_accounting_ps_hartree_expectation_ha;
    out.ps_matrix_xc_expectation_ha +=
        correction.energy_accounting_ps_xc_potential_expectation_ha;
  }
  finalize_paw_double_counting_terms(
      &out,
      "runtime_onsite_energy_correction");
  return out;
}

PawEnergyDoubleCountingFormulaDiagnostics run_paw_energy_double_counting_formula_diagnostic() {
  PawEnergyDoubleCountingFormulaDiagnostics diag;
  diag.smooth_energy_ha = -8.0;
  diag.ae_one_center_ha = 1.25;
  diag.ps_one_center_ha = 0.40;
  diag.smooth_plus_ae_minus_ps_ha =
      paw_total_energy_smooth_plus_ae_minus_ps(
          diag.smooth_energy_ha,
          diag.ae_one_center_ha,
          diag.ps_one_center_ha);
  diag.smooth_decomposition_residual_abs = std::abs(
      diag.smooth_plus_ae_minus_ps_ha
      - (diag.smooth_energy_ha + diag.ae_one_center_ha - diag.ps_one_center_ha));

  diag.band_sum_ha = -6.75;
  diag.double_counting_ha = 0.60;
  diag.band_sum_minus_dc_ha =
      paw_total_energy_band_sum_minus_double_counting(
          diag.band_sum_ha,
          diag.double_counting_ha);
  diag.band_sum_dc_residual_abs = std::abs(
      diag.band_sum_minus_dc_ha - (diag.band_sum_ha - diag.double_counting_ha));

  const double ae_dc_ha = 0.90;
  const double ps_dc_ha = -0.35;
  diag.core_shift_ha = 0.12;
  const auto assembled = assemble_paw_double_counting_terms(
      ae_dc_ha,
      ps_dc_ha,
      diag.core_shift_ha,
      1.70,
      "diagnostic");
  diag.assembled_ae_dc_ha = assembled.ae_energy_ha;
  diag.assembled_ps_dc_ha = assembled.ps_energy_ha;
  diag.assembled_total_dc_ha = assembled.total_ha;
  diag.assembled_total_residual_abs = std::abs(
      assembled.total_ha - (assembled.ae_energy_ha + assembled.ps_energy_ha));
  diag.core_shift_residual_abs = std::abs(
      assembled.ae_energy_ha - (ae_dc_ha - diag.core_shift_ha));
  return diag;
}

EnergyBreakdown evaluate_energy_breakdown_multi_species(
    const materialdft::Lattice& lattice,
    const std::vector<materialdft::UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const materialdft::ScfSettings& scf_settings,
    double ecut_ha,
    bool use_nonlocal
) {
  if (atom_species.size() != atom_frac_positions.size()) {
    throw std::invalid_argument("evaluate_energy_breakdown_multi_species: atom_species size mismatch");
  }
  if (pseudos.empty()) {
    throw std::invalid_argument("evaluate_energy_breakdown_multi_species: pseudos must not be empty");
  }

  const materialdft::PlaneWaveBasis pw = materialdft::build_pw_basis_superset(
      lattice, ecut_ha, parsed_kpoints.frac);
  const auto kpoint_pw_mappings_eb = materialdft::build_kpoint_pw_mappings(
      pw, parsed_kpoints.frac, pw.fft_size);
  const std::vector<double> v_ext_r = potential_ha_to_ev(
      materialdft::local_potential_r_multi_species(
          pseudos,
          atom_species,
          pw,
          atom_frac_positions));

  std::vector<double> ion_charges(atom_frac_positions.size(), 0.0);
  for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || is >= static_cast<int>(pseudos.size())) {
      throw std::invalid_argument("evaluate_energy_breakdown_multi_species: atom species index out of range");
    }
    ion_charges[ia] = pseudos[static_cast<std::size_t>(is)].z_valence;
  }
  materialdft::EwaldOptions ewald_options;
  ewald_options.compute_stress = false;
  const materialdft::EwaldResult ewald = materialdft::compute_ewald_ion_ion(
      lattice,
      atom_frac_positions,
      ion_charges,
      ewald_options
  );

  std::vector<std::vector<materialdft::Complex>> h_nonlocal_by_k;
  std::vector<materialdft::NonlocalMatvecOp> h_nonlocal_ops_by_k;
  if (use_nonlocal) {
    const double q_max = max_q_for_pw_and_kpoints(pw, parsed_kpoints.frac);
    std::vector<materialdft::NonLocalFormFactorCache> nonlocal_caches;
    nonlocal_caches.reserve(pseudos.size());
    bool any_nonlocal = false;
    for (const auto& pseudo : pseudos) {
      const bool has_nonlocal = materialdft::has_nonlocal_projectors(pseudo);
      any_nonlocal = any_nonlocal || has_nonlocal;
      nonlocal_caches.push_back(
          has_nonlocal
              ? materialdft::build_nonlocal_form_factor_cache(pseudo, 1.05 * q_max, 8192)
              : materialdft::NonLocalFormFactorCache{}
      );
    }
    if (any_nonlocal) {
      h_nonlocal_ops_by_k.resize(parsed_kpoints.frac.size());
      for (std::size_t ik = 0; ik < parsed_kpoints.frac.size(); ++ik) {
        const auto pw_k = materialdft::build_kpoint_pw_basis(pw, kpoint_pw_mappings_eb[ik]);
        auto op_data = materialdft::build_nonlocal_hamiltonian_operator_data_multi_species(
            pw_k,
            pseudos,
            atom_species,
            atom_frac_positions,
            parsed_kpoints.frac[ik],
            nonlocal_caches
        );
        auto op_data_ptr = std::make_shared<materialdft::NonLocalHamiltonianOperatorData>(std::move(op_data));
        h_nonlocal_ops_by_k[ik] = [op_data_ptr](
            const materialdft::Complex* X,
            materialdft::Complex* HX,
            int n_pw,
            int n_vec
        ) {
          materialdft::apply_nonlocal_hamiltonian_operator(*op_data_ptr, X, HX, n_pw, n_vec);
        };
      }
    }
  }

  materialdft::ScfSettings scf_settings_effective = scf_settings;
  const bool pure_local_none_xc = !use_nonlocal
      && to_ascii_upper_local(scf_settings_effective.xc_functional) == "NONE";
  if (pure_local_none_xc
      && electronic_convergence_metric_label(scf_settings_effective) == "rho_tol_inf"
      && scf_settings_effective.max_iter >= 80
      && scf_settings_effective.rho_tol_inf > 1e-7) {
    scf_settings_effective.rho_tol_inf = 1e-7;
  }

  const materialdft::ScfResult scf = materialdft::run_scf_kpoints_hartree_with_retry(
      pw,
      v_ext_r,
      parsed_kpoints.frac,
      parsed_kpoints.weights,
      scf_settings_effective,
      h_nonlocal_by_k,
      h_nonlocal_ops_by_k,
      {},
      kpoint_pw_mappings_eb,
      false
  );
  if (!scf.converged) {
    std::ostringstream oss;
    oss << "evaluate_energy_breakdown_multi_species: SCF not converged (iter="
        << scf.iterations << ", residual_inf=" << scf.residual_inf << ")";
    throw std::runtime_error(oss.str());
  }
  const double e_psp_correction_ha = evaluate_psp_energy_correction_multi_species(
      pseudos,
      atom_species,
      scf_settings.n_electrons,
      lattice.volume
  );
  EnergyBreakdown out;
  out.e_kin_ha = scf.e_kin_ha;
  out.e_ext_ha = scf.e_ext_ha;
  out.e_hartree_ha = scf.e_hartree_ha;
  out.e_xc_ha = scf.e_xc_ha;
  out.e_nonlocal_ha = scf.e_nl_ha;
  out.e_ewald_ha = ewald.energy_ha;
  out.e_psp_correction_ha = e_psp_correction_ha;
  out.e_entropy_ha = scf.e_entropy_ha;
  out.e_total_no_entropy_ha = scf.e_total_ha + ewald.energy_ha + e_psp_correction_ha;
  out.e_total_free_ha = scf.e_free_ha + ewald.energy_ha + e_psp_correction_ha;
  out.fermi_level_ha = scf.fermi_level_ha;
  return out;
}

double evaluate_total_energy_multi_species(
    const materialdft::Lattice& lattice,
    const std::vector<materialdft::UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const materialdft::ScfSettings& scf_settings,
    double ecut_ha,
    bool use_nonlocal
) {
  return evaluate_energy_breakdown_multi_species(
      lattice,
      pseudos,
      atom_species,
      atom_frac_positions,
      parsed_kpoints,
      scf_settings,
      ecut_ha,
      use_nonlocal
  ).e_total_no_entropy_ha;
}

materialdft::Mat3d zero_mat3() {
  materialdft::Mat3d out{};
  for (int col = 0; col < 3; ++col) {
    for (int row = 0; row < 3; ++row) {
      out[col][row] = 0.0;
    }
  }
  return out;
}

std::vector<materialdft::Vec3d> compute_total_forces_fd_multi_species(
    const materialdft::Lattice& lattice,
    const std::vector<materialdft::UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const materialdft::ScfSettings& scf_settings,
    double ecut_ha,
    bool use_nonlocal,
    double delta_frac
) {
  if (!(delta_frac > 0.0)) {
    throw std::invalid_argument("compute_total_forces_fd_multi_species: delta_frac must be positive");
  }
  if (atom_species.size() != atom_frac_positions.size()) {
    throw std::invalid_argument("compute_total_forces_fd_multi_species: atom_species size mismatch");
  }
  if (atom_frac_positions.empty()) {
    throw std::invalid_argument("compute_total_forces_fd_multi_species: atom list must not be empty");
  }

  materialdft::Mat3d r_inv_t{};
  for (int col = 0; col < 3; ++col) {
    for (int row = 0; row < 3; ++row) {
      r_inv_t[col][row] = lattice.G[col][row] / materialdft::TWO_PI;
    }
  }

  const int n_atoms = static_cast<int>(atom_frac_positions.size());
  const int n_tasks = n_atoms * 3;
  std::vector<double> dE_dfrac_flat(static_cast<std::size_t>(n_tasks), 0.0);
  std::atomic<bool> has_exception{false};
  std::exception_ptr first_exception;

#ifdef MaterialDFT_HAS_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
  for (int task = 0; task < n_tasks; ++task) {
    if (has_exception.load(std::memory_order_relaxed)) {
      continue;
    }
    try {
      const int ia = task / 3;
      const int dim = task % 3;
      auto plus_positions = atom_frac_positions;
      auto minus_positions = atom_frac_positions;
      plus_positions[static_cast<std::size_t>(ia)][static_cast<std::size_t>(dim)] += delta_frac;
      minus_positions[static_cast<std::size_t>(ia)][static_cast<std::size_t>(dim)] -= delta_frac;

      const auto e_plus = evaluate_energy_breakdown_multi_species(
          lattice,
          pseudos,
          atom_species,
          plus_positions,
          parsed_kpoints,
          scf_settings,
          ecut_ha,
          use_nonlocal
      ).e_total_no_entropy_ha;
      const auto e_minus = evaluate_energy_breakdown_multi_species(
          lattice,
          pseudos,
          atom_species,
          minus_positions,
          parsed_kpoints,
          scf_settings,
          ecut_ha,
          use_nonlocal
      ).e_total_no_entropy_ha;
      dE_dfrac_flat[static_cast<std::size_t>(task)] = (e_plus - e_minus) / (2.0 * delta_frac);
    } catch (...) {
      has_exception.store(true, std::memory_order_relaxed);
#ifdef MaterialDFT_HAS_OPENMP
#pragma omp critical
#endif
      {
        if (!first_exception) {
          first_exception = std::current_exception();
        }
      }
    }
  }
  if (first_exception) {
    std::rethrow_exception(first_exception);
  }

  std::vector<materialdft::Vec3d> forces(atom_frac_positions.size(), materialdft::Vec3d{0.0, 0.0, 0.0});
  for (int ia = 0; ia < n_atoms; ++ia) {
    const materialdft::Vec3d dE_dfrac{
        dE_dfrac_flat[static_cast<std::size_t>(ia * 3 + 0)],
        dE_dfrac_flat[static_cast<std::size_t>(ia * 3 + 1)],
        dE_dfrac_flat[static_cast<std::size_t>(ia * 3 + 2)],
    };
    const materialdft::Vec3d grad_cart = materialdft::matvec(r_inv_t, dE_dfrac);
    forces[static_cast<std::size_t>(ia)][0] = -grad_cart[0];
    forces[static_cast<std::size_t>(ia)][1] = -grad_cart[1];
    forces[static_cast<std::size_t>(ia)][2] = -grad_cart[2];
  }

  return forces;
}

StressBreakdownNoPulay compute_stress_breakdown_fd_no_pulay(
    const materialdft::Lattice& lattice,
    const std::vector<materialdft::UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const materialdft::ScfSettings& scf_settings,
    double ecut_ha,
    bool use_nonlocal,
    double strain_delta
) {
  if (!(strain_delta > 0.0)) {
    throw std::invalid_argument("compute_stress_breakdown_fd_no_pulay: strain_delta must be positive");
  }
  StressBreakdownNoPulay out;
  constexpr int n_tasks = 6;
  const std::array<std::pair<int, int>, n_tasks> strain_tasks{{
      {0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2},
  }};
  std::array<double, n_tasks> sigma_kin{};
  std::array<double, n_tasks> sigma_local{};
  std::array<double, n_tasks> sigma_hartree{};
  std::array<double, n_tasks> sigma_xc{};
  std::array<double, n_tasks> sigma_nl{};
  std::array<double, n_tasks> sigma_ewald{};
  std::array<double, n_tasks> sigma_total{};
  std::atomic<bool> has_exception{false};
  std::exception_ptr first_exception;

#ifdef MaterialDFT_HAS_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
  for (int task = 0; task < n_tasks; ++task) {
    if (has_exception.load(std::memory_order_relaxed)) {
      continue;
    }
    try {
      const int alpha = strain_tasks[static_cast<std::size_t>(task)].first;
      const int beta = strain_tasks[static_cast<std::size_t>(task)].second;
      const materialdft::Mat3d r_plus = apply_infinitesimal_strain(lattice.R, alpha, beta, +strain_delta);
      const materialdft::Mat3d r_minus = apply_infinitesimal_strain(lattice.R, alpha, beta, -strain_delta);
      const auto plus = evaluate_energy_breakdown_multi_species(
          materialdft::Lattice::from_bohr(r_plus),
          pseudos,
          atom_species,
          atom_frac_positions,
          parsed_kpoints,
          scf_settings,
          ecut_ha,
          use_nonlocal
      );
      const auto minus = evaluate_energy_breakdown_multi_species(
          materialdft::Lattice::from_bohr(r_minus),
          pseudos,
          atom_species,
          atom_frac_positions,
          parsed_kpoints,
          scf_settings,
          ecut_ha,
          use_nonlocal
      );
      auto deriv_to_sigma = [&](double e_plus, double e_minus) {
        return (e_plus - e_minus) / (2.0 * strain_delta * lattice.volume);
      };
      sigma_kin[static_cast<std::size_t>(task)] = deriv_to_sigma(plus.e_kin_ha, minus.e_kin_ha);
      sigma_local[static_cast<std::size_t>(task)] = deriv_to_sigma(
          plus.e_ext_ha + plus.e_psp_correction_ha,
          minus.e_ext_ha + minus.e_psp_correction_ha
      );
      sigma_hartree[static_cast<std::size_t>(task)] = deriv_to_sigma(plus.e_hartree_ha, minus.e_hartree_ha);
      sigma_xc[static_cast<std::size_t>(task)] = deriv_to_sigma(plus.e_xc_ha, minus.e_xc_ha);
      sigma_nl[static_cast<std::size_t>(task)] = deriv_to_sigma(plus.e_nonlocal_ha, minus.e_nonlocal_ha);
      sigma_ewald[static_cast<std::size_t>(task)] = deriv_to_sigma(plus.e_ewald_ha, minus.e_ewald_ha);
      sigma_total[static_cast<std::size_t>(task)] = deriv_to_sigma(
          plus.e_total_no_entropy_ha,
          minus.e_total_no_entropy_ha
      );
    } catch (...) {
      has_exception.store(true, std::memory_order_relaxed);
#ifdef MaterialDFT_HAS_OPENMP
#pragma omp critical
#endif
      {
        if (!first_exception) {
          first_exception = std::current_exception();
        }
      }
    }
  }
  if (first_exception) {
    std::rethrow_exception(first_exception);
  }

  for (int task = 0; task < n_tasks; ++task) {
    const int alpha = strain_tasks[static_cast<std::size_t>(task)].first;
    const int beta = strain_tasks[static_cast<std::size_t>(task)].second;
    out.kinetic_ha_per_bohr3[beta][alpha] = sigma_kin[static_cast<std::size_t>(task)];
    out.local_ha_per_bohr3[beta][alpha] = sigma_local[static_cast<std::size_t>(task)];
    out.hartree_ha_per_bohr3[beta][alpha] = sigma_hartree[static_cast<std::size_t>(task)];
    out.xc_ha_per_bohr3[beta][alpha] = sigma_xc[static_cast<std::size_t>(task)];
    out.nonlocal_ha_per_bohr3[beta][alpha] = sigma_nl[static_cast<std::size_t>(task)];
    out.ewald_ha_per_bohr3[beta][alpha] = sigma_ewald[static_cast<std::size_t>(task)];
    out.total_ha_per_bohr3[beta][alpha] = sigma_total[static_cast<std::size_t>(task)];
    if (alpha != beta) {
      out.kinetic_ha_per_bohr3[alpha][beta] = sigma_kin[static_cast<std::size_t>(task)];
      out.local_ha_per_bohr3[alpha][beta] = sigma_local[static_cast<std::size_t>(task)];
      out.hartree_ha_per_bohr3[alpha][beta] = sigma_hartree[static_cast<std::size_t>(task)];
      out.xc_ha_per_bohr3[alpha][beta] = sigma_xc[static_cast<std::size_t>(task)];
      out.nonlocal_ha_per_bohr3[alpha][beta] = sigma_nl[static_cast<std::size_t>(task)];
      out.ewald_ha_per_bohr3[alpha][beta] = sigma_ewald[static_cast<std::size_t>(task)];
      out.total_ha_per_bohr3[alpha][beta] = sigma_total[static_cast<std::size_t>(task)];
    }
  }
  return out;
}

StressBreakdown compute_stress_breakdown_fd_with_pulay(
    const materialdft::Lattice& lattice,
    const std::vector<materialdft::UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const materialdft::ScfSettings& scf_settings,
    double ecut_ha,
    bool use_nonlocal,
    double strain_delta
) {
  const auto base = compute_stress_breakdown_fd_no_pulay(
      lattice,
      pseudos,
      atom_species,
      atom_frac_positions,
      parsed_kpoints,
      scf_settings,
      ecut_ha,
      use_nonlocal,
      strain_delta
  );
  const auto hi = compute_stress_breakdown_fd_no_pulay(
      lattice,
      pseudos,
      atom_species,
      atom_frac_positions,
      parsed_kpoints,
      scf_settings,
      ecut_ha * 1.01,
      use_nonlocal,
      strain_delta
  );

  StressBreakdown out;
  out.kinetic_ha_per_bohr3 = base.kinetic_ha_per_bohr3;
  out.local_ha_per_bohr3 = base.local_ha_per_bohr3;
  out.hartree_ha_per_bohr3 = base.hartree_ha_per_bohr3;
  out.xc_ha_per_bohr3 = base.xc_ha_per_bohr3;
  out.nonlocal_ha_per_bohr3 = base.nonlocal_ha_per_bohr3;
  out.ewald_ha_per_bohr3 = base.ewald_ha_per_bohr3;
  out.total_no_pulay_ha_per_bohr3 = base.total_ha_per_bohr3;
  for (int col = 0; col < 3; ++col) {
    for (int row = 0; row < 3; ++row) {
      out.pulay_ha_per_bohr3[col][row] = hi.total_ha_per_bohr3[col][row] - base.total_ha_per_bohr3[col][row];
      out.total_ha_per_bohr3[col][row] = out.total_no_pulay_ha_per_bohr3[col][row] + out.pulay_ha_per_bohr3[col][row];
    }
  }
  return out;
}

} // namespace materialdft
