#include "paw_initial_density.h"

#include "fft3d.h"
#include "module_potcar_density.h"
#include "paw_one_center.h"
#include "pw_index.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace materialdft {
namespace {

double clamp_double_local(double x, double lo, double hi) { return std::max(lo, std::min(hi, x)); }
double vec3_norm_local(const Vec3d& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
double wrap_fractional_component_local(double x) { const double wrapped = x - std::floor(x); return (wrapped >= 1.0) ? (wrapped - 1.0) : wrapped; }
Vec3d wrap_fractional_position_local(const Vec3d& frac) { return Vec3d{wrap_fractional_component_local(frac[0]), wrap_fractional_component_local(frac[1]), wrap_fractional_component_local(frac[2])}; }

double cubic_lagrange_sample_local(
    const std::vector<double>& samples,
    int center,
    double t
) {
  const double y_m1 = samples[static_cast<std::size_t>(center - 1)];
  const double y_0 = samples[static_cast<std::size_t>(center)];
  const double y_p1 = samples[static_cast<std::size_t>(center + 1)];
  const double y_p2 = samples[static_cast<std::size_t>(center + 2)];

  const double l_m1 = -t * (t - 1.0) * (t - 2.0) / 6.0;
  const double l_0 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
  const double l_p1 = -(t + 1.0) * t * (t - 2.0) / 2.0;
  const double l_p2 = (t + 1.0) * t * (t - 1.0) / 6.0;
  return l_m1 * y_m1 + l_0 * y_0 + l_p1 * y_p1 + l_p2 * y_p2;
}

double sample_uniform_reciprocal_table_local(
    const std::vector<double>& samples,
    double qmax,
    double q_bohr_inv
) {
  if (samples.empty()) {
    return 0.0;
  }
  if (!(std::isfinite(q_bohr_inv)) || q_bohr_inv <= 0.0) {
    return samples.front();
  }
  if (samples.size() == 1) {
    return samples.front();
  }
  if (samples.size() < 4) {
    if (q_bohr_inv >= qmax) {
      return 0.0;
    }
    const double last = static_cast<double>(samples.size() - 1);
    const double x = (q_bohr_inv / qmax) * last;
    const int lo = std::max(
        0,
        std::min(static_cast<int>(samples.size()) - 2, static_cast<int>(std::floor(x))));
    const double t = std::max(0.0, std::min(1.0, x - static_cast<double>(lo)));
    return samples[static_cast<std::size_t>(lo)] * (1.0 - t)
        + samples[static_cast<std::size_t>(lo + 1)] * t;
  }

  const double n = static_cast<double>(samples.size());
  const double safe_qmax = qmax - 3.0 * qmax / n;
  if (q_bohr_inv >= safe_qmax) {
    return 0.0;
  }
  const double shifted = q_bohr_inv * n / qmax + 1.0;
  const int naddr = std::max(static_cast<int>(shifted), 2);
  return cubic_lagrange_sample_local(samples, naddr - 1, shifted - static_cast<double>(naddr));
}

materialdft::Vec3d cartesian_g_from_fft_index_local(
    const materialdft::PlaneWaveBasis& pw,
    int gx,
    int gy,
    int gz
) {
  return materialdft::Vec3d{
      static_cast<double>(gx) * pw.lattice.G[0][0]
          + static_cast<double>(gy) * pw.lattice.G[0][1]
          + static_cast<double>(gz) * pw.lattice.G[0][2],
      static_cast<double>(gx) * pw.lattice.G[1][0]
          + static_cast<double>(gy) * pw.lattice.G[1][1]
          + static_cast<double>(gz) * pw.lattice.G[1][2],
      static_cast<double>(gx) * pw.lattice.G[2][0]
          + static_cast<double>(gy) * pw.lattice.G[2][1]
          + static_cast<double>(gz) * pw.lattice.G[2][2],
  };
}

bool on_fft_nyquist_plane_local(int ix, int iy, int iz, int nx, int ny, int nz) {
  return (nx % 2 == 0 && ix == nx / 2)
      || (ny % 2 == 0 && iy == ny / 2)
      || (nz % 2 == 0 && iz == nz / 2);
}

materialdft::Complex fractional_phase_local(int gx, int gy, int gz, const materialdft::Vec3d& tau_frac) {
  const double phase = -materialdft::TWO_PI * (
      static_cast<double>(gx) * tau_frac[0]
      + static_cast<double>(gy) * tau_frac[1]
      + static_cast<double>(gz) * tau_frac[2]);
  return materialdft::Complex(std::cos(phase), std::sin(phase));
}

double contract_reference_density_with_qij(
    const std::vector<std::vector<double>>& rho_reference,
    const std::vector<std::vector<double>>& qij,
    int n_active,
    const char* context
) {
  if (n_active < 0
      || static_cast<int>(rho_reference.size()) < n_active
      || static_cast<int>(qij.size()) < n_active) {
    throw std::invalid_argument(std::string(context) + ": matrix row mismatch");
  }
  double charge = 0.0;
  for (int i = 0; i < n_active; ++i) {
    if (static_cast<int>(rho_reference[static_cast<std::size_t>(i)].size()) < n_active
        || static_cast<int>(qij[static_cast<std::size_t>(i)].size()) < n_active) {
      throw std::invalid_argument(std::string(context) + ": matrix column mismatch");
    }
    for (int j = 0; j < n_active; ++j) {
      charge += rho_reference[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          * qij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
    }
  }
  return charge;
}

std::pair<double, double> rescale_density_integral_to_target(
    std::vector<double>* rho_r,
    double dv,
    double target_integral,
    const char* context
) {
  if (rho_r == nullptr) {
    throw std::invalid_argument(std::string(context) + ": null density");
  }
  if (!(dv > 0.0) || !std::isfinite(dv)) {
    throw std::invalid_argument(std::string(context) + ": invalid grid-cell volume");
  }
  double integral = 0.0;
  double abs_max = 0.0;
  for (double rho : *rho_r) {
    integral += rho * dv;
    abs_max = std::max(abs_max, std::abs(rho));
  }
  if (std::abs(integral) > 1e-14) {
    const double scale = target_integral / integral;
    if (std::isfinite(scale) && std::abs(scale - 1.0) > 1e-12) {
      integral = 0.0;
      abs_max = 0.0;
      for (double& rho : *rho_r) {
        rho *= scale;
        integral += rho * dv;
        abs_max = std::max(abs_max, std::abs(rho));
      }
    }
  }
  return {integral, abs_max};
}

double normalized_potcar_atomic_profile_q(
    const materialdft::PotcarDataset& dataset,
    double q_bohr_inv,
    const char* context
) {
  if (dataset.atomic_rho.empty()) {
    throw std::invalid_argument(std::string(context) + ": missing atomic_rho data");
  }
  if (!dataset.atomic_rho_has_uniform_q_grid || !(dataset.atomic_rho_qmax > 0.0)) {
    throw std::invalid_argument(std::string(context) + ": atomic_rho lacks a usable reciprocal grid");
  }
  const double atom_reference_charge = dataset.atomic_rho.front();
  if (!(std::abs(atom_reference_charge) > 1e-12)) {
    throw std::invalid_argument(std::string(context) + ": atomic_rho reference charge is too small");
  }
  return interpolate_uniform_atomic_rho_q(dataset, q_bohr_inv) / atom_reference_charge;
}

} // namespace

std::vector<double> build_paw_frozen_core_density(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_data,
    const std::vector<PawAtomRadialInterpolation>& paw_atom_interp,
    std::vector<double>* species_core_charges_out,
    std::vector<std::string>* species_core_sources_out
) {
  if (paw_atom_interp.empty()) {
    if (species_core_charges_out != nullptr) {
      species_core_charges_out->clear();
    }
    if (species_core_sources_out != nullptr) {
      species_core_sources_out->clear();
    }
    return {};
  }

  const int n_grid_total = paw_atom_interp.front().n_grid_total;
  for (const auto& atom_table : paw_atom_interp) {
    if (atom_table.n_grid_total != n_grid_total
        || atom_table.grid_indices.size() != atom_table.radial_lo.size()
        || atom_table.grid_indices.size() != atom_table.radial_t.size()) {
      throw std::invalid_argument(
          "build_paw_frozen_core_density: inconsistent atom interpolation table sizes");
    }
  }

  std::vector<std::vector<double>> species_profiles(
      paw_species_data.size(),
      std::vector<double>{});
  std::vector<double> species_core_charges(paw_species_data.size(), 0.0);
  std::vector<std::string> species_core_sources(paw_species_data.size(), "missing");

  for (std::size_t is = 0; is < paw_species_data.size(); ++is) {
    const auto& species_data = paw_species_data[is];
    if (species_data.radial_grid_bohr.size() < 2) {
      throw std::invalid_argument(
          "build_paw_frozen_core_density: species radial grid is too short");
    }

    const bool use_ps_core =
        species_data.onsite_core_ps.size() == species_data.radial_grid_bohr.size();
    const bool use_ae_core =
        !use_ps_core
        && species_data.onsite_core_ae.size() == species_data.radial_grid_bohr.size();
    if (use_ps_core) {
      species_profiles[is] = clip_nonnegative_density(species_data.onsite_core_ps);
      species_core_sources[is] = "onsite_core_ps";
    } else if (use_ae_core) {
      species_profiles[is] = clip_nonnegative_density(species_data.onsite_core_ae);
      species_core_sources[is] = "onsite_core_ae";
    } else {
      species_profiles[is].assign(species_data.radial_grid_bohr.size(), 0.0);
      species_core_sources[is] = "missing_zero";
    }
    species_core_charges[is] = radial_integral_4pi(
        species_data.radial_grid_bohr,
        species_profiles[is],
        "build_paw_frozen_core_density:core_charge");
  }

  std::vector<double> rho_out(static_cast<std::size_t>(n_grid_total), 0.0);
  for (const auto& atom_table : paw_atom_interp) {
    if (atom_table.species < 0
        || atom_table.species >= static_cast<int>(species_profiles.size())) {
      throw std::invalid_argument(
          "build_paw_frozen_core_density: atom species index out of range");
    }
    deposit_radial_profile_to_grid(
        species_profiles[static_cast<std::size_t>(atom_table.species)],
        atom_table,
        &rho_out);
  }

  if (species_core_charges_out != nullptr) {
    *species_core_charges_out = std::move(species_core_charges);
  }
  if (species_core_sources_out != nullptr) {
    *species_core_sources_out = std::move(species_core_sources);
  }
  return rho_out;
}

PawInitialReferenceSeed build_paw_initial_atomic_density_state(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_data,
    const std::vector<PawAtomRadialInterpolation>& paw_atom_interp,
    const std::vector<int>& atom_species,
    double dv
) {
  if (paw_atom_interp.empty()) {
    return {};
  }
  if (paw_atom_interp.size() != atom_species.size()) {
    throw std::invalid_argument("build_paw_initial_atomic_density_state: atom/species size mismatch");
  }
  if (!(dv > 0.0) || !std::isfinite(dv)) {
    throw std::invalid_argument("build_paw_initial_atomic_density_state: invalid grid-cell volume");
  }

  PawInitialReferenceSeed out;
  const std::size_t n_atoms = paw_atom_interp.size();
  const int n_grid = paw_atom_interp.front().n_grid_total;
  out.rho_aug_r.assign(static_cast<std::size_t>(n_grid), 0.0);
  out.atom_ae_kinetic_ha.assign(n_atoms, 0.0);
  out.atom_ps_kinetic_ha.assign(n_atoms, 0.0);
  out.atom_ae_hartree_ha.assign(n_atoms, 0.0);
  out.atom_ps_hartree_ha.assign(n_atoms, 0.0);
  out.atom_ae_xc_ha.assign(n_atoms, 0.0);
  out.atom_ps_xc_ha.assign(n_atoms, 0.0);
  out.atom_q_contract_total.assign(n_atoms, 0.0);
  out.atom_comp_charge.assign(n_atoms, 0.0);
  out.atom_rho_matrix_with_ref_flat.assign(n_atoms, std::vector<double>{});
  out.atom_rho_channel_with_ref_flat.assign(n_atoms, std::vector<double>{});

  for (std::size_t ia = 0; ia < n_atoms; ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || is >= static_cast<int>(paw_species_data.size())) {
      throw std::invalid_argument("build_paw_initial_atomic_density_state: species index out of range");
    }
    if (paw_atom_interp[ia].species != is) {
      throw std::invalid_argument("build_paw_initial_atomic_density_state: interpolation species mismatch");
    }
    const auto& species_data = paw_species_data[static_cast<std::size_t>(is)];
    const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
    const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
    if (n_active <= 0) {
      continue;
    }

    const auto rho_reference = build_reference_rho_ij(
        species_data.onsite_ref_rho_ij,
        n_active);
    std::vector<std::vector<double>> rho_reference_full =
        make_zero_square_matrix(nproj, "build_paw_initial_atomic_density_state:rho_reference_full");
    for (int i = 0; i < n_active; ++i) {
      for (int j = 0; j < n_active; ++j) {
        rho_reference_full[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
            rho_reference[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      }
    }
    out.atom_rho_matrix_with_ref_flat[ia].assign(
        static_cast<std::size_t>(nproj * nproj),
        0.0);
    for (int i = 0; i < nproj; ++i) {
      for (int j = 0; j < nproj; ++j) {
        out.atom_rho_matrix_with_ref_flat[ia][static_cast<std::size_t>(i * nproj + j)] =
            rho_reference_full[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      }
    }
    const auto rho_reference_channels = expand_projector_matrix_to_channels(
        rho_reference_full,
        species_data,
        "build_paw_initial_atomic_density_state:rho_reference_channels");
    const int n_channels = static_cast<int>(rho_reference_channels.size());
    out.atom_rho_channel_with_ref_flat[ia].assign(
        static_cast<std::size_t>(n_channels * n_channels),
        0.0);
    for (int c = 0; c < n_channels; ++c) {
      for (int cp = 0; cp < n_channels; ++cp) {
        out.atom_rho_channel_with_ref_flat[ia][static_cast<std::size_t>(c * n_channels + cp)] =
            rho_reference_channels[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)];
      }
    }
    for (int i = 0; i < n_active; ++i) {
      for (int j = 0; j < n_active; ++j) {
        const double coeff = rho_reference[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        out.rho_matrix_abs_max = std::max(out.rho_matrix_abs_max, std::abs(coeff));
      }
    }
    const double atom_matrix_charge = contract_reference_density_with_qij(
        rho_reference,
        species_data.onsite_qij,
        n_active,
        "build_paw_initial_atomic_density_state:matrix_charge");
    out.aug_matrix_charge += atom_matrix_charge;

    const auto comp_profile = build_compensation_profile_from_rho_matrix(
        species_data,
        rho_reference,
        n_active,
        "build_paw_initial_atomic_density_state:comp_profile");
    const double comp_charge = radial_integral_4pi(
        species_data.radial_grid_bohr,
        comp_profile,
        "build_paw_initial_atomic_density_state:comp_charge");
    out.aug_profile_charge += comp_charge;
    out.atom_q_contract_total[ia] = atom_matrix_charge;
    out.atom_comp_charge[ia] = comp_charge;
    deposit_radial_profile_to_grid(
        comp_profile,
        paw_atom_interp[ia],
        &out.rho_aug_r);

    out.atom_ae_kinetic_ha[ia] = species_data.onsite_ref_kinetic_ae;
    out.atom_ps_kinetic_ha[ia] = species_data.onsite_ref_kinetic_ps;
    out.atom_ae_hartree_ha[ia] = species_data.onsite_ref_hartree_ae;
    out.atom_ps_hartree_ha[ia] = species_data.onsite_ref_hartree_ps;
    out.atom_ae_xc_ha[ia] = species_data.onsite_ref_xc_ae;
    out.atom_ps_xc_ha[ia] = species_data.onsite_ref_xc_ps;
    out.ae_kinetic_ha += out.atom_ae_kinetic_ha[ia];
    out.ps_kinetic_ha += out.atom_ps_kinetic_ha[ia];
    out.ae_hartree_ha += out.atom_ae_hartree_ha[ia];
    out.ps_hartree_ha += out.atom_ps_hartree_ha[ia];
    out.ae_xc_ha += out.atom_ae_xc_ha[ia];
    out.ps_xc_ha += out.atom_ps_xc_ha[ia];
  }

  const auto [aug_integral, aug_abs_max] = rescale_density_integral_to_target(
      &out.rho_aug_r,
      dv,
      out.aug_matrix_charge,
      "build_paw_initial_atomic_density_state:rho_aug");
  out.rho_aug_integral = aug_integral;
  out.rho_aug_abs_max = aug_abs_max;
  out.aug_charge_closure_abs = std::max(
      std::abs(out.aug_profile_charge - out.aug_matrix_charge),
      std::abs(out.rho_aug_integral - out.aug_profile_charge));
  out.onsite_kinetic_ha = out.ae_kinetic_ha - out.ps_kinetic_ha;
  out.onsite_hartree_ha = out.ae_hartree_ha - out.ps_hartree_ha;
  out.onsite_xc_ha = out.ae_xc_ha - out.ps_xc_ha;
  out.onsite_total_ha =
      out.onsite_kinetic_ha + out.onsite_hartree_ha + out.onsite_xc_ha;
  return out;
}

PawInitialReferenceSeed build_paw_initial_reference_seed(
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_data,
    const std::vector<PawAtomRadialInterpolation>& paw_atom_interp,
    const std::vector<int>& atom_species,
    double dv
) {
  return build_paw_initial_atomic_density_state(
      paw_species_data,
      paw_atom_interp,
      atom_species,
      dv);
}

double interpolate_uniform_core_partial_q(
    const materialdft::PotcarDataset& dataset,
    double q_bohr_inv
) {
  if (dataset.core_charge_partial.empty()) {
    return 0.0;
  }
  if (!dataset.core_charge_partial_has_uniform_q_grid
      || !(dataset.core_charge_partial_qmax > 0.0)) {
    throw std::invalid_argument(
        "interpolate_uniform_core_partial_q: dataset does not provide a usable reciprocal grid");
  }
  return sample_uniform_reciprocal_table_local(
      dataset.core_charge_partial,
      dataset.core_charge_partial_qmax,
      q_bohr_inv);
}

std::vector<double> build_potcar_core_partial_reciprocal_density(
    const materialdft::PlaneWaveBasis& pw,
    const std::vector<materialdft::PotcarDataset>& species_datasets,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const std::vector<int>& atom_species,
    std::vector<double>* species_reference_charges_out,
    std::vector<double>* species_qmax_out,
    std::vector<materialdft::Complex>* rho_g_out
) {
  if (atom_frac_positions.size() != atom_species.size()) {
    throw std::invalid_argument(
        "build_potcar_core_partial_reciprocal_density: atom/species size mismatch");
  }
  if (species_datasets.empty()) {
    throw std::invalid_argument(
        "build_potcar_core_partial_reciprocal_density: no species datasets provided");
  }
  if (atom_frac_positions.empty()) {
    if (species_reference_charges_out != nullptr) {
      species_reference_charges_out->clear();
    }
    if (species_qmax_out != nullptr) {
      species_qmax_out->clear();
    }
    return {};
  }

  for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || is >= static_cast<int>(species_datasets.size())) {
      throw std::invalid_argument(
          "build_potcar_core_partial_reciprocal_density: species index out of range");
    }
  }

  std::vector<double> species_reference_charges(species_datasets.size(), 0.0);
  std::vector<double> species_qmax(species_datasets.size(), 0.0);
  for (std::size_t is = 0; is < species_datasets.size(); ++is) {
    const auto& dataset = species_datasets[is];
    if (dataset.core_charge_partial.empty()) {
      throw std::invalid_argument(
          "build_potcar_core_partial_reciprocal_density: missing core_charge_partial data");
    }
    if (!dataset.core_charge_partial_has_uniform_q_grid
        || !(dataset.core_charge_partial_qmax > 0.0)) {
      throw std::invalid_argument(
          "build_potcar_core_partial_reciprocal_density: core_charge_partial lacks a usable reciprocal grid");
    }
    species_reference_charges[is] = dataset.core_charge_partial.front();
    species_qmax[is] = dataset.core_charge_partial_qmax;
  }

  const int nx = pw.fft_size[0];
  const int ny = pw.fft_size[1];
  const int nz = pw.fft_size[2];
  const int n_grid = nx * ny * nz;
  const double inv_dv = static_cast<double>(n_grid) / pw.lattice.volume;

  std::vector<materialdft::Complex> rho_g(static_cast<std::size_t>(n_grid), materialdft::Complex{0.0, 0.0});
  std::vector<materialdft::Complex> rho_r_complex(static_cast<std::size_t>(n_grid), materialdft::Complex{0.0, 0.0});

  for (int flat = 0; flat < n_grid; ++flat) {
    const int ix = flat / (ny * nz);
    const int rem = flat - ix * ny * nz;
    const int iy = rem / nz;
    const int iz = rem - iy * nz;
    if (on_fft_nyquist_plane_local(ix, iy, iz, nx, ny, nz)) {
      continue;
    }

    const int gx = materialdft::signed_miller_from_fft_index(ix, nx);
    const int gy = materialdft::signed_miller_from_fft_index(iy, ny);
    const int gz = materialdft::signed_miller_from_fft_index(iz, nz);
    const materialdft::Vec3d g_cart = cartesian_g_from_fft_index_local(pw, gx, gy, gz);
    const double q_bohr_inv = std::sqrt(materialdft::norm2(g_cart));

    materialdft::Complex continuous_coeff{0.0, 0.0};
    for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
      const int is = atom_species[ia];
      const double rho_core_q = interpolate_uniform_core_partial_q(
          species_datasets[static_cast<std::size_t>(is)],
          q_bohr_inv);
      if (std::abs(rho_core_q) <= 1e-18) {
        continue;
      }
      continuous_coeff += rho_core_q * fractional_phase_local(gx, gy, gz, atom_frac_positions[ia]);
    }
    rho_g[static_cast<std::size_t>(flat)] = continuous_coeff * inv_dv;
  }

  const materialdft::FFT3D fft(nx, ny, nz);
  fft.backward(rho_g.data(), rho_r_complex.data());

  std::vector<double> rho_r(static_cast<std::size_t>(n_grid), 0.0);
  for (int ig = 0; ig < n_grid; ++ig) {
    rho_r[static_cast<std::size_t>(ig)] = std::real(rho_r_complex[static_cast<std::size_t>(ig)]);
  }

  if (rho_g_out != nullptr) {
    *rho_g_out = rho_g;
  }
  if (species_reference_charges_out != nullptr) {
    *species_reference_charges_out = std::move(species_reference_charges);
  }
  if (species_qmax_out != nullptr) {
    *species_qmax_out = std::move(species_qmax);
  }
  return rho_r;
}

std::vector<double> build_uniform_density_profile(
    int n_grid,
    double target_electrons,
    double volume
) {
  if (n_grid <= 0 || !(volume > 0.0)) {
    throw std::invalid_argument("build_uniform_density_profile: invalid grid or volume");
  }
  return std::vector<double>(
      static_cast<std::size_t>(n_grid),
      target_electrons / volume);
}

std::vector<double> sanitize_density_profile(
    const std::vector<double>& rho_r,
    double target_electrons,
    double volume
) {
  if (!(target_electrons >= 0.0) || !(volume > 0.0)) {
    throw std::invalid_argument("sanitize_density_profile: invalid target electrons or volume");
  }
  if (rho_r.empty()) {
    return {};
  }
  const double dv = volume / static_cast<double>(rho_r.size());
  std::vector<double> out(rho_r.size(), 0.0);
  double integral = 0.0;
  for (std::size_t i = 0; i < rho_r.size(); ++i) {
    const double value = std::isfinite(rho_r[i]) ? std::max(0.0, rho_r[i]) : 0.0;
    out[i] = value;
    integral += value * dv;
  }
  if (!(integral > 1e-14)) {
    return build_uniform_density_profile(
        static_cast<int>(rho_r.size()),
        target_electrons,
        volume);
  }
  const double scale = target_electrons / integral;
  for (double& value : out) {
    value *= scale;
  }
  return out;
}

double wrap_minimum_image_component(double x) {
  return x - std::round(x);
}

materialdft::Vec3d minimum_image_fractional_delta(
    const materialdft::Vec3d& from_frac,
    const materialdft::Vec3d& to_frac
) {
  return materialdft::Vec3d{
      wrap_minimum_image_component(from_frac[0] - to_frac[0]),
      wrap_minimum_image_component(from_frac[1] - to_frac[1]),
      wrap_minimum_image_component(from_frac[2] - to_frac[2]),
  };
}

std::vector<double> build_weighted_potcar_atomic_profile_field(
    const materialdft::PlaneWaveBasis& pw,
    const std::vector<materialdft::PotcarDataset>& species_datasets,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const std::vector<int>& atom_species,
    const std::vector<double>& atom_weights
) {
  if (atom_frac_positions.size() != atom_species.size()
      || atom_frac_positions.size() != atom_weights.size()) {
    throw std::invalid_argument(
        "build_weighted_potcar_atomic_profile_field: atom/species/weight size mismatch");
  }
  if (species_datasets.empty()) {
    throw std::invalid_argument(
        "build_weighted_potcar_atomic_profile_field: no species datasets provided");
  }
  if (atom_frac_positions.empty()) {
    return {};
  }

  const int nx = pw.fft_size[0];
  const int ny = pw.fft_size[1];
  const int nz = pw.fft_size[2];
  const int n_grid = nx * ny * nz;
  const double inv_dv = static_cast<double>(n_grid) / pw.lattice.volume;
  std::vector<materialdft::Complex> field_g(
      static_cast<std::size_t>(n_grid),
      materialdft::Complex{0.0, 0.0});
  std::vector<materialdft::Complex> field_r_complex(
      static_cast<std::size_t>(n_grid),
      materialdft::Complex{0.0, 0.0});

  for (int flat = 0; flat < n_grid; ++flat) {
    const int ix = flat / (ny * nz);
    const int rem = flat - ix * ny * nz;
    const int iy = rem / nz;
    const int iz = rem - iy * nz;
    if (on_fft_nyquist_plane_local(ix, iy, iz, nx, ny, nz)) {
      continue;
    }

    const int gx = materialdft::signed_miller_from_fft_index(ix, nx);
    const int gy = materialdft::signed_miller_from_fft_index(iy, ny);
    const int gz = materialdft::signed_miller_from_fft_index(iz, nz);
    const materialdft::Vec3d g_cart = cartesian_g_from_fft_index_local(pw, gx, gy, gz);
    const double q_bohr_inv = std::sqrt(materialdft::norm2(g_cart));
    materialdft::Complex continuous_coeff{0.0, 0.0};

    for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
      const double atom_weight = atom_weights[ia];
      if (std::abs(atom_weight) <= 1e-18) {
        continue;
      }
      const int is = atom_species[ia];
      if (is < 0 || is >= static_cast<int>(species_datasets.size())) {
        throw std::invalid_argument(
            "build_weighted_potcar_atomic_profile_field: species index out of range");
      }
      const double radial_shape = normalized_potcar_atomic_profile_q(
          species_datasets[static_cast<std::size_t>(is)],
          q_bohr_inv,
          "build_weighted_potcar_atomic_profile_field");
      if (std::abs(radial_shape) <= 1e-18) {
        continue;
      }
      continuous_coeff += atom_weight
          * radial_shape
          * fractional_phase_local(gx, gy, gz, wrap_fractional_position_local(atom_frac_positions[ia]));
    }
    field_g[static_cast<std::size_t>(flat)] = continuous_coeff * inv_dv;
  }

  const materialdft::FFT3D fft(nx, ny, nz);
  fft.backward(field_g.data(), field_r_complex.data());

  std::vector<double> field_r(static_cast<std::size_t>(n_grid), 0.0);
  for (int ig = 0; ig < n_grid; ++ig) {
    field_r[static_cast<std::size_t>(ig)] =
        std::real(field_r_complex[static_cast<std::size_t>(ig)]);
  }
  return field_r;
}

std::vector<double> build_weighted_periodic_gaussian_profile_field(
    const materialdft::PlaneWaveBasis& pw,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const std::vector<double>& atom_weights
) {
  if (atom_frac_positions.size() != atom_weights.size()) {
    throw std::invalid_argument(
        "build_weighted_periodic_gaussian_profile_field: atom/weight size mismatch");
  }
  if (atom_frac_positions.empty()) {
    return {};
  }

  const int nx = pw.fft_size[0];
  const int ny = pw.fft_size[1];
  const int nz = pw.fft_size[2];
  const int n_grid = nx * ny * nz;
  const double dv = pw.lattice.volume / static_cast<double>(n_grid);
  const materialdft::Vec3d a1{pw.lattice.R[0][0], pw.lattice.R[0][1], pw.lattice.R[0][2]};
  const materialdft::Vec3d a2{pw.lattice.R[1][0], pw.lattice.R[1][1], pw.lattice.R[1][2]};
  const materialdft::Vec3d a3{pw.lattice.R[2][0], pw.lattice.R[2][1], pw.lattice.R[2][2]};
  const double min_lattice_norm = std::min(vec3_norm_local(a1), std::min(vec3_norm_local(a2), vec3_norm_local(a3)));
  const double sigma_bohr = clamp_double_local(0.15 * min_lattice_norm, 0.5, 2.5);
  const double inv_two_sigma2 = 1.0 / (2.0 * sigma_bohr * sigma_bohr);

  std::vector<double> field_r(static_cast<std::size_t>(n_grid), 0.0);
  for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
    const double atom_weight = atom_weights[ia];
    if (std::abs(atom_weight) <= 1e-18) {
      continue;
    }
    const auto tau_frac = wrap_fractional_position_local(atom_frac_positions[ia]);
    std::vector<double> atom_profile(static_cast<std::size_t>(n_grid), 0.0);
    double atom_integral = 0.0;
    for (int ix = 0; ix < nx; ++ix) {
      const double x_frac = static_cast<double>(ix) / static_cast<double>(nx);
      for (int iy = 0; iy < ny; ++iy) {
        const double y_frac = static_cast<double>(iy) / static_cast<double>(ny);
        for (int iz = 0; iz < nz; ++iz) {
          const double z_frac = static_cast<double>(iz) / static_cast<double>(nz);
          const auto delta_frac = minimum_image_fractional_delta(
              materialdft::Vec3d{x_frac, y_frac, z_frac},
              tau_frac);
          const auto delta_cart = materialdft::matvec(pw.lattice.R, delta_frac);
          const double value = std::exp(-materialdft::norm2(delta_cart) * inv_two_sigma2);
          const int idx = materialdft::flat_index_3d(ix, iy, iz, ny, nz);
          atom_profile[static_cast<std::size_t>(idx)] = value;
          atom_integral += value * dv;
        }
      }
    }
    if (!(atom_integral > 1e-18)) {
      const int ix = materialdft::wrap_index(
          static_cast<int>(std::lround(tau_frac[0] * static_cast<double>(nx))),
          nx);
      const int iy = materialdft::wrap_index(
          static_cast<int>(std::lround(tau_frac[1] * static_cast<double>(ny))),
          ny);
      const int iz = materialdft::wrap_index(
          static_cast<int>(std::lround(tau_frac[2] * static_cast<double>(nz))),
          nz);
      const int idx = materialdft::flat_index_3d(ix, iy, iz, ny, nz);
      field_r[static_cast<std::size_t>(idx)] += atom_weight / dv;
      continue;
    }
    const double atom_scale = atom_weight / atom_integral;
    for (int ig = 0; ig < n_grid; ++ig) {
      field_r[static_cast<std::size_t>(ig)] +=
          atom_scale * atom_profile[static_cast<std::size_t>(ig)];
    }
  }
  return field_r;
}

PawInitialAtomicDensityFormulaDiagnostics run_paw_initial_atomic_density_formula_diagnostic() {
  PawInitialAtomicDensityFormulaDiagnostics diag;

  PotcarDataset dataset;
  dataset.element = "Xx";
  dataset.atomic_rho = {4.0, 2.0, 0.5, 0.0, 0.0};
  dataset.atomic_rho_qmax = 4.0;
  dataset.atomic_rho_has_uniform_q_grid = true;

  Mat3d r_bohr{};
  r_bohr[0][0] = 8.0;
  r_bohr[1][1] = 8.0;
  r_bohr[2][2] = 8.0;
  const auto lattice = Lattice::from_bohr(r_bohr);
  const auto pw = PlaneWaveBasis::build(lattice, 2.0);
  const std::vector<Vec3d> atoms{
      Vec3d{0.0, 0.0, 0.0},
      Vec3d{0.5, 0.5, 0.5},
  };
  const std::vector<int> atom_species{0, 0};
  const std::vector<double> weights_a{1.0, 0.0};
  const std::vector<double> weights_b{0.0, 2.0};
  const std::vector<double> weights_sum{1.0, 2.0};
  const auto field_a = build_weighted_potcar_atomic_profile_field(
      pw, {dataset}, atoms, atom_species, weights_a);
  const auto field_b = build_weighted_potcar_atomic_profile_field(
      pw, {dataset}, atoms, atom_species, weights_b);
  const auto field_sum = build_weighted_potcar_atomic_profile_field(
      pw, {dataset}, atoms, atom_species, weights_sum);
  const double dv_grid = lattice.volume / static_cast<double>(field_sum.size());
  for (std::size_t i = 0; i < field_sum.size(); ++i) {
    diag.atomic_superposition_linearity_abs = std::max(
        diag.atomic_superposition_linearity_abs,
        std::abs(field_sum[i] - field_a[i] - field_b[i]));
    diag.atomic_superposition_integral += field_sum[i] * dv_grid;
  }
  diag.n_atoms = static_cast<int>(atoms.size());
  diag.atomic_superposition_expected_integral = weights_sum[0] + weights_sum[1];
  diag.atomic_superposition_integral_abs =
      std::abs(diag.atomic_superposition_integral - diag.atomic_superposition_expected_integral);

  PawSpeciesRadialRuntimeData species_data;
  species_data.radial_grid_bohr = {0.25, 0.5, 1.0, 2.0, 4.0};
  species_data.onsite_n_active = 2;
  species_data.projector_l = {0, 0};
  species_data.channel_to_projector = {0, 1};
  species_data.channel_to_m = {0, 0};
  species_data.onsite_ref_rho_ij = {
      {1.2, 0.4},
      {0.2, 0.8},
  };
  species_data.onsite_qij = {
      {0.50, 0.10},
      {0.10, 0.25},
  };
  species_data.qij_radial_profiles.assign(
      2,
      std::vector<std::vector<double>>(
          2,
          std::vector<double>(species_data.radial_grid_bohr.size(), 0.0)));
  const std::vector<double> base_profile = {0.0, 0.35, 0.50, 0.22, 0.0};
  const double base_norm = radial_integral_4pi(
      species_data.radial_grid_bohr,
      base_profile,
      "run_paw_initial_atomic_density_formula_diagnostic:base_profile");
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      const double qij = species_data.onsite_qij[static_cast<std::size_t>(i)]
                                                [static_cast<std::size_t>(j)];
      for (std::size_t ir = 0; ir < base_profile.size(); ++ir) {
        species_data.qij_radial_profiles[static_cast<std::size_t>(i)]
                                        [static_cast<std::size_t>(j)]
                                        [ir] = qij * base_profile[ir] / base_norm;
      }
    }
  }
  species_data.onsite_ref_kinetic_ae = 3.0;
  species_data.onsite_ref_kinetic_ps = 1.25;
  species_data.onsite_ref_hartree_ae = 0.70;
  species_data.onsite_ref_hartree_ps = 0.20;
  species_data.onsite_ref_xc_ae = -0.60;
  species_data.onsite_ref_xc_ps = -0.15;

  PawAtomRadialInterpolation atom_table;
  atom_table.species = 0;
  atom_table.n_grid_total = static_cast<int>(species_data.radial_grid_bohr.size());
  for (int i = 0; i < atom_table.n_grid_total; ++i) {
    atom_table.grid_indices.push_back(i);
    atom_table.radial_lo.push_back(i);
    atom_table.radial_t.push_back(0.0);
    atom_table.radial_r_bohr.push_back(species_data.radial_grid_bohr[static_cast<std::size_t>(i)]);
    atom_table.unit_vectors.push_back(Vec3d{0.0, 0.0, 1.0});
  }
  const double dv_seed = 1.0;
  const auto seed = build_paw_initial_atomic_density_state(
      {species_data},
      {atom_table},
      {0},
      dv_seed);
  diag.n_projectors = 2;

  const auto reference = build_reference_rho_ij(
      species_data.onsite_ref_rho_ij,
      species_data.onsite_n_active);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      diag.reference_density_symmetry_abs = std::max(
          diag.reference_density_symmetry_abs,
          std::abs(reference[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                   - reference[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]));
    }
  }
  const double expected_matrix_charge = contract_reference_density_with_qij(
      reference,
      species_data.onsite_qij,
      species_data.onsite_n_active,
      "run_paw_initial_atomic_density_formula_diagnostic:matrix_charge");
  diag.reference_matrix_charge = seed.aug_matrix_charge;
  diag.reference_matrix_charge_formula_abs =
      std::abs(seed.aug_matrix_charge - expected_matrix_charge);
  diag.augmentation_charge_closure_abs = seed.aug_charge_closure_abs;
  const double expected_onsite =
      (species_data.onsite_ref_kinetic_ae - species_data.onsite_ref_kinetic_ps)
      + (species_data.onsite_ref_hartree_ae - species_data.onsite_ref_hartree_ps)
      + (species_data.onsite_ref_xc_ae - species_data.onsite_ref_xc_ps);
  diag.onsite_energy_split_abs = std::abs(seed.onsite_total_ha - expected_onsite);

  return diag;
}

SpinDensitySeedResult build_spin_seeded_initial_densities(
    const materialdft::PlaneWaveBasis& pw,
    const std::vector<double>& rho_total_input_r,
    double target_electrons,
    double target_magnetization,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const std::vector<int>& atom_species,
    const std::vector<double>& magmom_by_atom,
    const std::vector<materialdft::PotcarDataset>* species_datasets
) {
  const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
  const double volume = pw.lattice.volume;
  const double dv = volume / static_cast<double>(n_grid);
  SpinDensitySeedResult out;
  out.rho_total_r = rho_total_input_r.empty()
      ? build_uniform_density_profile(n_grid, target_electrons, volume)
      : sanitize_density_profile(rho_total_input_r, target_electrons, volume);

  const double mean_magmom = magmom_by_atom.empty()
      ? 0.0
      : (target_magnetization / static_cast<double>(magmom_by_atom.size()));
  std::vector<double> unit_weights(atom_frac_positions.size(), 1.0);
  std::vector<double> centered_magmom_by_atom(atom_frac_positions.size(), 0.0);
  for (std::size_t ia = 0; ia < magmom_by_atom.size() && ia < centered_magmom_by_atom.size(); ++ia) {
    centered_magmom_by_atom[ia] = magmom_by_atom[ia] - mean_magmom;
  }

  std::vector<double> profile_sum_r;
  std::vector<double> centered_field_r;
  if (species_datasets != nullptr && !species_datasets->empty()) {
    try {
      profile_sum_r = build_weighted_potcar_atomic_profile_field(
          pw,
          *species_datasets,
          atom_frac_positions,
          atom_species,
          unit_weights);
      centered_field_r = build_weighted_potcar_atomic_profile_field(
          pw,
          *species_datasets,
          atom_frac_positions,
          atom_species,
          centered_magmom_by_atom);
      out.localization_source = "potcar_atomic_rho";
    } catch (const std::exception& exc) {
      profile_sum_r.clear();
      centered_field_r.clear();
      out.localization_warning = exc.what();
    }
  }
  if (profile_sum_r.empty()) {
    profile_sum_r = build_weighted_periodic_gaussian_profile_field(
        pw,
        atom_frac_positions,
        unit_weights);
    centered_field_r = build_weighted_periodic_gaussian_profile_field(
        pw,
        atom_frac_positions,
        centered_magmom_by_atom);
    out.localization_source = "gaussian_fallback";
  }

  std::vector<double> delta_polarization_r(static_cast<std::size_t>(n_grid), 0.0);
  double delta_abs_max = 0.0;
  for (int ig = 0; ig < n_grid; ++ig) {
    const double profile_sum = profile_sum_r[static_cast<std::size_t>(ig)];
    if (!(profile_sum > 1e-14)) {
      continue;
    }
    const double delta_value = centered_field_r[static_cast<std::size_t>(ig)] / profile_sum;
    if (!std::isfinite(delta_value)) {
      continue;
    }
    delta_polarization_r[static_cast<std::size_t>(ig)] = delta_value;
    delta_abs_max = std::max(delta_abs_max, std::abs(delta_value));
  }
  if (delta_abs_max > 1e-14) {
    for (double& delta_value : delta_polarization_r) {
      delta_value /= delta_abs_max;
    }
  }

  double weighted_delta_mean = 0.0;
  if (target_electrons > 1e-14) {
    for (int ig = 0; ig < n_grid; ++ig) {
      weighted_delta_mean += out.rho_total_r[static_cast<std::size_t>(ig)]
          * delta_polarization_r[static_cast<std::size_t>(ig)] * dv;
    }
    weighted_delta_mean /= target_electrons;
  }
  for (double& delta_value : delta_polarization_r) {
    delta_value -= weighted_delta_mean;
  }

  double delta_zero_mean_abs_max = 0.0;
  for (double delta_value : delta_polarization_r) {
    delta_zero_mean_abs_max = std::max(delta_zero_mean_abs_max, std::abs(delta_value));
  }
  if (delta_zero_mean_abs_max > 1e-14) {
    for (double& delta_value : delta_polarization_r) {
      delta_value /= delta_zero_mean_abs_max;
    }
  }

  const double base_polarization = clamp_double_local(
      target_magnetization / std::max(target_electrons, 1e-14),
      -1.0,
      1.0);
  out.localization_lambda = std::max(0.0, 1.0 - std::abs(base_polarization));

  out.rho_up_r.resize(static_cast<std::size_t>(n_grid), 0.0);
  out.rho_dn_r.resize(static_cast<std::size_t>(n_grid), 0.0);
  for (int ig = 0; ig < n_grid; ++ig) {
    const double rho_total = out.rho_total_r[static_cast<std::size_t>(ig)];
    const double local_polarization = base_polarization
        + out.localization_lambda * delta_polarization_r[static_cast<std::size_t>(ig)];
    const double clamped_local_polarization = clamp_double_local(local_polarization, -1.0, 1.0);
    double rho_up = 0.5 * rho_total * (1.0 + clamped_local_polarization);
    double rho_dn = 0.5 * rho_total * (1.0 - clamped_local_polarization);
    if (rho_up < 0.0 && rho_up > -1e-12) {
      rho_up = 0.0;
    }
    if (rho_dn < 0.0 && rho_dn > -1e-12) {
      rho_dn = 0.0;
    }
    out.rho_up_r[static_cast<std::size_t>(ig)] = rho_up;
    out.rho_dn_r[static_cast<std::size_t>(ig)] = rho_dn;
  }
  return out;
}


} // namespace materialdft
