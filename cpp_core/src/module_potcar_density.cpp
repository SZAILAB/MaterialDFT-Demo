#include "module_potcar_density.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "fft3d.h"
#include "pw_index.h"

namespace {

double cubic_lagrange_sample(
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

double sample_uniform_reciprocal_table(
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
  return cubic_lagrange_sample(samples, naddr - 1, shifted - static_cast<double>(naddr));
}

materialdft::Vec3d cartesian_g_from_fft_index(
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

bool on_fft_nyquist_plane(int ix, int iy, int iz, int nx, int ny, int nz) {
  return (nx % 2 == 0 && ix == nx / 2)
      || (ny % 2 == 0 && iy == ny / 2)
      || (nz % 2 == 0 && iz == nz / 2);
}

materialdft::Complex fractional_phase(int gx, int gy, int gz, const materialdft::Vec3d& tau_frac) {
  const double phase = -materialdft::TWO_PI * (
      static_cast<double>(gx) * tau_frac[0]
      + static_cast<double>(gy) * tau_frac[1]
      + static_cast<double>(gz) * tau_frac[2]);
  return materialdft::Complex(std::cos(phase), std::sin(phase));
}

std::vector<double> transform_periodic_atom_profiles(
    const materialdft::PlaneWaveBasis& pw,
    const std::vector<materialdft::PotcarDataset>& species_datasets,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const std::vector<int>& atom_species,
    std::vector<materialdft::Complex>* rho_g_out
) {
  const int nx = pw.fft_size[0];
  const int ny = pw.fft_size[1];
  const int nz = pw.fft_size[2];
  const int n_grid = nx * ny * nz;
  const double inv_dv = static_cast<double>(n_grid) / pw.lattice.volume;

  std::vector<materialdft::Complex> rho_g(
      static_cast<std::size_t>(n_grid),
      materialdft::Complex{0.0, 0.0});
  for (int flat = 0; flat < n_grid; ++flat) {
    const int ix = flat / (ny * nz);
    const int rem = flat - ix * ny * nz;
    const int iy = rem / nz;
    const int iz = rem - iy * nz;
    if (on_fft_nyquist_plane(ix, iy, iz, nx, ny, nz)) {
      continue;
    }

    const int gx = materialdft::signed_miller_from_fft_index(ix, nx);
    const int gy = materialdft::signed_miller_from_fft_index(iy, ny);
    const int gz = materialdft::signed_miller_from_fft_index(iz, nz);
    const materialdft::Vec3d g_cart = cartesian_g_from_fft_index(pw, gx, gy, gz);
    const double q_bohr_inv = std::sqrt(materialdft::norm2(g_cart));

    materialdft::Complex continuous_coeff{0.0, 0.0};
    for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
      const int is = atom_species[ia];
      const double rho_atom_q = interpolate_uniform_atomic_rho_q(
          species_datasets[static_cast<std::size_t>(is)],
          q_bohr_inv);
      if (std::abs(rho_atom_q) <= 1e-18) {
        continue;
      }
      continuous_coeff += rho_atom_q * fractional_phase(gx, gy, gz, atom_frac_positions[ia]);
    }
    rho_g[static_cast<std::size_t>(flat)] = continuous_coeff * inv_dv;
  }

  const materialdft::FFT3D fft(nx, ny, nz);
  std::vector<materialdft::Complex> rho_r_complex(
      static_cast<std::size_t>(n_grid),
      materialdft::Complex{0.0, 0.0});
  fft.backward(rho_g.data(), rho_r_complex.data());

  std::vector<double> rho_r(static_cast<std::size_t>(n_grid), 0.0);
  for (int i = 0; i < n_grid; ++i) {
    rho_r[static_cast<std::size_t>(i)] = std::real(rho_r_complex[static_cast<std::size_t>(i)]);
  }
  if (rho_g_out != nullptr) {
    *rho_g_out = std::move(rho_g);
  }
  return rho_r;
}

}  // namespace

double interpolate_uniform_atomic_rho_q(
    const materialdft::PotcarDataset& dataset,
    double q_bohr_inv
) {
  if (dataset.atomic_rho.empty()) {
    return 0.0;
  }
  if (!dataset.atomic_rho_has_uniform_q_grid || !(dataset.atomic_rho_qmax > 0.0)) {
    throw std::invalid_argument(
        "interpolate_uniform_atomic_rho_q: dataset does not provide a usable uniform reciprocal grid");
  }
  return sample_uniform_reciprocal_table(
      dataset.atomic_rho,
      dataset.atomic_rho_qmax,
      q_bohr_inv);
}

std::vector<double> build_potcar_atomic_rho_reciprocal_initial_density(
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
        "build_potcar_atomic_rho_reciprocal_initial_density: atom/species size mismatch");
  }
  if (species_datasets.empty()) {
    throw std::invalid_argument(
        "build_potcar_atomic_rho_reciprocal_initial_density: no species datasets provided");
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
          "build_potcar_atomic_rho_reciprocal_initial_density: species index out of range");
    }
  }

  std::vector<double> species_reference_charges(species_datasets.size(), 0.0);
  std::vector<double> species_qmax(species_datasets.size(), 0.0);
  for (std::size_t is = 0; is < species_datasets.size(); ++is) {
    const auto& dataset = species_datasets[is];
    if (dataset.atomic_rho.empty()) {
      throw std::invalid_argument(
          "build_potcar_atomic_rho_reciprocal_initial_density: missing atomic_rho data");
    }
    if (!dataset.atomic_rho_has_uniform_q_grid || !(dataset.atomic_rho_qmax > 0.0)) {
      throw std::invalid_argument(
          "build_potcar_atomic_rho_reciprocal_initial_density: atomic_rho lacks a usable reciprocal grid");
    }
    species_reference_charges[is] = dataset.atomic_rho.front();
    species_qmax[is] = dataset.atomic_rho_qmax;
  }

  std::vector<double> rho_r = transform_periodic_atom_profiles(
      pw,
      species_datasets,
      atom_frac_positions,
      atom_species,
      rho_g_out);

  if (species_reference_charges_out != nullptr) {
    *species_reference_charges_out = std::move(species_reference_charges);
  }
  if (species_qmax_out != nullptr) {
    *species_qmax_out = std::move(species_qmax);
  }
  return rho_r;
}
