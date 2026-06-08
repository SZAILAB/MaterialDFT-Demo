#include "paw_runtime.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

#include "lattice.h"
#include "pw_index.h"
#include "types.h"

namespace materialdft {

namespace {

double wrap_fractional_component_runtime(double x) {
  const double wrapped = x - std::floor(x);
  return (wrapped >= 1.0) ? (wrapped - 1.0) : wrapped;
}

Vec3d wrap_fractional_position_runtime(const Vec3d& frac) {
  return Vec3d{
      wrap_fractional_component_runtime(frac[0]),
      wrap_fractional_component_runtime(frac[1]),
      wrap_fractional_component_runtime(frac[2]),
  };
}

double fractional_min_image_delta_runtime(double d) {
  return d - std::round(d);
}

std::vector<int> build_periodic_candidate_grid_indices(
    int n,
    double tau_frac,
    double frac_bound
) {
  if (n <= 0) {
    throw std::invalid_argument("build_periodic_candidate_grid_indices: grid size must be positive");
  }
  const double tau = wrap_fractional_component_runtime(tau_frac);
  const double bound = std::max(0.0, frac_bound);
  if (bound >= 0.5) {
    std::vector<int> out(static_cast<std::size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
      out[static_cast<std::size_t>(i)] = i;
    }
    return out;
  }

  const int center = static_cast<int>(std::floor(tau * static_cast<double>(n)));
  const int max_offset =
      std::min(n - 1, static_cast<int>(std::ceil(bound * static_cast<double>(n))) + 1);
  std::vector<int> out;
  out.reserve(static_cast<std::size_t>(2 * max_offset + 1));
  for (int offset = -max_offset; offset <= max_offset; ++offset) {
    const int wrapped = (center + offset % n + n) % n;
    out.push_back(wrapped);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

double associated_legendre_polynomial_runtime(int l, int m, double x) {
  if (l < 0 || m < 0 || m > l) {
    throw std::invalid_argument("associated_legendre_polynomial_runtime: invalid (l,m)");
  }
  const double x_clamped = std::max(-1.0, std::min(1.0, x));
  double p_mm = 1.0;
  if (m > 0) {
    const double sin_theta = std::sqrt(std::max(0.0, 1.0 - x_clamped * x_clamped));
    double odd = 1.0;
    for (int k = 1; k <= m; ++k) {
      p_mm *= -odd * sin_theta;
      odd += 2.0;
    }
  }
  if (l == m) {
    return p_mm;
  }
  double p_mmp1 = x_clamped * static_cast<double>(2 * m + 1) * p_mm;
  if (l == m + 1) {
    return p_mmp1;
  }
  for (int ell = m + 2; ell <= l; ++ell) {
    const double p_ll = (
        static_cast<double>(2 * ell - 1) * x_clamped * p_mmp1
        - static_cast<double>(ell + m - 1) * p_mm
    ) / static_cast<double>(ell - m);
    p_mm = p_mmp1;
    p_mmp1 = p_ll;
  }
  return p_mmp1;
}

} // namespace

std::vector<double> resample_uniform_source_to_target(
    const std::vector<double>& source,
    const std::vector<double>& target_r,
    double source_r_max,
    const char* context
) {
  if (source.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": source grid too short");
  }
  if (target_r.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": target grid too short");
  }
  if (!(source_r_max > 0.0) || !std::isfinite(source_r_max)) {
    throw std::invalid_argument(std::string(context) + ": invalid source r_max");
  }
  const double dr = source_r_max / static_cast<double>(source.size() - 1);
  std::vector<double> out(target_r.size(), 0.0);
  for (std::size_t i = 0; i < target_r.size(); ++i) {
    const double r = std::max(0.0, target_r[i]);
    const double x = std::clamp(r / dr, 0.0, static_cast<double>(source.size() - 1));
    const auto lo = static_cast<std::size_t>(std::floor(x));
    const auto hi = std::min(lo + 1, source.size() - 1);
    const double t = x - static_cast<double>(lo);
    out[i] = (1.0 - t) * source[lo] + t * source[hi];
  }
  return out;
}

std::vector<double> resample_uniform_compact_support_to_target(
    const std::vector<double>& source,
    const std::vector<double>& target_r,
    double source_r_max,
    const char* context
) {
  if (source.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": source grid too short");
  }
  if (target_r.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": target grid too short");
  }
  if (!(source_r_max > 0.0) || !std::isfinite(source_r_max)) {
    throw std::invalid_argument(std::string(context) + ": invalid source r_max");
  }
  const double dr = source_r_max / static_cast<double>(source.size() - 1);
  std::vector<double> out(target_r.size(), 0.0);
  for (std::size_t i = 0; i < target_r.size(); ++i) {
    const double r = std::max(0.0, target_r[i]);
    if (r >= source_r_max) {
      out[i] = 0.0;
      continue;
    }
    const double x = r / dr;
    const auto lo = static_cast<std::size_t>(std::floor(x));
    const auto hi = std::min(lo + 1, source.size() - 1);
    const double t = x - static_cast<double>(lo);
    out[i] = (1.0 - t) * source[lo] + t * source[hi];
  }
  return out;
}

double radial_overlap_common_grid(
    const std::vector<double>& r,
    const std::vector<double>& lhs,
    const std::vector<double>& rhs,
    const char* context
) {
  if (r.size() != lhs.size() || r.size() != rhs.size()) {
    throw std::invalid_argument(std::string(context) + ": grid/vector size mismatch");
  }
  if (r.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": radial grid too short");
  }
  double sum = 0.0;
  for (std::size_t i = 0; i + 1 < r.size(); ++i) {
    const double dr = r[i + 1] - r[i];
    if (dr < 0.0) {
      throw std::invalid_argument(std::string(context) + ": radial grid must be non-decreasing");
    }
    const double f0 = lhs[i] * rhs[i];
    const double f1 = lhs[i + 1] * rhs[i + 1];
    sum += 0.5 * (f0 + f1) * dr;
  }
  return sum;
}

PreparedUniformRadialSeries prepare_potcar_local_potential_series(
    const std::vector<double>& raw_values,
    const std::vector<double>& target_r,
    const char* context
) {
  if (target_r.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": target radial grid too short");
  }
  PreparedUniformRadialSeries prepared;
  if (raw_values.empty()) {
    prepared.values.assign(target_r.size(), 0.0);
    prepared.r_max_bohr = target_r.back();
    prepared.parse_mode = "empty_fallback_zero";
    return prepared;
  }

  const double target_r_max = std::max(1e-8, target_r.back());
  prepared.values = raw_values;
  prepared.r_max_bohr = target_r_max;
  prepared.parse_mode = "assume_target_rmax";
  if (raw_values.size() == target_r.size()) {
    prepared.parse_mode = "already_on_target_grid";
    return prepared;
  }

  if (raw_values.size() >= 3) {
    const double head = raw_values.front();
    const bool plausible_rmax_header =
        std::isfinite(head)
        && head > std::max(1.5 * target_r_max, target_r_max + 1e-3);
    if (plausible_rmax_header) {
      prepared.values.assign(raw_values.begin() + 1, raw_values.end());
      if (prepared.values.size() >= 2) {
        prepared.r_max_bohr = head;
        prepared.had_leading_rmax_header = true;
        prepared.parse_mode = "leading_rmax_header_uniform";
        return prepared;
      }
      prepared.values = raw_values;
      prepared.r_max_bohr = target_r_max;
      prepared.parse_mode = "leading_rmax_header_but_short_fallback";
      prepared.had_leading_rmax_header = false;
      return prepared;
    }
  }

  prepared.parse_mode = "uniform_assume_target_rmax";
  return prepared;
}

UpfPseudoData potcar_dataset_to_upf_like_pseudo(
    const PotcarDataset& ds,
    const std::string& element,
    const PreparedUniformRadialSeries* prepared_local_potential,
    double energy_scale_to_ha,
    bool projector_divide_by_r,
    bool local_potential_divide_by_r
) {
  if (ds.radial_grid.size() < 2) {
    throw std::runtime_error(
        "POTCAR dataset for element=" + element + " has invalid radial grid (need at least 2 points)");
  }
  if (ds.local_potential.empty()) {
    throw std::runtime_error(
        "POTCAR dataset for element=" + element
        + " has empty local potential; cannot build UPF-like bridge");
  }
  const int mesh_size = static_cast<int>(ds.radial_grid.size());
  if (!std::isfinite(energy_scale_to_ha) || energy_scale_to_ha <= 0.0) {
    throw std::invalid_argument(
        "potcar_dataset_to_upf_like_pseudo: energy_scale_to_ha must be positive and finite");
  }
  materialdft::UpfPseudoData pseudo;
  pseudo.element = element;
  pseudo.z_valence = ds.zval;
  pseudo.mesh_size = mesh_size;
  pseudo.radial_grid_bohr = ds.radial_grid;
  PreparedUniformRadialSeries local_series;
  if (prepared_local_potential != nullptr) {
    local_series = *prepared_local_potential;
  } else {
    local_series = prepare_potcar_local_potential_series(
        ds.local_potential,
        ds.radial_grid,
        "potcar_dataset_to_upf_like_pseudo:prepare_local_potential");
  }
  if (local_series.values.empty()) {
    throw std::runtime_error(
        "POTCAR dataset for element=" + element
        + " produced empty local potential after preparation");
  }
  if (local_series.values.size() == ds.radial_grid.size()
      && std::abs(local_series.r_max_bohr - ds.radial_grid.back()) <= 1e-10) {
    pseudo.local_potential_ha = local_series.values;
  } else if (local_series.values.size() >= 2) {
    pseudo.local_potential_ha = resample_uniform_source_to_target(
        local_series.values,
        ds.radial_grid,
        local_series.r_max_bohr,
        "potcar_dataset_to_upf_like_pseudo:local_potential_resample");
  } else if (local_series.values.size() == 1) {
    pseudo.local_potential_ha.assign(ds.radial_grid.size(), local_series.values.front());
  } else {
    throw std::runtime_error(
        "POTCAR dataset for element=" + element
        + " has unsupported local potential series length after preparation");
  }
  for (double& value : pseudo.local_potential_ha) {
    value *= energy_scale_to_ha;
  }
  if (local_potential_divide_by_r) {
    for (std::size_t ir = 0; ir < pseudo.local_potential_ha.size(); ++ir) {
      const double rr = std::max(1e-12, pseudo.radial_grid_bohr[ir]);
      pseudo.local_potential_ha[ir] /= rr;
    }
  }

  int n_projectors = 0;
  for (const auto& channel : ds.nonlocal_channels) {
    if (channel.n_projectors <= 0) {
      throw std::runtime_error(
          "POTCAR dataset for element=" + element + " contains non-positive projector count");
    }
    if (static_cast<int>(channel.projector_real.size()) != channel.n_projectors) {
      throw std::runtime_error(
          "POTCAR dataset for element=" + element + " has projector count mismatch in non-local channel");
    }
    if (static_cast<int>(channel.projector_reciprocal.size()) != channel.n_projectors) {
      throw std::runtime_error(
          "POTCAR dataset for element=" + element
          + " has reciprocal projector count mismatch in non-local channel");
    }
    if (static_cast<int>(channel.d0_matrix.size()) != channel.n_projectors) {
      throw std::runtime_error(
          "POTCAR dataset for element=" + element + " has D0 row mismatch in non-local channel");
    }
    for (const auto& row : channel.d0_matrix) {
      if (static_cast<int>(row.size()) != channel.n_projectors) {
        throw std::runtime_error(
            "POTCAR dataset for element=" + element + " has non-square D0 matrix in non-local channel");
      }
    }
    n_projectors += channel.n_projectors;
  }
  pseudo.n_projectors = n_projectors;
  pseudo.projector_l.reserve(static_cast<std::size_t>(n_projectors));
  pseudo.projector_beta_r.reserve(static_cast<std::size_t>(n_projectors));
  pseudo.projector_beta_q.reserve(static_cast<std::size_t>(n_projectors));
  pseudo.dij.assign(
      static_cast<std::size_t>(n_projectors),
      std::vector<double>(static_cast<std::size_t>(n_projectors), 0.0));
  int reciprocal_grid_size = 0;
  for (const auto& channel : ds.nonlocal_channels) {
    for (const auto& beta_q : channel.projector_reciprocal) {
      if (beta_q.size() < 2) {
        throw std::runtime_error(
            "POTCAR dataset for element=" + element
            + " has reciprocal projector block shorter than 2 points");
      }
      reciprocal_grid_size = std::max(reciprocal_grid_size, static_cast<int>(beta_q.size()));
    }
  }
  if (reciprocal_grid_size > 0) {
    const double projector_reciprocal_dq_ang_inv =
        ds.nonlocal_projector_qmax_ang_inv > 0.0
            ? ds.nonlocal_projector_qmax_ang_inv / static_cast<double>(reciprocal_grid_size)
            : POTCAR_PROJECTOR_RECIPROCAL_DQ_ANG_INV;
    pseudo.projector_q_grid_bohr_inv.resize(static_cast<std::size_t>(reciprocal_grid_size), 0.0);
    for (int iq = 0; iq < reciprocal_grid_size; ++iq) {
      // POTCAR reciprocal projector tables are tabulated on a 1/Angstrom q grid.
      // The internal lattice and kinetic path use Bohr units, so convert q to Bohr^-1.
      pseudo.projector_q_grid_bohr_inv[static_cast<std::size_t>(iq)] =
          projector_reciprocal_dq_ang_inv * materialdft::BOHR_TO_ANG * static_cast<double>(iq);
    }
  }
  int offset = 0;
  for (const auto& channel : ds.nonlocal_channels) {
    for (int ip = 0; ip < channel.n_projectors; ++ip) {
      if (channel.projector_real[static_cast<std::size_t>(ip)].empty()) {
        throw std::runtime_error(
            "POTCAR dataset for element=" + element + " has empty real-space projector block");
      }
      std::vector<double> projector_values = resample_uniform_compact_support_to_target(
          channel.projector_real[static_cast<std::size_t>(ip)],
          ds.radial_grid,
          channel.radius,
          "potcar_dataset_to_upf_like_pseudo:projector_resample");
      // POTCAR real-space projector blocks behave like beta(r), while the
      // shared nonlocal path stores an UPF-style radial table.
      for (std::size_t ir = 0; ir < projector_values.size(); ++ir) {
        projector_values[ir] *= ds.radial_grid[ir];
      }
      if (projector_divide_by_r && projector_values.size() == ds.radial_grid.size()) {
        for (std::size_t ir = 0; ir < projector_values.size(); ++ir) {
          const double rr = ds.radial_grid[ir];
          const double denom = std::max(1e-12, rr);
          projector_values[ir] /= denom;
        }
      }
      std::vector<double> projector_beta_q = channel.projector_reciprocal[static_cast<std::size_t>(ip)];
      if (!pseudo.projector_q_grid_bohr_inv.empty()
          && projector_beta_q.size() != pseudo.projector_q_grid_bohr_inv.size()) {
        const double projector_reciprocal_dq_ang_inv =
            ds.nonlocal_projector_qmax_ang_inv > 0.0
                ? ds.nonlocal_projector_qmax_ang_inv
                    / static_cast<double>(
                        channel.projector_reciprocal[static_cast<std::size_t>(ip)].size())
                : POTCAR_PROJECTOR_RECIPROCAL_DQ_ANG_INV;
        projector_beta_q = resample_uniform_source_to_target(
            projector_beta_q,
            pseudo.projector_q_grid_bohr_inv,
            projector_reciprocal_dq_ang_inv * materialdft::BOHR_TO_ANG
                * static_cast<double>(
                    channel.projector_reciprocal[static_cast<std::size_t>(ip)].size() - 1),
            "potcar_dataset_to_upf_like_pseudo:projector_reciprocal_resample");
      }
      pseudo.projector_l.push_back(channel.l);
      pseudo.projector_beta_r.push_back(std::move(projector_values));
      pseudo.projector_beta_q.push_back(std::move(projector_beta_q));
    }
    for (int i = 0; i < channel.n_projectors; ++i) {
      for (int j = 0; j < channel.n_projectors; ++j) {
        pseudo.dij[static_cast<std::size_t>(offset + i)][static_cast<std::size_t>(offset + j)] =
            channel.d0_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      }
    }
    offset += channel.n_projectors;
  }

  for (int i = 0; i < pseudo.n_projectors; ++i) {
    for (int j = i + 1; j < pseudo.n_projectors; ++j) {
      const double sym = 0.5 * (
          pseudo.dij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          + pseudo.dij[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]);
      pseudo.dij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = sym;
      pseudo.dij[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = sym;
    }
  }
  return pseudo;
}

std::vector<std::vector<double>> expand_projector_matrix_to_channels(
    const std::vector<std::vector<double>>& projector_matrix,
    const PawSpeciesRadialRuntimeData& species_data,
    const char* context
) {
  const int nproj = static_cast<int>(projector_matrix.size());
  for (const auto& row : projector_matrix) {
    if (static_cast<int>(row.size()) != nproj) {
      throw std::runtime_error(std::string(context) + ": projector matrix must be square");
    }
  }
  if (static_cast<int>(species_data.projector_l.size()) != nproj) {
    throw std::runtime_error(std::string(context) + ": projector_l size mismatch");
  }
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  if (static_cast<int>(species_data.channel_to_m.size()) != n_channels) {
    throw std::runtime_error(std::string(context) + ": channel mapping size mismatch");
  }
  std::vector<std::vector<double>> channels(
      static_cast<std::size_t>(n_channels),
      std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
  for (int ia = 0; ia < n_channels; ++ia) {
    const int ip_a = species_data.channel_to_projector[static_cast<std::size_t>(ia)];
    const int m_a = species_data.channel_to_m[static_cast<std::size_t>(ia)];
    if (ip_a < 0 || ip_a >= nproj) {
      throw std::runtime_error(std::string(context) + ": channel projector index out of range");
    }
    const int l_a = species_data.projector_l[static_cast<std::size_t>(ip_a)];
    for (int ib = 0; ib < n_channels; ++ib) {
      const int ip_b = species_data.channel_to_projector[static_cast<std::size_t>(ib)];
      const int m_b = species_data.channel_to_m[static_cast<std::size_t>(ib)];
      if (ip_b < 0 || ip_b >= nproj) {
        throw std::runtime_error(std::string(context) + ": channel projector index out of range");
      }
      const int l_b = species_data.projector_l[static_cast<std::size_t>(ip_b)];
      if (l_a != l_b || m_a != m_b) {
        continue;
      }
      channels[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] =
          projector_matrix[static_cast<std::size_t>(ip_a)][static_cast<std::size_t>(ip_b)];
    }
  }
  return channels;
}

std::vector<std::vector<double>> projector_matrix_from_channel_coupling(
    const std::vector<std::vector<double>>& channel_matrix,
    const PawSpeciesRadialRuntimeData& species_data,
    int nproj,
    const char* context
) {
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  if (static_cast<int>(channel_matrix.size()) != n_channels) {
    throw std::runtime_error(std::string(context) + ": channel matrix row mismatch");
  }
  std::vector<std::vector<double>> out(
      static_cast<std::size_t>(nproj),
      std::vector<double>(static_cast<std::size_t>(nproj), 0.0));
  std::vector<std::vector<double>> counts(
      static_cast<std::size_t>(nproj),
      std::vector<double>(static_cast<std::size_t>(nproj), 0.0));
  for (int ia = 0; ia < n_channels; ++ia) {
    if (static_cast<int>(channel_matrix[static_cast<std::size_t>(ia)].size()) != n_channels) {
      throw std::runtime_error(std::string(context) + ": channel matrix must be square");
    }
    const int ip_a = species_data.channel_to_projector[static_cast<std::size_t>(ia)];
    const int m_a = species_data.channel_to_m[static_cast<std::size_t>(ia)];
    if (ip_a < 0 || ip_a >= nproj) {
      throw std::runtime_error(std::string(context) + ": channel projector index out of range");
    }
    const int l_a = species_data.projector_l[static_cast<std::size_t>(ip_a)];
    for (int ib = 0; ib < n_channels; ++ib) {
      const int ip_b = species_data.channel_to_projector[static_cast<std::size_t>(ib)];
      const int m_b = species_data.channel_to_m[static_cast<std::size_t>(ib)];
      if (ip_b < 0 || ip_b >= nproj) {
        throw std::runtime_error(std::string(context) + ": channel projector index out of range");
      }
      const int l_b = species_data.projector_l[static_cast<std::size_t>(ip_b)];
      if (l_a != l_b || m_a != m_b) {
        continue;
      }
      out[static_cast<std::size_t>(ip_a)][static_cast<std::size_t>(ip_b)] +=
          channel_matrix[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)];
      counts[static_cast<std::size_t>(ip_a)][static_cast<std::size_t>(ip_b)] += 1.0;
    }
  }
  for (int i = 0; i < nproj; ++i) {
    for (int j = 0; j < nproj; ++j) {
      const double count = counts[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      if (count > 0.0) {
        out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] /= count;
      }
    }
  }
  return out;
}

std::vector<PawAtomRadialInterpolation> build_paw_atom_radial_interpolation(
    const PlaneWaveBasis& pw,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<int>& atom_species,
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_data
) {
  if (atom_frac_positions.size() != atom_species.size()) {
    throw std::invalid_argument("build_paw_atom_radial_interpolation: atom/species size mismatch");
  }
  const int nx = pw.fft_size[0];
  const int ny = pw.fft_size[1];
  const int nz = pw.fft_size[2];
  const int n_grid = nx * ny * nz;
  std::vector<PawAtomRadialInterpolation> out(atom_frac_positions.size());
  const auto inv_r = inv3(pw.lattice.R);

  for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || is >= static_cast<int>(paw_species_data.size())) {
      throw std::invalid_argument("build_paw_atom_radial_interpolation: species index out of range");
    }
    const auto& r_grid = paw_species_data[static_cast<std::size_t>(is)].radial_grid_bohr;
    if (r_grid.size() < 2) {
      throw std::invalid_argument("build_paw_atom_radial_interpolation: invalid radial grid");
    }
    const double r_max = r_grid.back();

    PawAtomRadialInterpolation table;
    table.species = is;
    table.n_grid_total = n_grid;
    const auto tau = wrap_fractional_position_runtime(atom_frac_positions[ia]);
    std::array<double, 3> frac_bounds{};
    for (int dim = 0; dim < 3; ++dim) {
      double row_norm_sq = 0.0;
      for (int col = 0; col < 3; ++col) {
        row_norm_sq += inv_r[col][dim] * inv_r[col][dim];
      }
      frac_bounds[static_cast<std::size_t>(dim)] =
          std::min(0.5, r_max * std::sqrt(row_norm_sq));
    }
    const auto x_indices = build_periodic_candidate_grid_indices(nx, tau[0], frac_bounds[0]);
    const auto y_indices = build_periodic_candidate_grid_indices(ny, tau[1], frac_bounds[1]);
    const auto z_indices = build_periodic_candidate_grid_indices(nz, tau[2], frac_bounds[2]);

    table.grid_indices.reserve(x_indices.size() * y_indices.size() * z_indices.size());
    table.radial_lo.reserve(table.grid_indices.capacity());
    table.radial_t.reserve(table.grid_indices.capacity());
    table.radial_r_bohr.reserve(table.grid_indices.capacity());
    table.unit_vectors.reserve(table.grid_indices.capacity());

    for (int ix : x_indices) {
      const double fx = static_cast<double>(ix) / static_cast<double>(nx);
      for (int iy : y_indices) {
        const double fy = static_cast<double>(iy) / static_cast<double>(ny);
        for (int iz : z_indices) {
          const double fz = static_cast<double>(iz) / static_cast<double>(nz);
          const double dx = fractional_min_image_delta_runtime(fx - tau[0]);
          const double dy = fractional_min_image_delta_runtime(fy - tau[1]);
          const double dz = fractional_min_image_delta_runtime(fz - tau[2]);
          const Vec3d dcart = matvec(pw.lattice.R, Vec3d{dx, dy, dz});
          const double r = std::sqrt(norm2(dcart));
          const int idx = flat_index_3d(ix, iy, iz, ny, nz);

          if (r > r_max) {
            continue;
          }
          Vec3d rhat{0.0, 0.0, 0.0};
          if (r > 1e-14) {
            rhat = Vec3d{dcart[0] / r, dcart[1] / r, dcart[2] / r};
          }
          if (r <= r_grid.front()) {
            table.grid_indices.push_back(idx);
            table.radial_lo.push_back(0);
            table.radial_t.push_back(0.0);
            table.radial_r_bohr.push_back(r);
            table.unit_vectors.push_back(rhat);
            continue;
          }
          if (r >= r_grid.back()) {
            table.grid_indices.push_back(idx);
            table.radial_lo.push_back(static_cast<int>(r_grid.size()) - 1);
            table.radial_t.push_back(0.0);
            table.radial_r_bohr.push_back(r);
            table.unit_vectors.push_back(rhat);
            continue;
          }

          const auto hi_it = std::lower_bound(r_grid.begin(), r_grid.end(), r);
          if (hi_it == r_grid.begin() || hi_it == r_grid.end()) {
            continue;
          }
          const int hi = static_cast<int>(std::distance(r_grid.begin(), hi_it));
          const int lo = hi - 1;
          const double r_lo = r_grid[static_cast<std::size_t>(lo)];
          const double r_hi = r_grid[static_cast<std::size_t>(hi)];
          const double t = (r_hi > r_lo) ? ((r - r_lo) / (r_hi - r_lo)) : 0.0;
          table.grid_indices.push_back(idx);
          table.radial_lo.push_back(lo);
          table.radial_t.push_back(std::max(0.0, std::min(1.0, t)));
          table.radial_r_bohr.push_back(r);
          table.unit_vectors.push_back(rhat);
        }
      }
    }
    out[ia] = std::move(table);
  }
  return out;
}

std::vector<double> spherical_average_field_on_radial_grid(
    const std::vector<double>& field_r,
    const PawAtomRadialInterpolation& atom_table,
    const std::vector<double>& radial_grid
) {
  if (atom_table.n_grid_total > 0
      && atom_table.n_grid_total != static_cast<int>(field_r.size())) {
    throw std::invalid_argument("spherical_average_field_on_radial_grid: field/table size mismatch");
  }
  if (atom_table.grid_indices.size() != atom_table.radial_lo.size()
      || atom_table.grid_indices.size() != atom_table.radial_t.size()) {
    throw std::invalid_argument("spherical_average_field_on_radial_grid: field/table size mismatch");
  }
  const int nr = static_cast<int>(radial_grid.size());
  std::vector<double> accum(static_cast<std::size_t>(nr), 0.0);
  std::vector<double> weight(static_cast<std::size_t>(nr), 0.0);
  double field_mean = 0.0;
  int n_finite = 0;

  for (std::size_t ip = 0; ip < atom_table.grid_indices.size(); ++ip) {
    const int ig = atom_table.grid_indices[ip];
    if (ig < 0 || ig >= static_cast<int>(field_r.size())) {
      throw std::invalid_argument("spherical_average_field_on_radial_grid: grid index out of range");
    }
    const double value = field_r[ig];
    if (std::isfinite(value)) {
      field_mean += value;
      n_finite += 1;
    } else {
      continue;
    }
    const int lo = atom_table.radial_lo[ip];
    if (lo < 0 || lo >= nr) {
      continue;
    }
    const int hi = std::min(lo + 1, nr - 1);
    const double t = atom_table.radial_t[ip];
    const double w_lo = 1.0 - t;
    const double w_hi = t;
    accum[static_cast<std::size_t>(lo)] += w_lo * value;
    weight[static_cast<std::size_t>(lo)] += w_lo;
    if (hi != lo) {
      accum[static_cast<std::size_t>(hi)] += w_hi * value;
      weight[static_cast<std::size_t>(hi)] += w_hi;
    }
  }

  const double fallback_mean = (n_finite > 0) ? (field_mean / static_cast<double>(n_finite)) : 0.0;
  std::vector<double> out(static_cast<std::size_t>(nr), fallback_mean);
  for (int ir = 0; ir < nr; ++ir) {
    const double w = weight[static_cast<std::size_t>(ir)];
    if (w > 1e-12) {
      out[static_cast<std::size_t>(ir)] = accum[static_cast<std::size_t>(ir)] / w;
    }
  }
  return out;
}

double integrate_radial_profile_against_field_on_grid(
    const std::vector<double>& field_r,
    const std::vector<double>& radial_profile,
    const PawAtomRadialInterpolation& atom_table,
    double dv
) {
  if (atom_table.n_grid_total > 0
      && atom_table.n_grid_total != static_cast<int>(field_r.size())) {
    throw std::invalid_argument(
        "integrate_radial_profile_against_field_on_grid: field/table size mismatch");
  }
  if (atom_table.grid_indices.size() != atom_table.radial_lo.size()
      || atom_table.grid_indices.size() != atom_table.radial_t.size()) {
    throw std::invalid_argument(
        "integrate_radial_profile_against_field_on_grid: field/table size mismatch");
  }
  if (!(dv > 0.0) || !std::isfinite(dv)) {
    throw std::invalid_argument(
        "integrate_radial_profile_against_field_on_grid: invalid grid-cell volume");
  }
  const int nr = static_cast<int>(radial_profile.size());
  double sum = 0.0;
  for (std::size_t ip = 0; ip < atom_table.grid_indices.size(); ++ip) {
    const int ig = atom_table.grid_indices[ip];
    if (ig < 0 || ig >= static_cast<int>(field_r.size())) {
      throw std::invalid_argument(
          "integrate_radial_profile_against_field_on_grid: grid index out of range");
    }
    const int lo = atom_table.radial_lo[ip];
    if (lo < 0 || lo >= nr) {
      continue;
    }
    const int hi = std::min(lo + 1, nr - 1);
    const double t = atom_table.radial_t[ip];
    const double profile_value =
        (1.0 - t) * radial_profile[static_cast<std::size_t>(lo)]
        + t * radial_profile[static_cast<std::size_t>(hi)];
    sum += field_r[static_cast<std::size_t>(ig)] * profile_value;
  }
  return sum * dv;
}

void deposit_radial_profile_to_grid(
    const std::vector<double>& radial_profile,
    const PawAtomRadialInterpolation& atom_table,
    std::vector<double>* rho_out
) {
  if (!rho_out) {
    throw std::invalid_argument("deposit_radial_profile_to_grid: null rho_out");
  }
  if (atom_table.n_grid_total > 0
      && atom_table.n_grid_total != static_cast<int>(rho_out->size())) {
    throw std::invalid_argument("deposit_radial_profile_to_grid: table/grid size mismatch");
  }
  if (atom_table.grid_indices.size() != atom_table.radial_lo.size()
      || atom_table.grid_indices.size() != atom_table.radial_t.size()) {
    throw std::invalid_argument("deposit_radial_profile_to_grid: table/grid size mismatch");
  }
  const int nr = static_cast<int>(radial_profile.size());
  for (std::size_t ip = 0; ip < atom_table.grid_indices.size(); ++ip) {
    const int ig = atom_table.grid_indices[ip];
    if (ig < 0 || ig >= static_cast<int>(rho_out->size())) {
      throw std::invalid_argument("deposit_radial_profile_to_grid: grid index out of range");
    }
    const int lo = atom_table.radial_lo[ip];
    if (lo < 0 || lo >= nr) {
      continue;
    }
    const int hi = std::min(lo + 1, nr - 1);
    const double t = atom_table.radial_t[ip];
    const double value =
        (1.0 - t) * radial_profile[static_cast<std::size_t>(lo)]
        + t * radial_profile[static_cast<std::size_t>(hi)];
    (*rho_out)[ig] += value;
  }
}

double real_spherical_harmonic_runtime(int l, int m, const Vec3d& rhat) {
  const double x = rhat[0];
  const double y = rhat[1];
  const double z = rhat[2];
  if (l < 0 || std::abs(m) > l) {
    throw std::invalid_argument("real_spherical_harmonic_runtime: invalid (l,m)");
  }
  if (l == 0 && m == 0) {
    return 0.5 / std::sqrt(PI);
  }
  if (l == 1) {
    const double c = std::sqrt(3.0 / (4.0 * PI));
    if (m == -1) {
      return c * y;
    }
    if (m == 0) {
      return c * z;
    }
    if (m == 1) {
      return c * x;
    }
  }
  if (l == 2) {
    if (m == -2) {
      return std::sqrt(15.0 / (4.0 * PI)) * x * y;
    }
    if (m == -1) {
      return std::sqrt(15.0 / (4.0 * PI)) * y * z;
    }
    if (m == 0) {
      return std::sqrt(5.0 / (16.0 * PI)) * (3.0 * z * z - 1.0);
    }
    if (m == 1) {
      return std::sqrt(15.0 / (4.0 * PI)) * x * z;
    }
    if (m == 2) {
      return std::sqrt(15.0 / (16.0 * PI)) * (x * x - y * y);
    }
  }
  if (l == 3) {
    if (m == -3) {
      return std::sqrt(35.0 / (32.0 * PI)) * y * (3.0 * x * x - y * y);
    }
    if (m == -2) {
      return std::sqrt(105.0 / (4.0 * PI)) * x * y * z;
    }
    if (m == -1) {
      return std::sqrt(21.0 / (32.0 * PI)) * y * (5.0 * z * z - 1.0);
    }
    if (m == 0) {
      return std::sqrt(7.0 / (16.0 * PI)) * z * (5.0 * z * z - 3.0);
    }
    if (m == 1) {
      return std::sqrt(21.0 / (32.0 * PI)) * x * (5.0 * z * z - 1.0);
    }
    if (m == 2) {
      return std::sqrt(105.0 / (16.0 * PI)) * z * (x * x - y * y);
    }
    if (m == 3) {
      return std::sqrt(35.0 / (32.0 * PI)) * x * (x * x - 3.0 * y * y);
    }
  }
  const double r2 = x * x + y * y + z * z;
  if (r2 <= 1e-28) {
    return (l == 0 && m == 0) ? std::sqrt(1.0 / (4.0 * PI)) : 0.0;
  }
  const double r = std::sqrt(r2);
  const double cos_theta = z / r;
  const double phi = std::atan2(y, x);
  const int abs_m = std::abs(m);
  const double p_lm = associated_legendre_polynomial_runtime(l, abs_m, cos_theta);
  const double log_norm = 0.5 * (
      std::log((2.0 * static_cast<double>(l) + 1.0) / (4.0 * PI))
      + std::lgamma(static_cast<double>(l - abs_m + 1))
      - std::lgamma(static_cast<double>(l + abs_m + 1)));
  const double norm = std::exp(log_norm);
  if (m == 0) {
    return norm * p_lm;
  }
  const double prefactor = ((abs_m % 2) == 0 ? 1.0 : -1.0) * std::sqrt(2.0) * norm * p_lm;
  if (m > 0) {
    return prefactor * std::cos(static_cast<double>(abs_m) * phi);
  }
  return prefactor * std::sin(static_cast<double>(abs_m) * phi);
}

double interpolated_radial_profile_value(
    const std::vector<double>& radial_profile,
    int lo,
    double t
) {
  const int nr = static_cast<int>(radial_profile.size());
  if (lo < 0 || lo >= nr) {
    return 0.0;
  }
  const int hi = std::min(lo + 1, nr - 1);
  return (1.0 - t) * radial_profile[static_cast<std::size_t>(lo)]
      + t * radial_profile[static_cast<std::size_t>(hi)];
}

std::vector<double> build_natural_cubic_second_derivatives(
    const std::vector<double>& radial_grid,
    const std::vector<double>& radial_profile
) {
  if (radial_grid.size() != radial_profile.size()) {
    throw std::invalid_argument("build_natural_cubic_second_derivatives: grid/profile size mismatch");
  }
  const int nr = static_cast<int>(radial_grid.size());
  if (nr < 3) {
    return std::vector<double>(radial_profile.size(), 0.0);
  }
  std::vector<double> a(static_cast<std::size_t>(nr), 0.0);
  std::vector<double> b(static_cast<std::size_t>(nr), 0.0);
  std::vector<double> c(static_cast<std::size_t>(nr), 0.0);
  std::vector<double> rhs(static_cast<std::size_t>(nr), 0.0);
  b.front() = 1.0;
  b.back() = 1.0;
  for (int i = 1; i + 1 < nr; ++i) {
    const double h0 =
        radial_grid[static_cast<std::size_t>(i)]
        - radial_grid[static_cast<std::size_t>(i - 1)];
    const double h1 =
        radial_grid[static_cast<std::size_t>(i + 1)]
        - radial_grid[static_cast<std::size_t>(i)];
    if (!(h0 > 0.0) || !(h1 > 0.0)) {
      throw std::invalid_argument("build_natural_cubic_second_derivatives: radial grid must be strictly increasing");
    }
    a[static_cast<std::size_t>(i)] = h0 / 6.0;
    b[static_cast<std::size_t>(i)] = (h0 + h1) / 3.0;
    c[static_cast<std::size_t>(i)] = h1 / 6.0;
    rhs[static_cast<std::size_t>(i)] =
        (radial_profile[static_cast<std::size_t>(i + 1)] - radial_profile[static_cast<std::size_t>(i)]) / h1
        - (radial_profile[static_cast<std::size_t>(i)] - radial_profile[static_cast<std::size_t>(i - 1)]) / h0;
  }
  for (int i = 1; i < nr; ++i) {
    if (std::abs(b[static_cast<std::size_t>(i - 1)]) <= 1e-30) {
      continue;
    }
    const double w = a[static_cast<std::size_t>(i)] / b[static_cast<std::size_t>(i - 1)];
    b[static_cast<std::size_t>(i)] -= w * c[static_cast<std::size_t>(i - 1)];
    rhs[static_cast<std::size_t>(i)] -= w * rhs[static_cast<std::size_t>(i - 1)];
  }
  std::vector<double> second(static_cast<std::size_t>(nr), 0.0);
  if (std::abs(b.back()) > 1e-30) {
    second.back() = rhs.back() / b.back();
  }
  for (int i = nr - 2; i >= 0; --i) {
    if (std::abs(b[static_cast<std::size_t>(i)]) <= 1e-30) {
      second[static_cast<std::size_t>(i)] = 0.0;
      continue;
    }
    second[static_cast<std::size_t>(i)] =
        (rhs[static_cast<std::size_t>(i)] - c[static_cast<std::size_t>(i)] * second[static_cast<std::size_t>(i + 1)])
        / b[static_cast<std::size_t>(i)];
  }
  return second;
}

namespace {

double evaluate_natural_cubic_interval(
    double x0,
    double x1,
    double y0,
    double y1,
    double m20,
    double m21,
    double x
) {
  const double h = x1 - x0;
  if (!(h > 0.0)) {
    return y0;
  }
  const double a = (x1 - x) / h;
  const double b = (x - x0) / h;
  return a * y0 + b * y1
      + ((a * a * a - a) * m20 + (b * b * b - b) * m21) * h * h / 6.0;
}

double evaluate_origin_cubic_extrapolation(
    const std::vector<double>& radial_grid,
    const std::vector<double>& radial_profile,
    double r_bohr
) {
  if (radial_grid.size() < 3 || radial_profile.size() < 3) {
    return radial_profile.empty() ? 0.0 : radial_profile.front();
  }
  const double xs[4] = {0.0, radial_grid[0], radial_grid[1], radial_grid[2]};
  const double ys[4] = {
      radial_profile[0],
      radial_profile[0],
      radial_profile[1],
      radial_profile[2]};
  double out = 0.0;
  for (int i = 0; i < 4; ++i) {
    double li = 1.0;
    for (int j = 0; j < 4; ++j) {
      if (i == j) {
        continue;
      }
      const double den = xs[i] - xs[j];
      if (std::abs(den) <= 1e-30) {
        return radial_profile[0];
      }
      li *= (r_bohr - xs[j]) / den;
    }
    out += ys[i] * li;
  }
  return out;
}

} // namespace

double evaluate_runtime_compensation_shape(
    const PawSpeciesRadialRuntimeData& species_data,
    int L,
    int radial_lo,
    double radial_t,
    double r_bohr
) {
  if (L < 0 || L >= static_cast<int>(species_data.compensation_profiles_by_l.size())) {
    return 0.0;
  }
  const auto& g_profile = species_data.compensation_profiles_by_l[static_cast<std::size_t>(L)];
  if (static_cast<int>(species_data.compensation_profile_second_derivatives_by_l.size()) <= L) {
    return interpolated_radial_profile_value(g_profile, radial_lo, radial_t);
  }
  const auto& second =
      species_data.compensation_profile_second_derivatives_by_l[static_cast<std::size_t>(L)];
  if (g_profile.size() < 2 || second.size() != g_profile.size()
      || species_data.radial_grid_bohr.size() != g_profile.size()) {
    return interpolated_radial_profile_value(g_profile, radial_lo, radial_t);
  }
  const auto& radial_grid = species_data.radial_grid_bohr;
  if (r_bohr < 0.0 || r_bohr > radial_grid.back()) {
    return 0.0;
  }
  if (r_bohr < radial_grid.front()) {
    return evaluate_origin_cubic_extrapolation(radial_grid, g_profile, r_bohr);
  }
  const int nr = static_cast<int>(radial_grid.size());
  const int lo = std::max(0, std::min(radial_lo, nr - 2));
  const int hi = lo + 1;
  return evaluate_natural_cubic_interval(
      radial_grid[static_cast<std::size_t>(lo)],
      radial_grid[static_cast<std::size_t>(hi)],
      g_profile[static_cast<std::size_t>(lo)],
      g_profile[static_cast<std::size_t>(hi)],
      second[static_cast<std::size_t>(lo)],
      second[static_cast<std::size_t>(hi)],
      r_bohr);
}

double deposit_compensation_channel_density_to_grid(
    const std::vector<double>& channel_matrix_flat,
    const PawSpeciesRadialRuntimeData& species_data,
    const PawAtomRadialInterpolation& atom_table,
    double dv,
    std::vector<double>* rho_out
) {
  if (!rho_out) {
    throw std::invalid_argument("deposit_compensation_channel_density_to_grid: null rho_out");
  }
  if (atom_table.n_grid_total > 0
      && atom_table.n_grid_total != static_cast<int>(rho_out->size())) {
    throw std::invalid_argument("deposit_compensation_channel_density_to_grid: table/grid size mismatch");
  }
  if (atom_table.grid_indices.size() != atom_table.radial_lo.size()
      || atom_table.grid_indices.size() != atom_table.radial_t.size()
      || atom_table.grid_indices.size() != atom_table.radial_r_bohr.size()
      || atom_table.grid_indices.size() != atom_table.unit_vectors.size()) {
    throw std::invalid_argument("deposit_compensation_channel_density_to_grid: table/grid size mismatch");
  }
  if (!(dv > 0.0) || !std::isfinite(dv)) {
    throw std::invalid_argument("deposit_compensation_channel_density_to_grid: invalid cell volume");
  }
  const int nproj = static_cast<int>(species_data.qij_multipole_moments.size());
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  if (n_channels <= 0) {
    return 0.0;
  }
  if (static_cast<int>(species_data.channel_to_m.size()) != n_channels
      || static_cast<int>(species_data.channel_multipole_terms.size()) != n_channels
      || static_cast<int>(channel_matrix_flat.size()) < n_channels * n_channels) {
    throw std::invalid_argument("deposit_compensation_channel_density_to_grid: channel size mismatch");
  }
  double charge = 0.0;
  for (std::size_t ip = 0; ip < atom_table.grid_indices.size(); ++ip) {
    const int ig = atom_table.grid_indices[ip];
    if (ig < 0 || ig >= static_cast<int>(rho_out->size())) {
      throw std::invalid_argument("deposit_compensation_channel_density_to_grid: grid index out of range");
    }
    const int radial_lo = atom_table.radial_lo[ip];
    const double radial_t = atom_table.radial_t[ip];
    const double r_bohr = atom_table.radial_r_bohr[ip];
    const auto& rhat = atom_table.unit_vectors[ip];
    double rho_value = 0.0;
    for (int ia = 0; ia < n_channels; ++ia) {
      const int ip_a = species_data.channel_to_projector[static_cast<std::size_t>(ia)];
      if (ip_a < 0 || ip_a >= nproj) {
        throw std::runtime_error(
            "deposit_compensation_channel_density_to_grid: projector index out of range");
      }
      for (int ib = 0; ib < n_channels; ++ib) {
        const double occ =
            channel_matrix_flat[static_cast<std::size_t>(ia * n_channels + ib)];
        if (std::abs(occ) <= 1e-30) {
          continue;
        }
        const int ip_b = species_data.channel_to_projector[static_cast<std::size_t>(ib)];
        if (ip_b < 0 || ip_b >= nproj) {
          throw std::runtime_error(
              "deposit_compensation_channel_density_to_grid: projector index out of range");
        }
        const auto& terms =
            species_data.channel_multipole_terms[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)];
        for (const auto& term : terms) {
          if (r_bohr <= 1e-12 && term.L != 0) {
            continue;
          }
          if (term.L < 0 || term.L > species_data.multipole_lmax
              || static_cast<int>(
                     species_data.qij_multipole_moments[static_cast<std::size_t>(ip_a)]
                                                          [static_cast<std::size_t>(ip_b)]
                         .size()) <= term.L) {
            continue;
          }
          const double q_l =
              species_data.qij_multipole_moments[static_cast<std::size_t>(ip_a)]
                                                [static_cast<std::size_t>(ip_b)]
                                                [static_cast<std::size_t>(term.L)];
          const double q_l_grid = (term.L > 0)
              ? q_l * std::pow(1.0 / BOHR_TO_ANG, static_cast<double>(term.L))
              : q_l;
          if (std::abs(q_l_grid) <= 1e-30) {
            continue;
          }
          const double g_l = evaluate_runtime_compensation_shape(
              species_data,
              term.L,
              radial_lo,
              radial_t,
              r_bohr);
          if (std::abs(g_l) <= 1e-30) {
            continue;
          }
          const double y_lm = real_spherical_harmonic_runtime(term.L, term.M, rhat);
          rho_value += occ * term.coeff * q_l_grid * g_l * y_lm;
        }
      }
    }
    (*rho_out)[static_cast<std::size_t>(ig)] += rho_value;
    charge += rho_value * dv;
  }
  return charge;
}

std::vector<NonLocalFormFactorCache> build_nonlocal_form_factor_caches_for_pseudos(
    const std::vector<UpfPseudoData>& pseudos,
    double q_max_bohr_inv,
    int q_grid_size,
    double q_max_scale
) {
  std::vector<NonLocalFormFactorCache> caches;
  caches.reserve(pseudos.size());
  for (const auto& pseudo : pseudos) {
    const bool has_nl = has_nonlocal_projectors(pseudo);
    caches.push_back(
        has_nl
            ? build_nonlocal_form_factor_cache(pseudo, q_max_scale * q_max_bohr_inv, q_grid_size)
            : NonLocalFormFactorCache{});
  }
  return caches;
}

std::vector<NonlocalMatvecOp> build_nonlocal_matvec_ops_multi_species(
    const PlaneWaveBasis& pw,
    const std::vector<KPointPWMapping>& kpoint_pw_mappings,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<NonLocalFormFactorCache>& caches,
    double op_prefactor,
    const NonlocalOperatorDumpCallback& dump_operator,
    const NonlocalMatvecDumpCallback& dump_matvec
) {
  if (caches.size() != pseudos.size()) {
    throw std::invalid_argument("build_nonlocal_matvec_ops_multi_species: cache/pseudo size mismatch");
  }
  if (kpoint_pw_mappings.size() != kpoints_frac.size()) {
    throw std::invalid_argument("build_nonlocal_matvec_ops_multi_species: k-point mapping size mismatch");
  }

  std::vector<NonlocalMatvecOp> ops(kpoints_frac.size());
  for (std::size_t ik = 0; ik < kpoints_frac.size(); ++ik) {
    const auto pw_k = build_kpoint_pw_basis(pw, kpoint_pw_mappings[ik]);
    auto op_data = build_nonlocal_hamiltonian_operator_data_multi_species(
        pw_k,
        pseudos,
        atom_species,
        atom_frac_positions,
        kpoints_frac[ik],
        caches);
    op_data.prefactor = op_prefactor;
    if (dump_operator) {
      dump_operator(static_cast<int>(ik), pw_k, kpoints_frac[ik], op_data);
    }

    auto op_data_ptr = std::make_shared<NonLocalHamiltonianOperatorData>(std::move(op_data));
    auto matvec_dump_call_count = std::make_shared<std::atomic<int>>(0);
    ops[ik] = [op_data_ptr, matvec_dump_call_count, dump_matvec, ik](
        const Complex* x_col_major,
        Complex* hx_col_major,
        int n_pw,
        int n_vec
    ) {
      apply_nonlocal_hamiltonian_operator(*op_data_ptr, x_col_major, hx_col_major, n_pw, n_vec);
      if (dump_matvec) {
        const int call_index = matvec_dump_call_count->fetch_add(1) + 1;
        dump_matvec(
            static_cast<int>(ik),
            call_index,
            *op_data_ptr,
            x_col_major,
            hx_col_major,
            n_pw,
            n_vec);
      }
    };
  }
  return ops;
}

} // namespace materialdft
