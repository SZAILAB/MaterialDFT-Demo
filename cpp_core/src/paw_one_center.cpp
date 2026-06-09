#include "paw_one_center.h"
#include "module_py_utils.h"
#include "fft3d.h"
#include "lda_xc_kernel.h"
#include "potential.h"
#include "pw_index.h"
#include "symmetry.h"
#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#ifdef MaterialDFT_HAS_LIBXC
#include <xc.h>
#endif
namespace py = pybind11;
using namespace pybind11::literals;
namespace materialdft {
namespace {
std::string trim_ascii_local(std::string value) {
  auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
  while (!value.empty() && is_space(static_cast<unsigned char>(value.front()))) value.erase(value.begin());
  while (!value.empty() && is_space(static_cast<unsigned char>(value.back()))) value.pop_back();
  return value;
}
std::string to_ascii_upper_local(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return value;
}
std::optional<int> atomic_number_from_symbol(const std::string& symbol_raw) {
  if (symbol_raw.empty()) {
    return std::nullopt;
  }
  const std::string symbol = to_ascii_upper_local(trim_ascii_local(symbol_raw));
  static const std::vector<std::string> kPeriodicTable = {"H","HE","LI","BE","B","C","N","O","F","NE","NA","MG","AL","SI","P","S","CL","AR","K","CA","SC","TI","V","CR","MN","FE","CO","NI","CU","ZN","GA","GE","AS","SE","BR","KR","RB","SR","Y","ZR","NB","MO","TC","RU","RH","PD","AG","CD","IN","SN","SB","TE","I","XE","CS","BA","LA","CE","PR","ND","PM","SM","EU","GD","TB","DY","HO","ER","TM","YB","LU","HF","TA","W","RE","OS","IR","PT","AU","HG","TL","PB","BI","PO","AT","RN","FR","RA","AC","TH","PA","U","NP","PU","AM","CM","BK","CF","ES","FM","MD","NO","LR","RF","DB","SG","BH","HS","MT","DS","RG","CN","NH","FL","MC","LV","TS","OG"};
  for (std::size_t i = 0; i < kPeriodicTable.size(); ++i) {
    if (kPeriodicTable[i] == symbol) return static_cast<int>(i + 1);
  }
  return std::nullopt;
}

double env_double_or_default(const char* name, double default_value) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') {
    return default_value;
  }
  char* end = nullptr;
  const double value = std::strtod(raw, &end);
  if (end == raw || !std::isfinite(value)) {
    return default_value;
  }
  return value;
}

std::string env_upper_or_default(const char* name, const char* default_value) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') {
    return std::string(default_value);
  }
  return to_ascii_upper_local(trim_ascii_local(raw));
}

struct SmoothPbeGgaGuardPolicy {
  std::string rho_mode = "MAX0";
  std::string guard_mode = "NONE";
  double rho_guard = 0.0;
  double sigma_guard = 0.0;
};

SmoothPbeGgaGuardPolicy smooth_pbe_gga_guard_policy_from_env() {
  SmoothPbeGgaGuardPolicy policy;
  policy.rho_mode = env_upper_or_default("MaterialDFT_SMOOTH_PBE_RHO_MODE", "MAX0");
  policy.guard_mode = env_upper_or_default("MaterialDFT_SMOOTH_PBE_GUARD_MODE", "NONE");
  policy.rho_guard = std::max(0.0, env_double_or_default("MaterialDFT_SMOOTH_PBE_RHO_GUARD", 0.0));
  policy.sigma_guard = std::max(0.0, env_double_or_default("MaterialDFT_SMOOTH_PBE_SIGMA_GUARD", 0.0));
  if (policy.rho_mode != "MAX0" && policy.rho_mode != "ABS") {
    policy.rho_mode = "MAX0";
  }
  if (policy.guard_mode != "NONE" && policy.guard_mode != "VSIGMA" && policy.guard_mode != "DENSITY") {
    policy.guard_mode = "NONE";
  }
  return policy;
}
} // namespace
std::vector<double> resample_by_index_linear(const std::vector<double>& src, std::size_t target_size) {
  if (target_size == 0) {
    throw std::invalid_argument("resample_by_index_linear: target_size must be positive");
  }
  if (src.empty()) {
    return std::vector<double>(target_size, 0.0);
  }
  if (src.size() == target_size) {
    return src;
  }
  if (target_size == 1) {
    return std::vector<double>{src.front()};
  }
  if (src.size() == 1) {
    return std::vector<double>(target_size, src.front());
  }

  const double src_last = static_cast<double>(src.size() - 1);
  const double dst_last = static_cast<double>(target_size - 1);
  std::vector<double> out(target_size, 0.0);
  for (std::size_t i = 0; i < target_size; ++i) {
    const double x = src_last * static_cast<double>(i) / dst_last;
    const auto lo = static_cast<std::size_t>(std::floor(x));
    const auto hi = std::min(lo + 1, src.size() - 1);
    const double t = x - static_cast<double>(lo);
    out[i] = (1.0 - t) * src[lo] + t * src[hi];
  }
  return out;
}

std::vector<std::vector<double>> parse_paw_qij_matrix_for_projectors(
    const materialdft::PotcarDataset& ds,
    int n_projectors
) {
  return materialdft::build_potcar_augmentation_qij_same_l(ds, n_projectors);
}

double matrix_symmetry_max_abs(const std::vector<std::vector<double>>& m) {
  const int n = static_cast<int>(m.size());
  double max_abs = 0.0;
  for (int i = 0; i < n; ++i) {
    if (static_cast<int>(m[static_cast<std::size_t>(i)].size()) != n) {
      throw std::invalid_argument("matrix_symmetry_max_abs: matrix must be square");
    }
    for (int j = i + 1; j < n; ++j) {
      max_abs = std::max(
          max_abs,
          std::abs(
              m[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
              - m[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]));
    }
  }
  return max_abs;
}

std::vector<std::vector<int>> build_species_atom_indices(
    const std::vector<int>& atom_species,
    int n_species
) {
  if (n_species <= 0) {
    throw std::invalid_argument("build_species_atom_indices: n_species must be positive");
  }
  std::vector<std::vector<int>> out(static_cast<std::size_t>(n_species));
  for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || is >= n_species) {
      throw std::invalid_argument("build_species_atom_indices: species index out of range");
    }
    out[static_cast<std::size_t>(is)].push_back(static_cast<int>(ia));
  }
  return out;
}

std::vector<int> count_atoms_by_species(
    const std::vector<int>& atom_species,
    int n_species
) {
  if (n_species <= 0) {
    throw std::invalid_argument("count_atoms_by_species: n_species must be positive");
  }
  std::vector<int> counts(static_cast<std::size_t>(n_species), 0);
  for (int species : atom_species) {
    if (species < 0 || species >= n_species) {
      throw std::invalid_argument("count_atoms_by_species: species index out of range");
    }
    counts[static_cast<std::size_t>(species)] += 1;
  }
  return counts;
}

// Formula: delta = d - round(d)
// Example input: d=1.7
// Example output: delta=-0.3
double fractional_min_image_delta(double d) {
  return d - std::round(d);
}

// Formula: I_seg = 0.5 * (y_left + y_right) * dx
// Example input: y_left=2.0, y_right=4.0, dx=0.5
// Example output: I_seg=1.5
double trapezoid_segment_contribution(
    double y_left,
    double y_right,
    double dx
) {
  return 0.5 * (y_left + y_right) * dx;
}

// Formula: dV_sph = 4*pi*r^2
// Example input: r=2.0 bohr
// Example output: dV_sph=50.2654824574
double radial_shell_measure_4pi_r2(double r_bohr) {
  return 4.0 * materialdft::PI * r_bohr * r_bohr;
}

// Formula: weighted(r) = 4*pi*r^2*f(r)
// Example input: r=2.0 bohr, f(r)=0.25
// Example output: weighted(r)=12.5663706144
double radial_weighted_value_4pi_r2(double r_bohr, double f_r) {
  return radial_shell_measure_4pi_r2(r_bohr) * f_r;
}

// Formula: p = a * b
// Example input: a=3.0, b=-2.0
// Example output: p=-6.0
double pair_product(double a, double b) {
  return a * b;
}

// Formula: r_safe = max(1e-8, r)
// Example input: r=0.0
// Example output: r_safe=1e-8
double safe_radius_for_division(double r_bohr) {
  return std::max(1e-8, r_bohr);
}

// Formula: inv_r = 1 / max(1e-8, r)
// Example input: r=2.0 bohr
// Example output: inv_r=0.5 bohr^-1
double safe_inverse_radius(double r_bohr) {
  return 1.0 / safe_radius_for_division(r_bohr);
}

// Formula: E_nuc = -Z * I, where I = int 4*pi*r^2*(rho(r)/r) dr
// Example input: Z=4.0, I=0.125
// Example output: E_nuc=-0.5 Ha
double nuclear_attraction_from_charge_integral(
    double z_nuclear,
    double integral_rho_over_r_ha
) {
  return -z_nuclear * integral_rho_over_r_ha;
}

// Formula: rho(r) = u_contract / (4*pi*r^2)
// Example input: u_contract=2.0, r=1.0 bohr
// Example output: rho(r)=0.1591549431
double spherical_density_from_u_contract(double u_contract, double r_bohr) {
  return u_contract / radial_shell_measure_4pi_r2(safe_radius_for_division(r_bohr));
}

// Formula: u_pair = coeff * phi_i * phi_j
// Example input: coeff=0.5, phi_i=2.0, phi_j=3.0
// Example output: u_pair=3.0
double partial_wave_density_pair_contribution(
    double coeff,
    double phi_i,
    double phi_j
) {
  return coeff * phi_i * phi_j;
}

// Formula: l_term = l * (l + 1)
// Example input: l=2
// Example output: l_term=6
double angular_l_l_plus_1(int l) {
  return static_cast<double>(l * (l + 1));
}

// Formula: t(r) = 0.5 * (du_i/dr * du_j/dr + l(l+1) * u_i * u_j / r^2)
// Example input: du_i/dr=1.0, du_j/dr=2.0, l_term=2.0, u_i=3.0, u_j=4.0, r=2.0
// Example output: t(r)=2.5
double kinetic_integrand_value(
    double dphi_i,
    double dphi_j,
    double l_term,
    double phi_i,
    double phi_j,
    double r_bohr
) {
  const double rr = safe_radius_for_division(r_bohr);
  return 0.5 * (dphi_i * dphi_j + l_term * phi_i * phi_j / (rr * rr));
}

// Formula: f_q(r) = 4*pi*r^2*rho(r)
// Example input: r=2.0 bohr, rho=0.5
// Example output: f_q(r)=25.1327412287
double hartree_enclosed_charge_integrand(double r_bohr, double rho_r) {
  return radial_weighted_value_4pi_r2(r_bohr, rho_r);
}

// Formula: f_s(r) = 4*pi*r*rho(r)
// Example input: r=2.0 bohr, rho=0.5
// Example output: f_s(r)=12.5663706144
double hartree_tail_integrand(double r_bohr, double rho_r) {
  return 4.0 * materialdft::PI * r_bohr * rho_r;
}

// Formula: V_H(r) = Q(r)/r + S(r)
// Example input: Q=2.0, r=4.0 bohr, S=0.25
// Example output: V_H(r)=0.75 Ha
double hartree_potential_from_prefix_suffix(
    double q_prefix,
    double r_bohr,
    double s_suffix
) {
  return q_prefix / safe_radius_for_division(r_bohr) + s_suffix;
}

// Formula: e_H(r) = 0.5 * 4*pi*r^2 * rho(r) * V_H(r)
// Example input: r=2.0 bohr, rho=0.25, V_H=1.5
// Example output: e_H(r)=3.7699111843
double hartree_energy_integrand_value(
    double r_bohr,
    double rho_r,
    double v_h_r
) {
  return 0.5 * radial_weighted_value_4pi_r2(r_bohr, rho_r) * v_h_r;
}

// Formula: v_ij(r) = scale * V(r) * phi_i(r) * phi_j(r)
// Example input: scale=0.2, V=3.0, phi_i=2.0, phi_j=5.0
// Example output: v_ij(r)=6.0
double potential_matrix_integrand_value(
    double degeneracy_scale,
    double v_r,
    double phi_i,
    double phi_j
) {
  return degeneracy_scale * v_r * phi_i * phi_j;
}

// Formula: c_ij = a_ij * b_ij
// Example input: a_ij=1.5, b_ij=-4.0
// Example output: c_ij=-6.0
double matrix_contraction_term(double a_ij, double b_ij) {
  return a_ij * b_ij;
}

// Formula: d_forward = (y1 - y0) / (x1 - x0)
// Example input: y1=4.0, y0=1.0, dx=1.5
// Example output: d_forward=2.0
double finite_difference_forward(double y1, double y0, double dx) {
  return (y1 - y0) / dx;
}

// Formula: d_central = (y_{i+1} - y_{i-1}) / (x_{i+1} - x_{i-1})
// Example input: y_next=5.0, y_prev=1.0, dx_span=2.0
// Example output: d_central=2.0
double finite_difference_central(double y_next, double y_prev, double dx_span) {
  return (y_next - y_prev) / dx_span;
}

// Formula: y_clipped = max(0, y)
// Example input: y=-0.7
// Example output: y_clipped=0.0
double clip_to_nonnegative(double value) {
  return std::max(0.0, value);
}

// Formula: sigma = |grad rho|^2 ; for spherical 1D radial grid, sigma=(drho/dr)^2
// Example input: drho_dr=-3.0
// Example output: sigma=9.0
double gga_sigma_from_radial_gradient(double drho_dr) {
  return drho_dr * drho_dr;
}

// Formula: e_xc_integrand = rho * eps_xc
// Example input: rho=0.4, eps_xc=-0.5
// Example output: e_xc_integrand=-0.2
double xc_energy_integrand_value(double rho, double eps_xc) {
  return rho * eps_xc;
}

double trapezoid_integral(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const char* context
) {
  if (x.size() != y.size()) {
    throw std::invalid_argument(std::string(context) + ": x/y size mismatch");
  }
  if (x.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": need at least two points");
  }
  double sum = 0.0;
  for (std::size_t i = 0; i + 1 < x.size(); ++i) {
    const double dx = x[i + 1] - x[i];
    if (dx < 0.0) {
      throw std::invalid_argument(std::string(context) + ": x must be non-decreasing");
    }
    sum += trapezoid_segment_contribution(y[i], y[i + 1], dx);
  }
  return sum;
}

bool is_nearly_log_radial_grid(const std::vector<double>& r_bohr, double* mean_dlog_out) {
  if (r_bohr.size() < 3 || r_bohr.front() <= 0.0) {
    return false;
  }
  double mean_dlog = 0.0;
  for (std::size_t i = 0; i + 1 < r_bohr.size(); ++i) {
    if (r_bohr[i + 1] <= r_bohr[i] || r_bohr[i + 1] <= 0.0) {
      return false;
    }
    mean_dlog += std::log(r_bohr[i + 1]) - std::log(r_bohr[i]);
  }
  mean_dlog /= static_cast<double>(r_bohr.size() - 1);
  if (mean_dlog <= 0.0 || !std::isfinite(mean_dlog)) {
    return false;
  }
  double max_dev = 0.0;
  for (std::size_t i = 0; i + 1 < r_bohr.size(); ++i) {
    const double dlog = std::log(r_bohr[i + 1]) - std::log(r_bohr[i]);
    max_dev = std::max(max_dev, std::abs(dlog - mean_dlog));
  }
  const double tolerance = std::max(1e-12, 1e-7 * mean_dlog);
  if (max_dev > tolerance) {
    return false;
  }
  if (mean_dlog_out != nullptr) {
    *mean_dlog_out = mean_dlog;
  }
  return true;
}

double radial_grid_dr_integral(
    const std::vector<double>& r_bohr,
    const std::vector<double>& f_r,
    const char* context
) {
  if (r_bohr.size() != f_r.size()) {
    throw std::invalid_argument(std::string(context) + ": r/f size mismatch");
  }
  if (r_bohr.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": need at least two points");
  }
  double mean_dlog = 0.0;
  if (!is_nearly_log_radial_grid(r_bohr, &mean_dlog)) {
    return trapezoid_integral(r_bohr, f_r, context);
  }
  // POTCAR PAW one-center arrays are stored on a logarithmic radial grid.
  // Integrate dr moments in x=log(r), where dr = r dx.
  double sum = 0.0;
  for (std::size_t i = 0; i + 1 < r_bohr.size(); ++i) {
    sum += trapezoid_segment_contribution(
        f_r[i] * r_bohr[i],
        f_r[i + 1] * r_bohr[i + 1],
        mean_dlog);
  }
  return sum;
}

double radial_grid_dr_integral_log_simpson(
    const std::vector<double>& r_bohr,
    const std::vector<double>& f_r,
    const char* context
) {
  if (r_bohr.size() != f_r.size()) {
    throw std::invalid_argument(std::string(context) + ": r/f size mismatch");
  }
  if (r_bohr.size() < 3) {
    return radial_grid_dr_integral(r_bohr, f_r, context);
  }
  double mean_dlog = 0.0;
  if (!is_nearly_log_radial_grid(r_bohr, &mean_dlog)) {
    return radial_grid_dr_integral(r_bohr, f_r, context);
  }
  double sum = 0.0;
  for (int k = static_cast<int>(r_bohr.size()) - 1; k >= 2; k -= 2) {
    sum += mean_dlog / 3.0
        * (f_r[static_cast<std::size_t>(k)] * r_bohr[static_cast<std::size_t>(k)]
           + 4.0 * f_r[static_cast<std::size_t>(k - 1)] * r_bohr[static_cast<std::size_t>(k - 1)]
           + f_r[static_cast<std::size_t>(k - 2)] * r_bohr[static_cast<std::size_t>(k - 2)]);
  }
  return sum;
}

std::string qij_l0_radial_quadrature_mode_name(QijL0RadialQuadratureMode mode) {
  switch (mode) {
    case QijL0RadialQuadratureMode::LogTrapezoid:
      return "log_trapezoid";
    case QijL0RadialQuadratureMode::LogRabSum:
      return "log_rab_sum";
    case QijL0RadialQuadratureMode::LogRabSimpson:
      return "log_rab_simpson";
  }
  return "log_trapezoid";
}

QijL0RadialQuadratureMode qij_l0_radial_quadrature_mode_from_env() {
  const char* raw = std::getenv("MaterialDFT_PAW_QIJ_L0_QUADRATURE");
  if (raw == nullptr || raw[0] == '\0') {
    return QijL0RadialQuadratureMode::LogRabSimpson;
  }
  std::string mode(raw);
  std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  if (mode == "log_rab_sum" || mode == "rab_sum" || mode == "sum") {
    return QijL0RadialQuadratureMode::LogRabSum;
  }
  if (mode == "log_rab_simpson" || mode == "rab_simpson" || mode == "simpson") {
    return QijL0RadialQuadratureMode::LogRabSimpson;
  }
  return QijL0RadialQuadratureMode::LogTrapezoid;
}

double simpson_integral_uniform_grid_with_trapezoid_tail(
    const std::vector<double>& y,
    double h,
    const char* context
) {
  if (y.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": need at least two points");
  }
  if (h <= 0.0 || !std::isfinite(h)) {
    throw std::invalid_argument(std::string(context) + ": invalid grid spacing");
  }
  const int n = static_cast<int>(y.size());
  const int intervals = n - 1;
  if (intervals < 2) {
    return trapezoid_segment_contribution(y.front(), y.back(), h);
  }
  int simpson_intervals = intervals;
  bool use_tail = false;
  if ((simpson_intervals & 1) != 0) {
    simpson_intervals -= 1;
    use_tail = true;
  }
  double sum = y[0] + y[static_cast<std::size_t>(simpson_intervals)];
  for (int i = 1; i < simpson_intervals; ++i) {
    sum += ((i & 1) != 0 ? 4.0 : 2.0) * y[static_cast<std::size_t>(i)];
  }
  double integral = (h / 3.0) * sum;
  if (use_tail) {
    integral += trapezoid_segment_contribution(
        y[static_cast<std::size_t>(simpson_intervals)],
        y[static_cast<std::size_t>(simpson_intervals + 1)],
        h);
  }
  return integral;
}

double qij_l0_radial_grid_dr_integral(
    const std::vector<double>& r_bohr,
    const std::vector<double>& f_r,
    QijL0RadialQuadratureMode mode,
    const char* context
) {
  if (r_bohr.size() != f_r.size()) {
    throw std::invalid_argument(std::string(context) + ": r/f size mismatch");
  }
  if (r_bohr.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": need at least two points");
  }
  double mean_dlog = 0.0;
  if (!is_nearly_log_radial_grid(r_bohr, &mean_dlog)) {
    return trapezoid_integral(r_bohr, f_r, context);
  }
  if (mode == QijL0RadialQuadratureMode::LogTrapezoid) {
    return radial_grid_dr_integral(r_bohr, f_r, context);
  }
  std::vector<double> rab_weighted(f_r.size(), 0.0);
  for (std::size_t i = 0; i < f_r.size(); ++i) {
    rab_weighted[i] = f_r[i] * r_bohr[i];
  }
  if (mode == QijL0RadialQuadratureMode::LogRabSum) {
    double sum = 0.0;
    for (double value : rab_weighted) {
      sum += value * mean_dlog;
    }
    return sum;
  }
  return simpson_integral_uniform_grid_with_trapezoid_tail(
      rab_weighted,
      mean_dlog,
      context);
}

double radial_integral_4pi(
    const std::vector<double>& r_bohr,
    const std::vector<double>& f_r,
    const char* context
) {
  if (r_bohr.size() != f_r.size()) {
    throw std::invalid_argument(std::string(context) + ": r/f size mismatch");
  }
  std::vector<double> weighted(r_bohr.size(), 0.0);
  for (std::size_t i = 0; i < r_bohr.size(); ++i) {
    weighted[i] = radial_weighted_value_4pi_r2(r_bohr[i], f_r[i]);
  }
  return qij_l0_radial_grid_dr_integral(
      r_bohr,
      weighted,
      QijL0RadialQuadratureMode::LogRabSimpson,
      context);
}

double radial_integral_4pi_product(
    const std::vector<double>& r_bohr,
    const std::vector<double>& a_r,
    const std::vector<double>& b_r,
    const char* context
) {
  if (r_bohr.size() != a_r.size() || r_bohr.size() != b_r.size()) {
    throw std::invalid_argument(std::string(context) + ": size mismatch");
  }
  std::vector<double> prod(r_bohr.size(), 0.0);
  for (std::size_t i = 0; i < r_bohr.size(); ++i) {
    prod[i] = pair_product(a_r[i], b_r[i]);
  }
  return radial_integral_4pi(r_bohr, prod, context);
}

std::vector<double> cumulative_radial_grid_dr_integral(
    const std::vector<double>& r_bohr,
    const std::vector<double>& f_r,
    bool suffix,
    const char* context
) {
  if (r_bohr.size() != f_r.size()) {
    throw std::invalid_argument(std::string(context) + ": r/f size mismatch");
  }
  if (r_bohr.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": need at least two points");
  }
  const int n = static_cast<int>(r_bohr.size());
  std::vector<double> out(r_bohr.size(), 0.0);
  double mean_dlog = 0.0;
  const bool log_grid = is_nearly_log_radial_grid(r_bohr, &mean_dlog);
  auto segment = [&](int lo, int hi) {
    const double dr = r_bohr[static_cast<std::size_t>(hi)] - r_bohr[static_cast<std::size_t>(lo)];
    if (dr < 0.0) {
      throw std::invalid_argument(std::string(context) + ": radial grid must be non-decreasing");
    }
    if (log_grid) {
      return trapezoid_segment_contribution(
          f_r[static_cast<std::size_t>(lo)] * r_bohr[static_cast<std::size_t>(lo)],
          f_r[static_cast<std::size_t>(hi)] * r_bohr[static_cast<std::size_t>(hi)],
          mean_dlog);
    }
    return trapezoid_segment_contribution(
        f_r[static_cast<std::size_t>(lo)],
        f_r[static_cast<std::size_t>(hi)],
        dr);
  };
  if (suffix) {
    for (int i = n - 2; i >= 0; --i) {
      out[static_cast<std::size_t>(i)] =
          out[static_cast<std::size_t>(i + 1)] + segment(i, i + 1);
    }
  } else {
    for (int i = 1; i < n; ++i) {
      out[static_cast<std::size_t>(i)] =
          out[static_cast<std::size_t>(i - 1)] + segment(i - 1, i);
    }
  }
  return out;
}

std::vector<double> cumulative_log_grid_simpson_dr_integral(
    const std::vector<double>& r,
    const std::vector<double>& f_r,
    bool suffix,
    const char* context
) {
  if (r.size() != f_r.size()) {
    throw std::invalid_argument(std::string(context) + ": r/f size mismatch");
  }
  if (r.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": need at least two points");
  }
  double h = 0.0;
  if (!is_nearly_log_radial_grid(r, &h)) {
    return cumulative_radial_grid_dr_integral(r, f_r, suffix, context);
  }

  auto cumulative_from_start = [h](const std::vector<double>& y) {
    const int n = static_cast<int>(y.size());
    std::vector<double> out(y.size(), 0.0);
    const double h3 = h / 3.0;
    for (int l = 2; l < n; l += 2) {
      out[static_cast<std::size_t>(l)] =
          out[static_cast<std::size_t>(l - 2)]
          + h3 * (y[static_cast<std::size_t>(l - 2)]
                  + 4.0 * y[static_cast<std::size_t>(l - 1)]
                  + y[static_cast<std::size_t>(l)]);
      out[static_cast<std::size_t>(l - 1)] =
          out[static_cast<std::size_t>(l - 2)]
          + h3 * (1.25 * y[static_cast<std::size_t>(l - 2)]
                  + 2.0 * y[static_cast<std::size_t>(l - 1)]
                  - 0.25 * y[static_cast<std::size_t>(l)]);
    }
    if (n % 2 == 0 && n >= 3) {
      out[static_cast<std::size_t>(n - 1)] =
          out[static_cast<std::size_t>(n - 3)]
          + h3 * (y[static_cast<std::size_t>(n - 3)]
                  + 4.0 * y[static_cast<std::size_t>(n - 2)]
                  + y[static_cast<std::size_t>(n - 1)]);
    }
    return out;
  };

  std::vector<double> y(r.size(), 0.0);
  for (std::size_t i = 0; i < r.size(); ++i) {
    y[i] = f_r[i] * r[i];
  }
  if (!suffix) {
    return cumulative_from_start(y);
  }

  std::vector<double> y_rev(y.rbegin(), y.rend());
  const auto rev = cumulative_from_start(y_rev);
  std::vector<double> out(r.size(), 0.0);
  const int n = static_cast<int>(r.size());
  for (int i = 0; i < n; ++i) {
    out[static_cast<std::size_t>(i)] = rev[static_cast<std::size_t>(n - 1 - i)];
  }
  return out;
}

double nuclear_attraction_energy_spherical(
    const std::vector<double>& r_bohr,
    const std::vector<double>& rho_r,
    double z_nuclear,
    const char* context
) {
  if (r_bohr.size() != rho_r.size()) {
    throw std::invalid_argument(std::string(context) + ": r/rho size mismatch");
  }
  if (!std::isfinite(z_nuclear)) {
    throw std::invalid_argument(std::string(context) + ": non-finite z_nuclear");
  }
  if (std::abs(z_nuclear) <= 1e-14) {
    return 0.0;
  }
  std::vector<double> integrand(r_bohr.size(), 0.0);
  for (std::size_t i = 0; i < r_bohr.size(); ++i) {
    integrand[i] = rho_r[i] * safe_inverse_radius(r_bohr[i]);
  }
  const double integral = radial_integral_4pi(r_bohr, integrand, context);
  return nuclear_attraction_from_charge_integral(z_nuclear, integral);
}

double local_potential_energy_spherical(
    const std::vector<double>& r_bohr,
    const std::vector<double>& rho_r,
    const std::vector<double>& v_local_r_ha,
    const char* context
) {
  return radial_integral_4pi_product(r_bohr, rho_r, v_local_r_ha, context);
}

std::vector<std::vector<double>> make_zero_square_matrix(int n, const char* context) {
  if (n <= 0) {
    throw std::invalid_argument(std::string(context) + ": matrix size must be positive");
  }
  return std::vector<std::vector<double>>(
      static_cast<std::size_t>(n),
      std::vector<double>(static_cast<std::size_t>(n), 0.0));
}

double contraction_ij(
    const std::vector<std::vector<double>>& rho_ij,
    const std::vector<std::vector<double>>& m_ij,
    const char* context
) {
  const int n = static_cast<int>(rho_ij.size());
  if (n <= 0 || static_cast<int>(m_ij.size()) != n) {
    throw std::invalid_argument(std::string(context) + ": matrix size mismatch");
  }
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    if (static_cast<int>(rho_ij[static_cast<std::size_t>(i)].size()) != n
        || static_cast<int>(m_ij[static_cast<std::size_t>(i)].size()) != n) {
      throw std::invalid_argument(std::string(context) + ": matrix must be square");
    }
    for (int j = 0; j < n; ++j) {
      sum += matrix_contraction_term(
          rho_ij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)],
          m_ij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]);
    }
  }
  return sum;
}

std::vector<double> radial_derivative_nonuniform(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const char* context
) {
  if (x.size() != y.size()) {
    throw std::invalid_argument(std::string(context) + ": x/y size mismatch");
  }
  if (x.size() < 2) {
    throw std::invalid_argument(std::string(context) + ": need at least two points");
  }
  const int n = static_cast<int>(x.size());
  std::vector<double> d(static_cast<std::size_t>(n), 0.0);
  const double dx0 = x[1] - x[0];
  if (dx0 <= 0.0) {
    throw std::invalid_argument(std::string(context) + ": radial grid must be strictly increasing");
  }
  d[0] = finite_difference_forward(y[1], y[0], dx0);
  for (int i = 1; i + 1 < n; ++i) {
    const double dx = x[static_cast<std::size_t>(i + 1)] - x[static_cast<std::size_t>(i - 1)];
    if (dx <= 0.0) {
      throw std::invalid_argument(std::string(context) + ": radial grid must be strictly increasing");
    }
    d[static_cast<std::size_t>(i)] = finite_difference_central(
        y[static_cast<std::size_t>(i + 1)],
        y[static_cast<std::size_t>(i - 1)],
        dx);
  }
  const double dxn = x[static_cast<std::size_t>(n - 1)] - x[static_cast<std::size_t>(n - 2)];
  if (dxn <= 0.0) {
    throw std::invalid_argument(std::string(context) + ": radial grid must be strictly increasing");
  }
  d[static_cast<std::size_t>(n - 1)] = finite_difference_forward(
      y[static_cast<std::size_t>(n - 1)],
      y[static_cast<std::size_t>(n - 2)],
      dxn);
  return d;
}

std::vector<double> clip_nonnegative_density(const std::vector<double>& rho) {
  std::vector<double> out(rho.size(), 0.0);
  for (std::size_t i = 0; i < rho.size(); ++i) {
    out[i] = clip_to_nonnegative(rho[i]);
  }
  return out;
}

std::vector<double> build_density_from_partial_waves(
    const std::vector<double>& r,
    const std::vector<std::vector<double>>& rho_ij,
    const std::vector<std::vector<double>>& waves,
    const std::vector<int>* l_values,
    int n_active
) {
  if (n_active <= 0 || n_active > static_cast<int>(waves.size())) {
    throw std::invalid_argument("build_density_from_partial_waves: invalid n_active");
  }
  if (static_cast<int>(rho_ij.size()) != n_active) {
    throw std::invalid_argument("build_density_from_partial_waves: rho_ij row mismatch");
  }
  const int nr = static_cast<int>(waves.front().size());
  if (static_cast<int>(r.size()) != nr) {
    throw std::invalid_argument("build_density_from_partial_waves: radial grid size mismatch");
  }
  if (nr < 2) {
    throw std::invalid_argument("build_density_from_partial_waves: radial size too small");
  }
  for (int i = 0; i < n_active; ++i) {
    if (static_cast<int>(rho_ij[static_cast<std::size_t>(i)].size()) != n_active) {
      throw std::invalid_argument("build_density_from_partial_waves: rho_ij must be square");
    }
    if (static_cast<int>(waves[static_cast<std::size_t>(i)].size()) != nr) {
      throw std::invalid_argument("build_density_from_partial_waves: wave radial size mismatch");
    }
  }
  if (l_values != nullptr && static_cast<int>(l_values->size()) < n_active) {
    throw std::invalid_argument("build_density_from_partial_waves: l table size mismatch");
  }
  std::vector<double> rho_r(static_cast<std::size_t>(nr), 0.0);
  for (int ir = 0; ir < nr; ++ir) {
    double u_contract = 0.0;
    for (int i = 0; i < n_active; ++i) {
      const double phi_i = waves[static_cast<std::size_t>(i)][static_cast<std::size_t>(ir)];
      int l_i = 0;
      if (l_values != nullptr) {
        l_i = (*l_values)[static_cast<std::size_t>(i)];
        if (l_i < 0) {
          throw std::invalid_argument("build_density_from_partial_waves: l must be non-negative");
        }
      }
      for (int j = 0; j < n_active; ++j) {
        if (l_values != nullptr) {
          const int l_j = (*l_values)[static_cast<std::size_t>(j)];
          if (l_j < 0) {
            throw std::invalid_argument("build_density_from_partial_waves: l must be non-negative");
          }
          if (l_i != l_j) {
            continue;
          }
        }
        const double phi_j = waves[static_cast<std::size_t>(j)][static_cast<std::size_t>(ir)];
        const double coeff = rho_ij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        u_contract += partial_wave_density_pair_contribution(coeff, phi_i, phi_j);
      }
    }
    rho_r[static_cast<std::size_t>(ir)] =
        spherical_density_from_u_contract(u_contract, r[static_cast<std::size_t>(ir)]);
  }
  return rho_r;
}

std::vector<std::vector<double>> build_kinetic_matrix_from_partial_waves(
    const std::vector<double>& r,
    const std::vector<std::vector<double>>& waves,
    const std::vector<int>& l_values,
    int n_active
) {
  if (n_active <= 0 || n_active > static_cast<int>(waves.size())) {
    throw std::invalid_argument("build_kinetic_matrix_from_partial_waves: invalid n_active");
  }
  if (n_active > static_cast<int>(l_values.size())) {
    throw std::invalid_argument("build_kinetic_matrix_from_partial_waves: l table size mismatch");
  }
  auto out = make_zero_square_matrix(n_active, "build_kinetic_matrix_from_partial_waves");
  std::vector<std::vector<double>> dphi;
  dphi.reserve(static_cast<std::size_t>(n_active));
  for (int i = 0; i < n_active; ++i) {
    if (waves[static_cast<std::size_t>(i)].size() != r.size()) {
      throw std::invalid_argument("build_kinetic_matrix_from_partial_waves: wave radial size mismatch");
    }
    dphi.push_back(radial_derivative_nonuniform(
        r,
        waves[static_cast<std::size_t>(i)],
        "build_kinetic_matrix_from_partial_waves"));
  }
  std::vector<double> integrand(r.size(), 0.0);
  for (int i = 0; i < n_active; ++i) {
    const int l_i = l_values[static_cast<std::size_t>(i)];
    if (l_i < 0) {
      throw std::invalid_argument("build_kinetic_matrix_from_partial_waves: l must be non-negative");
    }
    for (int j = i; j < n_active; ++j) {
      const int l_j = l_values[static_cast<std::size_t>(j)];
      if (l_j < 0) {
        throw std::invalid_argument("build_kinetic_matrix_from_partial_waves: l must be non-negative");
      }
      if (l_i != l_j) {
        continue;
      }
      const double ll = angular_l_l_plus_1(l_i);
      for (std::size_t ir = 0; ir < r.size(); ++ir) {
        const double phi_i = waves[static_cast<std::size_t>(i)][ir];  // u_i(r)
        const double phi_j = waves[static_cast<std::size_t>(j)][ir];  // u_j(r)
        integrand[ir] = kinetic_integrand_value(
            dphi[static_cast<std::size_t>(i)][ir],
            dphi[static_cast<std::size_t>(j)][ir],
            ll,
            phi_i,
            phi_j,
            r[ir]);
      }
      const double tij = trapezoid_integral(
          r,
          integrand,
          "build_kinetic_matrix_from_partial_waves:integral");
      out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = tij;
      out[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = tij;
    }
  }
  return out;
}

std::vector<double> hartree_potential_spherical(
    const std::vector<double>& r,
    const std::vector<double>& rho
) {
  if (r.size() != rho.size()) {
    throw std::invalid_argument("hartree_potential_spherical: size mismatch");
  }
  if (r.size() < 2) {
    throw std::invalid_argument("hartree_potential_spherical: need at least two points");
  }
  const int n = static_cast<int>(r.size());
  std::vector<double> f_q(static_cast<std::size_t>(n), 0.0);
  std::vector<double> f_s(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    const double ri = r[static_cast<std::size_t>(i)];
    f_q[static_cast<std::size_t>(i)] =
        hartree_enclosed_charge_integrand(ri, rho[static_cast<std::size_t>(i)]);
    f_s[static_cast<std::size_t>(i)] =
        hartree_tail_integrand(ri, rho[static_cast<std::size_t>(i)]);
  }
  const auto q_prefix = cumulative_radial_grid_dr_integral(
      r,
      f_q,
      false,
      "hartree_potential_spherical:q_prefix");
  const auto s_suffix = cumulative_radial_grid_dr_integral(
      r,
      f_s,
      true,
      "hartree_potential_spherical:s_suffix");
  std::vector<double> v_h(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    const double ri = r[static_cast<std::size_t>(i)];
    if (ri > 1e-8) {
      v_h[static_cast<std::size_t>(i)] =
          hartree_potential_from_prefix_suffix(
              q_prefix[static_cast<std::size_t>(i)],
              ri,
              s_suffix[static_cast<std::size_t>(i)]);
    } else if (n > 1) {
      v_h[static_cast<std::size_t>(i)] =
          hartree_potential_from_prefix_suffix(
              q_prefix[1],
              r[1],
              s_suffix[static_cast<std::size_t>(i)]);
    } else {
      v_h[static_cast<std::size_t>(i)] = s_suffix[static_cast<std::size_t>(i)];
    }
  }
  return v_h;
}

double hartree_energy_spherical(
    const std::vector<double>& r,
    const std::vector<double>& rho
) {
  if (r.size() != rho.size()) {
    throw std::invalid_argument("hartree_energy_spherical: size mismatch");
  }
  if (r.size() < 2) {
    throw std::invalid_argument("hartree_energy_spherical: need at least two points");
  }
  const int n = static_cast<int>(r.size());
  const auto v_h = hartree_potential_spherical(r, rho);
  std::vector<double> integrand(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    const double ri = r[static_cast<std::size_t>(i)];
    integrand[static_cast<std::size_t>(i)] =
        hartree_energy_integrand_value(
            ri,
            rho[static_cast<std::size_t>(i)],
            v_h[static_cast<std::size_t>(i)]);
  }
  return qij_l0_radial_grid_dr_integral(
      r,
      integrand,
      QijL0RadialQuadratureMode::LogRabSimpson,
      "hartree_energy_spherical:integral");
}

std::vector<std::vector<double>> build_potential_matrix_from_partial_waves(
    const std::vector<double>& r,
    const std::vector<double>& v_r,
    const std::vector<std::vector<double>>& waves,
    const std::vector<int>& l_values,
    int n_active,
    const char* context
) {
  if (static_cast<int>(v_r.size()) != static_cast<int>(r.size())) {
    throw std::invalid_argument(std::string(context) + ": radial potential size mismatch");
  }
  if (n_active <= 0 || n_active > static_cast<int>(waves.size())) {
    throw std::invalid_argument(std::string(context) + ": invalid n_active");
  }
  if (n_active > static_cast<int>(l_values.size())) {
    throw std::invalid_argument(std::string(context) + ": l table size mismatch");
  }
  auto out = make_zero_square_matrix(n_active, context);
  std::vector<double> integrand(r.size(), 0.0);
  for (int i = 0; i < n_active; ++i) {
    if (waves[static_cast<std::size_t>(i)].size() != r.size()) {
      throw std::invalid_argument(std::string(context) + ": wave radial size mismatch");
    }
    const int l_i = l_values[static_cast<std::size_t>(i)];
    if (l_i < 0) {
      throw std::invalid_argument(std::string(context) + ": l must be non-negative");
    }
    for (int j = i; j < n_active; ++j) {
      if (waves[static_cast<std::size_t>(j)].size() != r.size()) {
        throw std::invalid_argument(std::string(context) + ": wave radial size mismatch");
      }
      const int l_j = l_values[static_cast<std::size_t>(j)];
      if (l_j < 0) {
        throw std::invalid_argument(std::string(context) + ": l must be non-negative");
      }
      if (l_i != l_j) {
        continue;
      }
      for (std::size_t ir = 0; ir < r.size(); ++ir) {
        integrand[ir] = potential_matrix_integrand_value(
            1.0,
            v_r[ir],
            waves[static_cast<std::size_t>(i)][ir],
            waves[static_cast<std::size_t>(j)][ir]);
      }
      const double vij = trapezoid_integral(r, integrand, context);
      out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = vij;
      out[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = vij;
    }
  }
  return out;
}

double contraction_flat_square_with_square(
    const std::vector<double>& flat_a,
    const std::vector<std::vector<double>>& b,
    int n,
    const char* context
) {
  if (n <= 0) {
    throw std::invalid_argument(std::string(context) + ": n must be positive");
  }
  if (static_cast<int>(flat_a.size()) < n * n || static_cast<int>(b.size()) < n) {
    throw std::invalid_argument(std::string(context) + ": matrix size mismatch");
  }
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    if (static_cast<int>(b[static_cast<std::size_t>(i)].size()) < n) {
      throw std::invalid_argument(std::string(context) + ": matrix row size mismatch");
    }
    for (int j = 0; j < n; ++j) {
      sum += flat_a[static_cast<std::size_t>(i * n + j)]
          * b[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
    }
  }
  return sum;
}

std::vector<double> evaluate_xc_eps_spherical(
    const std::vector<double>& r,
    const std::vector<double>& rho,
    const std::string& xc_functional
) {
  if (r.size() != rho.size()) {
    throw std::invalid_argument("evaluate_xc_eps_spherical: r/rho size mismatch");
  }
  const auto rho_pos = clip_nonnegative_density(rho);
  std::vector<double> eps_xc(r.size(), 0.0);
  if (xc_functional == "NONE") {
    return eps_xc;
  }

  if (xc_functional == "LDA") {
    const auto xc = materialdft::evaluate_lda_xc_unpolarized(rho_pos);
    if (xc.eps_xc_ha.size() != rho_pos.size()) {
      throw std::runtime_error("evaluate_xc_eps_spherical: unexpected LDA XC output size");
    }
    return xc.eps_xc_ha;
  }

  const bool gga_pbe_like = (xc_functional == "PBE" || xc_functional == "LIBXC" || xc_functional == "LI");
  if (gga_pbe_like || xc_functional == "PBESOL") {
#ifndef MaterialDFT_HAS_LIBXC
    throw std::runtime_error(
        "evaluate_xc_eps_spherical: Libxc support is disabled for GGA functional");
#else
    int x_id = -1;
    int c_id = -1;
    if (gga_pbe_like) {
      x_id = XC_GGA_X_PBE;
      c_id = XC_GGA_C_PBE;
    } else {
#ifdef XC_GGA_X_PBE_SOL
#ifdef XC_GGA_C_PBE_SOL
      x_id = XC_GGA_X_PBE_SOL;
      c_id = XC_GGA_C_PBE_SOL;
#else
      throw std::runtime_error(
          "evaluate_xc_eps_spherical: XC_GGA_C_PBE_SOL unavailable in Libxc headers");
#endif
#else
      throw std::runtime_error(
          "evaluate_xc_eps_spherical: XC_GGA_X_PBE_SOL unavailable in Libxc headers");
#endif
    }

    std::vector<double> rho_eval(rho_pos.size(), 0.0);
    for (std::size_t i = 0; i < rho_pos.size(); ++i) {
      // Mirror SCF path safeguards for low-density GGA calls.
      rho_eval[i] = std::max(1e-14, rho_pos[i]);
    }
    const auto drho_dr = radial_derivative_nonuniform(
        r,
        rho_eval,
        "evaluate_xc_eps_spherical:drho_dr");
    std::vector<double> sigma(r.size(), 0.0);
    for (std::size_t i = 0; i < r.size(); ++i) {
      sigma[i] = gga_sigma_from_radial_gradient(drho_dr[i]);
    }

    xc_func_type gga_x;
    xc_func_type gga_c;
    if (xc_func_init(&gga_x, x_id, XC_UNPOLARIZED) != 0) {
      throw std::runtime_error(
          "evaluate_xc_eps_spherical: failed to initialize GGA exchange functional");
    }
    if (xc_func_init(&gga_c, c_id, XC_UNPOLARIZED) != 0) {
      xc_func_end(&gga_x);
      throw std::runtime_error(
          "evaluate_xc_eps_spherical: failed to initialize GGA correlation functional");
    }

    std::vector<double> exc_x(r.size(), 0.0);
    std::vector<double> vrho_x(r.size(), 0.0);
    std::vector<double> vsigma_x(r.size(), 0.0);
    std::vector<double> exc_c(r.size(), 0.0);
    std::vector<double> vrho_c(r.size(), 0.0);
    std::vector<double> vsigma_c(r.size(), 0.0);
    const int n = static_cast<int>(r.size());
    xc_gga_exc_vxc(
        &gga_x,
        n,
        rho_eval.data(),
        sigma.data(),
        exc_x.data(),
        vrho_x.data(),
        vsigma_x.data());
    xc_gga_exc_vxc(
        &gga_c,
        n,
        rho_eval.data(),
        sigma.data(),
        exc_c.data(),
        vrho_c.data(),
        vsigma_c.data());
    xc_func_end(&gga_x);
    xc_func_end(&gga_c);

    for (std::size_t i = 0; i < r.size(); ++i) {
      eps_xc[i] = exc_x[i] + exc_c[i];
    }
    return eps_xc;
#endif
  }

  throw std::invalid_argument("evaluate_xc_eps_spherical: unsupported XC functional label");
}

double xc_energy_spherical(
    const std::vector<double>& r,
    const std::vector<double>& rho,
    const std::string& xc_functional
) {
  const auto rho_pos = clip_nonnegative_density(rho);
  const auto eps_xc = evaluate_xc_eps_spherical(r, rho_pos, xc_functional);
  if (eps_xc.size() != rho_pos.size()) {
    throw std::runtime_error("xc_energy_spherical: unexpected XC output size");
  }
  std::vector<double> integrand(r.size(), 0.0);
  for (std::size_t i = 0; i < r.size(); ++i) {
    integrand[i] = xc_energy_integrand_value(rho_pos[i], eps_xc[i]);
  }
  return radial_integral_4pi(r, integrand, "xc_energy_spherical:integral");
}

std::vector<std::vector<double>> build_reference_rho_ij(
    const std::vector<std::vector<double>>& onsite_ref_rho,
    int n_active
) {
  auto rho = make_zero_square_matrix(n_active, "build_reference_rho_ij");
  bool has_nonzero = false;
  const int n_rows = static_cast<int>(onsite_ref_rho.size());
  for (int i = 0; i < n_active; ++i) {
    if (i >= n_rows) {
      continue;
    }
    const int n_cols = static_cast<int>(onsite_ref_rho[static_cast<std::size_t>(i)].size());
    for (int j = 0; j < n_active; ++j) {
      if (j >= n_cols) {
        continue;
      }
      const double value = onsite_ref_rho[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      rho[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = value;
      has_nonzero = has_nonzero || (std::abs(value) > 1e-12);
    }
  }
  for (int i = 0; i < n_active; ++i) {
    for (int j = i + 1; j < n_active; ++j) {
      const double sym =
          0.5 * (
              rho[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
              + rho[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]);
      rho[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = sym;
      rho[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = sym;
    }
  }
  if (!has_nonzero) {
    for (int i = 0; i < n_active; ++i) {
      rho[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = 1.0;
    }
  }
  return rho;
}

std::vector<std::vector<double>> build_channel_l0_projector_rho_ij(
    const std::vector<std::vector<double>>& rho_ij,
    const std::vector<int>& projector_l,
    int n_active,
    const char* context
) {
  if (n_active <= 0) {
    throw std::invalid_argument(std::string(context) + ": invalid n_active");
  }
  if (static_cast<int>(rho_ij.size()) < n_active
      || static_cast<int>(projector_l.size()) < n_active) {
    throw std::invalid_argument(std::string(context) + ": input size mismatch");
  }
  auto out = make_zero_square_matrix(n_active, context);
  for (int i = 0; i < n_active; ++i) {
    if (static_cast<int>(rho_ij[static_cast<std::size_t>(i)].size()) < n_active) {
      throw std::invalid_argument(std::string(context) + ": rho matrix must be square");
    }
    const int l_i = projector_l[static_cast<std::size_t>(i)];
    if (l_i < 0) {
      throw std::invalid_argument(std::string(context) + ": projector l must be non-negative");
    }
    for (int j = 0; j < n_active; ++j) {
      const int l_j = projector_l[static_cast<std::size_t>(j)];
      if (l_j < 0) {
        throw std::invalid_argument(std::string(context) + ": projector l must be non-negative");
      }
      if (l_i != l_j) {
        continue;
      }
      out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          rho_ij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          * static_cast<double>(2 * l_i + 1);
    }
  }
  return out;
}

double vasp_one_center_core_xc_energy_ev(
    const std::vector<double>& r_raw,
    const std::vector<double>& core_raw_l0,
    bool include_gga,
    const char* context);

std::vector<int> build_channel_to_projector(const std::vector<int>& projector_l) {
  std::vector<int> out;
  for (std::size_t ip = 0; ip < projector_l.size(); ++ip) {
    const int l = projector_l[ip];
    if (l < 0) {
      throw std::invalid_argument("build_channel_to_projector: projector l must be non-negative");
    }
    const int multiplicity = 2 * l + 1;
    for (int m = 0; m < multiplicity; ++m) {
      out.push_back(static_cast<int>(ip));
    }
  }
  return out;
}

std::vector<int> build_channel_to_m(const std::vector<int>& projector_l) {
  std::vector<int> out;
  for (int l : projector_l) {
    if (l < 0) {
      throw std::invalid_argument("build_channel_to_m: projector l must be non-negative");
    }
    for (int m = -l; m <= l; ++m) {
      out.push_back(m);
    }
  }
  return out;
}

std::vector<int> allowed_multipole_l_values(int l_a, int l_b) {
  if (l_a < 0 || l_b < 0) {
    throw std::invalid_argument("allowed_multipole_l_values: l must be non-negative");
  }
  std::vector<int> out;
  for (int L = std::abs(l_a - l_b); L <= l_a + l_b; ++L) {
    if (((l_a + l_b + L) & 1) != 0) {
      continue;
    }
    out.push_back(L);
  }
  return out;
}

const std::pair<std::vector<double>, std::vector<double>>& gauss_legendre_nodes_weights_runtime(int n) {
  static std::vector<std::pair<std::vector<double>, std::vector<double>>> cache(65);
  if (n <= 0 || n >= static_cast<int>(cache.size())) {
    throw std::invalid_argument("gauss_legendre_nodes_weights_runtime: unsupported order");
  }
  auto& entry = cache[static_cast<std::size_t>(n)];
  if (!entry.first.empty()) {
    return entry;
  }
  entry.first.assign(static_cast<std::size_t>(n), 0.0);
  entry.second.assign(static_cast<std::size_t>(n), 0.0);
  const int m = (n + 1) / 2;
  for (int i = 0; i < m; ++i) {
    double z = std::cos(materialdft::PI * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
    for (int iter = 0; iter < 100; ++iter) {
      double p1 = 1.0;
      double p2 = 0.0;
      for (int j = 1; j <= n; ++j) {
        const double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * static_cast<double>(j) - 1.0) * z * p2
              - (static_cast<double>(j) - 1.0) * p3)
            / static_cast<double>(j);
      }
      const double pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
      const double z_next = z - p1 / pp;
      if (std::abs(z_next - z) <= 1e-15) {
        z = z_next;
        break;
      }
      z = z_next;
    }
    double p1 = 1.0;
    double p2 = 0.0;
    for (int j = 1; j <= n; ++j) {
      const double p3 = p2;
      p2 = p1;
      p1 = ((2.0 * static_cast<double>(j) - 1.0) * z * p2
            - (static_cast<double>(j) - 1.0) * p3)
          / static_cast<double>(j);
    }
    const double pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
    const double w = 2.0 / ((1.0 - z * z) * pp * pp);
    entry.first[static_cast<std::size_t>(i)] = -z;
    entry.first[static_cast<std::size_t>(n - 1 - i)] = z;
    entry.second[static_cast<std::size_t>(i)] = w;
    entry.second[static_cast<std::size_t>(n - 1 - i)] = w;
  }
  return entry;
}

double real_gaunt_coefficient_runtime(int l_a, int m_a, int l_b, int m_b, int L, int M) {
  const auto& nodes_weights = gauss_legendre_nodes_weights_runtime(48);
  const auto& mu_nodes = nodes_weights.first;
  const auto& mu_weights = nodes_weights.second;
  constexpr int NPHI = 192;
  const double dphi = materialdft::TWO_PI / static_cast<double>(NPHI);
  double sum = 0.0;
  for (std::size_t it = 0; it < mu_nodes.size(); ++it) {
    const double mu = mu_nodes[it];
    const double sin_theta = std::sqrt(std::max(0.0, 1.0 - mu * mu));
    for (int iphi = 0; iphi < NPHI; ++iphi) {
      const double phi = (static_cast<double>(iphi) + 0.5) * dphi;
      const materialdft::Vec3d rhat{
          sin_theta * std::cos(phi),
          sin_theta * std::sin(phi),
          mu};
      sum += mu_weights[it] * dphi
          * real_spherical_harmonic_runtime(l_a, m_a, rhat)
          * real_spherical_harmonic_runtime(l_b, m_b, rhat)
          * real_spherical_harmonic_runtime(L, M, rhat);
    }
  }
  return sum;
}

double spherical_bessel_x_times_derivative_runtime(int l, double x) {
  if (l < 0) {
    throw std::invalid_argument("spherical_bessel_x_times_derivative_runtime: invalid l");
  }
  return static_cast<double>(l) * materialdft::spherical_bessel_j(l, x)
      - x * materialdft::spherical_bessel_j(l + 1, x);
}

std::vector<double> spherical_bessel_j_zeros_runtime(int l, int n_roots) {
  if (l < 0 || n_roots <= 0) {
    throw std::invalid_argument("spherical_bessel_j_zeros_runtime: invalid arguments");
  }
  std::vector<double> roots;
  roots.reserve(static_cast<std::size_t>(n_roots));
  double x_prev = 1e-8;
  double y_prev = materialdft::spherical_bessel_j(l, x_prev);
  const double dx = 0.01;
  for (double x = x_prev + dx; x <= 128.0 && static_cast<int>(roots.size()) < n_roots; x += dx) {
    const double y = materialdft::spherical_bessel_j(l, x);
    if ((y_prev < 0.0 && y > 0.0) || (y_prev > 0.0 && y < 0.0)) {
      double lo = x - dx;
      double hi = x;
      double flo = y_prev;
      for (int iter = 0; iter < 80; ++iter) {
        const double mid = 0.5 * (lo + hi);
        const double fm = materialdft::spherical_bessel_j(l, mid);
        if (std::abs(fm) <= 1e-15 || 0.5 * (hi - lo) <= 1e-13) {
          lo = hi = mid;
          break;
        }
        if ((flo < 0.0 && fm > 0.0) || (flo > 0.0 && fm < 0.0)) {
          hi = mid;
        } else {
          lo = mid;
          flo = fm;
        }
      }
      roots.push_back(0.5 * (lo + hi));
    }
    x_prev = x;
    y_prev = y;
  }
  if (static_cast<int>(roots.size()) != n_roots) {
    throw std::runtime_error("spherical_bessel_j_zeros_runtime: insufficient roots found");
  }
  return roots;
}

struct BesselCompensationShapeParameters {
  int L = 0;
  double rc_bohr = 0.0;
  double x1 = 0.0;
  double x2 = 0.0;
  double a1 = 0.0;
  double a2 = 0.0;
};

double bessel_compensation_basis_moment(int L, double rc_bohr, double x_zero) {
  // Closed-form Bessel integral identity (Gradshteyn & Ryzhik 6.561.5,
  // also derivable from d/du [u^(L+2) j_{L+1}(u)] = u^(L+2) j_L(u)):
  //
  //   integral_0^a u^(L+2) j_L(u) du = a^(L+2) j_{L+1}(a)
  //
  // Substituting u = x_zero * r / rc_bohr with a = x_zero gives
  //
  //   integral_0^{rc_bohr} r^(L+2) j_L(x_zero r / rc_bohr) dr
  //     = rc_bohr^(L+3) / x_zero * j_{L+1}(x_zero).
  //
  // Compared to a Gauss-Legendre quadrature this is exact (up to the
  // accuracy of spherical_bessel_j) and avoids the radial loop.
  if (!(x_zero > 0.0)) {
    throw std::invalid_argument(
        "bessel_compensation_basis_moment: x_zero must be positive");
  }
  if (!(rc_bohr > 0.0)) {
    throw std::invalid_argument(
        "bessel_compensation_basis_moment: rc_bohr must be positive");
  }
  const double radial_scale = std::pow(rc_bohr, static_cast<double>(L + 3));
  return radial_scale / x_zero * materialdft::spherical_bessel_j(L + 1, x_zero);
}

BesselCompensationShapeParameters build_bessel_compensation_shape_parameters(
    int L,
    double rc_bohr
) {
  if (L < 0) {
    throw std::invalid_argument("build_bessel_compensation_shape_parameters: invalid L");
  }
  if (!(rc_bohr > 0.0) || !std::isfinite(rc_bohr)) {
    throw std::invalid_argument("build_bessel_compensation_shape_parameters: invalid rc_bohr");
  }
  const auto zeros = spherical_bessel_j_zeros_runtime(L, 2);
  const double x1 = zeros[0];
  const double x2 = zeros[1];

  // For roots x_i of j_L, the recurrence j'_L(x)=L j_L(x)/x-j_{L+1}(x)
  // gives x_i j'_L(x_i) = -x_i j_{L+1}(x_i). The pair below is therefore
  // in the nullspace of the cutoff-slope constraint, and the closed-form
  // Bessel moment fixes its normalization to unit multipole moment.
  const double j_next_x1 = materialdft::spherical_bessel_j(L + 1, x1);
  const double j_next_x2 = materialdft::spherical_bessel_j(L + 1, x2);
  const double rc_moment_scale =
      std::pow(rc_bohr, static_cast<double>(L + 3)) * (x2 * x2 - x1 * x1);
  const double a1_den = rc_moment_scale * j_next_x1;
  const double a2_den = rc_moment_scale * j_next_x2;
  if (a1_den == 0.0
      || a2_den == 0.0
      || !std::isfinite(a1_den)
      || !std::isfinite(a2_den)) {
    throw std::runtime_error("build_bessel_compensation_shape_parameters: singular constraint system");
  }
  const double a1 = x1 * x2 * x2 / a1_den;
  const double a2 = -x1 * x1 * x2 / a2_den;
  if (!std::isfinite(a1) || !std::isfinite(a2)) {
    throw std::runtime_error("build_bessel_compensation_shape_parameters: non-finite coefficients");
  }
  return BesselCompensationShapeParameters{
      L,
      rc_bohr,
      x1,
      x2,
      a1,
      a2};
}

double evaluate_bessel_compensation_shape(
    const BesselCompensationShapeParameters& params,
    double r_bohr
) {
  if (r_bohr < 0.0 || r_bohr > params.rc_bohr) {
    return 0.0;
  }
  return params.a1 * materialdft::spherical_bessel_j(params.L, params.x1 * r_bohr / params.rc_bohr)
      + params.a2 * materialdft::spherical_bessel_j(params.L, params.x2 * r_bohr / params.rc_bohr);
}

std::vector<double> build_bessel_compensation_shape_l(
    int L,
    const std::vector<double>& radial_grid_bohr,
    double rc_bohr
) {
  const auto params = build_bessel_compensation_shape_parameters(L, rc_bohr);
  std::vector<double> profile(radial_grid_bohr.size(), 0.0);
  for (std::size_t ir = 0; ir < radial_grid_bohr.size(); ++ir) {
    profile[ir] = evaluate_bessel_compensation_shape(params, radial_grid_bohr[ir]);
  }
  return profile;
}

double radial_moment_from_delta_wave_profile(
    const std::vector<double>& radial_grid_bohr,
    const std::vector<double>& delta_wave_profile,
    int L,
    const char* context
) {
  if (radial_grid_bohr.size() != delta_wave_profile.size()) {
    throw std::invalid_argument(std::string(context) + ": radial profile size mismatch");
  }
  std::vector<double> integrand(radial_grid_bohr.size(), 0.0);
  for (std::size_t ir = 0; ir < radial_grid_bohr.size(); ++ir) {
    integrand[ir] = std::pow(radial_grid_bohr[ir], static_cast<double>(L))
        * delta_wave_profile[ir];
  }
  return radial_grid_dr_integral_log_simpson(radial_grid_bohr, integrand, context);
}

PawQijPartialWaveL0Diagnostic compute_paw_qij_partial_wave_l0_diagnostic(
    const materialdft::PotcarDataset& dataset,
    const materialdft::UpfPseudoData& pseudo,
    const std::vector<std::vector<double>>& potcar_qij
) {
  PawQijPartialWaveL0Diagnostic diag;
  const auto quadrature_mode = qij_l0_radial_quadrature_mode_from_env();
  diag.quadrature_mode = qij_l0_radial_quadrature_mode_name(quadrature_mode);
  const int nproj = pseudo.n_projectors;
  diag.n_projectors = nproj;
  diag.partial_wave_l0 = make_zero_square_matrix(
      nproj, "compute_paw_qij_partial_wave_l0_diagnostic:partial_wave_l0");
  diag.potcar_qij_same_l = make_zero_square_matrix(
      nproj, "compute_paw_qij_partial_wave_l0_diagnostic:potcar_qij_same_l");
  diag.partial_wave_l0_minus_potcar_same_l = make_zero_square_matrix(
      nproj, "compute_paw_qij_partial_wave_l0_diagnostic:diff");
  diag.compared_mask.assign(
      static_cast<std::size_t>(nproj),
      std::vector<int>(static_cast<std::size_t>(nproj), 0));

  const int nr = static_cast<int>(dataset.radial_grid.size());
  diag.n_waves_used = std::min({
      nproj,
      static_cast<int>(dataset.pseudo_partial_waves.size()),
      static_cast<int>(dataset.ae_partial_waves.size()),
      static_cast<int>(pseudo.projector_l.size())});
  if (nproj <= 0 || nr <= 0 || diag.n_waves_used <= 0) {
    return diag;
  }

  double sum_abs = 0.0;
  double sum_sq = 0.0;
  std::vector<double> delta_wave(static_cast<std::size_t>(nr), 0.0);
  for (int i = 0; i < diag.n_waves_used; ++i) {
    for (int j = 0; j < diag.n_waves_used; ++j) {
      const int l_i = pseudo.projector_l[static_cast<std::size_t>(i)];
      const int l_j = pseudo.projector_l[static_cast<std::size_t>(j)];
      if (l_i != l_j) {
        continue;
      }
      const auto& ae_i = dataset.ae_partial_waves[static_cast<std::size_t>(i)];
      const auto& ae_j = dataset.ae_partial_waves[static_cast<std::size_t>(j)];
      const auto& ps_i = dataset.pseudo_partial_waves[static_cast<std::size_t>(i)];
      const auto& ps_j = dataset.pseudo_partial_waves[static_cast<std::size_t>(j)];
      if (static_cast<int>(ae_i.size()) != nr
          || static_cast<int>(ae_j.size()) != nr
          || static_cast<int>(ps_i.size()) != nr
          || static_cast<int>(ps_j.size()) != nr) {
        throw std::runtime_error(
            "compute_paw_qij_partial_wave_l0_diagnostic: partial-wave size mismatch");
      }
      for (int ir = 0; ir < nr; ++ir) {
        delta_wave[static_cast<std::size_t>(ir)] =
            ae_i[static_cast<std::size_t>(ir)] * ae_j[static_cast<std::size_t>(ir)]
            - ps_i[static_cast<std::size_t>(ir)] * ps_j[static_cast<std::size_t>(ir)];
      }
      const double l0 = qij_l0_radial_grid_dr_integral(
          dataset.radial_grid,
          delta_wave,
          quadrature_mode,
          "compute_paw_qij_partial_wave_l0_diagnostic:l0");
      const double qij =
          (i < static_cast<int>(potcar_qij.size())
           && j < static_cast<int>(potcar_qij[static_cast<std::size_t>(i)].size()))
              ? potcar_qij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
              : 0.0;
      const double diff = l0 - qij;
      diag.partial_wave_l0[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = l0;
      diag.potcar_qij_same_l[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = qij;
      diag.partial_wave_l0_minus_potcar_same_l[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = diff;
      diag.compared_mask[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = 1;

      const double abs_diff = std::abs(diff);
      diag.abs_max = std::max(diag.abs_max, abs_diff);
      if (i == j) {
        diag.diag_abs_max = std::max(diag.diag_abs_max, abs_diff);
      } else {
        diag.offdiag_abs_max = std::max(diag.offdiag_abs_max, abs_diff);
      }
      diag.potcar_abs_max = std::max(diag.potcar_abs_max, std::abs(qij));
      diag.partial_wave_l0_abs_max = std::max(diag.partial_wave_l0_abs_max, std::abs(l0));
      sum_abs += abs_diff;
      sum_sq += diff * diff;
      diag.n_compared += 1;
    }
  }
  if (diag.n_compared > 0) {
    const double denom = static_cast<double>(diag.n_compared);
    diag.mean_abs = sum_abs / denom;
    diag.rms = std::sqrt(sum_sq / denom);
  }
  return diag;
}

py::list int_matrix_to_pylist(const std::vector<std::vector<int>>& rows) {
  py::list out;
  for (const auto& row : rows) {
    py::list row_py;
    for (int value : row) {
      row_py.append(value);
    }
    out.append(row_py);
  }
  return out;
}

py::dict paw_qij_partial_wave_l0_diagnostic_to_pydict(
    const PawQijPartialWaveL0Diagnostic& diag
) {
  py::dict out;
  out["source"] = "ae_ps_partial_wave_l0_radial_moment_minus_potcar_qij";
  out["dimension_note"] =
      "dimensionless same-l L=0 radial-dr moment; cross-l entries are not compared";
  out["quadrature_mode"] = diag.quadrature_mode;
  out["n_projectors"] = diag.n_projectors;
  out["n_waves_used"] = diag.n_waves_used;
  out["n_compared"] = diag.n_compared;
  out["abs_max"] = diag.abs_max;
  out["mean_abs"] = diag.mean_abs;
  out["rms"] = diag.rms;
  out["diag_abs_max"] = diag.diag_abs_max;
  out["offdiag_abs_max"] = diag.offdiag_abs_max;
  out["potcar_abs_max"] = diag.potcar_abs_max;
  out["partial_wave_l0_abs_max"] = diag.partial_wave_l0_abs_max;
  out["partial_wave_l0"] = double_matrix_to_pylist(diag.partial_wave_l0);
  out["potcar_qij_same_l"] = double_matrix_to_pylist(diag.potcar_qij_same_l);
  out["partial_wave_l0_minus_potcar_same_l"] =
      double_matrix_to_pylist(diag.partial_wave_l0_minus_potcar_same_l);
  out["compared_mask"] = int_matrix_to_pylist(diag.compared_mask);
  return out;
}

int merge_paw_qij_partial_wave_l0_with_potcar_fallback(
    std::vector<std::vector<double>>* qij,
    const PawQijPartialWaveL0Diagnostic& diag
) {
  if (qij == nullptr || qij->empty()) {
    return 0;
  }
  int replaced = 0;
  const std::size_t n = std::min({
      qij->size(),
      diag.partial_wave_l0.size(),
      diag.compared_mask.size()});
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t m = std::min({
        (*qij)[i].size(),
        diag.partial_wave_l0[i].size(),
        diag.compared_mask[i].size()});
    for (std::size_t j = 0; j < m; ++j) {
      if (diag.compared_mask[i][j] == 0) {
        continue;
      }
      (*qij)[i][j] = diag.partial_wave_l0[i][j];
      replaced += 1;
    }
  }
  return replaced;
}

int count_paw_qij_nonzero_potcar_fallback_entries(
    const std::vector<std::vector<double>>& qij_potcar,
    const PawQijPartialWaveL0Diagnostic& diag
) {
  int count = 0;
  for (std::size_t i = 0; i < qij_potcar.size(); ++i) {
    for (std::size_t j = 0; j < qij_potcar[i].size(); ++j) {
      const bool compared =
          i < diag.compared_mask.size()
          && j < diag.compared_mask[i].size()
          && diag.compared_mask[i][j] != 0;
      if (!compared && std::abs(qij_potcar[i][j]) > 1e-14) {
        count += 1;
      }
    }
  }
  return count;
}

py::dict build_paw_qij_partial_wave_l0_diagnostics_by_element(
    const std::vector<materialdft::PotcarDataset>& datasets,
    const std::vector<materialdft::UpfPseudoData>& pseudos,
    const std::vector<std::vector<std::vector<double>>>& qij_by_species,
    const std::vector<std::string>& species_elements
) {
  py::dict by_element;
  const std::size_t n = std::min({
      datasets.size(),
      pseudos.size(),
      qij_by_species.size(),
      species_elements.size()});
  for (std::size_t is = 0; is < n; ++is) {
    const py::str element_key(species_elements[is]);
    try {
      by_element[element_key] = paw_qij_partial_wave_l0_diagnostic_to_pydict(
          compute_paw_qij_partial_wave_l0_diagnostic(
              datasets[is],
              pseudos[is],
              qij_by_species[is]));
    } catch (const std::exception& exc) {
      py::dict item;
      item["error"] = exc.what();
      by_element[element_key] = item;
    }
  }
  return by_element;
}

std::vector<double> solve_small_dense_linear_system_runtime(
    std::vector<std::vector<double>> a,
    std::vector<double> b,
    const char* context
) {
  const int n = static_cast<int>(b.size());
  if (static_cast<int>(a.size()) != n) {
    throw std::runtime_error(std::string(context) + ": row size mismatch");
  }
  for (const auto& row : a) {
    if (static_cast<int>(row.size()) != n) {
      throw std::runtime_error(std::string(context) + ": matrix must be square");
    }
  }
  for (int i = 0; i < n; ++i) {
    int pivot = i;
    double pivot_abs = std::abs(a[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)]);
    for (int r = i + 1; r < n; ++r) {
      const double cand = std::abs(a[static_cast<std::size_t>(r)][static_cast<std::size_t>(i)]);
      if (cand > pivot_abs) {
        pivot = r;
        pivot_abs = cand;
      }
    }
    if (pivot_abs <= 1e-14 || !std::isfinite(pivot_abs)) {
      throw std::runtime_error(std::string(context) + ": singular normal matrix");
    }
    if (pivot != i) {
      std::swap(a[static_cast<std::size_t>(i)], a[static_cast<std::size_t>(pivot)]);
      std::swap(b[static_cast<std::size_t>(i)], b[static_cast<std::size_t>(pivot)]);
    }
    const double diag = a[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
    for (int c = i; c < n; ++c) {
      a[static_cast<std::size_t>(i)][static_cast<std::size_t>(c)] /= diag;
    }
    b[static_cast<std::size_t>(i)] /= diag;
    for (int r = 0; r < n; ++r) {
      if (r == i) {
        continue;
      }
      const double factor = a[static_cast<std::size_t>(r)][static_cast<std::size_t>(i)];
      if (factor == 0.0) {
        continue;
      }
      for (int c = i; c < n; ++c) {
        a[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] -=
            factor * a[static_cast<std::size_t>(i)][static_cast<std::size_t>(c)];
      }
      b[static_cast<std::size_t>(r)] -= factor * b[static_cast<std::size_t>(i)];
    }
  }
  return b;
}

std::vector<materialdft::Vec3d> real_spherical_rotation_sample_points_runtime() {
  std::vector<materialdft::Vec3d> points;
  points.reserve(96);
  constexpr int n = 96;
  const double golden_angle = materialdft::PI * (3.0 - std::sqrt(5.0));
  for (int i = 0; i < n; ++i) {
    const double z = 1.0 - 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(n);
    const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
    const double phi = golden_angle * static_cast<double>(i);
    points.push_back(materialdft::Vec3d{r * std::cos(phi), r * std::sin(phi), z});
  }
  return points;
}

std::vector<std::vector<double>> real_spherical_rotation_matrix_runtime(
    int l,
    const materialdft::Mat3d& cart_rotation
) {
  if (l < 0) {
    throw std::invalid_argument("real_spherical_rotation_matrix_runtime: invalid l");
  }
  const int n = 2 * l + 1;
  std::vector<std::vector<double>> yty(
      static_cast<std::size_t>(n),
      std::vector<double>(static_cast<std::size_t>(n), 0.0));
  std::vector<std::vector<double>> yrot(
      static_cast<std::size_t>(n),
      std::vector<double>(static_cast<std::size_t>(n), 0.0));
  const auto points = real_spherical_rotation_sample_points_runtime();
  const auto rot_inv = materialdft::transpose3(cart_rotation);
  for (const auto& rhat : points) {
    std::vector<double> basis(static_cast<std::size_t>(n), 0.0);
    std::vector<double> rotated_basis(static_cast<std::size_t>(n), 0.0);
    const auto rin = materialdft::matvec(rot_inv, rhat);
    for (int m = -l; m <= l; ++m) {
      basis[static_cast<std::size_t>(m + l)] =
          real_spherical_harmonic_runtime(l, m, rhat);
      rotated_basis[static_cast<std::size_t>(m + l)] =
          real_spherical_harmonic_runtime(l, m, rin);
    }
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        yty[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] +=
            basis[static_cast<std::size_t>(i)] * basis[static_cast<std::size_t>(j)];
        yrot[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] +=
            basis[static_cast<std::size_t>(i)] * rotated_basis[static_cast<std::size_t>(j)];
      }
    }
  }
  std::vector<std::vector<double>> rotation(
      static_cast<std::size_t>(n),
      std::vector<double>(static_cast<std::size_t>(n), 0.0));
  for (int src = 0; src < n; ++src) {
    std::vector<double> rhs(static_cast<std::size_t>(n), 0.0);
    for (int row = 0; row < n; ++row) {
      rhs[static_cast<std::size_t>(row)] = yrot[static_cast<std::size_t>(row)][static_cast<std::size_t>(src)];
    }
    const auto coeff = solve_small_dense_linear_system_runtime(
        yty,
        rhs,
        "real_spherical_rotation_matrix_runtime");
    for (int dst = 0; dst < n; ++dst) {
      rotation[static_cast<std::size_t>(dst)][static_cast<std::size_t>(src)] =
          coeff[static_cast<std::size_t>(dst)];
    }
  }
  return rotation;
}

std::vector<std::vector<double>> rotate_paw_channel_density_matrix_runtime(
    const std::vector<double>& channel_matrix_flat,
    const PawSpeciesRadialRuntimeData& species_data,
    const materialdft::Mat3d& cart_rotation,
    const char* context
) {
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  if (n_channels <= 0) {
    return {};
  }
  if (static_cast<int>(channel_matrix_flat.size()) < n_channels * n_channels
      || static_cast<int>(species_data.channel_to_m.size()) != n_channels) {
    throw std::runtime_error(std::string(context) + ": channel matrix size mismatch");
  }
  const int lmax = species_data.projector_l.empty()
      ? 0
      : *std::max_element(species_data.projector_l.begin(), species_data.projector_l.end());
  std::vector<std::vector<std::vector<double>>> rotations(static_cast<std::size_t>(lmax + 1));
  for (int l = 0; l <= lmax; ++l) {
    rotations[static_cast<std::size_t>(l)] =
        real_spherical_rotation_matrix_runtime(l, cart_rotation);
  }
  std::vector<std::vector<double>> channel_rotation(
      static_cast<std::size_t>(n_channels),
      std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
  for (int dst = 0; dst < n_channels; ++dst) {
    const int ip_dst = species_data.channel_to_projector[static_cast<std::size_t>(dst)];
    const int m_dst = species_data.channel_to_m[static_cast<std::size_t>(dst)];
    if (ip_dst < 0 || ip_dst >= static_cast<int>(species_data.projector_l.size())) {
      throw std::runtime_error(std::string(context) + ": destination projector index out of range");
    }
    const int l_dst = species_data.projector_l[static_cast<std::size_t>(ip_dst)];
    for (int src = 0; src < n_channels; ++src) {
      const int ip_src = species_data.channel_to_projector[static_cast<std::size_t>(src)];
      const int m_src = species_data.channel_to_m[static_cast<std::size_t>(src)];
      if (ip_src < 0 || ip_src >= static_cast<int>(species_data.projector_l.size())) {
        throw std::runtime_error(std::string(context) + ": source projector index out of range");
      }
      if (ip_src != ip_dst) {
        continue;
      }
      const int l_src = species_data.projector_l[static_cast<std::size_t>(ip_src)];
      if (l_src != l_dst) {
        continue;
      }
      channel_rotation[static_cast<std::size_t>(dst)][static_cast<std::size_t>(src)] =
          rotations[static_cast<std::size_t>(l_dst)]
                   [static_cast<std::size_t>(m_dst + l_dst)]
                   [static_cast<std::size_t>(m_src + l_dst)];
    }
  }
  std::vector<std::vector<double>> rotated(
      static_cast<std::size_t>(n_channels),
      std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
  for (int i = 0; i < n_channels; ++i) {
    for (int j = 0; j < n_channels; ++j) {
      double sum = 0.0;
      for (int a = 0; a < n_channels; ++a) {
        const double u_ia = channel_rotation[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)];
        if (u_ia == 0.0) {
          continue;
        }
        for (int b = 0; b < n_channels; ++b) {
          const double u_jb = channel_rotation[static_cast<std::size_t>(j)][static_cast<std::size_t>(b)];
          if (u_jb == 0.0) {
            continue;
          }
          sum += u_ia
              * channel_matrix_flat[static_cast<std::size_t>(a * n_channels + b)]
              * u_jb;
        }
      }
      rotated[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = sum;
    }
  }
  return rotated;
}

double symmetrize_paw_one_center_density_matrices_inplace(
    std::vector<std::vector<double>>& atom_rho_channel,
    std::vector<std::vector<double>>& atom_rho_proj,
    const std::vector<int>& atom_species,
    const std::vector<PawSpeciesRadialRuntimeData>& species_data_by_species,
    const std::vector<materialdft::SymmetryOperation>& operations
) {
  const int n_atoms = static_cast<int>(atom_rho_channel.size());
  if (n_atoms <= 0 || operations.size() <= 1) {
    return 0.0;
  }
  if (static_cast<int>(atom_rho_proj.size()) != n_atoms
      || static_cast<int>(atom_species.size()) != n_atoms) {
    throw std::runtime_error("symmetrize_paw_one_center_density_matrices_inplace: atom size mismatch");
  }
  std::vector<std::vector<double>> accum_channel(n_atoms);
  std::vector<int> counts(static_cast<std::size_t>(n_atoms), 0);
  for (int ia = 0; ia < n_atoms; ++ia) {
    const int is = atom_species[static_cast<std::size_t>(ia)];
    if (is < 0 || is >= static_cast<int>(species_data_by_species.size())) {
      throw std::runtime_error(
          "symmetrize_paw_one_center_density_matrices_inplace: atom species index out of range");
    }
    const int n_channels =
        static_cast<int>(species_data_by_species[static_cast<std::size_t>(is)].channel_to_projector.size());
    accum_channel[static_cast<std::size_t>(ia)].assign(
        static_cast<std::size_t>(n_channels * n_channels), 0.0);
  }
  for (const auto& op : operations) {
    if (static_cast<int>(op.permutation.size()) != n_atoms) {
      continue;
    }
    for (int src = 0; src < n_atoms; ++src) {
      const int dst = op.permutation[static_cast<std::size_t>(src)];
      if (dst < 0 || dst >= n_atoms) {
        continue;
      }
      const int src_species = atom_species[static_cast<std::size_t>(src)];
      const int dst_species = atom_species[static_cast<std::size_t>(dst)];
      if (src_species != dst_species) {
        continue;
      }
      const auto& species_data = species_data_by_species[static_cast<std::size_t>(src_species)];
      const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
      if (static_cast<int>(atom_rho_channel[static_cast<std::size_t>(src)].size())
          < n_channels * n_channels
          || static_cast<int>(accum_channel[static_cast<std::size_t>(dst)].size())
              < n_channels * n_channels) {
        throw std::runtime_error(
            "symmetrize_paw_one_center_density_matrices_inplace: channel matrix size mismatch");
      }
      const auto rotated = rotate_paw_channel_density_matrix_runtime(
          atom_rho_channel[static_cast<std::size_t>(src)],
          species_data,
          op.cart_rotation,
          "symmetrize_paw_one_center_density_matrices_inplace");
      for (int i = 0; i < n_channels; ++i) {
        for (int j = 0; j < n_channels; ++j) {
          accum_channel[static_cast<std::size_t>(dst)][static_cast<std::size_t>(i * n_channels + j)] +=
              rotated[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
      }
      counts[static_cast<std::size_t>(dst)] += 1;
    }
  }
  double max_delta = 0.0;
  for (int ia = 0; ia < n_atoms; ++ia) {
    const int count = counts[static_cast<std::size_t>(ia)];
    if (count <= 0) {
      continue;
    }
    const int is = atom_species[static_cast<std::size_t>(ia)];
    const auto& species_data = species_data_by_species[static_cast<std::size_t>(is)];
    const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
    const double inv_count = 1.0 / static_cast<double>(count);
    for (int i = 0; i < n_channels; ++i) {
      for (int j = 0; j < n_channels; ++j) {
        const std::size_t idx = static_cast<std::size_t>(i * n_channels + j);
        const double value = accum_channel[static_cast<std::size_t>(ia)][idx] * inv_count;
        max_delta = std::max(
            max_delta,
            std::abs(value - atom_rho_channel[static_cast<std::size_t>(ia)][idx]));
        atom_rho_channel[static_cast<std::size_t>(ia)][idx] = value;
      }
    }
    std::vector<std::vector<double>> channel_matrix(
        static_cast<std::size_t>(n_channels),
        std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
    for (int i = 0; i < n_channels; ++i) {
      for (int j = 0; j < n_channels; ++j) {
        channel_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
            atom_rho_channel[static_cast<std::size_t>(ia)][static_cast<std::size_t>(i * n_channels + j)];
      }
    }
    const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
    const auto projector_matrix = projector_matrix_from_channel_coupling(
        channel_matrix,
        species_data,
        nproj,
        "symmetrize_paw_one_center_density_matrices_inplace: projector rho from channels");
    atom_rho_proj[static_cast<std::size_t>(ia)].assign(
        static_cast<std::size_t>(nproj * nproj), 0.0);
    for (int i = 0; i < nproj; ++i) {
      for (int j = 0; j < nproj; ++j) {
        atom_rho_proj[static_cast<std::size_t>(ia)][static_cast<std::size_t>(i * nproj + j)] =
            projector_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      }
    }
  }
  return max_delta;
}

std::vector<std::vector<double>> integrate_paw_onsite_hamiltonian_channels_on_fft_grid(
    const std::vector<double>& v_eff_r_ev,
    const PawAtomRadialInterpolation& atom_table,
    const PawSpeciesRadialRuntimeData& species_data,
    double dv
) {
  if (atom_table.n_grid_total > 0
      && atom_table.n_grid_total != static_cast<int>(v_eff_r_ev.size())) {
    throw std::invalid_argument("integrate_paw_onsite_hamiltonian_channels_on_fft_grid: field/table size mismatch");
  }
  if (atom_table.grid_indices.size() != atom_table.radial_lo.size()
      || atom_table.grid_indices.size() != atom_table.radial_t.size()
      || atom_table.grid_indices.size() != atom_table.radial_r_bohr.size()
      || atom_table.grid_indices.size() != atom_table.unit_vectors.size()) {
    throw std::invalid_argument("integrate_paw_onsite_hamiltonian_channels_on_fft_grid: table size mismatch");
  }
  if (!(dv > 0.0) || !std::isfinite(dv)) {
    throw std::invalid_argument("integrate_paw_onsite_hamiltonian_channels_on_fft_grid: invalid cell volume");
  }
  const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  if (static_cast<int>(species_data.channel_to_m.size()) != n_channels) {
    throw std::runtime_error("integrate_paw_onsite_hamiltonian_channels_on_fft_grid: channel mapping size mismatch");
  }
  std::vector<std::vector<double>> out(
      static_cast<std::size_t>(n_channels),
      std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
  std::vector<std::vector<double>> q_grid_integral(
      static_cast<std::size_t>(n_channels),
      std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
  std::vector<std::vector<double>> q_l0_grid_integral(
      static_cast<std::size_t>(n_channels),
      std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
  const char* l_decomp_dump_dir_raw = std::getenv("MaterialDFT_DEBUG_PAW_DIJ_L_DECOMP_DIR");
  const bool l_decomp_dump_enabled =
      l_decomp_dump_dir_raw != nullptr && l_decomp_dump_dir_raw[0] != '\0';
  std::vector<std::vector<std::vector<double>>> out_by_l;
  std::vector<std::vector<std::vector<double>>> q_by_l;
  if (l_decomp_dump_enabled) {
    out_by_l.assign(
        static_cast<std::size_t>(species_data.multipole_lmax + 1),
        std::vector<std::vector<double>>(
            static_cast<std::size_t>(n_channels),
            std::vector<double>(static_cast<std::size_t>(n_channels), 0.0)));
    q_by_l.assign(
        static_cast<std::size_t>(species_data.multipole_lmax + 1),
        std::vector<std::vector<double>>(
            static_cast<std::size_t>(n_channels),
            std::vector<double>(static_cast<std::size_t>(n_channels), 0.0)));
  }
  const auto q_target_channels = expand_projector_matrix_to_channels(
      species_data.onsite_qij,
      species_data,
      "integrate_paw_onsite_hamiltonian_channels_on_fft_grid: Qij channel target");
  std::vector<std::vector<double>> v_lm(
      static_cast<std::size_t>(species_data.multipole_lmax + 1));
  std::vector<std::vector<double>> moment_lm(
      static_cast<std::size_t>(species_data.multipole_lmax + 1));
  for (int L = 0; L <= species_data.multipole_lmax; ++L) {
    v_lm[static_cast<std::size_t>(L)].assign(static_cast<std::size_t>(2 * L + 1), 0.0);
    moment_lm[static_cast<std::size_t>(L)].assign(static_cast<std::size_t>(2 * L + 1), 0.0);
  }
  for (std::size_t ip = 0; ip < atom_table.grid_indices.size(); ++ip) {
    const int ig = atom_table.grid_indices[ip];
    if (ig < 0 || ig >= static_cast<int>(v_eff_r_ev.size())) {
      throw std::invalid_argument("integrate_paw_onsite_hamiltonian_channels_on_fft_grid: grid index out of range");
    }
    const double v = v_eff_r_ev[static_cast<std::size_t>(ig)];
    if (!std::isfinite(v)) {
      continue;
    }
    const int radial_lo = atom_table.radial_lo[ip];
    const double radial_t = atom_table.radial_t[ip];
    const double r_bohr = atom_table.radial_r_bohr[ip];
    const auto& rhat = atom_table.unit_vectors[ip];
    if (r_bohr <= 1e-12) {
      const double g0 = evaluate_runtime_compensation_shape(
          species_data,
          0,
          radial_lo,
          radial_t,
          r_bohr);
      if (std::abs(g0) <= 1e-30) {
        continue;
      }
      for (int ia = 0; ia < n_channels; ++ia) {
        const int ip_a = species_data.channel_to_projector[static_cast<std::size_t>(ia)];
        const int m_a = species_data.channel_to_m[static_cast<std::size_t>(ia)];
        const int l_a = species_data.projector_l[static_cast<std::size_t>(ip_a)];
        for (int ib = 0; ib < n_channels; ++ib) {
          const int ip_b = species_data.channel_to_projector[static_cast<std::size_t>(ib)];
          const int m_b = species_data.channel_to_m[static_cast<std::size_t>(ib)];
          const int l_b = species_data.projector_l[static_cast<std::size_t>(ip_b)];
          if (l_a != l_b || m_a != m_b) {
            continue;
          }
          const double qij =
              species_data.onsite_qij[static_cast<std::size_t>(ip_a)][static_cast<std::size_t>(ip_b)];
          if (std::abs(qij) <= 1e-30) {
            continue;
          }
          const double q_direct = (qij / (4.0 * materialdft::PI)) * g0 * dv;
          q_grid_integral[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] += q_direct;
          q_l0_grid_integral[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] += q_direct;
          out[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] += v * q_direct;
          if (l_decomp_dump_enabled) {
            q_by_l[0][static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] += q_direct;
            out_by_l[0][static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] += v * q_direct;
          }
        }
      }
      continue;
    }
    for (int L = 0; L <= species_data.multipole_lmax; ++L) {
      if (static_cast<int>(species_data.compensation_profiles_by_l.size()) <= L) {
        continue;
      }
      const double g_l = evaluate_runtime_compensation_shape(
          species_data,
          L,
          radial_lo,
          radial_t,
          r_bohr);
      if (std::abs(g_l) <= 1e-30) {
        continue;
      }
      for (int M = -L; M <= L; ++M) {
        const double y_lm = real_spherical_harmonic_runtime(L, M, rhat);
        if (std::abs(y_lm) <= 1e-30) {
          continue;
        }
        const double basis = g_l * y_lm * dv;
        moment_lm[static_cast<std::size_t>(L)][static_cast<std::size_t>(M + L)] += basis;
        v_lm[static_cast<std::size_t>(L)][static_cast<std::size_t>(M + L)] += v * basis;
      }
    }
  }
  for (int ia = 0; ia < n_channels; ++ia) {
    const int ip_a = species_data.channel_to_projector[static_cast<std::size_t>(ia)];
    if (ip_a < 0 || ip_a >= nproj) {
      throw std::runtime_error(
          "integrate_paw_onsite_hamiltonian_channels_on_fft_grid: projector index out of range");
    }
    for (int ib = 0; ib < n_channels; ++ib) {
      const int ip_b = species_data.channel_to_projector[static_cast<std::size_t>(ib)];
      if (ip_b < 0 || ip_b >= nproj) {
        throw std::runtime_error(
            "integrate_paw_onsite_hamiltonian_channels_on_fft_grid: projector index out of range");
      }
      const auto& terms =
          species_data.channel_multipole_terms[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)];
      for (const auto& term : terms) {
        const double q_l =
            species_data.qij_multipole_moments[static_cast<std::size_t>(ip_a)][static_cast<std::size_t>(ip_b)][static_cast<std::size_t>(term.L)];
        const double q_l_grid = (term.L > 0)
            ? q_l * std::pow(1.0 / materialdft::BOHR_TO_ANG, static_cast<double>(term.L))
            : q_l;
        if (std::abs(q_l_grid) <= 1e-30) {
          continue;
        }
        const double q_contrib =
            term.coeff * q_l_grid
            * moment_lm[static_cast<std::size_t>(term.L)][static_cast<std::size_t>(term.M + term.L)];
        const double out_contrib =
            term.coeff * q_l_grid
            * v_lm[static_cast<std::size_t>(term.L)][static_cast<std::size_t>(term.M + term.L)];
        q_grid_integral[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] +=
            q_contrib;
        if (term.L == 0) {
          q_l0_grid_integral[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] +=
              q_contrib;
        }
        out[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] +=
            out_contrib;
        if (l_decomp_dump_enabled) {
          q_by_l[static_cast<std::size_t>(term.L)][static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] +=
              q_contrib;
          out_by_l[static_cast<std::size_t>(term.L)][static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] +=
              out_contrib;
        }
      }
    }
  }
  if (l_decomp_dump_enabled) {
    static std::atomic<int> call_counter{0};
    const int call_id = call_counter.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path dump_dir(l_decomp_dump_dir_raw);
    std::error_code mkdir_ec;
    std::filesystem::create_directories(dump_dir, mkdir_ec);
    std::ostringstream name;
    name << "paw_onsite_hamiltonian_l_decomp_call" << std::setw(4) << std::setfill('0') << call_id << ".txt";
    std::ofstream dump(dump_dir / name.str());
    dump << std::setprecision(17);
    dump << "call " << call_id << "\n";
    dump << "nproj " << nproj << "\n";
    dump << "n_channels " << n_channels << "\n";
    dump << "multipole_lmax " << species_data.multipole_lmax << "\n";
    dump << "projector_l";
    for (int l : species_data.projector_l) {
      dump << " " << l;
    }
    dump << "\nchannel_to_projector";
    for (int ip : species_data.channel_to_projector) {
      dump << " " << ip;
    }
    dump << "\nchannel_to_m";
    for (int m : species_data.channel_to_m) {
      dump << " " << m;
    }
    dump << "\n";
    auto dump_matrix = [&](const std::string& label, const std::vector<std::vector<double>>& matrix) {
      dump << label << "\n";
      for (const auto& row : matrix) {
        for (std::size_t j = 0; j < row.size(); ++j) {
          if (j > 0) {
            dump << " ";
          }
          dump << row[j];
        }
        dump << "\n";
      }
    };
    std::vector<std::vector<double>> scale(
        static_cast<std::size_t>(n_channels),
        std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
    for (int ia = 0; ia < n_channels; ++ia) {
      for (int ib = 0; ib < n_channels; ++ib) {
        const double target = q_target_channels[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)];
        const double actual = q_grid_integral[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)];
        if (std::abs(target) <= 1e-14) {
          scale[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] = 0.0;
        } else if (std::abs(actual) > 1e-14) {
          scale[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] = target / actual;
        } else {
          scale[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] = 1.0;
        }
      }
    }
    dump_matrix("q_target", q_target_channels);
    dump_matrix("q_actual_raw", q_grid_integral);
    dump_matrix("q_l0_actual_raw", q_l0_grid_integral);
    dump_matrix("scale", scale);
    dump_matrix("dij_raw_total", out);
    for (int L = 0; L <= species_data.multipole_lmax; ++L) {
      dump_matrix("q_raw_L" + std::to_string(L), q_by_l[static_cast<std::size_t>(L)]);
      dump_matrix("dij_raw_L" + std::to_string(L), out_by_l[static_cast<std::size_t>(L)]);
      std::vector<std::vector<double>> scaled_l(
          static_cast<std::size_t>(n_channels),
          std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
      for (int ia = 0; ia < n_channels; ++ia) {
        for (int ib = 0; ib < n_channels; ++ib) {
          scaled_l[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] =
              out_by_l[static_cast<std::size_t>(L)][static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)]
              * scale[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)];
        }
      }
      dump_matrix("dij_scaled_L" + std::to_string(L), scaled_l);
    }
  }
  (void)q_grid_integral;
  (void)q_target_channels;
  return out;
}

PawSpeciesRadialRuntimeData build_paw_species_radial_runtime_data(
    const materialdft::PotcarDataset& dataset,
    const materialdft::UpfPseudoData& pseudo,
    const std::vector<std::vector<double>>& qij,
    bool core_density_is_4pir2rho,
    bool core_density_is_y00_r2rho,
    bool core_density_is_y00_r2rho_ang,
    const std::string& xc_functional,
    bool local_subtract_z_over_r,
    bool hartree_ps_use_ae_core
) {
  if (dataset.radial_grid.size() < 2) {
    throw std::runtime_error("PAW runtime: missing radial grid in POTCAR dataset");
  }
  const int nproj = pseudo.n_projectors;
  if (nproj <= 0) {
    throw std::runtime_error("PAW runtime: non-positive projector count");
  }
  if (static_cast<int>(qij.size()) != nproj) {
    throw std::runtime_error("PAW runtime: Qij row count mismatch with projector count");
  }
  for (const auto& row : qij) {
    if (static_cast<int>(row.size()) != nproj) {
      throw std::runtime_error("PAW runtime: Qij must be square");
    }
  }
  if (static_cast<int>(pseudo.projector_l.size()) != nproj) {
    throw std::runtime_error("PAW runtime: projector_l size mismatch with projector count");
  }

  const int nr = static_cast<int>(dataset.radial_grid.size());
  const int n_waves = std::min({
      nproj,
      static_cast<int>(dataset.pseudo_partial_waves.size()),
      static_cast<int>(dataset.ae_partial_waves.size())});
  if (n_waves <= 0) {
    throw std::runtime_error("PAW runtime: missing PAW partial-wave tables");
  }
  for (int i = 0; i < n_waves; ++i) {
    if (static_cast<int>(dataset.pseudo_partial_waves[static_cast<std::size_t>(i)].size()) != nr
        || static_cast<int>(dataset.ae_partial_waves[static_cast<std::size_t>(i)].size()) != nr) {
      throw std::runtime_error("PAW runtime: partial-wave table size mismatch with radial grid");
    }
  }

  std::vector<std::vector<std::vector<double>>> qij_radial(
      static_cast<std::size_t>(nproj),
      std::vector<std::vector<double>>(
          static_cast<std::size_t>(nproj),
          std::vector<double>(static_cast<std::size_t>(nr), 0.0)));
  std::vector<std::vector<std::vector<double>>> one_center_qij_radial(
      static_cast<std::size_t>(nproj),
      std::vector<std::vector<double>>(
          static_cast<std::size_t>(nproj),
          std::vector<double>(static_cast<std::size_t>(nr), 0.0)));
  const int l_max = pseudo.projector_l.empty()
      ? 0
      : *std::max_element(pseudo.projector_l.begin(), pseudo.projector_l.end());
  const int multipole_lmax = std::max(0, 2 * l_max);
  std::vector<std::vector<double>> compensation_profiles_by_l(
      static_cast<std::size_t>(multipole_lmax + 1));
  std::vector<std::vector<double>> one_center_compensation_profiles_by_l(
      static_cast<std::size_t>(multipole_lmax + 1));
  std::vector<std::vector<double>> compensation_profile_second_derivatives_by_l(
      static_cast<std::size_t>(multipole_lmax + 1));
  std::vector<std::vector<std::vector<double>>> qij_multipole_moments(
      static_cast<std::size_t>(nproj),
      std::vector<std::vector<double>>(
          static_cast<std::size_t>(nproj),
          std::vector<double>(static_cast<std::size_t>(multipole_lmax + 1), 0.0)));
  std::vector<std::vector<std::vector<double>>> dij_delta_wave_profiles(
      static_cast<std::size_t>(nproj),
      std::vector<std::vector<double>>(
          static_cast<std::size_t>(nproj),
          std::vector<double>(static_cast<std::size_t>(nr), 0.0)));
  int fallback_count = 0;

  const double compensation_radius_bohr =
      // Keep the L=0 compensation profile on the PAW radial-set support so
      // the already-matched augmentation-overlap normalization stays unchanged.
      (dataset.paw_radial_sets_radius_bohr > 1e-8
       && std::isfinite(dataset.paw_radial_sets_radius_bohr))
          ? dataset.paw_radial_sets_radius_bohr
          : ((dataset.rdep_bohr > 1e-8 && std::isfinite(dataset.rdep_bohr))
                 ? dataset.rdep_bohr
                 : ((dataset.rdept_bohr > 1e-8 && std::isfinite(dataset.rdept_bohr))
                        ? dataset.rdept_bohr
                        : dataset.radial_grid.back()));
  compensation_profiles_by_l.front() = build_bessel_compensation_shape_l(
      0,
      dataset.radial_grid,
      compensation_radius_bohr);
  const double one_center_compensation_radius =
      (dataset.paw_radial_sets_radius_ang > 1e-8
       && std::isfinite(dataset.paw_radial_sets_radius_ang))
          ? dataset.paw_radial_sets_radius_ang
          : compensation_radius_bohr;
  one_center_compensation_profiles_by_l.front() = build_bessel_compensation_shape_l(
      0,
      dataset.radial_grid,
      one_center_compensation_radius);
  compensation_profile_second_derivatives_by_l.front() = build_natural_cubic_second_derivatives(
      dataset.radial_grid,
      compensation_profiles_by_l.front());
  for (int L = 1; L <= multipole_lmax; ++L) {
    compensation_profiles_by_l[static_cast<std::size_t>(L)] = build_bessel_compensation_shape_l(
        L,
        dataset.radial_grid,
        compensation_radius_bohr);
    compensation_profile_second_derivatives_by_l[static_cast<std::size_t>(L)] =
        build_natural_cubic_second_derivatives(
            dataset.radial_grid,
            compensation_profiles_by_l[static_cast<std::size_t>(L)]);
    one_center_compensation_profiles_by_l[static_cast<std::size_t>(L)] =
        build_bessel_compensation_shape_l(
            L,
            dataset.radial_grid,
            one_center_compensation_radius);
  }
  for (int i = 0; i < nproj; ++i) {
    for (int j = i; j < nproj; ++j) {
      if (i < n_waves && j < n_waves) {
        const auto& ae_i = dataset.ae_partial_waves[static_cast<std::size_t>(i)];
        const auto& ae_j = dataset.ae_partial_waves[static_cast<std::size_t>(j)];
        const auto& ps_i = dataset.pseudo_partial_waves[static_cast<std::size_t>(i)];
        const auto& ps_j = dataset.pseudo_partial_waves[static_cast<std::size_t>(j)];
        for (int ir = 0; ir < nr; ++ir) {
          const double delta_wave =
              ae_i[static_cast<std::size_t>(ir)] * ae_j[static_cast<std::size_t>(ir)]
              - ps_i[static_cast<std::size_t>(ir)] * ps_j[static_cast<std::size_t>(ir)];
          dij_delta_wave_profiles[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)][static_cast<std::size_t>(ir)] =
              delta_wave;
          dij_delta_wave_profiles[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)][static_cast<std::size_t>(ir)] =
              delta_wave;
        }
        for (int L : allowed_multipole_l_values(
                 pseudo.projector_l[static_cast<std::size_t>(i)],
                 pseudo.projector_l[static_cast<std::size_t>(j)])) {
          const double q_l = radial_moment_from_delta_wave_profile(
              dataset.radial_grid,
              dij_delta_wave_profiles[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)],
              L,
              "build_paw_species_radial_runtime_data:qij_multipole_moment");
          qij_multipole_moments[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)][static_cast<std::size_t>(L)] =
              q_l;
          qij_multipole_moments[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)][static_cast<std::size_t>(L)] =
              q_l;
        }
      } else {
        fallback_count += 1;
      }

      const double target_qij = qij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      if (std::abs(target_qij) <= 1e-14) {
        continue;
      }
      for (int ir = 0; ir < nr; ++ir) {
        const double value =
            (target_qij / (4.0 * materialdft::PI))
            * compensation_profiles_by_l.front()[static_cast<std::size_t>(ir)];
        const double one_center_value =
            (target_qij / (4.0 * materialdft::PI))
            * one_center_compensation_profiles_by_l.front()[static_cast<std::size_t>(ir)];
        qij_radial[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)][static_cast<std::size_t>(ir)] = value;
        qij_radial[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)][static_cast<std::size_t>(ir)] = value;
        one_center_qij_radial[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)][static_cast<std::size_t>(ir)] =
            one_center_value;
        one_center_qij_radial[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)][static_cast<std::size_t>(ir)] =
            one_center_value;
      }
    }
  }
  const auto channel_to_projector = build_channel_to_projector(pseudo.projector_l);
  const auto channel_to_m = build_channel_to_m(pseudo.projector_l);
  const int n_channels = static_cast<int>(channel_to_projector.size());
  std::vector<std::vector<std::vector<PawSpeciesRadialRuntimeData::MultipoleAngularTerm>>> channel_multipole_terms(
      static_cast<std::size_t>(n_channels),
      std::vector<std::vector<PawSpeciesRadialRuntimeData::MultipoleAngularTerm>>(
          static_cast<std::size_t>(n_channels)));
  for (int ia = 0; ia < n_channels; ++ia) {
    const int ip_a = channel_to_projector[static_cast<std::size_t>(ia)];
    const int l_a = pseudo.projector_l[static_cast<std::size_t>(ip_a)];
    const int m_a = channel_to_m[static_cast<std::size_t>(ia)];
    for (int ib = 0; ib < n_channels; ++ib) {
      const int ip_b = channel_to_projector[static_cast<std::size_t>(ib)];
      const int l_b = pseudo.projector_l[static_cast<std::size_t>(ip_b)];
      const int m_b = channel_to_m[static_cast<std::size_t>(ib)];
      auto& terms = channel_multipole_terms[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)];
      for (int L : allowed_multipole_l_values(l_a, l_b)) {
        for (int M = -L; M <= L; ++M) {
          const double coeff = real_gaunt_coefficient_runtime(l_a, m_a, l_b, m_b, L, M);
          if (std::abs(coeff) <= 1e-10) {
            continue;
          }
          terms.push_back(PawSpeciesRadialRuntimeData::MultipoleAngularTerm{L, M, coeff});
        }
      }
    }
  }

  auto onsite_delta_t = make_zero_square_matrix(nproj, "build_paw_species_radial_runtime_data:onsite_delta_t");
  auto onsite_t_ae = make_zero_square_matrix(nproj, "build_paw_species_radial_runtime_data:onsite_t_ae");
  auto onsite_t_ps = make_zero_square_matrix(nproj, "build_paw_species_radial_runtime_data:onsite_t_ps");
  auto onsite_qij = make_zero_square_matrix(nproj, "build_paw_species_radial_runtime_data:onsite_qij");
  auto onsite_ref_rho = make_zero_square_matrix(nproj, "build_paw_species_radial_runtime_data:onsite_ref_rho");
  auto onsite_correction = make_zero_square_matrix(nproj, "build_paw_species_radial_runtime_data:onsite_correction");
  if (!dataset.atomic_occupancies.empty()) {
    const std::size_t full_size =
        static_cast<std::size_t>(nproj) * static_cast<std::size_t>(nproj);
    const std::size_t tri_size =
        static_cast<std::size_t>(nproj) * static_cast<std::size_t>(nproj + 1) / 2;
    if (dataset.atomic_occupancies.size() == full_size) {
      for (int i = 0; i < nproj; ++i) {
        for (int j = 0; j < nproj; ++j) {
          onsite_ref_rho[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
              dataset.atomic_occupancies[
                  static_cast<std::size_t>(i) * static_cast<std::size_t>(nproj)
                  + static_cast<std::size_t>(j)];
        }
      }
    } else if (dataset.atomic_occupancies.size() == tri_size) {
      std::size_t idx = 0;
      for (int i = 0; i < nproj; ++i) {
        for (int j = i; j < nproj; ++j) {
          const double value = dataset.atomic_occupancies[idx++];
          onsite_ref_rho[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = value;
          onsite_ref_rho[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = value;
        }
      }
    }
  }
  std::vector<std::vector<double>> onsite_phi_ae;
  std::vector<std::vector<double>> onsite_phi_ps;
  std::vector<double> onsite_core_ae(static_cast<std::size_t>(nr), 0.0);
  std::vector<double> onsite_core_ps(static_cast<std::size_t>(nr), 0.0);
  std::vector<double> onsite_core_ps_hartree(static_cast<std::size_t>(nr), 0.0);
  std::string onsite_core_ps_hartree_source = "core_charge_pseudized";
  std::vector<double> onsite_local_potential_ha(static_cast<std::size_t>(nr), 0.0);
  double onsite_local_potential_source_rmax_bohr = std::max(1e-8, dataset.radial_grid.back());
  bool onsite_local_potential_had_leading_rmax_header = false;
  std::string onsite_local_potential_parse_mode = "none";
  double onsite_nuclear_charge = 0.0;
  std::string onsite_nuclear_charge_source = "none";
  if (static_cast<int>(dataset.core_charge.size()) == nr) {
    onsite_core_ae = dataset.core_charge;
  }
  if (static_cast<int>(dataset.core_charge_pseudized.size()) == nr) {
    onsite_core_ps = dataset.core_charge_pseudized;
    onsite_core_ps_hartree = onsite_core_ps;
  } else {
    onsite_core_ps_hartree_source = "core_charge_pseudized_missing_fallback_zero";
  }
  if (!dataset.local_potential.empty()) {
    const auto local_series = materialdft::prepare_potcar_local_potential_series(
        dataset.local_potential,
        dataset.radial_grid,
        "build_paw_species_radial_runtime_data:prepare_local_potential");
    onsite_local_potential_source_rmax_bohr = local_series.r_max_bohr;
    onsite_local_potential_had_leading_rmax_header = local_series.had_leading_rmax_header;
    onsite_local_potential_parse_mode = local_series.parse_mode;
    if (local_series.values.size() == static_cast<std::size_t>(nr)
        && std::abs(local_series.r_max_bohr - dataset.radial_grid.back()) <= 1e-10) {
      onsite_local_potential_ha = local_series.values;
    } else if (local_series.values.size() >= 2) {
      onsite_local_potential_ha = materialdft::resample_uniform_source_to_target(
          local_series.values,
          dataset.radial_grid,
          local_series.r_max_bohr,
          "build_paw_species_radial_runtime_data:local_potential_resample");
    } else if (local_series.values.size() == 1) {
      onsite_local_potential_ha.assign(static_cast<std::size_t>(nr), local_series.values.front());
    }
  }
  if (const auto z_atomic = atomic_number_from_symbol(dataset.element); z_atomic.has_value()) {
    onsite_nuclear_charge = static_cast<double>(*z_atomic);
    onsite_nuclear_charge_source = "atomic_number_from_element";
  } else if (dataset.zval > 1e-8) {
    onsite_nuclear_charge = dataset.zval;
    onsite_nuclear_charge_source = "zval_fallback";
  }
  if (local_subtract_z_over_r && std::abs(onsite_nuclear_charge) > 1e-14) {
    for (int ir = 0; ir < nr; ++ir) {
      const double rr = std::max(1e-8, dataset.radial_grid[static_cast<std::size_t>(ir)]);
      onsite_local_potential_ha[static_cast<std::size_t>(ir)] -= onsite_nuclear_charge / rr;
    }
  }
  if (core_density_is_4pir2rho || core_density_is_y00_r2rho
      || core_density_is_y00_r2rho_ang) {
    auto convert_core_raw_to_rho = [&](std::vector<double>* values) {
      if (!values) {
        return;
      }
      for (int ir = 0; ir < nr; ++ir) {
        double r = dataset.radial_grid[static_cast<std::size_t>(ir)];
        if (r <= 1e-10 && nr > 1) {
          r = dataset.radial_grid[1];
        }
        if (core_density_is_y00_r2rho_ang) {
          const double r_ang = r * materialdft::BOHR_TO_ANG;
          const double rho_ang3 =
              (*values)[static_cast<std::size_t>(ir)]
              / ((2.0 * std::sqrt(materialdft::PI)) * std::max(r_ang * r_ang, 1e-16));
          const double ang3_per_bohr3 =
              materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG;
          (*values)[static_cast<std::size_t>(ir)] = rho_ang3 * ang3_per_bohr3;
        } else {
          const double angular_norm =
              core_density_is_y00_r2rho ? (2.0 * std::sqrt(materialdft::PI)) : (4.0 * materialdft::PI);
          const double denom = angular_norm * std::max(r * r, 1e-16);
          (*values)[static_cast<std::size_t>(ir)] /= denom;
        }
      }
    };
    convert_core_raw_to_rho(&onsite_core_ae);
    convert_core_raw_to_rho(&onsite_core_ps);
    convert_core_raw_to_rho(&onsite_core_ps_hartree);
  }
  if (hartree_ps_use_ae_core && onsite_core_ae.size() == onsite_core_ps_hartree.size()) {
    onsite_core_ps_hartree = onsite_core_ae;
    onsite_core_ps_hartree_source = "core_charge_ae_proxy";
  }
  int onsite_n_active = 0;
  double onsite_lambda_h = 0.0;
  double onsite_lambda_h_ae = 0.0;
  double onsite_lambda_h_ps = 0.0;
  double onsite_lambda_xc = 0.0;
  double onsite_lambda_xc_ae = 0.0;
  double onsite_lambda_xc_ps = 0.0;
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
  double onsite_ref_nuclear_ae_no_core_ha = 0.0;
  double onsite_ref_nuclear_ae_with_core_ha = 0.0;
  double onsite_ref_local_ps_no_core_ha = 0.0;
  double onsite_ref_local_ps_with_core_ha = 0.0;
  auto onsite_nuclear_ae_matrix_no_core = make_zero_square_matrix(
      nproj,
      "build_paw_species_radial_runtime_data:onsite_nuclear_ae_matrix_no_core");
  auto onsite_local_ps_base_matrix_no_core = make_zero_square_matrix(
      nproj,
      "build_paw_species_radial_runtime_data:onsite_local_ps_base_matrix_no_core");
  auto onsite_local_ps_comp_matrix_no_core = make_zero_square_matrix(
      nproj,
      "build_paw_species_radial_runtime_data:onsite_local_ps_comp_matrix_no_core");
  auto onsite_local_ps_total_matrix_no_core = make_zero_square_matrix(
      nproj,
      "build_paw_species_radial_runtime_data:onsite_local_ps_total_matrix_no_core");
  double onsite_ref_nuclear_ae_no_core_matrix_contraction_ha = 0.0;
  double onsite_ref_local_ps_base_no_core_matrix_contraction_ha = 0.0;
  double onsite_ref_local_ps_comp_no_core_matrix_contraction_ha = 0.0;
  double onsite_ref_local_ps_total_no_core_matrix_contraction_ha = 0.0;
  const double onsite_core_ae_integral_4pir2 = radial_integral_4pi(
      dataset.radial_grid,
      onsite_core_ae,
      "build_paw_species_radial_runtime_data:core_ae_charge_if_rho");
  const double onsite_core_ps_integral_4pir2 = radial_integral_4pi(
      dataset.radial_grid,
      onsite_core_ps,
      "build_paw_species_radial_runtime_data:core_ps_charge_if_rho");
  const double onsite_core_ps_hartree_integral_4pir2 = radial_integral_4pi(
      dataset.radial_grid,
      onsite_core_ps_hartree,
      "build_paw_species_radial_runtime_data:core_ps_hartree_charge_if_rho");
  const double onsite_core_ae_integral_raw_dr = trapezoid_integral(
      dataset.radial_grid,
      onsite_core_ae,
      "build_paw_species_radial_runtime_data:core_ae_raw_dr");
  const double onsite_core_ps_integral_raw_dr = trapezoid_integral(
      dataset.radial_grid,
      onsite_core_ps,
      "build_paw_species_radial_runtime_data:core_ps_raw_dr");
  const double onsite_core_ps_hartree_integral_raw_dr = trapezoid_integral(
      dataset.radial_grid,
      onsite_core_ps_hartree,
      "build_paw_species_radial_runtime_data:core_ps_hartree_raw_dr");
  double core_ae_abs_max = 0.0;
  double core_ps_abs_max = 0.0;
  double core_ps_hartree_abs_max = 0.0;
  for (int ir = 0; ir < nr; ++ir) {
    core_ae_abs_max = std::max(core_ae_abs_max, std::abs(onsite_core_ae[static_cast<std::size_t>(ir)]));
    core_ps_abs_max = std::max(core_ps_abs_max, std::abs(onsite_core_ps[static_cast<std::size_t>(ir)]));
    core_ps_hartree_abs_max = std::max(
        core_ps_hartree_abs_max,
        std::abs(onsite_core_ps_hartree[static_cast<std::size_t>(ir)]));
  }
  const double onsite_core_hartree_ae_ha =
      (core_ae_abs_max > 1e-14)
          ? hartree_energy_spherical(dataset.radial_grid, onsite_core_ae)
          : 0.0;
  const double onsite_core_hartree_ps_ha =
      (core_ps_hartree_abs_max > 1e-14)
          ? hartree_energy_spherical(dataset.radial_grid, onsite_core_ps_hartree)
          : 0.0;
  auto raw_l0_core_xc_energy_ha = [&](
      const std::vector<double>& raw_core,
      const char* context) {
    if (static_cast<int>(raw_core.size()) != nr) {
      throw std::invalid_argument(std::string(context) + ": raw core size mismatch");
    }
    std::vector<double> r_bohr(static_cast<std::size_t>(nr), 0.0);
    std::vector<double> rho_bohr(static_cast<std::size_t>(nr), 0.0);
    const double y00_r2_scale = 2.0 * std::sqrt(materialdft::PI);
    const double a0_ang3 =
        materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG;
    for (int ir = 0; ir < nr; ++ir) {
      const double r_raw = dataset.radial_grid[static_cast<std::size_t>(ir)];
      const double r2 = r_raw * r_raw;
      r_bohr[static_cast<std::size_t>(ir)] = r_raw / materialdft::BOHR_TO_ANG;
      if (r2 > 1e-30) {
        const double rho_raw =
            raw_core[static_cast<std::size_t>(ir)] / (y00_r2_scale * r2);
        rho_bohr[static_cast<std::size_t>(ir)] = rho_raw * a0_ang3;
      }
    }
    return xc_energy_spherical(r_bohr, rho_bohr, xc_functional);
  };
  const bool use_vasp_raw_core_xc =
      (xc_functional == "PBE" || xc_functional == "LIBXC" || xc_functional == "LI");
  const double onsite_core_xc_ae_ha =
      (core_ae_abs_max > 1e-14)
          ? (use_vasp_raw_core_xc
                ? vasp_one_center_core_xc_energy_ev(
                      dataset.radial_grid,
                      onsite_core_ae,
                      true,
                      "build_paw_species_radial_runtime_data:core_xc_ae_vasp_raw")
                      * materialdft::EV_TO_HA
                : raw_l0_core_xc_energy_ha(
                      onsite_core_ae,
                      "build_paw_species_radial_runtime_data:core_xc_ae_raw_l0"))
          : 0.0;
  const double onsite_core_xc_ps_ha =
      (core_ps_abs_max > 1e-14)
          ? (use_vasp_raw_core_xc
                ? vasp_one_center_core_xc_energy_ev(
                      dataset.radial_grid,
                      onsite_core_ps,
                      true,
                      "build_paw_species_radial_runtime_data:core_xc_ps_vasp_raw")
                      * materialdft::EV_TO_HA
                : raw_l0_core_xc_energy_ha(
                      onsite_core_ps,
                      "build_paw_species_radial_runtime_data:core_xc_ps_raw_l0"))
          : 0.0;
  const double onsite_core_nuclear_ae_ha =
      (core_ae_abs_max > 1e-14 && std::abs(onsite_nuclear_charge) > 1e-14)
          ? nuclear_attraction_energy_spherical(
                dataset.radial_grid,
                onsite_core_ae,
                onsite_nuclear_charge,
                "build_paw_species_radial_runtime_data:core_nuclear_ae")
          : 0.0;
  const double onsite_core_local_ps_ha =
      (core_ps_abs_max > 1e-14
          && onsite_local_potential_ha.size() == static_cast<std::size_t>(nr))
          ? local_potential_energy_spherical(
                dataset.radial_grid,
                onsite_core_ps,
                onsite_local_potential_ha,
                "build_paw_species_radial_runtime_data:core_local_ps")
          : 0.0;
  if (n_waves > 0) {
    std::vector<std::vector<double>> phi_ps;
    std::vector<std::vector<double>> phi_ae;
    std::vector<int> l_active;
    phi_ps.reserve(static_cast<std::size_t>(n_waves));
    phi_ae.reserve(static_cast<std::size_t>(n_waves));
    l_active.reserve(static_cast<std::size_t>(n_waves));
    for (int i = 0; i < n_waves; ++i) {
      phi_ps.push_back(dataset.pseudo_partial_waves[static_cast<std::size_t>(i)]);
      phi_ae.push_back(dataset.ae_partial_waves[static_cast<std::size_t>(i)]);
      l_active.push_back(pseudo.projector_l[static_cast<std::size_t>(i)]);
    }
    onsite_phi_ps = phi_ps;
    onsite_phi_ae = phi_ae;
    onsite_n_active = n_waves;
    const auto rho_ref = build_reference_rho_ij(onsite_ref_rho, n_waves);
    auto rho_ps = build_density_from_partial_waves(
        dataset.radial_grid,
        rho_ref,
        phi_ps,
        &l_active,
        n_waves);
    auto rho_ae = build_density_from_partial_waves(
        dataset.radial_grid,
        rho_ref,
        phi_ae,
        &l_active,
        n_waves);
    onsite_ref_charge_ae = radial_integral_4pi(
        dataset.radial_grid,
        rho_ae,
        "build_paw_species_radial_runtime_data:rho_ref_ae_charge");
    onsite_ref_charge_ps = radial_integral_4pi(
        dataset.radial_grid,
        rho_ps,
        "build_paw_species_radial_runtime_data:rho_ref_ps_charge");
    onsite_ref_charge_delta = onsite_ref_charge_ae - onsite_ref_charge_ps;
    std::vector<double> onsite_ref_comp_profile(static_cast<std::size_t>(nr), 0.0);
    for (int i = 0; i < n_waves; ++i) {
      for (int j = 0; j < n_waves; ++j) {
        const double coeff = rho_ref[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        if (std::abs(coeff) <= 1e-16) {
          continue;
        }
        const auto& q_profile =
            qij_radial[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        for (int ir = 0; ir < nr; ++ir) {
          onsite_ref_comp_profile[static_cast<std::size_t>(ir)] +=
              coeff * q_profile[static_cast<std::size_t>(ir)];
        }
      }
    }
    const auto t_ps = build_kinetic_matrix_from_partial_waves(
        dataset.radial_grid,
        phi_ps,
        l_active,
        n_waves);
    const auto t_ae = build_kinetic_matrix_from_partial_waves(
        dataset.radial_grid,
        phi_ae,
        l_active,
        n_waves);
    onsite_ref_kinetic_ae = contraction_ij(
        rho_ref,
        t_ae,
        "build_paw_species_radial_runtime_data:rho_t_ae_ref");
    onsite_ref_kinetic_ps = contraction_ij(
        rho_ref,
        t_ps,
        "build_paw_species_radial_runtime_data:rho_t_ps_ref");
    auto qij_active = make_zero_square_matrix(n_waves, "build_paw_species_radial_runtime_data:qij_active");
    for (int i = 0; i < n_waves; ++i) {
      for (int j = 0; j < n_waves; ++j) {
        qij_active[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
            qij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      }
    }
    if (std::abs(onsite_nuclear_charge) > 1e-14) {
      std::vector<double> nuclear_potential_ha(static_cast<std::size_t>(nr), 0.0);
      for (int ir = 0; ir < nr; ++ir) {
        const double rr = std::max(1e-8, dataset.radial_grid[static_cast<std::size_t>(ir)]);
        nuclear_potential_ha[static_cast<std::size_t>(ir)] = -onsite_nuclear_charge / rr;
      }
      const auto nuclear_matrix = build_potential_matrix_from_partial_waves(
          dataset.radial_grid,
          nuclear_potential_ha,
          phi_ae,
          l_active,
          n_waves,
          "build_paw_species_radial_runtime_data:nuclear_ae_matrix_no_core");
      for (int i = 0; i < n_waves; ++i) {
        for (int j = 0; j < n_waves; ++j) {
          onsite_nuclear_ae_matrix_no_core[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
              nuclear_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
      }
      onsite_ref_nuclear_ae_no_core_matrix_contraction_ha = contraction_ij(
          rho_ref,
          nuclear_matrix,
          "build_paw_species_radial_runtime_data:ref_nuclear_ae_matrix_no_core");
    }
    if (onsite_local_potential_ha.size() == static_cast<std::size_t>(nr)) {
      const auto local_ps_base_matrix = build_potential_matrix_from_partial_waves(
          dataset.radial_grid,
          onsite_local_potential_ha,
          phi_ps,
          l_active,
          n_waves,
          "build_paw_species_radial_runtime_data:local_ps_base_matrix_no_core");
      auto local_ps_comp_matrix = make_zero_square_matrix(
          n_waves,
          "build_paw_species_radial_runtime_data:local_ps_comp_matrix_no_core_active");
      for (int i = 0; i < n_waves; ++i) {
        for (int j = 0; j < n_waves; ++j) {
          const double comp_ij = radial_integral_4pi_product(
              dataset.radial_grid,
              qij_radial[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)],
              onsite_local_potential_ha,
              "build_paw_species_radial_runtime_data:local_ps_comp_matrix_no_core");
          local_ps_comp_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = comp_ij;
          const double total_ij =
              local_ps_base_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] + comp_ij;
          onsite_local_ps_base_matrix_no_core[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
              local_ps_base_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
          onsite_local_ps_comp_matrix_no_core[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
              comp_ij;
          onsite_local_ps_total_matrix_no_core[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
              total_ij;
        }
      }
      onsite_ref_local_ps_base_no_core_matrix_contraction_ha = contraction_ij(
          rho_ref,
          local_ps_base_matrix,
          "build_paw_species_radial_runtime_data:ref_local_ps_base_matrix_no_core");
      onsite_ref_local_ps_comp_no_core_matrix_contraction_ha = contraction_ij(
          rho_ref,
          local_ps_comp_matrix,
          "build_paw_species_radial_runtime_data:ref_local_ps_comp_matrix_no_core");
      onsite_ref_local_ps_total_no_core_matrix_contraction_ha =
          onsite_ref_local_ps_base_no_core_matrix_contraction_ha
          + onsite_ref_local_ps_comp_no_core_matrix_contraction_ha;
    }
    const double e_h_ae_single = hartree_energy_spherical(dataset.radial_grid, rho_ae);
    const double e_h_ps_single = hartree_energy_spherical(dataset.radial_grid, rho_ps);
    onsite_ref_hartree_ae = e_h_ae_single;
    onsite_ref_hartree_ps = e_h_ps_single;
    onsite_ref_hartree_ae_with_core_ha = e_h_ae_single;
    onsite_ref_hartree_ps_with_core_ha = e_h_ps_single;
    std::vector<double> rho_ae_h_with_core = rho_ae;
    std::vector<double> rho_ps_h_with_core = rho_ps;
    if (onsite_core_ae.size() == rho_ae_h_with_core.size()) {
      for (std::size_t ir = 0; ir < rho_ae_h_with_core.size(); ++ir) {
        rho_ae_h_with_core[ir] += onsite_core_ae[ir];
      }
      onsite_ref_hartree_ae_with_core_ha =
          hartree_energy_spherical(dataset.radial_grid, rho_ae_h_with_core)
          - onsite_core_hartree_ae_ha;
      onsite_ref_hartree_ae_core_shift_ha =
          onsite_ref_hartree_ae_with_core_ha - onsite_ref_hartree_ae;
    }
    if (onsite_core_ps_hartree.size() == rho_ps_h_with_core.size()) {
      for (std::size_t ir = 0; ir < rho_ps_h_with_core.size(); ++ir) {
        rho_ps_h_with_core[ir] += onsite_core_ps_hartree[ir];
      }
      onsite_ref_hartree_ps_with_core_ha =
          hartree_energy_spherical(dataset.radial_grid, rho_ps_h_with_core)
          - onsite_core_hartree_ps_ha;
      onsite_ref_hartree_ps_core_shift_ha =
          onsite_ref_hartree_ps_with_core_ha - onsite_ref_hartree_ps;
    }
    const double delta_e_h_single = e_h_ae_single - e_h_ps_single;
    auto rho_ae_xc = rho_ae;
    auto rho_ps_xc = rho_ps;
    for (int ir = 0; ir < nr; ++ir) {
      rho_ae_xc[static_cast<std::size_t>(ir)] += onsite_core_ae[static_cast<std::size_t>(ir)];
      rho_ps_xc[static_cast<std::size_t>(ir)] += onsite_core_ps[static_cast<std::size_t>(ir)];
    }
    const double e_xc_ae_single = xc_energy_spherical(dataset.radial_grid, rho_ae_xc, xc_functional);
    const double e_xc_ps_single = xc_energy_spherical(dataset.radial_grid, rho_ps_xc, xc_functional);
    onsite_ref_xc_ae = e_xc_ae_single;
    onsite_ref_xc_ps = e_xc_ps_single;
    const double delta_e_xc_single = e_xc_ae_single - e_xc_ps_single;
    if (std::abs(onsite_nuclear_charge) > 1e-14) {
      onsite_ref_nuclear_ae_no_core_ha = nuclear_attraction_energy_spherical(
          dataset.radial_grid,
          rho_ae,
          onsite_nuclear_charge,
          "build_paw_species_radial_runtime_data:ref_nuclear_ae_no_core");
      std::vector<double> rho_ae_with_core = rho_ae;
      if (onsite_core_ae.size() == rho_ae_with_core.size()) {
        for (std::size_t ir = 0; ir < rho_ae_with_core.size(); ++ir) {
          rho_ae_with_core[ir] += onsite_core_ae[ir];
        }
      }
      onsite_ref_nuclear_ae_with_core_ha = nuclear_attraction_energy_spherical(
          dataset.radial_grid,
          rho_ae_with_core,
          onsite_nuclear_charge,
          "build_paw_species_radial_runtime_data:ref_nuclear_ae_with_core");
    }
    if (onsite_local_potential_ha.size() == static_cast<std::size_t>(nr)) {
      std::vector<double> rho_ps_with_comp = rho_ps;
      for (std::size_t ir = 0; ir < rho_ps_with_comp.size(); ++ir) {
        rho_ps_with_comp[ir] += onsite_ref_comp_profile[ir];
      }
      onsite_ref_local_ps_no_core_ha = local_potential_energy_spherical(
          dataset.radial_grid,
          rho_ps_with_comp,
          onsite_local_potential_ha,
          "build_paw_species_radial_runtime_data:ref_local_ps_no_core");
      std::vector<double> rho_ps_with_core_comp = rho_ps_with_comp;
      if (onsite_core_ps.size() == rho_ps_with_core_comp.size()) {
        for (std::size_t ir = 0; ir < rho_ps_with_core_comp.size(); ++ir) {
          rho_ps_with_core_comp[ir] += onsite_core_ps[ir];
        }
      }
      onsite_ref_local_ps_with_core_ha = local_potential_energy_spherical(
          dataset.radial_grid,
          rho_ps_with_core_comp,
          onsite_local_potential_ha,
          "build_paw_species_radial_runtime_data:ref_local_ps_with_core");
    }
    const double rho_q_ref = contraction_ij(
        rho_ref,
        qij_active,
        "build_paw_species_radial_runtime_data:rho_q_ref");
    onsite_ref_q_contract = rho_q_ref;
    onsite_ref_charge_delta_minus_q = onsite_ref_charge_delta - onsite_ref_q_contract;
    if (std::abs(rho_q_ref) > 1e-12) {
      onsite_lambda_h = delta_e_h_single / rho_q_ref;
      onsite_lambda_h_ae = e_h_ae_single / rho_q_ref;
      onsite_lambda_h_ps = e_h_ps_single / rho_q_ref;
      onsite_lambda_xc = delta_e_xc_single / rho_q_ref;
      onsite_lambda_xc_ae = e_xc_ae_single / rho_q_ref;
      onsite_lambda_xc_ps = e_xc_ps_single / rho_q_ref;
    }
    for (int i = 0; i < n_waves; ++i) {
      for (int j = 0; j < n_waves; ++j) {
        const double t_ae_ij = t_ae[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        const double t_ps_ij = t_ps[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        const double delta_t_ij =
            t_ae_ij - t_ps_ij;
        const double qij_ij = qij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        onsite_delta_t[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = delta_t_ij;
        onsite_t_ae[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = t_ae_ij;
        onsite_t_ps[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = t_ps_ij;
        onsite_qij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = qij_ij;
        onsite_correction[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
            delta_t_ij + (onsite_lambda_h + onsite_lambda_xc) * qij_ij;
      }
    }
  }

  PawSpeciesRadialRuntimeData out;
  out.radial_grid_bohr = dataset.radial_grid;
  out.qij_radial_profiles = std::move(qij_radial);
  out.one_center_qij_radial_profiles = std::move(one_center_qij_radial);
  out.compensation_profiles_by_l = std::move(compensation_profiles_by_l);
  out.one_center_compensation_profiles_by_l = std::move(one_center_compensation_profiles_by_l);
  out.compensation_profile_second_derivatives_by_l = std::move(compensation_profile_second_derivatives_by_l);
  out.qij_multipole_moments = std::move(qij_multipole_moments);
  out.channel_multipole_terms = std::move(channel_multipole_terms);
  out.dij_delta_wave_profiles = std::move(dij_delta_wave_profiles);
  out.compensation_radius_bohr = compensation_radius_bohr;
  out.multipole_lmax = multipole_lmax;
  out.projector_l = pseudo.projector_l;
  out.channel_to_projector = channel_to_projector;
  out.channel_to_m = channel_to_m;
  out.onsite_delta_t_ha = std::move(onsite_delta_t);
  out.onsite_t_ae_ha = std::move(onsite_t_ae);
  out.onsite_t_ps_ha = std::move(onsite_t_ps);
  out.onsite_qij = std::move(onsite_qij);
  out.onsite_ref_rho_ij = std::move(onsite_ref_rho);
  out.onsite_correction_ha = std::move(onsite_correction);
  out.onsite_phi_ae = std::move(onsite_phi_ae);
  out.onsite_phi_ps = std::move(onsite_phi_ps);
  out.onsite_core_ae = std::move(onsite_core_ae);
  out.onsite_core_ps = std::move(onsite_core_ps);
  out.onsite_core_ps_hartree = std::move(onsite_core_ps_hartree);
  out.onsite_core_ps_hartree_source = std::move(onsite_core_ps_hartree_source);
  out.onsite_local_potential_ha = std::move(onsite_local_potential_ha);
  out.onsite_local_potential_source_rmax_bohr = onsite_local_potential_source_rmax_bohr;
  out.onsite_local_potential_had_leading_rmax_header = onsite_local_potential_had_leading_rmax_header;
  out.onsite_local_potential_parse_mode = std::move(onsite_local_potential_parse_mode);
  out.onsite_nuclear_charge = onsite_nuclear_charge;
  out.onsite_nuclear_charge_source = std::move(onsite_nuclear_charge_source);
  out.onsite_ref_nuclear_ae_no_core_ha = onsite_ref_nuclear_ae_no_core_ha;
  out.onsite_ref_nuclear_ae_with_core_ha = onsite_ref_nuclear_ae_with_core_ha;
  out.onsite_ref_local_ps_no_core_ha = onsite_ref_local_ps_no_core_ha;
  out.onsite_ref_local_ps_with_core_ha = onsite_ref_local_ps_with_core_ha;
  out.onsite_nuclear_ae_matrix_no_core_ha = std::move(onsite_nuclear_ae_matrix_no_core);
  out.onsite_local_ps_base_matrix_no_core_ha = std::move(onsite_local_ps_base_matrix_no_core);
  out.onsite_local_ps_comp_matrix_no_core_ha = std::move(onsite_local_ps_comp_matrix_no_core);
  out.onsite_local_ps_total_matrix_no_core_ha = std::move(onsite_local_ps_total_matrix_no_core);
  out.onsite_ref_nuclear_ae_no_core_matrix_contraction_ha =
      onsite_ref_nuclear_ae_no_core_matrix_contraction_ha;
  out.onsite_ref_local_ps_base_no_core_matrix_contraction_ha =
      onsite_ref_local_ps_base_no_core_matrix_contraction_ha;
  out.onsite_ref_local_ps_comp_no_core_matrix_contraction_ha =
      onsite_ref_local_ps_comp_no_core_matrix_contraction_ha;
  out.onsite_ref_local_ps_total_no_core_matrix_contraction_ha =
      onsite_ref_local_ps_total_no_core_matrix_contraction_ha;
  out.onsite_ref_charge_ae = onsite_ref_charge_ae;
  out.onsite_ref_charge_ps = onsite_ref_charge_ps;
  out.onsite_ref_charge_delta = onsite_ref_charge_delta;
  out.onsite_ref_q_contract = onsite_ref_q_contract;
  out.onsite_ref_charge_delta_minus_q = onsite_ref_charge_delta_minus_q;
  out.onsite_ref_kinetic_ae = onsite_ref_kinetic_ae;
  out.onsite_ref_kinetic_ps = onsite_ref_kinetic_ps;
  out.onsite_ref_hartree_ae = onsite_ref_hartree_ae;
  out.onsite_ref_hartree_ps = onsite_ref_hartree_ps;
  out.onsite_ref_hartree_ae_with_core_ha = onsite_ref_hartree_ae_with_core_ha;
  out.onsite_ref_hartree_ps_with_core_ha = onsite_ref_hartree_ps_with_core_ha;
  out.onsite_ref_hartree_ae_core_shift_ha = onsite_ref_hartree_ae_core_shift_ha;
  out.onsite_ref_hartree_ps_core_shift_ha = onsite_ref_hartree_ps_core_shift_ha;
  out.onsite_ref_xc_ae = onsite_ref_xc_ae;
  out.onsite_ref_xc_ps = onsite_ref_xc_ps;
  out.onsite_core_ae_integral_4pir2 = onsite_core_ae_integral_4pir2;
  out.onsite_core_ps_integral_4pir2 = onsite_core_ps_integral_4pir2;
  out.onsite_core_ps_hartree_integral_4pir2 = onsite_core_ps_hartree_integral_4pir2;
  out.onsite_core_ae_integral_raw_dr = onsite_core_ae_integral_raw_dr;
  out.onsite_core_ps_integral_raw_dr = onsite_core_ps_integral_raw_dr;
  out.onsite_core_ps_hartree_integral_raw_dr = onsite_core_ps_hartree_integral_raw_dr;
  out.onsite_core_hartree_ae_ha = onsite_core_hartree_ae_ha;
  out.onsite_core_hartree_ps_ha = onsite_core_hartree_ps_ha;
  out.onsite_core_xc_ae_ha = onsite_core_xc_ae_ha;
  out.onsite_core_xc_ps_ha = onsite_core_xc_ps_ha;
  out.onsite_dexc_ha =
      (dataset.has_dexc ? dataset.dexc_ev * materialdft::EV_TO_HA : 0.0)
      + onsite_core_xc_ae_ha;
  out.onsite_core_nuclear_ae_ha = onsite_core_nuclear_ae_ha;
  out.onsite_core_local_ps_ha = onsite_core_local_ps_ha;
  out.onsite_n_active = onsite_n_active;
  out.onsite_lambda_h = onsite_lambda_h;
  out.onsite_lambda_h_ae = onsite_lambda_h_ae;
  out.onsite_lambda_h_ps = onsite_lambda_h_ps;
  out.onsite_lambda_xc = onsite_lambda_xc;
  out.onsite_lambda_xc_ae = onsite_lambda_xc_ae;
  out.onsite_lambda_xc_ps = onsite_lambda_xc_ps;
  out.fallback_profile_count = fallback_count;
  return out;
}

std::vector<double> build_compensation_profile_from_rho_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<std::vector<double>>>& qij_radial_profiles,
    const std::vector<std::vector<double>>& rho_ij,
    int n_active,
    const char* context
) {
  if (n_active < 0) {
    throw std::invalid_argument(std::string(context) + ": n_active must be non-negative");
  }
  if (static_cast<int>(rho_ij.size()) < n_active) {
    throw std::invalid_argument(std::string(context) + ": rho_ij row mismatch");
  }
  if (species_data.radial_grid_bohr.empty()) {
    throw std::invalid_argument(std::string(context) + ": empty radial grid");
  }
  const int nr = static_cast<int>(species_data.radial_grid_bohr.size());
  std::vector<double> out(static_cast<std::size_t>(nr), 0.0);
  for (int i = 0; i < n_active; ++i) {
    if (static_cast<int>(rho_ij[static_cast<std::size_t>(i)].size()) < n_active) {
      throw std::invalid_argument(std::string(context) + ": rho_ij must be square");
    }
    if (static_cast<int>(qij_radial_profiles.size()) <= i) {
      throw std::invalid_argument(std::string(context) + ": qij profile row mismatch");
    }
    for (int j = 0; j < n_active; ++j) {
      if (static_cast<int>(qij_radial_profiles[static_cast<std::size_t>(i)].size()) <= j) {
        throw std::invalid_argument(std::string(context) + ": qij profile column mismatch");
      }
      const double coeff = rho_ij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      if (std::abs(coeff) <= 1e-30) {
        continue;
      }
      const auto& q_profile =
          qij_radial_profiles[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      if (static_cast<int>(q_profile.size()) != nr) {
        throw std::invalid_argument(std::string(context) + ": qij radial size mismatch");
      }
      for (int ir = 0; ir < nr; ++ir) {
        out[static_cast<std::size_t>(ir)] += coeff * q_profile[static_cast<std::size_t>(ir)];
      }
    }
  }
  return out;
}

std::vector<double> build_compensation_profile_from_rho_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<double>>& rho_ij,
    int n_active,
    const char* context
) {
  return build_compensation_profile_from_rho_matrix(
      species_data,
      species_data.qij_radial_profiles,
      rho_ij,
      n_active,
      context);
}

std::vector<double> evaluate_xc_potential_spherical(
    const std::vector<double>& r,
    const std::vector<double>& rho,
    const std::string& xc_functional
) {
  if (r.size() != rho.size()) {
    throw std::invalid_argument("evaluate_xc_potential_spherical: r/rho size mismatch");
  }
  std::vector<double> v_xc(r.size(), 0.0);
  if (xc_functional == "NONE") {
    return v_xc;
  }

  const auto rho_pos = clip_nonnegative_density(rho);
  if (xc_functional == "LDA") {
    const auto xc = materialdft::evaluate_lda_xc_unpolarized(rho_pos);
    if (xc.v_xc_ha.size() != rho_pos.size()) {
      throw std::runtime_error(
          "evaluate_xc_potential_spherical: unexpected LDA XC output size");
    }
    return xc.v_xc_ha;
  }

  const bool gga_pbe_like =
      (xc_functional == "PBE" || xc_functional == "LIBXC" || xc_functional == "LI");
  if (gga_pbe_like || xc_functional == "PBESOL") {
#ifndef MaterialDFT_HAS_LIBXC
    throw std::runtime_error(
        "evaluate_xc_potential_spherical: Libxc support is disabled for GGA functional");
#else
    int x_id = -1;
    int c_id = -1;
    if (gga_pbe_like) {
      x_id = XC_GGA_X_PBE;
      c_id = XC_GGA_C_PBE;
    } else {
#ifdef XC_GGA_X_PBE_SOL
#ifdef XC_GGA_C_PBE_SOL
      x_id = XC_GGA_X_PBE_SOL;
      c_id = XC_GGA_C_PBE_SOL;
#else
      throw std::runtime_error(
          "evaluate_xc_potential_spherical: XC_GGA_C_PBE_SOL unavailable in Libxc headers");
#endif
#else
      throw std::runtime_error(
          "evaluate_xc_potential_spherical: XC_GGA_X_PBE_SOL unavailable in Libxc headers");
#endif
    }

    std::vector<double> rho_eval(rho_pos.size(), 0.0);
    for (std::size_t i = 0; i < rho_pos.size(); ++i) {
      rho_eval[i] = std::max(1e-14, rho_pos[i]);
    }
    const auto drho_dr = radial_derivative_nonuniform(
        r,
        rho_eval,
        "evaluate_xc_potential_spherical:drho_dr");
    std::vector<double> sigma(r.size(), 0.0);
    for (std::size_t i = 0; i < r.size(); ++i) {
      sigma[i] = gga_sigma_from_radial_gradient(drho_dr[i]);
    }

    xc_func_type gga_x;
    xc_func_type gga_c;
    if (xc_func_init(&gga_x, x_id, XC_UNPOLARIZED) != 0) {
      throw std::runtime_error(
          "evaluate_xc_potential_spherical: failed to initialize GGA exchange functional");
    }
    if (xc_func_init(&gga_c, c_id, XC_UNPOLARIZED) != 0) {
      xc_func_end(&gga_x);
      throw std::runtime_error(
          "evaluate_xc_potential_spherical: failed to initialize GGA correlation functional");
    }

    std::vector<double> exc_x(r.size(), 0.0);
    std::vector<double> vrho_x(r.size(), 0.0);
    std::vector<double> vsigma_x(r.size(), 0.0);
    std::vector<double> exc_c(r.size(), 0.0);
    std::vector<double> vrho_c(r.size(), 0.0);
    std::vector<double> vsigma_c(r.size(), 0.0);
    const int n = static_cast<int>(r.size());
    xc_gga_exc_vxc(
        &gga_x,
        n,
        rho_eval.data(),
        sigma.data(),
        exc_x.data(),
        vrho_x.data(),
        vsigma_x.data());
    xc_gga_exc_vxc(
        &gga_c,
        n,
        rho_eval.data(),
        sigma.data(),
        exc_c.data(),
        vrho_c.data(),
        vsigma_c.data());
    xc_func_end(&gga_x);
    xc_func_end(&gga_c);

    std::vector<double> vrho(r.size(), 0.0);
    std::vector<double> vsigma(r.size(), 0.0);
    for (std::size_t i = 0; i < r.size(); ++i) {
      vrho[i] = vrho_x[i] + vrho_c[i];
      vsigma[i] = vsigma_x[i] + vsigma_c[i];
    }
    std::vector<double> radial_flux(r.size(), 0.0);
    for (std::size_t i = 0; i < r.size(); ++i) {
      radial_flux[i] = r[i] * r[i] * vsigma[i] * drho_dr[i];
    }
    const auto dflux_dr = radial_derivative_nonuniform(
        r,
        radial_flux,
        "evaluate_xc_potential_spherical:dflux_dr");
    for (std::size_t i = 0; i < r.size(); ++i) {
      double r2 = r[i] * r[i];
      if (r2 <= 1e-16 && r.size() > 1) {
        r2 = std::max(r[1] * r[1], 1e-16);
      } else {
        r2 = std::max(r2, 1e-16);
      }
      const double div_term = dflux_dr[i] / r2;
      v_xc[i] = vrho[i] - 2.0 * div_term;
    }
    return v_xc;
#endif
  }

  throw std::invalid_argument(
      "evaluate_xc_potential_spherical: unsupported XC functional label");
}

struct LdaXcResponseKernel {
  std::vector<double> linear;
  std::vector<double> curvature;
};

void vasp_xc_excor_der_para(double rho, int nder, std::array<double, 4>& exca);

double spherical_harmonic_y00_normalization() {
  return 1.0 / std::sqrt(4.0 * materialdft::PI);
}

double independent_lm_linear_response_increment(double kernel_linear, double delta_rho_lm) {
  return kernel_linear * delta_rho_lm;
}

double local_monopole_back_response_increment(
    double kernel_curvature,
    double y00,
    double nonspherical_density_norm2
) {
  return 0.5 * kernel_curvature * y00 * nonspherical_density_norm2;
}

LdaXcResponseKernel evaluate_lda_xc_response_kernel(
    const std::vector<double>& rho
) {
  if (rho.empty()) {
    return {};
  }
  const auto rho_pos = clip_nonnegative_density(rho);
  LdaXcResponseKernel out;
  out.linear.assign(rho_pos.size(), 0.0);
  out.curvature.assign(rho_pos.size(), 0.0);
  for (std::size_t i = 0; i < rho_pos.size(); ++i) {
    if (rho_pos[i] <= 0.0) {
      continue;
    }
    std::array<double, 4> exca{};
    vasp_xc_excor_der_para(rho_pos[i], 1, exca);
    out.linear[i] = exca[2] * materialdft::EV_TO_HA;
    out.curvature[i] = exca[3] * materialdft::EV_TO_HA;
  }
  return out;
}

void add_nonspherical_lda_xc_response(
    std::vector<std::vector<double>>& v_lm,
    const std::vector<std::vector<double>>& rho_lm,
    const std::vector<double>& rho_spherical
) {
  if (v_lm.empty() && rho_lm.empty()) {
    return;
  }
  if (v_lm.size() != rho_lm.size()) {
    throw std::invalid_argument(
        "add_nonspherical_lda_xc_response: LM component count mismatch");
  }
  const auto kernel = evaluate_lda_xc_response_kernel(rho_spherical);
  const std::size_t nr = kernel.linear.size();
  if (nr == 0 || v_lm.size() <= 1) {
    return;
  }
  for (std::size_t lm = 0; lm < v_lm.size(); ++lm) {
    if (v_lm[lm].size() != nr || rho_lm[lm].size() != nr) {
      throw std::invalid_argument(
          "add_nonspherical_lda_xc_response: LM radial size mismatch");
    }
  }

  for (std::size_t ir = 0; ir < nr; ++ir) {
    double nonspherical_norm2 = 0.0;
    for (std::size_t lm = 1; lm < v_lm.size(); ++lm) {
      const double delta_rho_lm = rho_lm[lm][ir];
      nonspherical_norm2 += delta_rho_lm * delta_rho_lm;
      v_lm[lm][ir] += independent_lm_linear_response_increment(
          kernel.linear[ir],
          delta_rho_lm);
    }
    v_lm.front()[ir] += local_monopole_back_response_increment(
        kernel.curvature[ir],
        spherical_harmonic_y00_normalization(),
        nonspherical_norm2);
  }
}

py::dict test_nonspherical_lda_xc_response_surface() {
  const std::vector<double> rho_spherical = {0.12, 0.24, 0.36};
  const std::vector<std::vector<double>> rho_lm = {
      {0.0, 0.0, 0.0},
      {0.010, -0.015, 0.020},
      {-0.030, 0.025, 0.010},
      {0.0, 0.0, 0.0}};
  std::vector<std::vector<double>> v_lm(
      rho_lm.size(),
      std::vector<double>(rho_spherical.size(), 0.0));
  add_nonspherical_lda_xc_response(v_lm, rho_lm, rho_spherical);
  const auto kernel = evaluate_lda_xc_response_kernel(rho_spherical);

  double independent_lm_residual_max = 0.0;
  double monopole_back_response_projection_residual_max = 0.0;
  for (std::size_t lm = 1; lm < rho_lm.size(); ++lm) {
    for (std::size_t ir = 0; ir < rho_spherical.size(); ++ir) {
      const double expected = independent_lm_linear_response_increment(
          kernel.linear[ir],
          rho_lm[lm][ir]);
      independent_lm_residual_max =
          std::max(independent_lm_residual_max, std::abs(v_lm[lm][ir] - expected));
    }
  }
  for (std::size_t ir = 0; ir < rho_spherical.size(); ++ir) {
    double nonspherical_norm2 = 0.0;
    for (std::size_t lm = 1; lm < rho_lm.size(); ++lm) {
      nonspherical_norm2 += rho_lm[lm][ir] * rho_lm[lm][ir];
    }
    const double expected = local_monopole_back_response_increment(
        kernel.curvature[ir],
        spherical_harmonic_y00_normalization(),
        nonspherical_norm2);
    monopole_back_response_projection_residual_max =
        std::max(monopole_back_response_projection_residual_max,
                 std::abs(v_lm.front()[ir] - expected));
  }

  std::vector<std::vector<double>> rho_lm_single = rho_lm;
  for (std::size_t ir = 0; ir < rho_spherical.size(); ++ir) {
    rho_lm_single[2][ir] = 0.0;
  }
  std::vector<std::vector<double>> v_lm_single(
      rho_lm_single.size(),
      std::vector<double>(rho_spherical.size(), 0.0));
  add_nonspherical_lda_xc_response(v_lm_single, rho_lm_single, rho_spherical);
  double lm_independence_residual_max = 0.0;
  for (std::size_t ir = 0; ir < rho_spherical.size(); ++ir) {
    lm_independence_residual_max =
        std::max(lm_independence_residual_max, std::abs(v_lm[1][ir] - v_lm_single[1][ir]));
  }

  std::vector<std::vector<double>> rho_lm_rot_a = {
      {0.0, 0.0, 0.0},
      {0.018, -0.012, 0.009},
      {0.0, 0.0, 0.0},
      {0.0, 0.0, 0.0}};
  std::vector<std::vector<double>> rho_lm_rot_b = {
      {0.0, 0.0, 0.0},
      {0.0, 0.0, 0.0},
      {0.018, -0.012, 0.009},
      {0.0, 0.0, 0.0}};
  std::vector<std::vector<double>> v_lm_rot_a(
      rho_lm_rot_a.size(),
      std::vector<double>(rho_spherical.size(), 0.0));
  std::vector<std::vector<double>> v_lm_rot_b(
      rho_lm_rot_b.size(),
      std::vector<double>(rho_spherical.size(), 0.0));
  add_nonspherical_lda_xc_response(v_lm_rot_a, rho_lm_rot_a, rho_spherical);
  add_nonspherical_lda_xc_response(v_lm_rot_b, rho_lm_rot_b, rho_spherical);
  double monopole_rotation_residual_max = 0.0;
  for (std::size_t ir = 0; ir < rho_spherical.size(); ++ir) {
    monopole_rotation_residual_max =
        std::max(monopole_rotation_residual_max,
                 std::abs(v_lm_rot_a.front()[ir] - v_lm_rot_b.front()[ir]));
  }

  std::vector<std::vector<double>> v_lm_low_density = {
      {0.0, 0.0, 0.0},
      {0.02, -0.01, 0.03},
      {-0.015, 0.02, -0.01},
      {0.01, 0.0, -0.02}};
  std::vector<std::vector<double>> rho_lm_low_density = v_lm_low_density;
  for (auto& row : v_lm_low_density) {
    std::fill(row.begin(), row.end(), 0.0);
  }
  const std::vector<double> rho_low_density = {0.0, -1.0e-12, 1.0e-14};
  add_nonspherical_lda_xc_response(v_lm_low_density, rho_lm_low_density, rho_low_density);
  bool low_density_response_finite = true;
  for (const auto& row : v_lm_low_density) {
    for (double value : row) {
      low_density_response_finite = low_density_response_finite && std::isfinite(value);
    }
  }

  bool lm_size_mismatch_raises = false;
  try {
    std::vector<std::vector<double>> bad_v = {
        {0.0, 0.0, 0.0},
        {0.0, 0.0}};
    std::vector<std::vector<double>> bad_rho = {
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0}};
    add_nonspherical_lda_xc_response(bad_v, bad_rho, rho_spherical);
  } catch (const std::invalid_argument&) {
    lm_size_mismatch_raises = true;
  }

  std::vector<std::vector<double>> v_lm_ae(
      rho_lm.size(),
      std::vector<double>(rho_spherical.size(), 0.0));
  std::vector<std::vector<double>> v_lm_ps(
      rho_lm.size(),
      std::vector<double>(rho_spherical.size(), 0.0));
  add_nonspherical_lda_xc_response(v_lm_ae, rho_lm, rho_spherical);
  add_nonspherical_lda_xc_response(v_lm_ps, rho_lm, rho_spherical);
  double ae_ps_contract_residual_max = 0.0;
  for (std::size_t lm = 0; lm < rho_lm.size(); ++lm) {
    for (std::size_t ir = 0; ir < rho_spherical.size(); ++ir) {
      ae_ps_contract_residual_max =
          std::max(ae_ps_contract_residual_max,
                   std::abs(v_lm_ae[lm][ir] - v_lm_ps[lm][ir]));
    }
  }

  const double y00 = spherical_harmonic_y00_normalization();
  py::dict out;
  out["rho_points"] = static_cast<int>(rho_spherical.size());
  out["lm_components"] = static_cast<int>(rho_lm.size());
  out["y00"] = y00;
  out["y00_formula_residual"] = y00 - 1.0 / std::sqrt(4.0 * materialdft::PI);
  out["independent_lm_linear_residual_max"] = independent_lm_residual_max;
  out["lm_independence_residual_max"] = lm_independence_residual_max;
  out["monopole_back_response_projection_residual_max"] =
      monopole_back_response_projection_residual_max;
  out["monopole_back_response_rotation_residual_max"] =
      monopole_rotation_residual_max;
  out["local_monopole_response_status"] = "implemented_local_second_order_projection";
  out["lm_size_mismatch_raises"] = lm_size_mismatch_raises;
  out["low_density_response_finite"] = low_density_response_finite;
  out["ae_ps_contract_residual_max"] = ae_ps_contract_residual_max;
  out["linear_kernel_finite"] = std::all_of(
      kernel.linear.begin(),
      kernel.linear.end(),
      [](double value) { return std::isfinite(value); });
  out["curvature_kernel_finite"] = std::all_of(
      kernel.curvature.begin(),
      kernel.curvature.end(),
      [](double value) { return std::isfinite(value); });
  return out;
}

std::vector<double> solve_dense_linear_system(
    std::vector<std::vector<double>> a,
    std::vector<double> b,
    const char* context
) {
  const int n = static_cast<int>(a.size());
  if (n <= 0 || static_cast<int>(b.size()) != n) {
    throw std::invalid_argument(std::string(context) + ": dimension mismatch");
  }
  for (const auto& row : a) {
    if (static_cast<int>(row.size()) != n) {
      throw std::invalid_argument(std::string(context) + ": matrix must be square");
    }
  }
  for (int k = 0; k < n; ++k) {
    int pivot = k;
    double pivot_abs = std::abs(a[static_cast<std::size_t>(k)][static_cast<std::size_t>(k)]);
    for (int i = k + 1; i < n; ++i) {
      const double candidate =
          std::abs(a[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)]);
      if (candidate > pivot_abs) {
        pivot = i;
        pivot_abs = candidate;
      }
    }
    if (!(pivot_abs > 1e-20)) {
      throw std::runtime_error(std::string(context) + ": singular normal matrix");
    }
    if (pivot != k) {
      std::swap(a[static_cast<std::size_t>(pivot)], a[static_cast<std::size_t>(k)]);
      std::swap(b[static_cast<std::size_t>(pivot)], b[static_cast<std::size_t>(k)]);
    }
    const double diag = a[static_cast<std::size_t>(k)][static_cast<std::size_t>(k)];
    for (int j = k; j < n; ++j) {
      a[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)] /= diag;
    }
    b[static_cast<std::size_t>(k)] /= diag;
    for (int i = 0; i < n; ++i) {
      if (i == k) {
        continue;
      }
      const double factor = a[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
      if (std::abs(factor) <= 1e-30) {
        continue;
      }
      for (int j = k; j < n; ++j) {
        a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] -=
            factor * a[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)];
      }
      b[static_cast<std::size_t>(i)] -= factor * b[static_cast<std::size_t>(k)];
    }
  }
  return b;
}

std::vector<std::vector<double>> fit_initial_paw_rho_matrix_from_density_target(
    const std::vector<double>& rho_target_ps_comp,
    const PawSpeciesRadialRuntimeData& species_data
) {
  const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
  auto out = make_zero_square_matrix(
      std::max(1, nproj),
      "fit_initial_paw_rho_matrix_from_density_target");
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  if (n_active <= 0) {
    return out;
  }
  if (rho_target_ps_comp.size() != species_data.radial_grid_bohr.size()) {
    throw std::invalid_argument(
        "fit_initial_paw_rho_matrix_from_density_target: radial target size mismatch");
  }

  std::vector<std::pair<int, int>> pairs;
  std::vector<std::vector<double>> basis_functions;
  for (int i = 0; i < n_active; ++i) {
    for (int j = i; j < n_active; ++j) {
      if (species_data.projector_l[static_cast<std::size_t>(i)]
          != species_data.projector_l[static_cast<std::size_t>(j)]) {
        continue;
      }
      auto rho_basis = make_zero_square_matrix(
          n_active,
          "fit_initial_paw_rho_matrix_from_density_target:rho_basis");
      rho_basis[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = 1.0;
      if (i != j) {
        rho_basis[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = 1.0;
      }
      auto basis = build_density_from_partial_waves(
          species_data.radial_grid_bohr,
          rho_basis,
          species_data.onsite_phi_ps,
          &species_data.projector_l,
          n_active);
      const auto comp_basis = build_compensation_profile_from_rho_matrix(
          species_data,
          rho_basis,
          n_active,
          "fit_initial_paw_rho_matrix_from_density_target:comp_basis");
      for (std::size_t ir = 0; ir < basis.size(); ++ir) {
        basis[ir] += comp_basis[ir];
      }
      pairs.emplace_back(i, j);
      basis_functions.push_back(std::move(basis));
    }
  }
  if (basis_functions.empty()) {
    return out;
  }

  const int n_basis = static_cast<int>(basis_functions.size());
  auto normal = make_zero_square_matrix(
      n_basis,
      "fit_initial_paw_rho_matrix_from_density_target:normal");
  std::vector<double> rhs(static_cast<std::size_t>(n_basis), 0.0);
  double diag_mean = 0.0;
  for (int a = 0; a < n_basis; ++a) {
    rhs[static_cast<std::size_t>(a)] = radial_integral_4pi_product(
        species_data.radial_grid_bohr,
        basis_functions[static_cast<std::size_t>(a)],
        rho_target_ps_comp,
        "fit_initial_paw_rho_matrix_from_density_target:rhs");
    for (int b = a; b < n_basis; ++b) {
      const double value = radial_integral_4pi_product(
          species_data.radial_grid_bohr,
          basis_functions[static_cast<std::size_t>(a)],
          basis_functions[static_cast<std::size_t>(b)],
          "fit_initial_paw_rho_matrix_from_density_target:normal");
      normal[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] = value;
      normal[static_cast<std::size_t>(b)][static_cast<std::size_t>(a)] = value;
      if (a == b) {
        diag_mean += std::abs(value);
      }
    }
  }
  diag_mean /= static_cast<double>(n_basis);
  const double reg = std::max(1e-12, 1e-10 * std::max(1.0, diag_mean));
  for (int a = 0; a < n_basis; ++a) {
    normal[static_cast<std::size_t>(a)][static_cast<std::size_t>(a)] += reg;
  }
  const auto coeffs = solve_dense_linear_system(
      normal,
      rhs,
      "fit_initial_paw_rho_matrix_from_density_target:solve");
  for (int a = 0; a < n_basis; ++a) {
    const auto [i, j] = pairs[static_cast<std::size_t>(a)];
    const double value = coeffs[static_cast<std::size_t>(a)];
    out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = value;
    out[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = value;
  }
  return out;
}

std::vector<std::vector<double>> build_paw_one_center_total_from_rho_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<double>>& rho_projector,
    const std::string& xc_functional
) {
  const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  auto out = make_zero_square_matrix(
      std::max(1, n_active),
      "build_paw_one_center_total_from_rho_matrix");
  if (n_active <= 0) {
    return out;
  }
  if (static_cast<int>(rho_projector.size()) < n_active) {
    throw std::invalid_argument(
        "build_paw_one_center_total_from_rho_matrix: rho row mismatch");
  }
  auto rho_active = make_zero_square_matrix(
      n_active,
      "build_paw_one_center_total_from_rho_matrix:rho_active");
  for (int i = 0; i < n_active; ++i) {
    if (static_cast<int>(rho_projector[static_cast<std::size_t>(i)].size()) < n_active) {
      throw std::invalid_argument(
          "build_paw_one_center_total_from_rho_matrix: rho column mismatch");
    }
    for (int j = 0; j < n_active; ++j) {
      rho_active[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          rho_projector[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
    }
  }

  const auto rho_ae = build_density_from_partial_waves(
      species_data.radial_grid_bohr,
      rho_active,
      species_data.onsite_phi_ae,
      &species_data.projector_l,
      n_active);
  const auto rho_ps = build_density_from_partial_waves(
      species_data.radial_grid_bohr,
      rho_active,
      species_data.onsite_phi_ps,
      &species_data.projector_l,
      n_active);
  const auto rho_comp = build_compensation_profile_from_rho_matrix(
      species_data,
      rho_active,
      n_active,
      "build_paw_one_center_total_from_rho_matrix:rho_comp");
  auto rho_ps_comp = rho_ps;
  for (std::size_t ir = 0; ir < rho_ps_comp.size(); ++ir) {
    rho_ps_comp[ir] += rho_comp[ir];
  }

  const auto v_h_ae = hartree_potential_spherical(species_data.radial_grid_bohr, rho_ae);
  const auto v_h_ps = hartree_potential_spherical(species_data.radial_grid_bohr, rho_ps_comp);
  const auto v_xc_ae = evaluate_xc_potential_spherical(
      species_data.radial_grid_bohr,
      rho_ae,
      xc_functional);
  const auto v_xc_ps = evaluate_xc_potential_spherical(
      species_data.radial_grid_bohr,
      rho_ps_comp,
      xc_functional);

  const auto hartree_ae_matrix = build_potential_matrix_from_partial_waves(
      species_data.radial_grid_bohr,
      v_h_ae,
      species_data.onsite_phi_ae,
      species_data.projector_l,
      n_active,
      "build_paw_one_center_total_from_rho_matrix:hartree_ae_matrix");
  const auto hartree_ps_base_matrix = build_potential_matrix_from_partial_waves(
      species_data.radial_grid_bohr,
      v_h_ps,
      species_data.onsite_phi_ps,
      species_data.projector_l,
      n_active,
      "build_paw_one_center_total_from_rho_matrix:hartree_ps_base_matrix");
  const auto xc_ae_matrix = build_potential_matrix_from_partial_waves(
      species_data.radial_grid_bohr,
      v_xc_ae,
      species_data.onsite_phi_ae,
      species_data.projector_l,
      n_active,
      "build_paw_one_center_total_from_rho_matrix:xc_ae_matrix");
  const auto xc_ps_base_matrix = build_potential_matrix_from_partial_waves(
      species_data.radial_grid_bohr,
      v_xc_ps,
      species_data.onsite_phi_ps,
      species_data.projector_l,
      n_active,
      "build_paw_one_center_total_from_rho_matrix:xc_ps_base_matrix");

  for (int i = 0; i < n_active; ++i) {
    for (int j = 0; j < n_active; ++j) {
      double hartree_ps_comp = 0.0;
      double xc_ps_comp = 0.0;
      if (static_cast<int>(species_data.qij_radial_profiles.size()) > i
          && static_cast<int>(species_data.qij_radial_profiles[static_cast<std::size_t>(i)].size()) > j) {
        const auto& q_profile =
            species_data.qij_radial_profiles[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        hartree_ps_comp = radial_integral_4pi_product(
            species_data.radial_grid_bohr,
            q_profile,
            v_h_ps,
            "build_paw_one_center_total_from_rho_matrix:hartree_ps_comp");
        xc_ps_comp = radial_integral_4pi_product(
            species_data.radial_grid_bohr,
            q_profile,
            v_xc_ps,
            "build_paw_one_center_total_from_rho_matrix:xc_ps_comp");
      }
      const double nuclear_ae =
          (static_cast<int>(species_data.onsite_nuclear_ae_matrix_no_core_ha.size()) > i
           && static_cast<int>(species_data.onsite_nuclear_ae_matrix_no_core_ha[static_cast<std::size_t>(i)].size()) > j)
          ? species_data.onsite_nuclear_ae_matrix_no_core_ha[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          : 0.0;
      const double local_ps_base =
          (static_cast<int>(species_data.onsite_local_ps_base_matrix_no_core_ha.size()) > i
           && static_cast<int>(species_data.onsite_local_ps_base_matrix_no_core_ha[static_cast<std::size_t>(i)].size()) > j)
          ? species_data.onsite_local_ps_base_matrix_no_core_ha[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          : 0.0;
      const double local_ps_comp =
          (static_cast<int>(species_data.onsite_local_ps_comp_matrix_no_core_ha.size()) > i
           && static_cast<int>(species_data.onsite_local_ps_comp_matrix_no_core_ha[static_cast<std::size_t>(i)].size()) > j)
          ? species_data.onsite_local_ps_comp_matrix_no_core_ha[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          : 0.0;
      out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          species_data.onsite_delta_t_ha[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          + nuclear_ae
          + hartree_ae_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          + xc_ae_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          - local_ps_base
          - local_ps_comp
          - hartree_ps_base_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          - hartree_ps_comp
          - xc_ps_base_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          - xc_ps_comp;
    }
  }
  return out;
}

PawPseudoOneCenterMatrixDoubleCountingTerms build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<double>>& rho_projector,
    const std::string& xc_functional
) {
  const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  PawPseudoOneCenterMatrixDoubleCountingTerms out;
  if (n_active <= 0) {
    return out;
  }
  if (static_cast<int>(rho_projector.size()) < n_active) {
    throw std::invalid_argument(
        "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix: rho row mismatch");
  }
  auto rho_active = make_zero_square_matrix(
      n_active,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:rho_active");
  for (int i = 0; i < n_active; ++i) {
    if (static_cast<int>(rho_projector[static_cast<std::size_t>(i)].size()) < n_active) {
      throw std::invalid_argument(
          "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix: rho column mismatch");
    }
    for (int j = 0; j < n_active; ++j) {
      rho_active[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          rho_projector[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
    }
  }

  const auto rho_ps = build_density_from_partial_waves(
      species_data.radial_grid_bohr,
      rho_active,
      species_data.onsite_phi_ps,
      &species_data.projector_l,
      n_active);
  const auto rho_comp = build_compensation_profile_from_rho_matrix(
      species_data,
      rho_active,
      n_active,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:rho_comp");
  auto rho_ps_comp = rho_ps;
  for (std::size_t ir = 0; ir < rho_ps_comp.size(); ++ir) {
    rho_ps_comp[ir] += rho_comp[ir];
  }
  auto rho_ps_xc = rho_ps_comp;
  if (species_data.onsite_core_ps.size() == rho_ps_xc.size()) {
    for (std::size_t ir = 0; ir < rho_ps_xc.size(); ++ir) {
      rho_ps_xc[ir] += species_data.onsite_core_ps[ir];
    }
  }

  const auto v_h_ps = hartree_potential_spherical(species_data.radial_grid_bohr, rho_ps_comp);
  const auto v_xc_ps = evaluate_xc_potential_spherical(
      species_data.radial_grid_bohr,
      rho_ps_xc,
      xc_functional);
  const double e_h_ps = hartree_energy_spherical(species_data.radial_grid_bohr, rho_ps_comp);
  const double e_xc_ps = xc_energy_spherical(species_data.radial_grid_bohr, rho_ps_xc, xc_functional);

  const auto hartree_ps_base_matrix = build_potential_matrix_from_partial_waves(
      species_data.radial_grid_bohr,
      v_h_ps,
      species_data.onsite_phi_ps,
      species_data.projector_l,
      n_active,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:hartree_ps_base_matrix");
  const auto xc_ps_base_matrix = build_potential_matrix_from_partial_waves(
      species_data.radial_grid_bohr,
      v_xc_ps,
      species_data.onsite_phi_ps,
      species_data.projector_l,
      n_active,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:xc_ps_base_matrix");

  auto kinetic_matrix = make_zero_square_matrix(
      n_active,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:kinetic_matrix");
  auto local_matrix = make_zero_square_matrix(
      n_active,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:local_matrix");
  auto hartree_matrix = make_zero_square_matrix(
      n_active,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:hartree_matrix");
  auto xc_matrix = make_zero_square_matrix(
      n_active,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:xc_matrix");
  for (int i = 0; i < n_active; ++i) {
    for (int j = 0; j < n_active; ++j) {
      kinetic_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          species_data.onsite_t_ps_ha[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
      const double local_base =
          (static_cast<int>(species_data.onsite_local_ps_base_matrix_no_core_ha.size()) > i
           && static_cast<int>(species_data.onsite_local_ps_base_matrix_no_core_ha[static_cast<std::size_t>(i)].size()) > j)
          ? species_data.onsite_local_ps_base_matrix_no_core_ha[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          : 0.0;
      const double local_comp =
          (static_cast<int>(species_data.onsite_local_ps_comp_matrix_no_core_ha.size()) > i
           && static_cast<int>(species_data.onsite_local_ps_comp_matrix_no_core_ha[static_cast<std::size_t>(i)].size()) > j)
          ? species_data.onsite_local_ps_comp_matrix_no_core_ha[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          : 0.0;
      local_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          local_base + local_comp;
      double hartree_comp = 0.0;
      double xc_comp = 0.0;
      if (static_cast<int>(species_data.qij_radial_profiles.size()) > i
          && static_cast<int>(species_data.qij_radial_profiles[static_cast<std::size_t>(i)].size()) > j) {
        const auto& q_profile =
            species_data.qij_radial_profiles[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        hartree_comp = radial_integral_4pi_product(
            species_data.radial_grid_bohr,
            q_profile,
            v_h_ps,
            "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:hartree_ps_comp");
        xc_comp = radial_integral_4pi_product(
            species_data.radial_grid_bohr,
            q_profile,
            v_xc_ps,
            "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:xc_ps_comp");
      }
      hartree_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          hartree_ps_base_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          + hartree_comp;
      xc_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          xc_ps_base_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          + xc_comp;
    }
  }

  out.kinetic_energy_ha = contraction_ij(
      rho_active,
      kinetic_matrix,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:kinetic_energy");
  out.local_energy_ha = contraction_ij(
      rho_active,
      local_matrix,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:local_energy");
  out.hartree_energy_ha = e_h_ps;
  out.xc_energy_ha = e_xc_ps;
  out.kinetic_expectation_ha = out.kinetic_energy_ha;
  out.local_expectation_ha = out.local_energy_ha;
  out.hartree_expectation_ha = contraction_ij(
      rho_active,
      hartree_matrix,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:hartree_expectation");
  out.xc_expectation_ha = contraction_ij(
      rho_active,
      xc_matrix,
      "build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix:xc_expectation");
  out.energy_ha =
      out.kinetic_energy_ha + out.local_energy_ha + out.hartree_energy_ha + out.xc_energy_ha;
  out.band_expectation_ha =
      out.kinetic_expectation_ha + out.local_expectation_ha
      + out.hartree_expectation_ha + out.xc_expectation_ha;
  out.pawpsdc_ha = out.band_expectation_ha - out.energy_ha;
  out.scalar_pawpsdc_ha =
      out.hartree_energy_ha - out.xc_energy_ha + out.xc_expectation_ha;
  return out;
}

struct VaspOneCenterRadialGrid {
  int nmax = 0;
  double h = 0.0;
  std::vector<double> r;
  std::vector<double> si;
};

std::vector<double> vasp_simpson_weights_on_log_grid(const std::vector<double>& radial_grid) {
  const int nmax = static_cast<int>(radial_grid.size());
  std::vector<double> weights(static_cast<std::size_t>(nmax), 0.0);
  if (nmax < 3) {
    return weights;
  }
  const double h = std::log(radial_grid.back() / radial_grid.front()) / static_cast<double>(nmax - 1);
  for (int k = nmax - 1; k >= 2; k -= 2) {
    weights[static_cast<std::size_t>(k)] += radial_grid[static_cast<std::size_t>(k)] * h / 3.0;
    weights[static_cast<std::size_t>(k - 1)] = 4.0 * radial_grid[static_cast<std::size_t>(k - 1)] * h / 3.0;
    weights[static_cast<std::size_t>(k - 2)] += radial_grid[static_cast<std::size_t>(k - 2)] * h / 3.0;
  }
  return weights;
}

VaspOneCenterRadialGrid make_vasp_one_center_radial_grid(const std::vector<double>& radial_grid_raw) {
  if (radial_grid_raw.size() < 3 || radial_grid_raw.front() <= 0.0 || radial_grid_raw.back() <= radial_grid_raw.front()) {
    throw std::invalid_argument("make_vasp_one_center_radial_grid: invalid radial grid");
  }
  VaspOneCenterRadialGrid grid;
  grid.nmax = static_cast<int>(radial_grid_raw.size());
  grid.r = radial_grid_raw;
  grid.h = std::log(grid.r.back() / grid.r.front()) / static_cast<double>(grid.nmax - 1);
  grid.si = vasp_simpson_weights_on_log_grid(grid.r);
  return grid;
}

void radial_one_center_hartree(
    int L,
    const VaspOneCenterRadialGrid& grid,
    const std::vector<double>& rho,
    std::vector<double>& pot,
    double& dhartree);
py::dict test_radial_one_center_hartree_placeholder();

std::vector<std::vector<double>> build_paw_raw_radial_multipoles_from_lm_occupancy(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& rho_lm_flat,
    const std::vector<std::vector<double>>& waves,
    bool include_compensation,
    const char* context);

void log_grid_radial_derivative(
    const VaspOneCenterRadialGrid& grid,
    const std::vector<double>& rho,
    std::vector<double>& drho
) {
  // Differentiate on x=log(r), then apply d/d r = (1/r) d/d x.
  // This matches the radial-log-mesh structure used by libPAW-style grids.
  const int n = grid.nmax;
  if (static_cast<int>(rho.size()) != n || static_cast<int>(grid.r.size()) != n) {
    throw std::invalid_argument("log_grid_radial_derivative: radial grid/rho size mismatch");
  }
  if (n < 2) {
    throw std::invalid_argument("log_grid_radial_derivative: at least two radial points are required");
  }
  drho.assign(static_cast<std::size_t>(n), 0.0);

  std::vector<double> log_r(static_cast<std::size_t>(n), 0.0);
  for (int i = 0; i < n; ++i) {
    if (grid.r[static_cast<std::size_t>(i)] <= 0.0) {
      throw std::invalid_argument("log_grid_radial_derivative: radial grid must be positive");
    }
    log_r[static_cast<std::size_t>(i)] = std::log(grid.r[static_cast<std::size_t>(i)]);
  }

  auto apply_chain_rule = [&]() {
    for (int i = 0; i < n; ++i) {
      drho[static_cast<std::size_t>(i)] /= grid.r[static_cast<std::size_t>(i)];
    }
  };

  bool uniform_log_mesh = n >= 5;
  const double h0 = log_r[1] - log_r[0];
  if (h0 <= 0.0) {
    uniform_log_mesh = false;
  }
  for (int i = 1; i < n - 1 && uniform_log_mesh; ++i) {
    const double h = log_r[static_cast<std::size_t>(i + 1)] - log_r[static_cast<std::size_t>(i)];
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon()
        * std::max(1.0, std::abs(h0));
    uniform_log_mesh = h > 0.0 && std::abs(h - h0) <= tolerance;
  }

  if (uniform_log_mesh) {
    const double inv_12h = 1.0 / (12.0 * h0);
    drho[0] = (-25.0 * rho[0] + 48.0 * rho[1] - 36.0 * rho[2]
               + 16.0 * rho[3] - 3.0 * rho[4]) * inv_12h;
    drho[1] = (-3.0 * rho[0] - 10.0 * rho[1] + 18.0 * rho[2]
               - 6.0 * rho[3] + rho[4]) * inv_12h;
    for (int i = 2; i <= n - 3; ++i) {
      drho[static_cast<std::size_t>(i)] =
          (rho[static_cast<std::size_t>(i - 2)]
           - 8.0 * rho[static_cast<std::size_t>(i - 1)]
           + 8.0 * rho[static_cast<std::size_t>(i + 1)]
           - rho[static_cast<std::size_t>(i + 2)])
          * inv_12h;
    }
    drho[static_cast<std::size_t>(n - 2)] =
        (-rho[static_cast<std::size_t>(n - 5)]
         + 6.0 * rho[static_cast<std::size_t>(n - 4)]
         - 18.0 * rho[static_cast<std::size_t>(n - 3)]
         + 10.0 * rho[static_cast<std::size_t>(n - 2)]
         + 3.0 * rho[static_cast<std::size_t>(n - 1)])
        * inv_12h;
    drho[static_cast<std::size_t>(n - 1)] =
        (3.0 * rho[static_cast<std::size_t>(n - 5)]
         - 16.0 * rho[static_cast<std::size_t>(n - 4)]
         + 36.0 * rho[static_cast<std::size_t>(n - 3)]
         - 48.0 * rho[static_cast<std::size_t>(n - 2)]
         + 25.0 * rho[static_cast<std::size_t>(n - 1)])
        * inv_12h;
    apply_chain_rule();
    return;
  }

  if (n == 2) {
    const double h = log_r[1] - log_r[0];
    if (h <= 0.0) {
      throw std::invalid_argument("log_grid_radial_derivative: radial grid must be increasing");
    }
    drho[0] = (rho[1] - rho[0]) / h;
    drho[1] = drho[0];
    apply_chain_rule();
    return;
  }

  auto derivative_at = [&](int i0, int i1, int i2, int eval) {
    const double x0 = log_r[static_cast<std::size_t>(i0)];
    const double x1 = log_r[static_cast<std::size_t>(i1)];
    const double x2 = log_r[static_cast<std::size_t>(i2)];
    const double x = log_r[static_cast<std::size_t>(eval)];
    if (!(x0 < x1 && x1 < x2)) {
      throw std::invalid_argument("log_grid_radial_derivative: radial grid must be increasing");
    }
    const double c0 = (2.0 * x - x1 - x2) / ((x0 - x1) * (x0 - x2));
    const double c1 = (2.0 * x - x0 - x2) / ((x1 - x0) * (x1 - x2));
    const double c2 = (2.0 * x - x0 - x1) / ((x2 - x0) * (x2 - x1));
    return c0 * rho[static_cast<std::size_t>(i0)]
        + c1 * rho[static_cast<std::size_t>(i1)]
        + c2 * rho[static_cast<std::size_t>(i2)];
  };
  drho[0] = derivative_at(0, 1, 2, 0);
  for (int i = 1; i < n - 1; ++i) {
    drho[static_cast<std::size_t>(i)] = derivative_at(i - 1, i, i + 1, i);
  }
  drho[static_cast<std::size_t>(n - 1)] = derivative_at(n - 3, n - 2, n - 1, n - 1);
  apply_chain_rule();
}

double vasp_xc_ex_function(double rs, int iflg, bool trel) {
  static constexpr std::array<double, 2> cx{0.9163305865663, 1.1545041946774};
  static constexpr double cbeta = 0.0140;
  double ex = -cx[static_cast<std::size_t>(iflg - 1)] / rs;
  if (trel) {
    const double b = cbeta / rs;
    double f = std::log(b + std::sqrt(1.0 + b * b)) / (b * b);
    f = (std::sqrt(1.0 + b * b) / b) - f;
    if (b < 1.0e-5) {
      f = b * (2.0 / 3.0 - 0.7 * b * b);
    }
    ex = (1.0 - 1.5 * f * f) * ex;
  }
  return ex;
}

double vasp_xc_vx_function(double rs, int iflg, bool trel) {
  static constexpr std::array<double, 2> cx{1.2217741154217, 1.5393389262365};
  static constexpr double cbeta = 0.0140;
  double vx = -cx[static_cast<std::size_t>(iflg - 1)] / rs;
  if (trel) {
    const double b = cbeta / rs;
    double f = std::log(b + std::sqrt(1.0 + b * b)) / b / std::sqrt(1.0 + b * b);
    if (b < 1.0e-5) {
      f = 1.0 - b * b * (2.0 / 3.0 - b * b * 31.0 / 30.0);
    }
    vx = (-0.5 + 1.5 * f) * vx;
  }
  return vx;
}

void vasp_xc_gcor(double a, double a1, double b1, double b2, double b3, double b4,
                  double rtrs, double& gg, double& ggrs) {
  const double q0 = -2.0 * a * (1.0 + a1 * rtrs * rtrs);
  const double q1 = 2.0 * a * rtrs * (b1 + rtrs * (b2 + rtrs * (b3 + b4 * rtrs)));
  const double q2 = std::log(1.0 + 1.0 / q1);
  gg = q0 * q2;
  const double q3 = a * (b1 / rtrs + 2.0 * b2 + rtrs * (3.0 * b3 + 4.0 * b4 * rtrs));
  ggrs = -2.0 * a * a1 * q2 - q0 * q3 / (q1 * (1.0 + q1));
}

void vasp_xc_corpbe_lda(double rs, double zeta, double& ec, double& vcup, double& vcdn) {
  if (!(rs > 0.0) || !std::isfinite(rs)) {
    ec = 0.0;
    vcup = 0.0;
    vcdn = 0.0;
    return;
  }
  const double zeta_clamped = std::max(-1.0, std::min(1.0, zeta));
  if (std::abs(zeta_clamped) > 1.0e-14) {
    throw std::invalid_argument(
        "vasp_xc_corpbe_lda: spin-polarized PW92 correlation is interface-only; "
        "use the LibXC polarized path for ISPIN=2");
  }
  double eu = 0.0;
  double eurs = 0.0;
  vasp_xc_gcor(
      0.0310907,
      0.21370,
      7.5957,
      3.5876,
      1.6382,
      0.49294,
      std::sqrt(rs),
      eu,
      eurs);
  ec = 2.0 * eu;
  const double vc = 2.0 * (eu - rs * eurs / 3.0);
  vcup = vc;
  vcdn = vc;
}

struct VaspLdaParamagneticTerms {
  double energy_density_ev = 0.0;
  double potential_ev = 0.0;
  double d_potential_d_density_ev = 0.0;
  double d2_potential_d_density2_ev = 0.0;
};

VaspLdaParamagneticTerms vasp_xc_excor_para_terms(double rho) {
  const auto point = evaluate_lda_pw92_unpolarized_ang(rho);
  return VaspLdaParamagneticTerms{
      point.energy_density_ev_per_ang3,
      point.potential_ev,
      point.d_potential_d_density_ev_ang3,
      point.d2_potential_d_density2_ev_ang6};
}

void vasp_xc_excor_para_point(double rho, double& exc, double& dexc) {
  const auto terms = vasp_xc_excor_para_terms(rho);
  exc = terms.energy_density_ev;
  dexc = terms.potential_ev;
}

void vasp_xc_excor_der_para(double rho, int nder, std::array<double, 4>& exca) {
  if (nder < 0 || nder > 2) {
    throw std::invalid_argument("vasp_xc_excor_der_para: nder must be 0, 1, or 2");
  }
  const auto terms = vasp_xc_excor_para_terms(rho);
  exca.fill(0.0);
  exca[0] = terms.energy_density_ev;
  exca[1] = terms.potential_ev;
  if (nder >= 1) {
    exca[2] = terms.d_potential_d_density_ev;
  }
  if (nder >= 2) {
    exca[3] = terms.d2_potential_d_density2_ev;
  }
}

py::dict test_vasp_lda_xc_kernel_surface() {
  const std::vector<double> densities = {
      1.0e-10,
      1.0e-8,
      1.0001e-8,
      3.0e-8,
      1.0e-6,
      1.0e-4,
      1.0e-2,
      0.1,
      1.0,
      5.0};
  double max_energy_residual = 0.0;
  double max_potential_residual = 0.0;
  double max_first_derivative_residual = 0.0;
  double max_second_derivative_residual = 0.0;
  bool finite_terms = true;
  bool floor_derivatives_zero = true;
  for (double rho : densities) {
    const auto terms = vasp_xc_excor_para_terms(rho);
    std::array<double, 4> exca{};
    vasp_xc_excor_der_para(rho, 2, exca);
    max_energy_residual =
        std::max(max_energy_residual, std::abs(exca[0] - terms.energy_density_ev));
    max_potential_residual =
        std::max(max_potential_residual, std::abs(exca[1] - terms.potential_ev));
    max_first_derivative_residual =
        std::max(max_first_derivative_residual, std::abs(exca[2] - terms.d_potential_d_density_ev));
    max_second_derivative_residual =
        std::max(max_second_derivative_residual, std::abs(exca[3] - terms.d2_potential_d_density2_ev));
    finite_terms = finite_terms
        && std::isfinite(terms.energy_density_ev)
        && std::isfinite(terms.potential_ev)
        && std::isfinite(terms.d_potential_d_density_ev)
        && std::isfinite(terms.d2_potential_d_density2_ev);
    if (std::abs(rho) <= LDA_XC_DENSITY_FLOOR_ANG3) {
      floor_derivatives_zero = floor_derivatives_zero
          && terms.d_potential_d_density_ev == 0.0
          && terms.d2_potential_d_density2_ev == 0.0;
    }
  }

  double ec = 0.0;
  double vcup = 0.0;
  double vcdn = 0.0;
  vasp_xc_corpbe_lda(2.0, 0.0, ec, vcup, vcdn);
  bool polarized_contract_raises = false;
  try {
    vasp_xc_corpbe_lda(2.0, 0.2, ec, vcup, vcdn);
  } catch (const std::invalid_argument&) {
    polarized_contract_raises = true;
  }

  py::dict out;
  out["status"] = "implemented";
  out["functional"] = "Slater exchange + PW92 unpolarized correlation";
  out["density_floor_ang3"] = LDA_XC_DENSITY_FLOOR_ANG3;
  out["unit_boundary"] = "rho in e/Ang^3, energy density in eV/Ang^3, potential and density derivatives in eV";
  out["spin_unpolarized_path"] = "implemented";
  out["spin_polarized_correlation_path"] = "interface_only_libxc_contract";
  out["polarized_contract_raises"] = polarized_contract_raises;
  out["sample_count"] = static_cast<int>(densities.size());
  out["energy_derivative_self_residual_max"] = max_energy_residual;
  out["potential_derivative_self_residual_max"] = max_potential_residual;
  out["first_response_self_residual_max"] = max_first_derivative_residual;
  out["second_response_self_residual_max"] = max_second_derivative_residual;
  out["floor_derivatives_zero"] = floor_derivatives_zero;
  out["finite_terms"] = finite_terms;
  return out;
}

struct VaspGgaUnpolarizedResult {
  double exc = 0.0;
  double excd = 0.0;
  double excdd = 0.0;
};

struct PbeGradientContribution {
  double energy_per_particle = 0.0;
  double local_potential = 0.0;
  double gradient_derivative = 0.0;
};

struct PbeExchangeParameters {
  double kappa = 0.0;
  double mu = 0.0;
  double lda_energy_coeff = 0.0;
};

constexpr PbeExchangeParameters pbe_exchange_parameters() {
  return PbeExchangeParameters{
      0.8040,
      0.2195149727645171,
      -0.738558766382022405884230032680836};
}

struct PbeCorrelationParameters {
  double beta = 0.0;
  double gamma = 0.0;
};

constexpr PbeCorrelationParameters pbe_correlation_parameters() {
  return PbeCorrelationParameters{
      0.06672455060314922,
      0.03109069086965489503494086371273};
}

double pbe_exchange_reduced_gradient(double density_bohr3, double grad_density_bohr4) {
  if (density_bohr3 <= 1.0e-10) {
    return 0.0;
  }
  const double fermi_wavevector =
      std::cbrt(3.0 * materialdft::PI * materialdft::PI * density_bohr3);
  return grad_density_bohr4 / (2.0 * fermi_wavevector * density_bohr3);
}

double pbe_exchange_enhancement(double reduced_gradient, const PbeExchangeParameters& params) {
  const double reduced_gradient2 = reduced_gradient * reduced_gradient;
  const double denominator = 1.0 + (params.mu / params.kappa) * reduced_gradient2;
  return 1.0 + params.kappa - params.kappa / denominator;
}

double pbe_exchange_enhancement_derivative(
    double reduced_gradient,
    const PbeExchangeParameters& params
) {
  const double reduced_gradient2 = reduced_gradient * reduced_gradient;
  const double denominator = 1.0 + (params.mu / params.kappa) * reduced_gradient2;
  return 2.0 * params.mu * reduced_gradient / (denominator * denominator);
}

double pbe_correlation_reduced_gradient(
    double density_bohr3,
    double grad_density_bohr4,
    double screening_wavevector
) {
  if (density_bohr3 <= 1.0e-10) {
    return 0.0;
  }
  return grad_density_bohr4 / (2.0 * screening_wavevector * density_bohr3);
}

double pbe_correlation_a_term(
    double lda_correlation_energy,
    const PbeCorrelationParameters& params
) {
  const double beta_over_gamma = params.beta / params.gamma;
  return beta_over_gamma / std::expm1(-lda_correlation_energy / params.gamma);
}

double pbe_correlation_gradient_log_correction(
    double reduced_gradient,
    double pbe_a,
    const PbeCorrelationParameters& params
) {
  const double beta_over_gamma = params.beta / params.gamma;
  const double t2 = reduced_gradient * reduced_gradient;
  const double t4 = t2 * t2;
  const double pbe_a2 = pbe_a * pbe_a;
  const double numerator = beta_over_gamma * t2 * (1.0 + pbe_a * t2);
  const double denominator = 1.0 + pbe_a * t2 + pbe_a2 * t4;
  return params.gamma * std::log1p(numerator / denominator);
}

double pbe_correlation_log_correction_response(
    double reduced_gradient,
    double pbe_a,
    const PbeCorrelationParameters& params
) {
  const double beta_over_gamma = params.beta / params.gamma;
  const double t2 = reduced_gradient * reduced_gradient;
  const double t4 = t2 * t2;
  const double pbe_a2 = pbe_a * pbe_a;
  const double denominator = 1.0 + pbe_a * t2 + pbe_a2 * t4;
  const double response_denominator =
      denominator * denominator
      + beta_over_gamma * t2 * (1.0 + pbe_a * t2) * denominator;
  return 2.0 * params.beta * (1.0 + 2.0 * pbe_a * t2) / response_denominator;
}

double gga_potential_from_local_and_divergence(
    double local_potential_ev,
    double divergence_ev
) {
  return local_potential_ev - divergence_ev;
}

void vasp_xc_gcor2_exact(double a, double a1, double b1, double b2, double b3, double b4,
                         double rtrs, double& gg, double& ggrs) {
  if (rtrs > 1.0e10) {
    gg = 0.0;
    ggrs = 0.0;
    return;
  }
  vasp_xc_gcor(a, a1, b1, b2, b3, b4, rtrs, gg, ggrs);
}

PbeGradientContribution pbe_exchange_gradient_contribution(
    double density_bohr3,
    double grad_density_bohr4
) {
  const auto params = pbe_exchange_parameters();
  PbeGradientContribution out;
  if (density_bohr3 <= 0.0) {
    return out;
  }
  const double density_third = std::cbrt(density_bohr3);
  const double reduced_gradient = pbe_exchange_reduced_gradient(
      density_bohr3,
      grad_density_bohr4);
  const double enhancement = pbe_exchange_enhancement(reduced_gradient, params);
  const double d_enhancement_ds =
      pbe_exchange_enhancement_derivative(reduced_gradient, params);
  const double lda_eps = params.lda_energy_coeff * density_third;

  // Spin-unpolarized PBE exchange contribution is reported in Rydberg
  // units here
  out.energy_per_particle = 2.0 * lda_eps * (enhancement - 1.0);
  out.local_potential =
      2.0 * lda_eps * (4.0 / 3.0)
      * ((enhancement - 1.0) - reduced_gradient * d_enhancement_ds);
  out.gradient_derivative =
      2.0 * params.lda_energy_coeff * d_enhancement_ds
      / (2.0 * std::cbrt(3.0 * materialdft::PI * materialdft::PI));
  return out;
}

PbeGradientContribution pbe_correlation_gradient_contribution(
    double density_bohr3,
    double grad_density_bohr4
) {
  const auto params = pbe_correlation_parameters();
  PbeGradientContribution out;
  if (density_bohr3 <= 0.0) {
    return out;
  }
  const double density_third = std::cbrt(density_bohr3);
  const double rs = std::cbrt(0.75 / materialdft::PI) / density_third;
  const double kf = std::cbrt(3.0 * materialdft::PI * materialdft::PI) * density_third;
  const double ks = std::sqrt(4.0 * kf / materialdft::PI);
  const double reduced_gradient = pbe_correlation_reduced_gradient(
      density_bohr3,
      grad_density_bohr4,
      ks);

  double lda_corr = 0.0;
  double d_lda_corr_drs = 0.0;
  vasp_xc_gcor2_exact(
      0.0310907,
      0.21370,
      7.5957,
      3.5876,
      1.6382,
      0.49294,
      std::sqrt(rs),
      lda_corr,
      d_lda_corr_drs);
  if (lda_corr == 0.0) {
    return out;
  }

  const double beta_over_gamma = params.beta / params.gamma;
  const double pbe_a = pbe_correlation_a_term(lda_corr, params);
  const double t2 = reduced_gradient * reduced_gradient;
  const double t4 = t2 * t2;
  const double pbe_a2 = pbe_a * pbe_a;
  const double denominator = 1.0 + pbe_a * t2 + pbe_a2 * t4;
  out.energy_per_particle = pbe_correlation_gradient_log_correction(
      reduced_gradient,
      pbe_a,
      params);

  const double response_denominator =
      denominator * denominator
      + beta_over_gamma * t2 * (1.0 + pbe_a * t2) * denominator;
  const double d_h_response = pbe_correlation_log_correction_response(
      reduced_gradient,
      pbe_a,
      params);
  const double d_h_da =
      -params.beta * pbe_a * t4 * reduced_gradient * reduced_gradient
      * (2.0 + pbe_a * t2) / response_denominator;
  const double d_a_dec =
      pbe_a * pbe_a * (beta_over_gamma / pbe_a + 1.0) / params.beta;
  const double d_h_drs =
      -(rs / 3.0) * d_h_da * d_a_dec * d_lda_corr_drs;

  out.local_potential =
      out.energy_per_particle + d_h_drs - (7.0 / 6.0) * t2 * d_h_response;
  out.gradient_derivative = 0.5 * reduced_gradient * d_h_response / ks;
  return out;
}

VaspGgaUnpolarizedResult vasp_xc_gga_driver_pbe_exact(double d, double dd) {
  VaspGgaUnpolarizedResult result;
  if (d <= 0.0) {
    return result;
  }
  const auto exchange = pbe_exchange_gradient_contribution(d, dd);
  const auto correlation = pbe_correlation_gradient_contribution(d, dd);
  result.exc = exchange.energy_per_particle + 2.0 * correlation.energy_per_particle;
  result.excd = exchange.local_potential + 2.0 * correlation.local_potential;
  result.excdd = exchange.gradient_derivative + 2.0 * correlation.gradient_derivative;
  return result;
}

py::dict test_vasp_pbe_gradient_driver_surface() {
  const auto exchange_params = pbe_exchange_parameters();
  const auto correlation_params = pbe_correlation_parameters();
  double exchange_s_residual_max = 0.0;
  double exchange_enhancement_residual_max = 0.0;
  double exchange_enhancement_derivative_residual_max = 0.0;
  double exchange_energy_residual_max = 0.0;
  double correlation_t_residual_max = 0.0;
  double correlation_a_residual_max = 0.0;
  double correlation_log_residual_max = 0.0;
  double correlation_response_residual_max = 0.0;
  double driver_additivity_residual_max = 0.0;
  bool finite_terms = true;

  const std::vector<std::pair<double, double>> samples = {
      {0.03, 0.004},
      {0.2, 0.08},
      {1.0, 0.3}};
  for (const auto& [density, gradient] : samples) {
    const double density_third = std::cbrt(density);
    const double kf = std::cbrt(3.0 * materialdft::PI * materialdft::PI * density);
    const double exchange_s = pbe_exchange_reduced_gradient(density, gradient);
    const double exchange_s_direct = gradient / (2.0 * kf * density);
    exchange_s_residual_max =
        std::max(exchange_s_residual_max, std::abs(exchange_s - exchange_s_direct));

    const double s2 = exchange_s * exchange_s;
    const double exchange_denominator =
        1.0 + (exchange_params.mu / exchange_params.kappa) * s2;
    const double exchange_enhancement_direct =
        1.0 + exchange_params.kappa - exchange_params.kappa / exchange_denominator;
    const double exchange_enhancement =
        pbe_exchange_enhancement(exchange_s, exchange_params);
    exchange_enhancement_residual_max =
        std::max(exchange_enhancement_residual_max,
                 std::abs(exchange_enhancement - exchange_enhancement_direct));

    const double exchange_derivative =
        pbe_exchange_enhancement_derivative(exchange_s, exchange_params);
    const double h_s = 1.0e-6 * std::max(1.0, std::abs(exchange_s));
    const double exchange_derivative_fd =
        (pbe_exchange_enhancement(exchange_s + h_s, exchange_params)
         - pbe_exchange_enhancement(exchange_s - h_s, exchange_params))
        / (2.0 * h_s);
    exchange_enhancement_derivative_residual_max =
        std::max(exchange_enhancement_derivative_residual_max,
                 std::abs(exchange_derivative - exchange_derivative_fd));

    const auto exchange = pbe_exchange_gradient_contribution(density, gradient);
    const double lda_eps = exchange_params.lda_energy_coeff * density_third;
    const double exchange_energy_direct = 2.0 * lda_eps * (exchange_enhancement - 1.0);
    exchange_energy_residual_max =
        std::max(exchange_energy_residual_max,
                 std::abs(exchange.energy_per_particle - exchange_energy_direct));

    const double rs = std::cbrt(0.75 / materialdft::PI) / density_third;
    const double ks = std::sqrt(4.0 * kf / materialdft::PI);
    const double correlation_t = pbe_correlation_reduced_gradient(density, gradient, ks);
    const double correlation_t_direct = gradient / (2.0 * ks * density);
    correlation_t_residual_max =
        std::max(correlation_t_residual_max,
                 std::abs(correlation_t - correlation_t_direct));

    double lda_corr = 0.0;
    double d_lda_corr_drs = 0.0;
    vasp_xc_gcor2_exact(
        0.0310907,
        0.21370,
        7.5957,
        3.5876,
        1.6382,
        0.49294,
        std::sqrt(rs),
        lda_corr,
        d_lda_corr_drs);
    const double beta_over_gamma = correlation_params.beta / correlation_params.gamma;
    const double pbe_a = pbe_correlation_a_term(lda_corr, correlation_params);
    const double pbe_a_direct = beta_over_gamma / std::expm1(-lda_corr / correlation_params.gamma);
    correlation_a_residual_max =
        std::max(correlation_a_residual_max, std::abs(pbe_a - pbe_a_direct));

    const double t2 = correlation_t * correlation_t;
    const double t4 = t2 * t2;
    const double pbe_a2 = pbe_a * pbe_a;
    const double numerator = beta_over_gamma * t2 * (1.0 + pbe_a * t2);
    const double denominator = 1.0 + pbe_a * t2 + pbe_a2 * t4;
    const double correlation_log_direct =
        correlation_params.gamma * std::log1p(numerator / denominator);
    const double correlation_log =
        pbe_correlation_gradient_log_correction(correlation_t, pbe_a, correlation_params);
    correlation_log_residual_max =
        std::max(correlation_log_residual_max,
                 std::abs(correlation_log - correlation_log_direct));

    const double response_denominator =
        denominator * denominator + numerator * denominator;
    const double correlation_response_direct =
        2.0 * correlation_params.beta * (1.0 + 2.0 * pbe_a * t2) / response_denominator;
    const double correlation_response =
        pbe_correlation_log_correction_response(correlation_t, pbe_a, correlation_params);
    correlation_response_residual_max =
        std::max(correlation_response_residual_max,
                 std::abs(correlation_response - correlation_response_direct));

    const auto correlation = pbe_correlation_gradient_contribution(density, gradient);
    const auto driver = vasp_xc_gga_driver_pbe_exact(density, gradient);
    driver_additivity_residual_max =
        std::max(driver_additivity_residual_max,
                 std::abs(driver.exc - (exchange.energy_per_particle
                                        + 2.0 * correlation.energy_per_particle)));
    driver_additivity_residual_max =
        std::max(driver_additivity_residual_max,
                 std::abs(driver.excd - (exchange.local_potential
                                         + 2.0 * correlation.local_potential)));
    driver_additivity_residual_max =
        std::max(driver_additivity_residual_max,
                 std::abs(driver.excdd - (exchange.gradient_derivative
                                          + 2.0 * correlation.gradient_derivative)));

    finite_terms = finite_terms
        && std::isfinite(exchange.energy_per_particle)
        && std::isfinite(exchange.local_potential)
        && std::isfinite(exchange.gradient_derivative)
        && std::isfinite(correlation.energy_per_particle)
        && std::isfinite(correlation.local_potential)
        && std::isfinite(correlation.gradient_derivative)
        && std::isfinite(d_lda_corr_drs);
  }

  const double local_potential = 3.5;
  const double divergence = 1.25;
  const double divergence_residual =
      gga_potential_from_local_and_divergence(local_potential, divergence)
      - (local_potential - divergence);

  py::dict out;
  out["sample_count"] = static_cast<int>(samples.size());
  out["exchange_kappa"] = exchange_params.kappa;
  out["exchange_mu"] = exchange_params.mu;
  out["correlation_beta"] = correlation_params.beta;
  out["correlation_gamma"] = correlation_params.gamma;
  out["exchange_s_residual_max"] = exchange_s_residual_max;
  out["exchange_enhancement_residual_max"] = exchange_enhancement_residual_max;
  out["exchange_enhancement_derivative_residual_max"] =
      exchange_enhancement_derivative_residual_max;
  out["exchange_energy_residual_max"] = exchange_energy_residual_max;
  out["correlation_t_residual_max"] = correlation_t_residual_max;
  out["correlation_a_residual_max"] = correlation_a_residual_max;
  out["correlation_log_residual_max"] = correlation_log_residual_max;
  out["correlation_response_residual_max"] = correlation_response_residual_max;
  out["driver_additivity_residual_max"] = driver_additivity_residual_max;
  out["gga_potential_divergence_residual"] = divergence_residual;
  out["finite_terms"] = finite_terms;
  return out;
}

double one_center_double_counting_from_terms(
    double hartree_energy,
    double xc_energy,
    double xc_potential_expectation
) {
  return -hartree_energy + xc_energy - xc_potential_expectation;
}

double pseudo_side_pawpsdc_from_double_counting(double pseudo_double_counting) {
  return -pseudo_double_counting;
}

double vasp_one_center_core_xc_energy_ev(
    const std::vector<double>& r_raw,
    const std::vector<double>& core_raw_l0,
    bool include_gga,
    const char* context
) {
  static constexpr double kScale = 2.0 * 1.772453850905516027;
  if (r_raw.size() != core_raw_l0.size()) {
    throw std::invalid_argument(std::string(context) + ": raw radial size mismatch");
  }
  const auto grid = make_vasp_one_center_radial_grid(r_raw);
  double dexc_lda = 0.0;
  double dexc_gga = 0.0;
  std::vector<double> rhot(static_cast<std::size_t>(grid.nmax), 0.0);
  for (int i = 0; i < grid.nmax; ++i) {
    const double r = grid.r[static_cast<std::size_t>(i)];
    rhot[static_cast<std::size_t>(i)] =
        core_raw_l0[static_cast<std::size_t>(i)] / (kScale * r * r);
  }
  for (int i = 0; i < grid.nmax; ++i) {
    const double density = rhot[static_cast<std::size_t>(i)];
    if (density <= 0.0) {
      continue;
    }
    double exc = 0.0;
    double dexc = 0.0;
    vasp_xc_excor_para_point(density, exc, dexc);
    const double sim = grid.si[static_cast<std::size_t>(i)] * kScale;
    dexc_lda += (exc / density) * core_raw_l0[static_cast<std::size_t>(i)] * sim;
  }
  if (include_gga) {
    std::vector<double> grad;
    log_grid_radial_derivative(grid, rhot, grad);
    for (int i = 0; i < grid.nmax; ++i) {
      const double density = rhot[static_cast<std::size_t>(i)];
      if (density <= 1.0e-10) {
        continue;
      }
      const auto gga = vasp_xc_gga_driver_pbe_exact(
          density * std::pow(BOHR_TO_ANG, 3),
          grad[static_cast<std::size_t>(i)] * std::pow(BOHR_TO_ANG, 4));
      const double sim = grid.si[static_cast<std::size_t>(i)] * kScale;
      dexc_gga += gga.exc * core_raw_l0[static_cast<std::size_t>(i)] * RYDBERG_TO_EV * sim;
    }
  }
  return dexc_lda + dexc_gga;
}

PawOutcarXcencSelection select_paw_outcar_xcenc(
    bool paw_mode,
    const std::optional<SmoothPbeXcencComponents>& smooth_pbe_xcenc_terms,
    double libxc_unshifted_like_ha
) {
  if (paw_mode && smooth_pbe_xcenc_terms.has_value()) {
    return PawOutcarXcencSelection{
        smooth_pbe_xcenc_terms->total_ha,
        "smooth_pbe_xcenc"};
  }
  return PawOutcarXcencSelection{
      libxc_unshifted_like_ha,
      "libxc_unshifted_fallback"};
}

SmoothPbeGridXcEvaluation smooth_pbe_xc_unpolarized_grid(
    const materialdft::PlaneWaveBasis& pw,
    const std::vector<double>& rho_total_bohr_r,
    const char* context
) {
#ifndef MaterialDFT_HAS_LIBXC
  (void)pw;
  (void)rho_total_bohr_r;
  const std::string label = context != nullptr ? std::string(context) : std::string("smooth PBE");
  throw std::runtime_error(label + ": Libxc support is disabled (MaterialDFT_USE_LIBXC=OFF)");
#else
  const int nx = pw.fft_size[0];
  const int ny = pw.fft_size[1];
  const int nz = pw.fft_size[2];
  const int n_grid = nx * ny * nz;
  if (static_cast<int>(rho_total_bohr_r.size()) != n_grid) {
    const std::string label = context != nullptr ? std::string(context) : std::string("smooth PBE");
    throw std::invalid_argument(label + ": rho_total size mismatch with FFT grid");
  }

  const SmoothPbeGgaGuardPolicy guard_policy = smooth_pbe_gga_guard_policy_from_env();
  std::vector<double> rho(static_cast<std::size_t>(n_grid), 0.0);
  for (int i = 0; i < n_grid; ++i) {
    const double rho_raw = rho_total_bohr_r[static_cast<std::size_t>(i)];
    if (guard_policy.guard_mode == "DENSITY" && rho_raw <= guard_policy.rho_guard) {
      rho[static_cast<std::size_t>(i)] = 0.0;
    } else if (guard_policy.rho_mode == "ABS") {
      rho[static_cast<std::size_t>(i)] = std::abs(rho_raw);
    } else {
      rho[static_cast<std::size_t>(i)] = std::max(0.0, rho_raw);
    }
  }

  FFT3D fft(nx, ny, nz);
  std::vector<Vec3d> gcart_by_idx(static_cast<std::size_t>(n_grid), Vec3d{0.0, 0.0, 0.0});
  for (int ix = 0; ix < nx; ++ix) {
    const int gx = signed_miller_from_fft_index(ix, nx);
    for (int iy = 0; iy < ny; ++iy) {
      const int gy = signed_miller_from_fft_index(iy, ny);
      for (int iz = 0; iz < nz; ++iz) {
        const int gz = signed_miller_from_fft_index(iz, nz);
        const int idx = flat_index_3d(ix, iy, iz, ny, nz);
        gcart_by_idx[static_cast<std::size_t>(idx)] = matvec(pw.lattice.G, Vec3i{gx, gy, gz});
      }
    }
  }

  std::vector<Complex> rho_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  std::vector<Complex> rho_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  for (int i = 0; i < n_grid; ++i) {
    rho_c[static_cast<std::size_t>(i)] = Complex{rho[static_cast<std::size_t>(i)], 0.0};
  }
  fft.forward(rho_c.data(), rho_g.data());

  const Complex imag_unit{0.0, 1.0};
  std::vector<Complex> grad_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  std::vector<Complex> grad_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  std::vector<double> grad_x(static_cast<std::size_t>(n_grid), 0.0);
  std::vector<double> grad_y(static_cast<std::size_t>(n_grid), 0.0);
  std::vector<double> grad_z(static_cast<std::size_t>(n_grid), 0.0);
  for (int comp = 0; comp < 3; ++comp) {
    for (int idx = 0; idx < n_grid; ++idx) {
      const double g_comp = gcart_by_idx[static_cast<std::size_t>(idx)][comp];
      grad_g[static_cast<std::size_t>(idx)] = imag_unit * g_comp * rho_g[static_cast<std::size_t>(idx)];
    }
    fft.backward(grad_g.data(), grad_r_c.data());
    for (int idx = 0; idx < n_grid; ++idx) {
      const double value = std::real(grad_r_c[static_cast<std::size_t>(idx)]);
      if (comp == 0) {
        grad_x[static_cast<std::size_t>(idx)] = value;
      } else if (comp == 1) {
        grad_y[static_cast<std::size_t>(idx)] = value;
      } else {
        grad_z[static_cast<std::size_t>(idx)] = value;
      }
    }
  }

  std::vector<double> sigma(static_cast<std::size_t>(n_grid), 0.0);
  for (int i = 0; i < n_grid; ++i) {
    const double gx = grad_x[static_cast<std::size_t>(i)];
    const double gy = grad_y[static_cast<std::size_t>(i)];
    const double gz = grad_z[static_cast<std::size_t>(i)];
    sigma[static_cast<std::size_t>(i)] = gx * gx + gy * gy + gz * gz;
    if (!std::isfinite(sigma[static_cast<std::size_t>(i)])) {
      sigma[static_cast<std::size_t>(i)] = 0.0;
    }
  }

  xc_func_type gga_x;
  xc_func_type gga_c;
  if (xc_func_init(&gga_x, XC_GGA_X_PBE, XC_UNPOLARIZED) != 0) {
    throw std::runtime_error("smooth_pbe_xc_unpolarized_grid: failed to initialize PBE exchange");
  }
  if (xc_func_init(&gga_c, XC_GGA_C_PBE, XC_UNPOLARIZED) != 0) {
    xc_func_end(&gga_x);
    throw std::runtime_error("smooth_pbe_xc_unpolarized_grid: failed to initialize PBE correlation");
  }

  std::vector<double> exc_x(static_cast<std::size_t>(n_grid), 0.0);
  std::vector<double> vrho_x(static_cast<std::size_t>(n_grid), 0.0);
  std::vector<double> vsigma_x(static_cast<std::size_t>(n_grid), 0.0);
  std::vector<double> exc_c(static_cast<std::size_t>(n_grid), 0.0);
  std::vector<double> vrho_c(static_cast<std::size_t>(n_grid), 0.0);
  std::vector<double> vsigma_c(static_cast<std::size_t>(n_grid), 0.0);
  xc_gga_exc_vxc(&gga_x, n_grid, rho.data(), sigma.data(), exc_x.data(), vrho_x.data(), vsigma_x.data());
  xc_gga_exc_vxc(&gga_c, n_grid, rho.data(), sigma.data(), exc_c.data(), vrho_c.data(), vsigma_c.data());
  xc_func_end(&gga_x);
  xc_func_end(&gga_c);

  std::vector<double> eps_xc(static_cast<std::size_t>(n_grid), 0.0);
  std::vector<double> vrho(static_cast<std::size_t>(n_grid), 0.0);
  std::vector<double> vsigma(static_cast<std::size_t>(n_grid), 0.0);
  for (int i = 0; i < n_grid; ++i) {
    const double rho_i = rho[static_cast<std::size_t>(i)];
    const double sigma_i = sigma[static_cast<std::size_t>(i)];
    eps_xc[static_cast<std::size_t>(i)] =
        exc_x[static_cast<std::size_t>(i)] + exc_c[static_cast<std::size_t>(i)];
    vrho[static_cast<std::size_t>(i)] =
        vrho_x[static_cast<std::size_t>(i)] + vrho_c[static_cast<std::size_t>(i)];
    vsigma[static_cast<std::size_t>(i)] =
        vsigma_x[static_cast<std::size_t>(i)] + vsigma_c[static_cast<std::size_t>(i)];
    const bool sigma_guarded = guard_policy.sigma_guard > 0.0 && sigma_i <= guard_policy.sigma_guard;
    const bool rho_guarded = guard_policy.rho_guard > 0.0 && rho_i <= guard_policy.rho_guard;
    if (guard_policy.guard_mode == "DENSITY" && (rho_guarded || sigma_guarded)) {
      eps_xc[static_cast<std::size_t>(i)] = 0.0;
      vrho[static_cast<std::size_t>(i)] = 0.0;
      vsigma[static_cast<std::size_t>(i)] = 0.0;
    } else if (guard_policy.guard_mode == "VSIGMA" && sigma_guarded) {
      vsigma[static_cast<std::size_t>(i)] = 0.0;
    }
    if (!std::isfinite(eps_xc[static_cast<std::size_t>(i)])
        || !std::isfinite(vrho[static_cast<std::size_t>(i)])
        || !std::isfinite(vsigma[static_cast<std::size_t>(i)])) {
      eps_xc[static_cast<std::size_t>(i)] = 0.0;
      vrho[static_cast<std::size_t>(i)] = 0.0;
      vsigma[static_cast<std::size_t>(i)] = 0.0;
    }
  }

  std::vector<Complex> fx_r(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  std::vector<Complex> fy_r(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  std::vector<Complex> fz_r(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  for (int i = 0; i < n_grid; ++i) {
    const double factor = vsigma[static_cast<std::size_t>(i)];
    fx_r[static_cast<std::size_t>(i)] = Complex{factor * grad_x[static_cast<std::size_t>(i)], 0.0};
    fy_r[static_cast<std::size_t>(i)] = Complex{factor * grad_y[static_cast<std::size_t>(i)], 0.0};
    fz_r[static_cast<std::size_t>(i)] = Complex{factor * grad_z[static_cast<std::size_t>(i)], 0.0};
  }

  std::vector<Complex> fx_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  std::vector<Complex> fy_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  std::vector<Complex> fz_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  fft.forward(fx_r.data(), fx_g.data());
  fft.forward(fy_r.data(), fy_g.data());
  fft.forward(fz_r.data(), fz_g.data());

  std::vector<Complex> div_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  std::vector<Complex> div_r_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  for (int idx = 0; idx < n_grid; ++idx) {
    const auto& g = gcart_by_idx[static_cast<std::size_t>(idx)];
    div_g[static_cast<std::size_t>(idx)] = imag_unit * (
        g[0] * fx_g[static_cast<std::size_t>(idx)]
        + g[1] * fy_g[static_cast<std::size_t>(idx)]
        + g[2] * fz_g[static_cast<std::size_t>(idx)]);
  }
  fft.backward(div_g.data(), div_r_c.data());

  SmoothPbeGridXcEvaluation out;
  out.eps_xc_ha = std::move(eps_xc);
  out.v_xc_ha.resize(static_cast<std::size_t>(n_grid), 0.0);
  for (int i = 0; i < n_grid; ++i) {
    out.v_xc_ha[static_cast<std::size_t>(i)] =
        vrho[static_cast<std::size_t>(i)] - 2.0 * std::real(div_r_c[static_cast<std::size_t>(i)]);
  }
  out.functional_name = "GGA_X_PBE+GGA_C_PBE";
  return out;
#endif
}

SmoothPbeXcencComponents smooth_pbe_xcenc_unpolarized(
    const materialdft::PlaneWaveBasis& pw,
    const std::vector<double>& rho_valence_accounting_bohr_r,
    const std::vector<double>& rho_core_bohr_r,
    const char* context
) {
  static constexpr double lda_charge_floor = 1.0e-8;
  static constexpr double pbe_density_floor_ang3 = 2.0e-10;
  static constexpr double pbe_gradient_floor_ang4 = 2.0e-10;
  const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
  if (static_cast<int>(rho_valence_accounting_bohr_r.size()) != n_grid) {
    const std::string label = context != nullptr ? std::string(context) : std::string("smooth PBE XCENC");
    throw std::invalid_argument(label + ": rho_valence_accounting size mismatch with FFT grid");
  }
  if (!rho_core_bohr_r.empty() && static_cast<int>(rho_core_bohr_r.size()) != n_grid) {
    const std::string label = context != nullptr ? std::string(context) : std::string("smooth PBE XCENC");
    throw std::invalid_argument(label + ": rho_core size mismatch with FFT grid");
  }

  const int nx = pw.fft_size[0];
  const int ny = pw.fft_size[1];
  const int nz = pw.fft_size[2];
  const double bohr3_to_ang3 = materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG;
  const double omega_ang3 = pw.lattice.volume * bohr3_to_ang3;
  const double dv_bohr3 = pw.lattice.volume / static_cast<double>(n_grid);
  const double dv_ang3 = omega_ang3 / static_cast<double>(n_grid);
  const double bohr4_to_ang4 = bohr3_to_ang3 * materialdft::BOHR_TO_ANG;

  std::vector<double> rho_val_ang(static_cast<std::size_t>(n_grid), 0.0);
  std::vector<double> rho_total_ang(static_cast<std::size_t>(n_grid), 0.0);
  SmoothPbeXcencComponents out;
  for (int i = 0; i < n_grid; ++i) {
    const double val = rho_valence_accounting_bohr_r[static_cast<std::size_t>(i)];
    const double core = rho_core_bohr_r.empty() ? 0.0 : rho_core_bohr_r[static_cast<std::size_t>(i)];
    rho_val_ang[static_cast<std::size_t>(i)] = val / bohr3_to_ang3;
    rho_total_ang[static_cast<std::size_t>(i)] = (val + core) / bohr3_to_ang3;
    out.integral_valence_electrons += val * dv_bohr3;
    out.integral_core_electrons += core * dv_bohr3;
  }

  double lda_exc_ev = 0.0;
  double lda_vxc_valence_ev = 0.0;
  for (int i = 0; i < n_grid; ++i) {
    const double rho_lda_ang =
        std::max(rho_total_ang[static_cast<std::size_t>(i)], lda_charge_floor / omega_ang3);
    double exc_density_ev_per_ang3 = 0.0;
    double vxc_ev = 0.0;
    vasp_xc_excor_para_point(rho_lda_ang, exc_density_ev_per_ang3, vxc_ev);
    lda_exc_ev += exc_density_ev_per_ang3 * dv_ang3;
    lda_vxc_valence_ev += vxc_ev * rho_val_ang[static_cast<std::size_t>(i)] * dv_ang3;
    out.vxc_abs_max_ha = std::max(out.vxc_abs_max_ha, std::abs(vxc_ev * materialdft::EV_TO_HA));
  }

  FFT3D fft(nx, ny, nz);
  std::vector<Complex> rho_r(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  std::vector<Complex> rho_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  for (int i = 0; i < n_grid; ++i) {
    rho_r[static_cast<std::size_t>(i)] =
        Complex{rho_total_ang[static_cast<std::size_t>(i)], 0.0};
  }
  fft.forward(rho_r.data(), rho_g.data());

  std::vector<Vec3d> reciprocal_cart_ang(static_cast<std::size_t>(n_grid), Vec3d{0.0, 0.0, 0.0});
  for (int ix = 0; ix < nx; ++ix) {
    const int gx = signed_miller_from_fft_index(ix, nx);
    for (int iy = 0; iy < ny; ++iy) {
      const int gy = signed_miller_from_fft_index(iy, ny);
      for (int iz = 0; iz < nz; ++iz) {
        const int gz = signed_miller_from_fft_index(iz, nz);
        const int idx = flat_index_3d(ix, iy, iz, ny, nz);
        const auto g_bohr = matvec(pw.lattice.G, Vec3i{gx, gy, gz});
        reciprocal_cart_ang[static_cast<std::size_t>(idx)] = Vec3d{
            g_bohr[0] / materialdft::BOHR_TO_ANG,
            g_bohr[1] / materialdft::BOHR_TO_ANG,
            g_bohr[2] / materialdft::BOHR_TO_ANG};
      }
    }
  }

  const Complex imag_unit{0.0, 1.0};
  auto spectral_derivative_real = [&](const std::vector<Complex>& source_g, int axis) {
    std::vector<Complex> work_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> work_r(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    for (int idx = 0; idx < n_grid; ++idx) {
      work_g[static_cast<std::size_t>(idx)] =
          imag_unit * reciprocal_cart_ang[static_cast<std::size_t>(idx)][axis]
          * source_g[static_cast<std::size_t>(idx)];
    }
    fft.backward(work_g.data(), work_r.data());
    std::vector<double> out_r(static_cast<std::size_t>(n_grid), 0.0);
    for (int idx = 0; idx < n_grid; ++idx) {
      out_r[static_cast<std::size_t>(idx)] = std::real(work_r[static_cast<std::size_t>(idx)]);
    }
    return out_r;
  };

  std::array<std::vector<double>, 3> grad_ang{
      spectral_derivative_real(rho_g, 0),
      spectral_derivative_real(rho_g, 1),
      spectral_derivative_real(rho_g, 2)};

  std::array<std::vector<double>, 3> vector_field;
  for (auto& component : vector_field) {
    component.assign(static_cast<std::size_t>(n_grid), 0.0);
  }
  std::vector<double> gga_vxc_ev(static_cast<std::size_t>(n_grid), 0.0);
  double gga_exc_ev = 0.0;
  for (int i = 0; i < n_grid; ++i) {
    const double gx = grad_ang[0][static_cast<std::size_t>(i)];
    const double gy = grad_ang[1][static_cast<std::size_t>(i)];
    const double gz = grad_ang[2][static_cast<std::size_t>(i)];
    const double grad_norm_ang = std::sqrt(gx * gx + gy * gy + gz * gz);
    const double rho_ang =
        std::max(rho_total_ang[static_cast<std::size_t>(i)], pbe_density_floor_ang3);
    const double grad_total_ang = std::max(grad_norm_ang, pbe_gradient_floor_ang4);
    const auto gga = vasp_xc_gga_driver_pbe_exact(
        rho_ang * bohr3_to_ang3,
        grad_total_ang * bohr4_to_ang4);
    const double gradient_derivative_ev_ang =
        gga.excdd * RYDBERG_TO_EV * materialdft::BOHR_TO_ANG / grad_total_ang;
    gga_vxc_ev[static_cast<std::size_t>(i)] = gga.excd * RYDBERG_TO_EV;
    for (int comp = 0; comp < 3; ++comp) {
      vector_field[static_cast<std::size_t>(comp)][static_cast<std::size_t>(i)] =
          grad_ang[static_cast<std::size_t>(comp)][static_cast<std::size_t>(i)]
          * gradient_derivative_ev_ang;
    }
    gga_exc_ev += gga.exc * rho_ang * RYDBERG_TO_EV * dv_ang3;
  }

  auto forward_real_field = [&](const std::vector<double>& real_values) {
    std::vector<Complex> real_c(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    std::vector<Complex> spectrum(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
    for (int i = 0; i < n_grid; ++i) {
      real_c[static_cast<std::size_t>(i)] =
          Complex{real_values[static_cast<std::size_t>(i)], 0.0};
    }
    fft.forward(real_c.data(), spectrum.data());
    return spectrum;
  };

  std::vector<Complex> div_g(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  std::vector<Complex> div_r(static_cast<std::size_t>(n_grid), Complex{0.0, 0.0});
  const std::array<std::vector<Complex>, 3> vector_field_g{
      forward_real_field(vector_field[0]),
      forward_real_field(vector_field[1]),
      forward_real_field(vector_field[2])};
  for (int idx = 0; idx < n_grid; ++idx) {
    const auto& g = reciprocal_cart_ang[static_cast<std::size_t>(idx)];
    div_g[static_cast<std::size_t>(idx)] =
        imag_unit
        * (g[0] * vector_field_g[0][static_cast<std::size_t>(idx)]
           + g[1] * vector_field_g[1][static_cast<std::size_t>(idx)]
           + g[2] * vector_field_g[2][static_cast<std::size_t>(idx)]);
  }
  fft.backward(div_g.data(), div_r.data());

  double gga_vxc_valence_ev = 0.0;
  for (int i = 0; i < n_grid; ++i) {
    gga_vxc_ev[static_cast<std::size_t>(i)] -=
        std::real(div_r[static_cast<std::size_t>(i)]);
    gga_vxc_valence_ev +=
        gga_vxc_ev[static_cast<std::size_t>(i)]
        * rho_val_ang[static_cast<std::size_t>(i)]
        * dv_ang3;
    out.vxc_abs_max_ha =
        std::max(out.vxc_abs_max_ha, std::abs(gga_vxc_ev[static_cast<std::size_t>(i)] * materialdft::EV_TO_HA));
  }

  out.e_xc_total_ha = (lda_exc_ev + gga_exc_ev) * materialdft::EV_TO_HA;
  out.vxc_valence_expectation_ha =
      (lda_vxc_valence_ev + gga_vxc_valence_ev) * materialdft::EV_TO_HA;
  out.total_ha = out.e_xc_total_ha - out.vxc_valence_expectation_ha;
  return out;
}

PawOneCenterDoubleCountingTerms build_paw_one_center_double_counting_terms_from_rho_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<double>>& rho_projector,
    const std::string& xc_functional
) {
  const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  PawOneCenterDoubleCountingTerms out;
  if (n_active <= 0) {
    return out;
  }
  if (static_cast<int>(rho_projector.size()) < n_active) {
    throw std::invalid_argument(
        "build_paw_one_center_double_counting_terms_from_rho_matrix: rho row mismatch");
  }
  auto rho_active = make_zero_square_matrix(
      n_active,
      "build_paw_one_center_double_counting_terms_from_rho_matrix:rho_active");
  for (int i = 0; i < n_active; ++i) {
    if (static_cast<int>(rho_projector[static_cast<std::size_t>(i)].size()) < n_active) {
      throw std::invalid_argument(
          "build_paw_one_center_double_counting_terms_from_rho_matrix: rho column mismatch");
    }
    for (int j = 0; j < n_active; ++j) {
      rho_active[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          rho_projector[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
    }
  }

  const auto rho_ae = build_density_from_partial_waves(
      species_data.radial_grid_bohr,
      rho_active,
      species_data.onsite_phi_ae,
      &species_data.projector_l,
      n_active);
  const auto rho_ps = build_density_from_partial_waves(
      species_data.radial_grid_bohr,
      rho_active,
      species_data.onsite_phi_ps,
      &species_data.projector_l,
      n_active);
  const auto rho_comp = build_compensation_profile_from_rho_matrix(
      species_data,
      species_data.one_center_qij_radial_profiles.empty()
          ? species_data.qij_radial_profiles
          : species_data.one_center_qij_radial_profiles,
      rho_active,
      n_active,
      "build_paw_one_center_double_counting_terms_from_rho_matrix:rho_comp");

  auto rho_ps_comp = rho_ps;
  for (std::size_t ir = 0; ir < rho_ps_comp.size(); ++ir) {
    rho_ps_comp[ir] += rho_comp[ir];
  }

  auto raw_l0_profile_to_spherical_density = [](
      const std::vector<double>& r_raw,
      const std::vector<double>& raw_l0,
      const char* context) {
    if (r_raw.size() != raw_l0.size()) {
      throw std::invalid_argument(std::string(context) + ": radial grid/raw profile size mismatch");
    }
    std::vector<double> rho(raw_l0.size(), 0.0);
    const double y00_r2_scale = 2.0 * std::sqrt(materialdft::PI);
    for (std::size_t ir = 0; ir < raw_l0.size(); ++ir) {
      const double r2 = r_raw[ir] * r_raw[ir];
      if (r2 > 1e-30) {
        rho[ir] = raw_l0[ir] / (y00_r2_scale * r2);
      }
    }
    return rho;
  };
  auto rho_ae_xc = rho_ae;
  auto rho_ps_xc = rho_ps_comp;
  if (species_data.onsite_core_ae.size() == rho_ae_xc.size()) {
    const auto core_ae_density = raw_l0_profile_to_spherical_density(
        species_data.radial_grid_bohr,
        species_data.onsite_core_ae,
        "build_paw_one_center_double_counting_terms_from_rho_matrix:core_ae_xc");
    for (std::size_t ir = 0; ir < rho_ae_xc.size(); ++ir) {
      rho_ae_xc[ir] += core_ae_density[ir];
    }
  }
  if (species_data.onsite_core_ps.size() == rho_ps_xc.size()) {
    const auto core_ps_density = raw_l0_profile_to_spherical_density(
        species_data.radial_grid_bohr,
        species_data.onsite_core_ps,
        "build_paw_one_center_double_counting_terms_from_rho_matrix:core_ps_xc");
    for (std::size_t ir = 0; ir < rho_ps_xc.size(); ++ir) {
      rho_ps_xc[ir] += core_ps_density[ir];
    }
  }

  auto convert_raw_ang_density_to_bohr_units = [](
      const std::vector<double>& r_raw_ang,
      const std::vector<double>& rho_raw_ang,
      std::vector<double>* r_bohr_out,
      std::vector<double>* rho_bohr_out,
      const char* context) {
    if (r_raw_ang.size() != rho_raw_ang.size()) {
      throw std::invalid_argument(std::string(context) + ": radial grid/rho size mismatch");
    }
    if (r_bohr_out == nullptr || rho_bohr_out == nullptr) {
      throw std::invalid_argument(std::string(context) + ": null output");
    }
    r_bohr_out->assign(r_raw_ang.size(), 0.0);
    rho_bohr_out->assign(rho_raw_ang.size(), 0.0);
    const double a0_ang3 =
        materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG * materialdft::BOHR_TO_ANG;
    for (std::size_t ir = 0; ir < r_raw_ang.size(); ++ir) {
      (*r_bohr_out)[ir] = r_raw_ang[ir] / materialdft::BOHR_TO_ANG;
      (*rho_bohr_out)[ir] = rho_raw_ang[ir] * a0_ang3;
    }
  };
  std::vector<double> r_ae_bohr;
  std::vector<double> rho_ae_bohr;
  std::vector<double> rho_ae_xc_bohr;
  convert_raw_ang_density_to_bohr_units(
      species_data.radial_grid_bohr,
      rho_ae,
      &r_ae_bohr,
      &rho_ae_bohr,
      "build_paw_one_center_double_counting_terms_from_rho_matrix:rho_ae_units");
  convert_raw_ang_density_to_bohr_units(
      species_data.radial_grid_bohr,
      rho_ae_xc,
      &r_ae_bohr,
      &rho_ae_xc_bohr,
      "build_paw_one_center_double_counting_terms_from_rho_matrix:rho_ae_xc_units");
  std::vector<double> r_ps_bohr;
  std::vector<double> rho_ps_comp_bohr;
  std::vector<double> rho_ps_xc_bohr;
  convert_raw_ang_density_to_bohr_units(
      species_data.radial_grid_bohr,
      rho_ps_comp,
      &r_ps_bohr,
      &rho_ps_comp_bohr,
      "build_paw_one_center_double_counting_terms_from_rho_matrix:rho_ps_units");
  convert_raw_ang_density_to_bohr_units(
      species_data.radial_grid_bohr,
      rho_ps_xc,
      &r_ps_bohr,
      &rho_ps_xc_bohr,
      "build_paw_one_center_double_counting_terms_from_rho_matrix:rho_ps_xc_units");

  const double e_h_ae = hartree_energy_spherical(r_ae_bohr, rho_ae_bohr);
  const double e_h_ps = hartree_energy_spherical(r_ps_bohr, rho_ps_comp_bohr);
  const double e_xc_ae = xc_energy_spherical(r_ae_bohr, rho_ae_xc_bohr, xc_functional);
  const double e_xc_ps = xc_energy_spherical(r_ps_bohr, rho_ps_xc_bohr, xc_functional);
  const auto v_xc_ae = evaluate_xc_potential_spherical(
      r_ae_bohr,
      rho_ae_xc_bohr,
      xc_functional);
  const auto v_xc_ps = evaluate_xc_potential_spherical(
      r_ps_bohr,
      rho_ps_xc_bohr,
      xc_functional);
  const double e_vxc_ae = radial_integral_4pi_product(
      r_ae_bohr,
      rho_ae_bohr,
      v_xc_ae,
      "build_paw_one_center_double_counting_terms_from_rho_matrix:vxc_ae");
  const double e_vxc_ps = radial_integral_4pi_product(
      r_ps_bohr,
      rho_ps_comp_bohr,
      v_xc_ps,
      "build_paw_one_center_double_counting_terms_from_rho_matrix:vxc_ps");

  out.ae_dc_ha = -e_h_ae + e_xc_ae - e_vxc_ae;
  out.ps_dc_ha = -e_h_ps + e_xc_ps - e_vxc_ps;
  return out;
}

int lm_flat_index_runtime(int L, int M) {
  if (L < 0 || std::abs(M) > L) {
    throw std::invalid_argument("lm_flat_index_runtime: invalid (L,M)");
  }
  return L * L + (M + L);
}

std::vector<std::vector<double>> build_nonlocal_hamiltonian_correction(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::string& xc_functional,
    const char* context);

int onsite_density_moment_carrier_size(const PawSpeciesRadialRuntimeData& species_data) {
  const int nproj = static_cast<int>(species_data.projector_l.size());
  if (nproj <= 0) {
    return 0;
  }
  int lmax = std::max(0, species_data.multipole_lmax);
  for (const auto& row : species_data.channel_multipole_terms) {
    for (const auto& col : row) {
      for (const auto& term : col) {
        lmax = std::max(lmax, term.L);
      }
    }
  }
  const int nlm = (lmax + 1) * (lmax + 1);
  return nproj * nproj * nlm;
}

std::vector<double> build_projection_density_moments_from_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_matrix_flat,
    const char* context
) {
  const int nproj = static_cast<int>(species_data.projector_l.size());
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  const int total_size = onsite_density_moment_carrier_size(species_data);
  if (nproj <= 0 || n_channels <= 0 || total_size <= 0) {
    return {};
  }
  if (static_cast<int>(projection_density_matrix_flat.size()) < n_channels * n_channels) {
    throw std::invalid_argument(std::string(context) + ": projection density matrix size mismatch");
  }
  if (static_cast<int>(species_data.channel_multipole_terms.size()) != n_channels) {
    throw std::invalid_argument(std::string(context) + ": multipole term row mismatch");
  }
  const int nlm = total_size / (nproj * nproj);
  std::vector<double> projection_density_moments(static_cast<std::size_t>(total_size), 0.0);
  auto flat_index = [nproj, nlm](int ip, int jp, int lm) {
    return (static_cast<std::size_t>(ip) * static_cast<std::size_t>(nproj)
            + static_cast<std::size_t>(jp))
        * static_cast<std::size_t>(nlm)
        + static_cast<std::size_t>(lm);
  };
  for (int c = 0; c < n_channels; ++c) {
    if (static_cast<int>(species_data.channel_multipole_terms[static_cast<std::size_t>(c)].size())
        != n_channels) {
      throw std::invalid_argument(std::string(context) + ": multipole term column mismatch");
    }
    const int ip = species_data.channel_to_projector[static_cast<std::size_t>(c)];
    if (ip < 0 || ip >= nproj) {
      continue;
    }
    for (int cp = 0; cp < n_channels; ++cp) {
      const int jp = species_data.channel_to_projector[static_cast<std::size_t>(cp)];
      if (jp < 0 || jp >= nproj) {
        continue;
      }
      const double density_matrix_value =
          projection_density_matrix_flat[static_cast<std::size_t>(c * n_channels + cp)];
      if (density_matrix_value == 0.0) {
        continue;
      }
      for (const auto& term :
           species_data.channel_multipole_terms[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)]) {
        if (term.L < 0 || std::abs(term.M) > term.L) {
          continue;
        }
        const int lm = lm_flat_index_runtime(term.L, term.M);
        if (lm >= nlm) {
          throw std::invalid_argument(std::string(context) + ": angular moment term exceeds carrier size");
        }
        projection_density_moments[flat_index(ip, jp, lm)] +=
            density_matrix_value * term.coeff;
      }
    }
  }
  return projection_density_moments;
}

std::vector<std::vector<double>> build_onsite_density_moments(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::vector<std::vector<double>>& partial_waves,
    bool include_compensation,
    const std::vector<double>* spherical_core,
    const char* context
) {
  const auto& r = species_data.radial_grid_bohr;
  const int nr = static_cast<int>(r.size());
  const int nproj = static_cast<int>(species_data.projector_l.size());
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  if (nr <= 0) {
    throw std::invalid_argument(std::string(context) + ": empty radial grid");
  }
  if (nproj <= 0 || n_active <= 0) {
    return {};
  }
  if (static_cast<int>(partial_waves.size()) < n_active) {
    throw std::invalid_argument(std::string(context) + ": partial-wave table row mismatch");
  }
  for (int ip = 0; ip < n_active; ++ip) {
    if (static_cast<int>(partial_waves[static_cast<std::size_t>(ip)].size()) != nr) {
      throw std::invalid_argument(std::string(context) + ": partial-wave radial size mismatch");
    }
  }
  if (spherical_core != nullptr && spherical_core->size() != r.size()) {
    throw std::invalid_argument(std::string(context) + ": core radial size mismatch");
  }
  const int expected = onsite_density_moment_carrier_size(species_data);
  if (expected <= 0 || static_cast<int>(projection_density_moments.size()) < expected) {
    throw std::invalid_argument(std::string(context) + ": projection density moment size mismatch");
  }
  const int nlm = expected / (nproj * nproj);
  std::vector<std::vector<double>> onsite_density_moments(
      static_cast<std::size_t>(nlm),
      std::vector<double>(r.size(), 0.0));
  auto coeff_at = [nproj, nlm, &projection_density_moments](int ip, int jp, int lm) {
    return projection_density_moments[
        (static_cast<std::size_t>(ip) * static_cast<std::size_t>(nproj)
         + static_cast<std::size_t>(jp))
        * static_cast<std::size_t>(nlm)
        + static_cast<std::size_t>(lm)];
  };
  int L = 0;
  for (int lm = 0; lm < nlm; ++lm) {
    while ((L + 1) * (L + 1) <= lm) {
      ++L;
    }
    for (int ip = 0; ip < n_active; ++ip) {
      for (int jp = 0; jp < n_active; ++jp) {
        const double coeff = coeff_at(ip, jp, lm);
        if (coeff == 0.0) {
          continue;
        }
        const double q_moment =
            (include_compensation
             && ip < static_cast<int>(species_data.qij_multipole_moments.size())
             && jp < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)].size())
             && L < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)].size()))
            ? species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)][static_cast<std::size_t>(L)]
            : 0.0;
        for (int ir = 0; ir < nr; ++ir) {
          const double rr = safe_radius_for_division(r[static_cast<std::size_t>(ir)]);
          double density =
              partial_waves[static_cast<std::size_t>(ip)][static_cast<std::size_t>(ir)]
              * partial_waves[static_cast<std::size_t>(jp)][static_cast<std::size_t>(ir)]
              / (rr * rr);
          if (include_compensation && q_moment != 0.0
              && L < static_cast<int>(species_data.one_center_compensation_profiles_by_l.size())) {
            density += q_moment
                * species_data.one_center_compensation_profiles_by_l[static_cast<std::size_t>(L)][static_cast<std::size_t>(ir)];
          }
          onsite_density_moments[static_cast<std::size_t>(lm)][static_cast<std::size_t>(ir)] += coeff * density;
        }
      }
    }
  }
  if (spherical_core != nullptr) {
    const double sqrt4pi = std::sqrt(4.0 * materialdft::PI);
    for (int ir = 0; ir < nr; ++ir) {
      onsite_density_moments[0][static_cast<std::size_t>(ir)] +=
          sqrt4pi * (*spherical_core)[static_cast<std::size_t>(ir)];
    }
  }
  return onsite_density_moments;
}

std::vector<std::vector<double>> build_projection_density_matrix_from_l0_moment(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const char* context
) {
  const int nproj = static_cast<int>(species_data.projector_l.size());
  const int expected = onsite_density_moment_carrier_size(species_data);
  std::vector<std::vector<double>> out(
      static_cast<std::size_t>(std::max(1, nproj)),
      std::vector<double>(static_cast<std::size_t>(std::max(1, nproj)), 0.0));
  if (nproj <= 0 || expected <= 0) {
    return out;
  }
  if (static_cast<int>(projection_density_moments.size()) < expected) {
    throw std::invalid_argument(std::string(context) + ": projection density moment size mismatch");
  }
  const int nlm = expected / (nproj * nproj);
  const int lm00 = lm_flat_index_runtime(0, 0);
  if (lm00 >= nlm) {
    return out;
  }
  const double sqrt4pi = std::sqrt(4.0 * materialdft::PI);
  for (int ip = 0; ip < nproj; ++ip) {
    for (int jp = 0; jp < nproj; ++jp) {
      out[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)] =
          sqrt4pi
          * projection_density_moments[
              (static_cast<std::size_t>(ip) * static_cast<std::size_t>(nproj)
               + static_cast<std::size_t>(jp))
              * static_cast<std::size_t>(nlm)
              + static_cast<std::size_t>(lm00)];
    }
  }
  return out;
}

std::vector<std::vector<double>> build_paw_density_multipoles_from_channel_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& rho_channel_flat,
    const std::vector<std::vector<double>>& waves,
    bool include_compensation,
    const std::vector<double>* spherical_core,
    const char* context
) {
  const auto& r = species_data.radial_grid_bohr;
  const int nr = static_cast<int>(r.size());
  const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  if (nr <= 0) {
    throw std::invalid_argument(std::string(context) + ": empty radial grid");
  }
  if (static_cast<int>(waves.size()) < n_active) {
    throw std::invalid_argument(std::string(context) + ": wave table row mismatch");
  }
  for (int i = 0; i < n_active; ++i) {
    if (static_cast<int>(waves[static_cast<std::size_t>(i)].size()) != nr) {
      throw std::invalid_argument(std::string(context) + ": wave radial size mismatch");
    }
  }
  if (static_cast<int>(rho_channel_flat.size()) < n_channels * n_channels) {
    throw std::invalid_argument(std::string(context) + ": channel rho matrix size mismatch");
  }
  if (static_cast<int>(species_data.channel_to_m.size()) != n_channels) {
    throw std::invalid_argument(std::string(context) + ": channel mapping size mismatch");
  }
  if (static_cast<int>(species_data.channel_multipole_terms.size()) != n_channels) {
    throw std::invalid_argument(std::string(context) + ": multipole term row mismatch");
  }
  if (spherical_core != nullptr && spherical_core->size() != r.size()) {
    throw std::invalid_argument(std::string(context) + ": core radial size mismatch");
  }

  int lmax = std::max(0, species_data.multipole_lmax);
  for (int c = 0; c < n_channels; ++c) {
    if (static_cast<int>(species_data.channel_multipole_terms[static_cast<std::size_t>(c)].size())
        != n_channels) {
      throw std::invalid_argument(std::string(context) + ": multipole term column mismatch");
    }
    for (int cp = 0; cp < n_channels; ++cp) {
      for (const auto& term :
           species_data.channel_multipole_terms[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)]) {
        lmax = std::max(lmax, term.L);
      }
    }
  }

  std::vector<std::vector<double>> n_lm(
      static_cast<std::size_t>((lmax + 1) * (lmax + 1)),
      std::vector<double>(r.size(), 0.0));
  for (int c = 0; c < n_channels; ++c) {
    const int ip = species_data.channel_to_projector[static_cast<std::size_t>(c)];
    if (ip < 0 || ip >= nproj || ip >= n_active) {
      continue;
    }
    for (int cp = 0; cp < n_channels; ++cp) {
      const double rho = rho_channel_flat[static_cast<std::size_t>(c * n_channels + cp)];
      if (rho == 0.0) {
        continue;
      }
      const int jp = species_data.channel_to_projector[static_cast<std::size_t>(cp)];
      if (jp < 0 || jp >= nproj || jp >= n_active) {
        continue;
      }
      const auto& terms =
          species_data.channel_multipole_terms[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)];
      if (terms.empty()) {
        continue;
      }
      for (const auto& term : terms) {
        if (term.L < 0 || std::abs(term.M) > term.L) {
          continue;
        }
        const int idx = lm_flat_index_runtime(term.L, term.M);
        const double q_moment =
            (include_compensation
             && ip < static_cast<int>(species_data.qij_multipole_moments.size())
             && jp < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)].size())
             && term.L < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)].size()))
            ? species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)][static_cast<std::size_t>(term.L)]
            : 0.0;
        for (int ir = 0; ir < nr; ++ir) {
          const double rr = safe_radius_for_division(r[static_cast<std::size_t>(ir)]);
          const double pair_density =
              waves[static_cast<std::size_t>(ip)][static_cast<std::size_t>(ir)]
              * waves[static_cast<std::size_t>(jp)][static_cast<std::size_t>(ir)]
              / (rr * rr);
          double value = pair_density;
          if (include_compensation && q_moment != 0.0
              && term.L < static_cast<int>(species_data.one_center_compensation_profiles_by_l.size())) {
            value += q_moment
                * species_data.one_center_compensation_profiles_by_l[static_cast<std::size_t>(term.L)][static_cast<std::size_t>(ir)];
          }
          n_lm[static_cast<std::size_t>(idx)][static_cast<std::size_t>(ir)] +=
              rho * term.coeff * value;
        }
      }
    }
  }

  if (spherical_core != nullptr) {
    const int idx00 = lm_flat_index_runtime(0, 0);
    const double sqrt4pi = std::sqrt(4.0 * materialdft::PI);
    for (int ir = 0; ir < nr; ++ir) {
      n_lm[static_cast<std::size_t>(idx00)][static_cast<std::size_t>(ir)] +=
          sqrt4pi * (*spherical_core)[static_cast<std::size_t>(ir)];
    }
  }
  return n_lm;
}

std::vector<double> spherical_density_from_l0_multipole(
    const std::vector<std::vector<double>>& n_lm,
    const std::vector<double>& r,
    const char* context
) {
  const int idx00 = lm_flat_index_runtime(0, 0);
  if (static_cast<int>(n_lm.size()) <= idx00
      || n_lm[static_cast<std::size_t>(idx00)].size() != r.size()) {
    throw std::invalid_argument(std::string(context) + ": L=0 density size mismatch");
  }
  std::vector<double> out(r.size(), 0.0);
  const double y00 = real_spherical_harmonic_runtime(0, 0, materialdft::Vec3d{0.0, 0.0, 1.0});
  for (std::size_t ir = 0; ir < r.size(); ++ir) {
    out[ir] = n_lm[static_cast<std::size_t>(idx00)][ir] * y00;
  }
  return out;
}

std::vector<double> hartree_potential_multipole(
    const std::vector<double>& r,
    const std::vector<double>& n_lm,
    int L,
    const char* context
) {
  if (r.size() != n_lm.size()) {
    throw std::invalid_argument(std::string(context) + ": radial density size mismatch");
  }
  const int n = static_cast<int>(r.size());
  if (n < 2 || L < 0) {
    throw std::invalid_argument(std::string(context) + ": invalid radial grid or L");
  }
  std::vector<double> prefix_integrand(r.size(), 0.0);
  std::vector<double> suffix_integrand(r.size(), 0.0);
  for (int i = 0; i < n; ++i) {
    const double rr = safe_radius_for_division(r[static_cast<std::size_t>(i)]);
    prefix_integrand[static_cast<std::size_t>(i)] =
        n_lm[static_cast<std::size_t>(i)] * std::pow(rr, L + 2);
    suffix_integrand[static_cast<std::size_t>(i)] =
        n_lm[static_cast<std::size_t>(i)] * std::pow(rr, 1 - L);
  }
  const auto prefix = cumulative_log_grid_simpson_dr_integral(
      r,
      prefix_integrand,
      false,
      context);
  const auto suffix = cumulative_log_grid_simpson_dr_integral(
      r,
      suffix_integrand,
      true,
      context);
  std::vector<double> v_lm(r.size(), 0.0);
  const double factor = 4.0 * materialdft::PI / static_cast<double>(2 * L + 1);
  for (int i = 0; i < n; ++i) {
    const double rr = safe_radius_for_division(r[static_cast<std::size_t>(i)]);
    const double inner = prefix[static_cast<std::size_t>(i)] / std::pow(rr, L + 1);
    const double outer = std::pow(rr, L) * suffix[static_cast<std::size_t>(i)];
    v_lm[static_cast<std::size_t>(i)] = factor * (inner + outer);
  }
  return v_lm;
}

double hartree_energy_from_density_multipoles(
    const std::vector<double>& r,
    const std::vector<std::vector<double>>& n_lm,
    const char* context
) {
  double energy = 0.0;
  int L = 0;
  for (std::size_t idx = 0; idx < n_lm.size(); ++idx) {
    while (static_cast<std::size_t>((L + 1) * (L + 1)) <= idx) {
      ++L;
    }
    if (n_lm[idx].size() != r.size()) {
      throw std::invalid_argument(std::string(context) + ": density multipole size mismatch");
    }
    bool nonzero = false;
    for (double v : n_lm[idx]) {
      if (std::abs(v) > 1e-18) {
        nonzero = true;
        break;
      }
    }
    if (!nonzero) {
      continue;
    }
    const auto v_lm = hartree_potential_multipole(r, n_lm[idx], L, context);
    std::vector<double> integrand(r.size(), 0.0);
    for (std::size_t ir = 0; ir < r.size(); ++ir) {
      integrand[ir] = 0.5 * r[ir] * r[ir] * n_lm[idx][ir] * v_lm[ir];
    }
    energy += qij_l0_radial_grid_dr_integral(
        r,
        integrand,
        QijL0RadialQuadratureMode::LogRabSimpson,
        context);
  }
  return energy;
}

struct PawLmDoubleCountingSideTerms {
  double hartree_energy_ha = 0.0;
  double xc_energy_ha = 0.0;
  double xc_potential_expectation_ha = 0.0;

  double double_counting_ha() const {
    return one_center_double_counting_from_terms(
        hartree_energy_ha,
        xc_energy_ha,
        xc_potential_expectation_ha);
  }

  double pseudo_pawpsdc_ha() const {
    return pseudo_side_pawpsdc_from_double_counting(double_counting_ha());
  }
};

PawLmDoubleCountingSideTerms evaluate_lm_one_center_double_counting_side(
    const std::vector<double>& radial_grid_bohr,
    const std::vector<std::vector<double>>& density_lm,
    const std::vector<std::vector<double>>& xc_density_lm,
    const std::string& xc_functional,
    const char* context
) {
  PawLmDoubleCountingSideTerms terms;
  const auto rho_xc_l0 = spherical_density_from_l0_multipole(
      xc_density_lm,
      radial_grid_bohr,
      (std::string(context) + ":rho_xc_l0").c_str());
  const auto rho_valence_l0 = spherical_density_from_l0_multipole(
      density_lm,
      radial_grid_bohr,
      (std::string(context) + ":rho_valence_l0").c_str());
  terms.hartree_energy_ha = hartree_energy_from_density_multipoles(
      radial_grid_bohr,
      density_lm,
      (std::string(context) + ":hartree_energy").c_str());
  terms.xc_energy_ha = xc_energy_spherical(
      radial_grid_bohr,
      rho_xc_l0,
      xc_functional);
  const auto v_xc = evaluate_xc_potential_spherical(
      radial_grid_bohr,
      rho_xc_l0,
      xc_functional);
  terms.xc_potential_expectation_ha = radial_integral_4pi_product(
      radial_grid_bohr,
      rho_valence_l0,
      v_xc,
      (std::string(context) + ":xc_potential_expectation").c_str());
  return terms;
}

PawPseudoOneCenterMatrixDoubleCountingTerms build_paw_channel_one_center_dc_terms(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& rho_channel_flat,
    const std::string& xc_functional,
    PawOneCenterDoubleCountingTerms* ae_terms_out
) {
  const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  PawPseudoOneCenterMatrixDoubleCountingTerms ps_out;
  if (ae_terms_out != nullptr) {
    *ae_terms_out = PawOneCenterDoubleCountingTerms{};
  }
  if (n_active <= 0) {
    return ps_out;
  }
  const auto ae_lm = build_paw_density_multipoles_from_channel_matrix(
      species_data,
      rho_channel_flat,
      species_data.onsite_phi_ae,
      false,
      nullptr,
      "build_paw_channel_one_center_dc_terms:ae_lm");
  const auto ps_lm = build_paw_density_multipoles_from_channel_matrix(
      species_data,
      rho_channel_flat,
      species_data.onsite_phi_ps,
      true,
      nullptr,
      "build_paw_channel_one_center_dc_terms:ps_lm");
  auto rho_ae_xc_lm = build_paw_density_multipoles_from_channel_matrix(
      species_data,
      rho_channel_flat,
      species_data.onsite_phi_ae,
      false,
      species_data.onsite_core_ae.empty() ? nullptr : &species_data.onsite_core_ae,
      "build_paw_channel_one_center_dc_terms:ae_xc_lm");
  auto rho_ps_xc_lm = build_paw_density_multipoles_from_channel_matrix(
      species_data,
      rho_channel_flat,
      species_data.onsite_phi_ps,
      true,
      species_data.onsite_core_ps.empty() ? nullptr : &species_data.onsite_core_ps,
      "build_paw_channel_one_center_dc_terms:ps_xc_lm");

  const auto rho_ae_xc_l0 = spherical_density_from_l0_multipole(
      rho_ae_xc_lm,
      species_data.radial_grid_bohr,
      "build_paw_channel_one_center_dc_terms:ae_xc_l0");
  const auto rho_ps_xc_l0 = spherical_density_from_l0_multipole(
      rho_ps_xc_lm,
      species_data.radial_grid_bohr,
      "build_paw_channel_one_center_dc_terms:ps_xc_l0");
  const auto rho_ae_l0 = spherical_density_from_l0_multipole(
      ae_lm,
      species_data.radial_grid_bohr,
      "build_paw_channel_one_center_dc_terms:ae_l0");
  const auto rho_ps_l0 = spherical_density_from_l0_multipole(
      ps_lm,
      species_data.radial_grid_bohr,
      "build_paw_channel_one_center_dc_terms:ps_l0");

  const double e_h_ae = hartree_energy_from_density_multipoles(
      species_data.radial_grid_bohr,
      ae_lm,
      "build_paw_channel_one_center_dc_terms:e_h_ae");
  const double e_h_ps = hartree_energy_from_density_multipoles(
      species_data.radial_grid_bohr,
      ps_lm,
      "build_paw_channel_one_center_dc_terms:e_h_ps");
  const double e_xc_ae = xc_energy_spherical(
      species_data.radial_grid_bohr,
      rho_ae_xc_l0,
      xc_functional);
  const double e_xc_ps = xc_energy_spherical(
      species_data.radial_grid_bohr,
      rho_ps_xc_l0,
      xc_functional);
  const auto v_xc_ae = evaluate_xc_potential_spherical(
      species_data.radial_grid_bohr,
      rho_ae_xc_l0,
      xc_functional);
  const auto v_xc_ps = evaluate_xc_potential_spherical(
      species_data.radial_grid_bohr,
      rho_ps_xc_l0,
      xc_functional);
  const double e_vxc_ae = radial_integral_4pi_product(
      species_data.radial_grid_bohr,
      rho_ae_l0,
      v_xc_ae,
      "build_paw_channel_one_center_dc_terms:vxc_ae_l0");
  const double e_vxc_ps = radial_integral_4pi_product(
      species_data.radial_grid_bohr,
      rho_ps_l0,
      v_xc_ps,
      "build_paw_channel_one_center_dc_terms:vxc_ps_l0");
  const double ae_dc_ha =
      one_center_double_counting_from_terms(e_h_ae, e_xc_ae, e_vxc_ae);
  const double ps_dc_ha =
      one_center_double_counting_from_terms(e_h_ps, e_xc_ps, e_vxc_ps);

  if (ae_terms_out != nullptr) {
    ae_terms_out->ae_dc_ha = ae_dc_ha;
    ae_terms_out->ps_dc_ha = ps_dc_ha;
  }
  ps_out.hartree_energy_ha = e_h_ps;
  ps_out.xc_energy_ha = e_xc_ps;
  ps_out.hartree_expectation_ha = 2.0 * e_h_ps;
  ps_out.xc_expectation_ha = e_vxc_ps;
  ps_out.energy_ha = e_h_ps + e_xc_ps;
  ps_out.band_expectation_ha = 2.0 * e_h_ps + e_vxc_ps;
  ps_out.pawpsdc_ha = pseudo_side_pawpsdc_from_double_counting(ps_dc_ha);
  ps_out.scalar_pawpsdc_ha = ps_out.pawpsdc_ha;
  return ps_out;
}

PawLmDoubleCountingSideTerms evaluate_raw_lm_hxc_double_counting_side(
    const std::vector<double>& radial_grid_bohr,
    const std::vector<std::vector<double>>& raw_density_moments,
    const std::vector<double>& core_raw_l0,
    bool include_gga,
    const char* context
) {
  static constexpr double sqrt4pi = 2.0 * 1.772453850905516027;
  PawLmDoubleCountingSideTerms terms;
  if (raw_density_moments.empty()) {
    return terms;
  }
  if (radial_grid_bohr.size() != core_raw_l0.size()) {
    throw std::invalid_argument(std::string(context) + ": core radial size mismatch");
  }
  const auto grid = make_vasp_one_center_radial_grid(radial_grid_bohr);
  const int nr = grid.nmax;
  for (const auto& rho : raw_density_moments) {
    if (static_cast<int>(rho.size()) != nr) {
      throw std::invalid_argument(std::string(context) + ": density radial size mismatch");
    }
  }

  double hartree_ev = 0.0;
  int L = 0;
  for (std::size_t lm = 0; lm < raw_density_moments.size(); ++lm) {
    while (static_cast<std::size_t>((L + 1) * (L + 1)) <= lm) {
      ++L;
    }
    std::vector<double> potential;
    double hartree_l_ev = 0.0;
    radial_one_center_hartree(
        L,
        grid,
        raw_density_moments[lm],
        potential,
        hartree_l_ev);
    hartree_ev += 0.5 * hartree_l_ev;
  }

  double exc_ev = 0.0;
  double vxc_expectation_ev = 0.0;
  std::vector<double> rho_total(static_cast<std::size_t>(nr), 0.0);
  for (int ir = 0; ir < nr; ++ir) {
    const double r = safe_radius_for_division(grid.r[static_cast<std::size_t>(ir)]);
    rho_total[static_cast<std::size_t>(ir)] =
        (raw_density_moments.front()[static_cast<std::size_t>(ir)]
         + core_raw_l0[static_cast<std::size_t>(ir)])
        / (sqrt4pi * r * r);
    if (rho_total[static_cast<std::size_t>(ir)] <= 1.0e-99) {
      continue;
    }
    std::array<double, 4> exca{};
    vasp_xc_excor_der_para(rho_total[static_cast<std::size_t>(ir)], 1, exca);
    const double valence_l0_density =
        raw_density_moments.front()[static_cast<std::size_t>(ir)] / (r * r);
    const double radial_weight = grid.si[static_cast<std::size_t>(ir)] * r * r;
    exc_ev += exca[0] * 4.0 * materialdft::PI * radial_weight;
    vxc_expectation_ev += exca[1] * valence_l0_density * sqrt4pi * radial_weight;
    for (std::size_t lm = 1; lm < raw_density_moments.size(); ++lm) {
      const double angular_density =
          raw_density_moments[lm][static_cast<std::size_t>(ir)] / (r * r);
      exc_ev += 0.5 * exca[2] * angular_density * angular_density * radial_weight;
      vxc_expectation_ev +=
          (0.5 * exca[3] * angular_density * angular_density / sqrt4pi
           * valence_l0_density
           + exca[2] * angular_density * angular_density)
          * radial_weight;
    }
  }

  if (include_gga) {
    std::vector<double> grad;
    log_grid_radial_derivative(grid, rho_total, grad);
    std::vector<double> dedgrad(static_cast<std::size_t>(nr), 0.0);
    std::vector<double> local_vxc(static_cast<std::size_t>(nr), 0.0);
    for (int ir = 0; ir < nr; ++ir) {
      const auto gga = vasp_xc_gga_driver_pbe_exact(
          rho_total[static_cast<std::size_t>(ir)] * std::pow(BOHR_TO_ANG, 3),
          grad[static_cast<std::size_t>(ir)] * std::pow(BOHR_TO_ANG, 4));
      const double r = safe_radius_for_division(grid.r[static_cast<std::size_t>(ir)]);
      const double radial_weight = grid.si[static_cast<std::size_t>(ir)] * sqrt4pi;
      exc_ev += gga.exc * rho_total[static_cast<std::size_t>(ir)] * RYDBERG_TO_EV
          * sqrt4pi * r * r * radial_weight;
      dedgrad[static_cast<std::size_t>(ir)] = gga.excdd * RYDBERG_TO_EV * BOHR_TO_ANG;
      local_vxc[static_cast<std::size_t>(ir)] = gga.excd * RYDBERG_TO_EV;
    }
    std::vector<double> grad_dedgrad;
    log_grid_radial_derivative(grid, dedgrad, grad_dedgrad);
    for (int ir = 0; ir < nr; ++ir) {
      const double r = safe_radius_for_division(grid.r[static_cast<std::size_t>(ir)]);
      const double vxc = local_vxc[static_cast<std::size_t>(ir)]
          - grad_dedgrad[static_cast<std::size_t>(ir)]
          - 2.0 * dedgrad[static_cast<std::size_t>(ir)] / r;
      const double radial_weight = grid.si[static_cast<std::size_t>(ir)] * sqrt4pi;
      vxc_expectation_ev +=
          vxc * raw_density_moments.front()[static_cast<std::size_t>(ir)] * radial_weight;
    }
  }

  terms.hartree_energy_ha = hartree_ev * materialdft::EV_TO_HA;
  terms.xc_energy_ha = exc_ev * materialdft::EV_TO_HA;
  terms.xc_potential_expectation_ha = vxc_expectation_ev * materialdft::EV_TO_HA;
  return terms;
}

std::vector<std::vector<double>> build_raw_onsite_density_moments(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::vector<std::vector<double>>& partial_waves,
    bool include_compensation,
    const char* context
);

PawOnsiteEnergyCorrectionRecord build_onsite_energy_correction(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::string& xc_functional
) {
  PawOnsiteEnergyCorrectionRecord record;
  const int nproj = static_cast<int>(species_data.projector_l.size());
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  if (n_active <= 0) {
    return record;
  }
  const bool use_direct_raw_lm_hxc =
      (xc_functional == "PBE" || xc_functional == "LIBXC" || xc_functional == "LI")
      && species_data.onsite_core_ae.size() == species_data.radial_grid_bohr.size()
      && species_data.onsite_core_ps.size() == species_data.radial_grid_bohr.size();
  if (use_direct_raw_lm_hxc) {
    const auto rho_ae_raw_moments = build_raw_onsite_density_moments(
        species_data,
        projection_density_moments,
        species_data.onsite_phi_ae,
        false,
        "build_onsite_energy_correction:direct_ae_raw_lm_density");
    const auto rho_ps_raw_moments = build_raw_onsite_density_moments(
        species_data,
        projection_density_moments,
        species_data.onsite_phi_ps,
        true,
        "build_onsite_energy_correction:direct_ps_raw_lm_density");
    const auto ae_terms = evaluate_raw_lm_hxc_double_counting_side(
        species_data.radial_grid_bohr,
        rho_ae_raw_moments,
        species_data.onsite_core_ae,
        true,
        "build_onsite_energy_correction:direct_ae_hxc");
    const auto ps_terms = evaluate_raw_lm_hxc_double_counting_side(
        species_data.radial_grid_bohr,
        rho_ps_raw_moments,
        species_data.onsite_core_ps,
        true,
        "build_onsite_energy_correction:direct_ps_hxc");
    record.ae_correction_ha = ae_terms.double_counting_ha();
    record.ps_correction_ha = ps_terms.double_counting_ha();
    record.total_correction_ha = record.ae_correction_ha - record.ps_correction_ha;
    record.energy_accounting_ae_correction_ha = record.ae_correction_ha;
    record.energy_accounting_ps_correction_ha = record.ps_correction_ha;
    record.energy_accounting_total_correction_ha = record.total_correction_ha;
    record.energy_accounting_ps_scalar_correction_ha =
        ps_terms.pseudo_pawpsdc_ha();
    record.ps_energy_ha = ps_terms.hartree_energy_ha + ps_terms.xc_energy_ha;
    record.ps_potential_expectation_ha =
        2.0 * ps_terms.hartree_energy_ha + ps_terms.xc_potential_expectation_ha;
    record.ps_hartree_energy_ha = ps_terms.hartree_energy_ha;
    record.ps_xc_energy_ha = ps_terms.xc_energy_ha;
    record.ps_xc_potential_expectation_ha = ps_terms.xc_potential_expectation_ha;
    record.energy_accounting_ps_energy_ha = record.ps_energy_ha;
    record.energy_accounting_ps_potential_expectation_ha =
        record.ps_potential_expectation_ha;
    record.energy_accounting_ps_hartree_energy_ha = record.ps_hartree_energy_ha;
    record.energy_accounting_ps_xc_energy_ha = record.ps_xc_energy_ha;
    record.energy_accounting_ps_hartree_expectation_ha =
        2.0 * record.ps_hartree_energy_ha;
    record.energy_accounting_ps_xc_potential_expectation_ha =
        record.ps_xc_potential_expectation_ha;
    return record;
  }
  const auto ae_density_moments = build_onsite_density_moments(
      species_data,
      projection_density_moments,
      species_data.onsite_phi_ae,
      false,
      nullptr,
      "build_onsite_energy_correction:ae_density_moments");
  const auto ps_density_moments = build_onsite_density_moments(
      species_data,
      projection_density_moments,
      species_data.onsite_phi_ps,
      true,
      nullptr,
      "build_onsite_energy_correction:ps_density_moments");
  const auto ae_xc_density_moments = build_onsite_density_moments(
      species_data,
      projection_density_moments,
      species_data.onsite_phi_ae,
      false,
      species_data.onsite_core_ae.empty() ? nullptr : &species_data.onsite_core_ae,
      "build_onsite_energy_correction:ae_xc_density_moments");
  const auto ps_xc_density_moments = build_onsite_density_moments(
      species_data,
      projection_density_moments,
      species_data.onsite_phi_ps,
      true,
      species_data.onsite_core_ps.empty() ? nullptr : &species_data.onsite_core_ps,
      "build_onsite_energy_correction:ps_xc_density_moments");
  const auto ae_terms = evaluate_lm_one_center_double_counting_side(
      species_data.radial_grid_bohr,
      ae_density_moments,
      ae_xc_density_moments,
      xc_functional,
      "build_onsite_energy_correction:ae_side");
  const auto ps_terms = evaluate_lm_one_center_double_counting_side(
      species_data.radial_grid_bohr,
      ps_density_moments,
      ps_xc_density_moments,
      xc_functional,
      "build_onsite_energy_correction:ps_side");
  record.ae_correction_ha = ae_terms.double_counting_ha();
  record.ps_correction_ha = ps_terms.double_counting_ha();
  record.total_correction_ha = record.ae_correction_ha - record.ps_correction_ha;
  record.ps_energy_ha = ps_terms.hartree_energy_ha + ps_terms.xc_energy_ha;
  record.ps_potential_expectation_ha =
      2.0 * ps_terms.hartree_energy_ha
      + ps_terms.xc_potential_expectation_ha;
  record.ps_hartree_energy_ha = ps_terms.hartree_energy_ha;
  record.ps_xc_energy_ha = ps_terms.xc_energy_ha;
  record.ps_xc_potential_expectation_ha = ps_terms.xc_potential_expectation_ha;

  const auto accounting_density_matrix = build_projection_density_matrix_from_l0_moment(
      species_data,
      projection_density_moments,
      "build_onsite_energy_correction:energy_accounting_density_matrix");
  const auto accounting_dc_terms = build_paw_one_center_double_counting_terms_from_rho_matrix(
      species_data,
      accounting_density_matrix,
      xc_functional);
  const auto accounting_ps_terms =
      build_paw_pseudo_one_center_matrix_dc_terms_from_rho_matrix(
          species_data,
          accounting_density_matrix,
          xc_functional);
  record.energy_accounting_ae_correction_ha = accounting_dc_terms.ae_dc_ha;
  record.energy_accounting_ps_correction_ha = accounting_dc_terms.ps_dc_ha;
  record.energy_accounting_total_correction_ha =
      accounting_dc_terms.ae_dc_ha - accounting_dc_terms.ps_dc_ha;
  record.energy_accounting_ps_energy_ha = accounting_ps_terms.energy_ha;
  record.energy_accounting_ps_potential_expectation_ha =
      accounting_ps_terms.band_expectation_ha;
  record.energy_accounting_ps_scalar_correction_ha =
      accounting_ps_terms.scalar_pawpsdc_ha;
  record.energy_accounting_ps_hartree_energy_ha =
      accounting_ps_terms.hartree_energy_ha;
  record.energy_accounting_ps_xc_energy_ha =
      accounting_ps_terms.xc_energy_ha;
  record.energy_accounting_ps_hartree_expectation_ha =
      accounting_ps_terms.hartree_expectation_ha;
  record.energy_accounting_ps_xc_potential_expectation_ha =
      accounting_ps_terms.xc_expectation_ha;
  return record;
}

PawOnsiteCorrectionFunctional build_onsite_paw_correction_functional(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::string& xc_functional,
    const char* context
) {
  PawOnsiteCorrectionFunctional out;
  out.nonlocal_hamiltonian_correction = build_nonlocal_hamiltonian_correction(
      species_data,
      projection_density_moments,
      xc_functional,
      context);
  out.onsite_energy_correction = build_onsite_energy_correction(
      species_data,
      projection_density_moments,
      xc_functional);
  return out;
}

double radial_integral_r2_product(
    const std::vector<double>& r,
    const std::vector<double>& a,
    const std::vector<double>& b,
    const char* context
) {
  if (r.size() != a.size() || r.size() != b.size()) {
    throw std::invalid_argument(std::string(context) + ": radial size mismatch");
  }
  std::vector<double> integrand(r.size(), 0.0);
  for (std::size_t ir = 0; ir < r.size(); ++ir) {
    integrand[ir] = r[ir] * r[ir] * a[ir] * b[ir];
  }
  return qij_l0_radial_grid_dr_integral(
      r,
      integrand,
      QijL0RadialQuadratureMode::LogRabSimpson,
      context);
}

std::vector<std::vector<double>> build_raw_onsite_density_moments(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::vector<std::vector<double>>& partial_waves,
    bool include_compensation,
    const char* context
) {
  const auto& r = species_data.radial_grid_bohr;
  const int nr = static_cast<int>(r.size());
  const int nproj = static_cast<int>(species_data.projector_l.size());
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  if (nr <= 0) {
    throw std::invalid_argument(std::string(context) + ": empty radial grid");
  }
  if (nproj <= 0 || n_active <= 0) {
    return {};
  }
  if (static_cast<int>(partial_waves.size()) < n_active) {
    throw std::invalid_argument(std::string(context) + ": partial-wave table row mismatch");
  }
  for (int ip = 0; ip < n_active; ++ip) {
    if (static_cast<int>(partial_waves[static_cast<std::size_t>(ip)].size()) != nr) {
      throw std::invalid_argument(std::string(context) + ": partial-wave radial size mismatch");
    }
  }
  const int expected = onsite_density_moment_carrier_size(species_data);
  if (expected <= 0 || static_cast<int>(projection_density_moments.size()) < expected) {
    throw std::invalid_argument(std::string(context) + ": projection density moment size mismatch");
  }
  const int nlm = expected / (nproj * nproj);
  std::vector<std::vector<double>> raw_density_moments(
      static_cast<std::size_t>(nlm),
      std::vector<double>(r.size(), 0.0));
  auto coeff_at = [nproj, nlm, &projection_density_moments](int ip, int jp, int lm) {
    return projection_density_moments[
        (static_cast<std::size_t>(ip) * static_cast<std::size_t>(nproj)
         + static_cast<std::size_t>(jp))
        * static_cast<std::size_t>(nlm)
        + static_cast<std::size_t>(lm)];
  };
  int L = 0;
  for (int lm = 0; lm < nlm; ++lm) {
    while ((L + 1) * (L + 1) <= lm) {
      ++L;
    }
    for (int ip = 0; ip < n_active; ++ip) {
      for (int jp = 0; jp < n_active; ++jp) {
        const double coeff = coeff_at(ip, jp, lm);
        if (coeff == 0.0) {
          continue;
        }
        const double q_moment =
            (include_compensation
             && ip < static_cast<int>(species_data.qij_multipole_moments.size())
             && jp < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)].size())
             && L < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)].size()))
            ? species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)][static_cast<std::size_t>(L)]
            : 0.0;
        for (int ir = 0; ir < nr; ++ir) {
          double value =
              partial_waves[static_cast<std::size_t>(ip)][static_cast<std::size_t>(ir)]
              * partial_waves[static_cast<std::size_t>(jp)][static_cast<std::size_t>(ir)];
          if (include_compensation && q_moment != 0.0
              && L < static_cast<int>(species_data.one_center_compensation_profiles_by_l.size())) {
            const double rr = safe_radius_for_division(r[static_cast<std::size_t>(ir)]);
            value += q_moment * rr * rr
                * species_data.one_center_compensation_profiles_by_l[static_cast<std::size_t>(L)][static_cast<std::size_t>(ir)];
          }
          raw_density_moments[static_cast<std::size_t>(lm)][static_cast<std::size_t>(ir)] += coeff * value;
        }
      }
    }
  }
  return raw_density_moments;
}

std::vector<std::vector<double>> build_paw_raw_radial_multipoles_from_lm_occupancy(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& rho_lm_flat,
    const std::vector<std::vector<double>>& waves,
    bool include_compensation,
    const char* context
) {
  return build_raw_onsite_density_moments(
      species_data,
      rho_lm_flat,
      waves,
      include_compensation,
      context);
}

void radial_one_center_hartree(
    int L,
    const VaspOneCenterRadialGrid& grid,
    const std::vector<double>& rho,
    std::vector<double>& pot,
    double& dhartree
) {
  if (L < 0) {
    throw std::invalid_argument("radial_one_center_hartree: L must be non-negative");
  }
  if (static_cast<int>(rho.size()) != grid.nmax
      || static_cast<int>(grid.r.size()) != grid.nmax
      || static_cast<int>(grid.si.size()) != grid.nmax) {
    throw std::invalid_argument("radial_one_center_hartree: radial size mismatch");
  }
  if (grid.nmax < 3) {
    throw std::invalid_argument("radial_one_center_hartree: need at least three radial points");
  }

  std::vector<double> inner_integrand(static_cast<std::size_t>(grid.nmax), 0.0);
  std::vector<double> outer_integrand(static_cast<std::size_t>(grid.nmax), 0.0);
  for (int i = 0; i < grid.nmax; ++i) {
    const double r = safe_radius_for_division(grid.r[static_cast<std::size_t>(i)]);
    const double r_l = std::pow(r, static_cast<double>(L));
    inner_integrand[static_cast<std::size_t>(i)] =
        rho[static_cast<std::size_t>(i)] * r_l;
    outer_integrand[static_cast<std::size_t>(i)] =
        rho[static_cast<std::size_t>(i)] / (r * r_l);
  }
  const auto inner_tail = cumulative_log_grid_simpson_dr_integral(
      grid.r,
      inner_integrand,
      true,
      "radial_one_center_hartree:inner");
  const auto outer_suffix = cumulative_log_grid_simpson_dr_integral(
      grid.r,
      outer_integrand,
      true,
      "radial_one_center_hartree:outer");
  const double total_inner = inner_tail.front();

  pot.assign(static_cast<std::size_t>(grid.nmax), 0.0);
  const double kernel_scale =
      (2.0 * RYDBERG_TO_EV * BOHR_TO_ANG) * 4.0 * materialdft::PI
      / static_cast<double>(2 * L + 1);
  dhartree = 0.0;
  for (int i = 0; i < grid.nmax; ++i) {
    const double r = safe_radius_for_division(grid.r[static_cast<std::size_t>(i)]);
    const double r_l = std::pow(r, static_cast<double>(L));
    const double inner =
        (total_inner - inner_tail[static_cast<std::size_t>(i)]) / (r * r_l);
    const double outer =
        r_l * outer_suffix[static_cast<std::size_t>(i)];
    pot[static_cast<std::size_t>(i)] = kernel_scale * (inner + outer);
    dhartree +=
        pot[static_cast<std::size_t>(i)]
        * rho[static_cast<std::size_t>(i)]
        * grid.si[static_cast<std::size_t>(i)];
  }
}

py::dict test_radial_one_center_hartree_placeholder() {
  auto log_grid = [](double r_min, double r_max, int n) {
    std::vector<double> r(static_cast<std::size_t>(n), 0.0);
    const double h = std::log(r_max / r_min) / static_cast<double>(n - 1);
    for (int i = 0; i < n; ++i) {
      r[static_cast<std::size_t>(i)] = r_min * std::exp(h * static_cast<double>(i));
    }
    return r;
  };
  auto simpson_uniform = [](const std::vector<double>& y, double h) {
    const int n = static_cast<int>(y.size());
    if (n < 2) {
      return 0.0;
    }
    const int intervals = n - 1;
    int simpson_intervals = intervals;
    bool use_tail = false;
    if ((simpson_intervals & 1) != 0) {
      --simpson_intervals;
      use_tail = true;
    }
    double sum = y.front() + y[static_cast<std::size_t>(simpson_intervals)];
    for (int i = 1; i < simpson_intervals; ++i) {
      sum += ((i & 1) != 0 ? 4.0 : 2.0) * y[static_cast<std::size_t>(i)];
    }
    double integral = h * sum / 3.0;
    if (use_tail) {
      integral += 0.5 * h
          * (y[static_cast<std::size_t>(simpson_intervals)]
             + y[static_cast<std::size_t>(simpson_intervals + 1)]);
    }
    return integral;
  };
  auto integrate_dr = [&](double a, double b, const auto& f) {
    if (!(b > a)) {
      return 0.0;
    }
    constexpr int intervals = 4096;
    const int n = intervals + 1;
    const double xa = std::log(a);
    const double xb = std::log(b);
    const double h = (xb - xa) / static_cast<double>(intervals);
    std::vector<double> y(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
      const double x = xa + h * static_cast<double>(i);
      const double r = std::exp(x);
      y[static_cast<std::size_t>(i)] = f(r) * r;
    }
    return simpson_uniform(y, h);
  };

  py::dict out;
  const double kernel_scale = (2.0 * RYDBERG_TO_EV * BOHR_TO_ANG) * 4.0 * materialdft::PI;
  const double r_min = 1.0e-3;
  const double r_max = 25.0;
  const int n = 801;
  double max_potential_error = 0.0;
  double max_energy_abs = 0.0;
  double min_energy_abs = std::numeric_limits<double>::infinity();
  for (int L = 0; L <= 3; ++L) {
    const auto r = log_grid(r_min, r_max, n);
    const auto grid = make_vasp_one_center_radial_grid(r);
    const double alpha = 0.8 + 0.1 * static_cast<double>(L);
    auto raw_density = [L, alpha](double rr) {
      return std::pow(rr, static_cast<double>(L + 2)) * std::exp(-alpha * rr);
    };
    std::vector<double> rho(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
      rho[static_cast<std::size_t>(i)] = raw_density(r[static_cast<std::size_t>(i)]);
    }
    std::vector<double> potential;
    double dhartree = 0.0;
    radial_one_center_hartree(L, grid, rho, potential, dhartree);
    for (int idx : {n / 10, n / 4, n / 2, 3 * n / 4, 9 * n / 10}) {
      const double rr = r[static_cast<std::size_t>(idx)];
      const double inner = integrate_dr(
          r_min,
          rr,
          [&](double rp) {
            return raw_density(rp) * std::pow(rp, static_cast<double>(L));
          });
      const double outer = integrate_dr(
          rr,
          r_max,
          [&](double rp) {
            return raw_density(rp) / std::pow(rp, static_cast<double>(L + 1));
          });
      const double reference =
          kernel_scale / static_cast<double>(2 * L + 1)
          * (std::pow(rr, static_cast<double>(L)) * outer
             + inner / std::pow(rr, static_cast<double>(L + 1)));
      max_potential_error = std::max(
          max_potential_error,
          std::abs(potential[static_cast<std::size_t>(idx)] - reference));
    }
    max_energy_abs = std::max(max_energy_abs, std::abs(dhartree));
    min_energy_abs = std::min(min_energy_abs, std::abs(dhartree));
  }
  out["status"] = "implemented";
  out["lmax_tested"] = 3;
  out["grid_points"] = n;
  out["max_abs_potential_error"] = max_potential_error;
  out["min_abs_dhartree_ev"] = min_energy_abs;
  out["max_abs_dhartree_ev"] = max_energy_abs;
  out["finite_terms"] = std::isfinite(max_potential_error)
      && std::isfinite(min_energy_abs)
      && std::isfinite(max_energy_abs);
  return out;
}

std::vector<std::vector<double>> compute_onsite_unweighted_potential_moments(
    const std::vector<double>& r_raw,
    const std::vector<std::vector<double>>& raw_density_moments,
    const std::vector<double>& core_raw_l0,
    bool include_gga,
    const char* context
) {
  static constexpr double kScale = 2.0 * 1.772453850905516027;
  if (raw_density_moments.empty()) {
    return {};
  }
  if (core_raw_l0.size() != r_raw.size()) {
    throw std::invalid_argument(std::string(context) + ": core radial size mismatch");
  }
  const auto grid = make_vasp_one_center_radial_grid(r_raw);
  const int nr = grid.nmax;
  for (const auto& rho : raw_density_moments) {
    if (static_cast<int>(rho.size()) != nr) {
      throw std::invalid_argument(std::string(context) + ": density moment radial size mismatch");
    }
  }
  std::vector<std::vector<double>> potential_moments(
      raw_density_moments.size(),
      std::vector<double>(static_cast<std::size_t>(nr), 0.0));
  int L = 0;
  for (std::size_t lm = 0; lm < raw_density_moments.size(); ++lm) {
    while (static_cast<std::size_t>((L + 1) * (L + 1)) <= lm) {
      ++L;
    }
    double dhartree = 0.0;
    radial_one_center_hartree(
        L,
        grid,
        raw_density_moments[lm],
        potential_moments[lm],
        dhartree);
  }

  std::vector<double> rhot(static_cast<std::size_t>(nr), 0.0);
  for (int i = 0; i < nr; ++i) {
    const double r = safe_radius_for_division(grid.r[static_cast<std::size_t>(i)]);
    rhot[static_cast<std::size_t>(i)] =
        (raw_density_moments.front()[static_cast<std::size_t>(i)]
         + core_raw_l0[static_cast<std::size_t>(i)])
        / (kScale * r * r);
    if (rhot[static_cast<std::size_t>(i)] <= 1.0e-99) {
      continue;
    }
    std::array<double, 4> exca{};
    vasp_xc_excor_der_para(rhot[static_cast<std::size_t>(i)], 1, exca);
    potential_moments.front()[static_cast<std::size_t>(i)] += exca[1] * kScale;
    for (std::size_t lm = 1; lm < raw_density_moments.size(); ++lm) {
      const double rhopa =
          raw_density_moments[lm][static_cast<std::size_t>(i)] / (r * r);
      const double dvxc1 = 0.5 * exca[3] * rhopa * rhopa / kScale;
      potential_moments.front()[static_cast<std::size_t>(i)] += dvxc1;
      potential_moments[lm][static_cast<std::size_t>(i)] += exca[2] * rhopa;
    }
  }
  if (include_gga) {
    std::vector<double> grad;
    log_grid_radial_derivative(grid, rhot, grad);
    std::vector<double> dedgrad_signed(static_cast<std::size_t>(nr), 0.0);
    std::vector<double> local_vxc(static_cast<std::size_t>(nr), 0.0);
    for (int i = 0; i < nr; ++i) {
      const auto gga = vasp_xc_gga_driver_pbe_exact(
          rhot[static_cast<std::size_t>(i)] * std::pow(BOHR_TO_ANG, 3),
          std::abs(grad[static_cast<std::size_t>(i)]) * std::pow(BOHR_TO_ANG, 4));
      const double dedgrad_ev_ang = gga.excdd * RYDBERG_TO_EV * BOHR_TO_ANG;
      dedgrad_signed[static_cast<std::size_t>(i)] =
          (grad[static_cast<std::size_t>(i)] < 0.0) ? -dedgrad_ev_ang : dedgrad_ev_ang;
      local_vxc[static_cast<std::size_t>(i)] = gga.excd * RYDBERG_TO_EV;
    }
    std::vector<double> div_response;
    log_grid_radial_derivative(grid, dedgrad_signed, div_response);
    for (int i = 0; i < nr; ++i) {
      const double r = safe_radius_for_division(grid.r[static_cast<std::size_t>(i)]);
      const double vxt = local_vxc[static_cast<std::size_t>(i)]
          - div_response[static_cast<std::size_t>(i)]
          - 2.0 * dedgrad_signed[static_cast<std::size_t>(i)] / r;
      potential_moments.front()[static_cast<std::size_t>(i)] += vxt * kScale;
    }
  }
  return potential_moments;
}

std::vector<std::vector<double>> project_unweighted_potential_moments_to_nonlocal_hamiltonian(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<double>>& unweighted_potential_moments,
    const std::vector<std::vector<double>>& partial_waves,
    double scale,
    bool include_compensation,
    const char* context
) {
  const auto& r = species_data.radial_grid_bohr;
  const auto grid = make_vasp_one_center_radial_grid(r);
  const int nr = grid.nmax;
  const int nproj = static_cast<int>(species_data.projector_l.size());
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  std::vector<std::vector<double>> matrix(
      static_cast<std::size_t>(std::max(1, n_channels)),
      std::vector<double>(static_cast<std::size_t>(std::max(1, n_channels)), 0.0));
  if (n_channels <= 0 || n_active <= 0 || unweighted_potential_moments.empty()) {
    return matrix;
  }
  if (static_cast<int>(partial_waves.size()) < n_active) {
    throw std::invalid_argument(std::string(context) + ": partial-wave table row mismatch");
  }
  for (int ip = 0; ip < n_active; ++ip) {
    if (static_cast<int>(partial_waves[static_cast<std::size_t>(ip)].size()) != nr) {
      throw std::invalid_argument(std::string(context) + ": partial-wave radial size mismatch");
    }
  }
  for (const auto& pot : unweighted_potential_moments) {
    if (static_cast<int>(pot.size()) != nr) {
      throw std::invalid_argument(std::string(context) + ": potential radial size mismatch");
    }
  }
  for (int c = 0; c < n_channels; ++c) {
    const int ip = species_data.channel_to_projector[static_cast<std::size_t>(c)];
    if (ip < 0 || ip >= n_active) {
      continue;
    }
    for (int cp = 0; cp < n_channels; ++cp) {
      const int jp = species_data.channel_to_projector[static_cast<std::size_t>(cp)];
      if (jp < 0 || jp >= n_active) {
        continue;
      }
      double value = 0.0;
      for (const auto& term :
           species_data.channel_multipole_terms[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)]) {
        const int lm = lm_flat_index_runtime(term.L, term.M);
        if (lm < 0 || lm >= static_cast<int>(unweighted_potential_moments.size())) {
          continue;
        }
        double term_value = 0.0;
        for (int ir = 0; ir < nr; ++ir) {
          term_value +=
              partial_waves[static_cast<std::size_t>(ip)][static_cast<std::size_t>(ir)]
              * partial_waves[static_cast<std::size_t>(jp)][static_cast<std::size_t>(ir)]
              * unweighted_potential_moments[static_cast<std::size_t>(lm)][static_cast<std::size_t>(ir)]
              * grid.si[static_cast<std::size_t>(ir)];
        }
        if (include_compensation
            && ip < static_cast<int>(species_data.qij_multipole_moments.size())
            && jp < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)].size())
            && term.L < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)].size())
            && term.L < static_cast<int>(species_data.one_center_compensation_profiles_by_l.size())) {
          const double q_l =
              species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)][static_cast<std::size_t>(term.L)];
          if (std::abs(q_l) > 1.0e-30) {
            double aug = 0.0;
            for (int ir = 0; ir < nr; ++ir) {
              const double rr = safe_radius_for_division(r[static_cast<std::size_t>(ir)]);
              aug += rr * rr
                  * species_data.one_center_compensation_profiles_by_l[static_cast<std::size_t>(term.L)][static_cast<std::size_t>(ir)]
                  * unweighted_potential_moments[static_cast<std::size_t>(lm)][static_cast<std::size_t>(ir)]
                  * grid.si[static_cast<std::size_t>(ir)];
            }
            term_value += q_l * aug;
          }
        }
        value += term.coeff * term_value;
      }
      matrix[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)] = scale * value;
    }
  }
  return matrix;
}

std::vector<std::vector<double>> build_nonlocal_hamiltonian_correction_raw_moment_path(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::string& xc_functional,
    const char* context
) {
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  std::vector<std::vector<double>> out(
      static_cast<std::size_t>(std::max(1, n_channels)),
      std::vector<double>(static_cast<std::size_t>(std::max(1, n_channels)), 0.0));
  if (n_channels <= 0) {
    return out;
  }
  const bool include_gga = (xc_functional == "PBE" || xc_functional == "LIBXC" || xc_functional == "LI");
  const auto rho_ae_lm = build_raw_onsite_density_moments(
      species_data,
      projection_density_moments,
      species_data.onsite_phi_ae,
      false,
      "build_nonlocal_hamiltonian_correction_raw_moment_path:rho_ae");
  const auto rho_ps_lm = build_raw_onsite_density_moments(
      species_data,
      projection_density_moments,
      species_data.onsite_phi_ps,
      true,
      "build_nonlocal_hamiltonian_correction_raw_moment_path:rho_ps");
  const auto pot_ae_lm = compute_onsite_unweighted_potential_moments(
      species_data.radial_grid_bohr,
      rho_ae_lm,
      species_data.onsite_core_ae,
      include_gga,
      "build_nonlocal_hamiltonian_correction_raw_moment_path:pot_ae");
  const auto pot_ps_lm = compute_onsite_unweighted_potential_moments(
      species_data.radial_grid_bohr,
      rho_ps_lm,
      species_data.onsite_core_ps,
      include_gga,
      "build_nonlocal_hamiltonian_correction_raw_moment_path:pot_ps");
  const auto ae_matrix = project_unweighted_potential_moments_to_nonlocal_hamiltonian(
      species_data,
      pot_ae_lm,
      species_data.onsite_phi_ae,
      1.0,
      false,
      "build_nonlocal_hamiltonian_correction_raw_moment_path:project_ae");
  const auto ps_matrix = project_unweighted_potential_moments_to_nonlocal_hamiltonian(
      species_data,
      pot_ps_lm,
      species_data.onsite_phi_ps,
      1.0,
      true,
      "build_nonlocal_hamiltonian_correction_raw_moment_path:project_ps");
  out.assign(
      static_cast<std::size_t>(n_channels),
      std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
  for (int c = 0; c < n_channels; ++c) {
    for (int cp = 0; cp < n_channels; ++cp) {
      out[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)] =
          ae_matrix[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)]
          - ps_matrix[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)];
    }
  }
  return out;
}

std::vector<std::vector<double>> build_paw_one_center_channel_potential_matrix_from_rho_channel_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& rho_channel_flat,
    const std::string& xc_functional,
    const char* context
) {
  const auto& r = species_data.radial_grid_bohr;
  const int nr = static_cast<int>(r.size());
  const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  std::vector<std::vector<double>> out(
      static_cast<std::size_t>(std::max(1, n_channels)),
      std::vector<double>(static_cast<std::size_t>(std::max(1, n_channels)), 0.0));
  if (nr <= 0 || n_active <= 0 || n_channels <= 0) {
    return out;
  }
  if (static_cast<int>(rho_channel_flat.size()) < n_channels * n_channels) {
    throw std::invalid_argument(std::string(context) + ": channel rho matrix size mismatch");
  }
  if (static_cast<int>(species_data.onsite_phi_ae.size()) < n_active
      || static_cast<int>(species_data.onsite_phi_ps.size()) < n_active) {
    throw std::invalid_argument(std::string(context) + ": partial-wave table size mismatch");
  }
  for (int i = 0; i < n_active; ++i) {
    if (static_cast<int>(species_data.onsite_phi_ae[static_cast<std::size_t>(i)].size()) != nr
        || static_cast<int>(species_data.onsite_phi_ps[static_cast<std::size_t>(i)].size()) != nr) {
      throw std::invalid_argument(std::string(context) + ": partial-wave radial size mismatch");
    }
  }

  const auto ae_lm = build_paw_density_multipoles_from_channel_matrix(
      species_data,
      rho_channel_flat,
      species_data.onsite_phi_ae,
      false,
      nullptr,
      "build_paw_one_center_channel_potential_matrix:ae_lm");
  const auto ps_lm = build_paw_density_multipoles_from_channel_matrix(
      species_data,
      rho_channel_flat,
      species_data.onsite_phi_ps,
      true,
      nullptr,
      "build_paw_one_center_channel_potential_matrix:ps_lm");
  if (ae_lm.size() != ps_lm.size()) {
    throw std::runtime_error(std::string(context) + ": AE/PS multipole count mismatch");
  }

  std::vector<std::vector<double>> v_ae_lm(
      ae_lm.size(),
      std::vector<double>(static_cast<std::size_t>(nr), 0.0));
  std::vector<std::vector<double>> v_ps_lm(
      ps_lm.size(),
      std::vector<double>(static_cast<std::size_t>(nr), 0.0));
  for (std::size_t lm = 0; lm < ae_lm.size(); ++lm) {
    int L = 0;
    while (static_cast<std::size_t>((L + 1) * (L + 1)) <= lm) {
      ++L;
    }
    v_ae_lm[lm] = hartree_potential_multipole(
        r,
        ae_lm[lm],
        L,
        "build_paw_one_center_channel_potential_matrix:hartree_ae");
    v_ps_lm[lm] = hartree_potential_multipole(
        r,
        ps_lm[lm],
        L,
        "build_paw_one_center_channel_potential_matrix:hartree_ps");
  }

  auto rho_ae_xc = spherical_density_from_l0_multipole(
      ae_lm,
      r,
      "build_paw_one_center_channel_potential_matrix:rho_ae_xc_l0");
  auto rho_ps_xc = spherical_density_from_l0_multipole(
      ps_lm,
      r,
      "build_paw_one_center_channel_potential_matrix:rho_ps_xc_l0");
  if (species_data.onsite_core_ae.size() == r.size()) {
    for (std::size_t ir = 0; ir < r.size(); ++ir) {
      rho_ae_xc[ir] += species_data.onsite_core_ae[ir];
    }
  }
  if (species_data.onsite_core_ps.size() == r.size()) {
    for (std::size_t ir = 0; ir < r.size(); ++ir) {
      rho_ps_xc[ir] += species_data.onsite_core_ps[ir];
    }
  }
  const auto v_xc_ae = evaluate_xc_potential_spherical(r, rho_ae_xc, xc_functional);
  const auto v_xc_ps = evaluate_xc_potential_spherical(r, rho_ps_xc, xc_functional);
  const double sqrt4pi = std::sqrt(4.0 * materialdft::PI);
  if (!v_ae_lm.empty()) {
    for (int ir = 0; ir < nr; ++ir) {
      v_ae_lm.front()[static_cast<std::size_t>(ir)] +=
          sqrt4pi * v_xc_ae[static_cast<std::size_t>(ir)];
      v_ps_lm.front()[static_cast<std::size_t>(ir)] +=
          sqrt4pi * v_xc_ps[static_cast<std::size_t>(ir)];
    }
  }
  add_nonspherical_lda_xc_response(v_ae_lm, ae_lm, rho_ae_xc);
  add_nonspherical_lda_xc_response(v_ps_lm, ps_lm, rho_ps_xc);

  auto project_channels = [&](
      const std::vector<std::vector<double>>& v_lm,
      const std::vector<std::vector<double>>& waves,
      bool include_compensation,
      const char* project_context) {
    std::vector<std::vector<double>> matrix(
        static_cast<std::size_t>(n_channels),
        std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
    for (int c = 0; c < n_channels; ++c) {
      const int ip = species_data.channel_to_projector[static_cast<std::size_t>(c)];
      if (ip < 0 || ip >= n_active) {
        continue;
      }
      for (int cp = 0; cp < n_channels; ++cp) {
        const int jp = species_data.channel_to_projector[static_cast<std::size_t>(cp)];
        if (jp < 0 || jp >= n_active) {
          continue;
        }
        const auto& terms =
            species_data.channel_multipole_terms[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)];
        double value = 0.0;
        for (const auto& term : terms) {
          const int lm = lm_flat_index_runtime(term.L, term.M);
          if (lm < 0 || lm >= static_cast<int>(v_lm.size())) {
            continue;
          }
          std::vector<double> wave_integrand(static_cast<std::size_t>(nr), 0.0);
          for (int ir = 0; ir < nr; ++ir) {
            wave_integrand[static_cast<std::size_t>(ir)] =
                waves[static_cast<std::size_t>(ip)][static_cast<std::size_t>(ir)]
                * waves[static_cast<std::size_t>(jp)][static_cast<std::size_t>(ir)]
                * v_lm[static_cast<std::size_t>(lm)][static_cast<std::size_t>(ir)];
          }
          double term_value = qij_l0_radial_grid_dr_integral(
              r,
              wave_integrand,
              QijL0RadialQuadratureMode::LogRabSimpson,
              project_context);
          if (include_compensation
              && ip < static_cast<int>(species_data.qij_multipole_moments.size())
              && jp < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)].size())
              && term.L < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)].size())
              && term.L < static_cast<int>(species_data.one_center_compensation_profiles_by_l.size())) {
            const double q_l =
                species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)][static_cast<std::size_t>(term.L)];
            if (std::abs(q_l) > 1e-30) {
              term_value += q_l * radial_integral_r2_product(
                  r,
                  species_data.one_center_compensation_profiles_by_l[static_cast<std::size_t>(term.L)],
                  v_lm[static_cast<std::size_t>(lm)],
                  project_context);
            }
          }
          value += term.coeff * term_value;
        }
        matrix[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)] = value;
      }
    }
    return matrix;
  };

  const auto ae_matrix = project_channels(
      v_ae_lm,
      species_data.onsite_phi_ae,
      false,
      "build_paw_one_center_channel_potential_matrix:project_ae");
  const auto ps_matrix = project_channels(
      v_ps_lm,
      species_data.onsite_phi_ps,
      true,
      "build_paw_one_center_channel_potential_matrix:project_ps");
  out.assign(
      static_cast<std::size_t>(n_channels),
      std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
  for (int c = 0; c < n_channels; ++c) {
    for (int cp = 0; cp < n_channels; ++cp) {
      out[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)] =
          ae_matrix[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)]
          - ps_matrix[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)];
    }
  }
  return out;
}

std::vector<std::vector<double>> build_nonlocal_hamiltonian_correction(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_moments,
    const std::string& xc_functional,
    const char* context
) {
  const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
  std::vector<std::vector<double>> out(
      static_cast<std::size_t>(std::max(1, n_channels)),
      std::vector<double>(static_cast<std::size_t>(std::max(1, n_channels)), 0.0));
  if (n_channels <= 0) {
    return out;
  }
  const bool can_use_raw =
      species_data.onsite_core_ae.size() == species_data.radial_grid_bohr.size()
      && species_data.onsite_core_ps.size() == species_data.radial_grid_bohr.size();
  if (can_use_raw) {
    return build_nonlocal_hamiltonian_correction_raw_moment_path(
        species_data,
        projection_density_moments,
        xc_functional,
        context);
  }

  const auto& r = species_data.radial_grid_bohr;
  const int nr = static_cast<int>(r.size());
  const int nproj = static_cast<int>(species_data.projector_l.size());
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  if (nr <= 0 || n_active <= 0) {
    return out;
  }
  const auto ae_lm = build_onsite_density_moments(
      species_data,
      projection_density_moments,
      species_data.onsite_phi_ae,
      false,
      nullptr,
      "build_nonlocal_hamiltonian_correction:ae_density_moments");
  const auto ps_lm = build_onsite_density_moments(
      species_data,
      projection_density_moments,
      species_data.onsite_phi_ps,
      true,
      nullptr,
      "build_nonlocal_hamiltonian_correction:ps_density_moments");
  std::vector<std::vector<double>> v_ae_lm(
      ae_lm.size(),
      std::vector<double>(static_cast<std::size_t>(nr), 0.0));
  std::vector<std::vector<double>> v_ps_lm(
      ps_lm.size(),
      std::vector<double>(static_cast<std::size_t>(nr), 0.0));
  int L = 0;
  for (std::size_t lm = 0; lm < ae_lm.size(); ++lm) {
    while (static_cast<std::size_t>((L + 1) * (L + 1)) <= lm) {
      ++L;
    }
    v_ae_lm[lm] = hartree_potential_multipole(
        r,
        ae_lm[lm],
        L,
        "build_nonlocal_hamiltonian_correction:hartree_ae");
    v_ps_lm[lm] = hartree_potential_multipole(
        r,
        ps_lm[lm],
        L,
        "build_nonlocal_hamiltonian_correction:hartree_ps");
  }
  auto rho_ae_xc = spherical_density_from_l0_multipole(
      ae_lm,
      r,
      "build_nonlocal_hamiltonian_correction:rho_ae_xc_l0");
  auto rho_ps_xc = spherical_density_from_l0_multipole(
      ps_lm,
      r,
      "build_nonlocal_hamiltonian_correction:rho_ps_xc_l0");
  if (species_data.onsite_core_ae.size() == r.size()) {
    for (std::size_t ir = 0; ir < r.size(); ++ir) {
      rho_ae_xc[ir] += species_data.onsite_core_ae[ir];
    }
  }
  if (species_data.onsite_core_ps.size() == r.size()) {
    for (std::size_t ir = 0; ir < r.size(); ++ir) {
      rho_ps_xc[ir] += species_data.onsite_core_ps[ir];
    }
  }
  const auto v_xc_ae = evaluate_xc_potential_spherical(r, rho_ae_xc, xc_functional);
  const auto v_xc_ps = evaluate_xc_potential_spherical(r, rho_ps_xc, xc_functional);
  const double sqrt4pi = std::sqrt(4.0 * materialdft::PI);
  for (int ir = 0; ir < nr && !v_ae_lm.empty(); ++ir) {
    v_ae_lm.front()[static_cast<std::size_t>(ir)] +=
        sqrt4pi * v_xc_ae[static_cast<std::size_t>(ir)];
    v_ps_lm.front()[static_cast<std::size_t>(ir)] +=
        sqrt4pi * v_xc_ps[static_cast<std::size_t>(ir)];
  }
  add_nonspherical_lda_xc_response(v_ae_lm, ae_lm, rho_ae_xc);
  add_nonspherical_lda_xc_response(v_ps_lm, ps_lm, rho_ps_xc);

  auto project_channels = [&](
      const std::vector<std::vector<double>>& v_lm,
      const std::vector<std::vector<double>>& waves,
      bool include_compensation,
      const char* project_context) {
    std::vector<std::vector<double>> matrix(
        static_cast<std::size_t>(n_channels),
        std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
    for (int c = 0; c < n_channels; ++c) {
      const int ip = species_data.channel_to_projector[static_cast<std::size_t>(c)];
      if (ip < 0 || ip >= n_active) {
        continue;
      }
      for (int cp = 0; cp < n_channels; ++cp) {
        const int jp = species_data.channel_to_projector[static_cast<std::size_t>(cp)];
        if (jp < 0 || jp >= n_active) {
          continue;
        }
        double value = 0.0;
        for (const auto& term :
             species_data.channel_multipole_terms[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)]) {
          const int lm = lm_flat_index_runtime(term.L, term.M);
          if (lm < 0 || lm >= static_cast<int>(v_lm.size())) {
            continue;
          }
          std::vector<double> integrand(static_cast<std::size_t>(nr), 0.0);
          for (int ir = 0; ir < nr; ++ir) {
            integrand[static_cast<std::size_t>(ir)] =
                waves[static_cast<std::size_t>(ip)][static_cast<std::size_t>(ir)]
                * waves[static_cast<std::size_t>(jp)][static_cast<std::size_t>(ir)]
                * v_lm[static_cast<std::size_t>(lm)][static_cast<std::size_t>(ir)];
          }
          double term_value = qij_l0_radial_grid_dr_integral(
              r,
              integrand,
              QijL0RadialQuadratureMode::LogRabSimpson,
              project_context);
          if (include_compensation
              && ip < static_cast<int>(species_data.qij_multipole_moments.size())
              && jp < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)].size())
              && term.L < static_cast<int>(species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)].size())
              && term.L < static_cast<int>(species_data.one_center_compensation_profiles_by_l.size())) {
            const double q_l =
                species_data.qij_multipole_moments[static_cast<std::size_t>(ip)][static_cast<std::size_t>(jp)][static_cast<std::size_t>(term.L)];
            if (std::abs(q_l) > 1e-30) {
              term_value += q_l * radial_integral_r2_product(
                  r,
                  species_data.one_center_compensation_profiles_by_l[static_cast<std::size_t>(term.L)],
                  v_lm[static_cast<std::size_t>(lm)],
                  project_context);
            }
          }
          value += term.coeff * term_value;
        }
        matrix[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)] = value;
      }
    }
    return matrix;
  };

  const auto ae_matrix = project_channels(
      v_ae_lm,
      species_data.onsite_phi_ae,
      false,
      "build_nonlocal_hamiltonian_correction:project_ae");
  const auto ps_matrix = project_channels(
      v_ps_lm,
      species_data.onsite_phi_ps,
      true,
      "build_nonlocal_hamiltonian_correction:project_ps");
  out.assign(
      static_cast<std::size_t>(n_channels),
      std::vector<double>(static_cast<std::size_t>(n_channels), 0.0));
  for (int c = 0; c < n_channels; ++c) {
    for (int cp = 0; cp < n_channels; ++cp) {
      out[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)] =
          ae_matrix[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)]
          - ps_matrix[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)];
    }
  }
  return out;
}

std::vector<std::vector<double>> build_nonlocal_hamiltonian_correction_from_projection_density_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<double>& projection_density_matrix_flat,
    const std::string& xc_functional,
    const char* context
) {
  const auto projection_density_moments = build_projection_density_moments_from_matrix(
      species_data,
      projection_density_matrix_flat,
      context);
  return build_nonlocal_hamiltonian_correction(
      species_data,
      projection_density_moments,
      xc_functional,
      context);
}

std::vector<std::vector<double>> build_paw_one_center_correction_from_rho_matrix(
    const PawSpeciesRadialRuntimeData& species_data,
    const std::vector<std::vector<double>>& rho_projector,
    const std::string& xc_functional
) {
  const int nproj = static_cast<int>(species_data.qij_radial_profiles.size());
  auto out = make_zero_square_matrix(
      std::max(1, nproj),
      "build_paw_one_center_correction_from_rho_matrix");
  const int n_active = std::max(0, std::min(species_data.onsite_n_active, nproj));
  if (n_active <= 0) {
    return out;
  }
  const auto total_current = build_paw_one_center_total_from_rho_matrix(
      species_data,
      rho_projector,
      xc_functional);
  const auto rho_reference = build_reference_rho_ij(
      species_data.onsite_ref_rho_ij,
      n_active);
  const auto total_reference = build_paw_one_center_total_from_rho_matrix(
      species_data,
      rho_reference,
      xc_functional);
  for (int i = 0; i < n_active; ++i) {
    for (int j = 0; j < n_active; ++j) {
      out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
          total_current[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
          - total_reference[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
    }
  }
  return out;
}

std::vector<std::vector<double>> build_paw_one_center_correction_from_density_target(
    const std::vector<double>& rho_target_ps_comp,
    const PawSpeciesRadialRuntimeData& species_data,
    const std::string& xc_functional
) {
  const auto rho_fit = fit_initial_paw_rho_matrix_from_density_target(
      rho_target_ps_comp,
      species_data);
  return build_paw_one_center_correction_from_rho_matrix(
      species_data,
      rho_fit,
      xc_functional);
}


} // namespace materialdft
