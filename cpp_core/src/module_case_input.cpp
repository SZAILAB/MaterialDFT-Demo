#include "module_case_input.h"

#include "kpoints.h"
#include "lattice.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace materialdft {

py::dict require_dict(const py::dict& parent, const char* key, const std::string& where) {
  if (!parent.contains(key)) {
    throw std::invalid_argument(where + "." + key + " is required");
  }
  if (!py::isinstance<py::dict>(parent[key])) {
    throw std::invalid_argument(where + "." + key + " must be an object");
  }
  return py::cast<py::dict>(parent[key]);
}

py::list require_list(const py::dict& parent, const char* key, const std::string& where) {
  if (!parent.contains(key)) {
    throw std::invalid_argument(where + "." + key + " is required");
  }
  if (!py::isinstance<py::list>(parent[key])) {
    throw std::invalid_argument(where + "." + key + " must be a list");
  }
  return py::cast<py::list>(parent[key]);
}

std::string to_ascii_upper(std::string value) {
  for (char& ch : value) {
    ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  }
  return value;
}

std::string to_ascii_lower(std::string value) {
  for (char& ch : value) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return value;
}

std::string trim_ascii(std::string value) {
  std::size_t first = 0;
  while (first < value.size() && std::isspace(static_cast<unsigned char>(value[first])) != 0) {
    ++first;
  }
  std::size_t last = value.size();
  while (last > first && std::isspace(static_cast<unsigned char>(value[last - 1])) != 0) {
    --last;
  }
  return value.substr(first, last - first);
}

std::optional<int> atomic_number_from_symbol(const std::string& symbol_raw) {
  if (symbol_raw.empty()) {
    return std::nullopt;
  }
  const std::string symbol = to_ascii_upper(trim_ascii(symbol_raw));
  static const std::vector<std::string> kPeriodicTable = {
      "H", "HE", "LI", "BE", "B", "C", "N", "O", "F", "NE",
      "NA", "MG", "AL", "SI", "P", "S", "CL", "AR", "K", "CA",
      "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN",
      "GA", "GE", "AS", "SE", "BR", "KR", "RB", "SR", "Y", "ZR",
      "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD", "IN", "SN",
      "SB", "TE", "I", "XE", "CS", "BA", "LA", "CE", "PR", "ND",
      "PM", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB",
      "LU", "HF", "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG",
      "TL", "PB", "BI", "PO", "AT", "RN", "FR", "RA", "AC", "TH",
      "PA", "U", "NP", "PU", "AM", "CM", "BK", "CF", "ES", "FM",
      "MD", "NO", "LR", "RF", "DB", "SG", "BH", "HS", "MT", "DS",
      "RG", "CN", "NH", "FL", "MC", "LV", "TS", "OG"};
  for (std::size_t i = 0; i < kPeriodicTable.size(); ++i) {
    if (kPeriodicTable[i] == symbol) {
      return static_cast<int>(i + 1);
    }
  }
  return std::nullopt;
}

std::optional<double> parse_finite_double(std::string raw) {
  raw = trim_ascii(std::move(raw));
  if (raw.empty()) {
    return std::nullopt;
  }
  try {
    std::size_t consumed = 0;
    const double value = std::stod(raw, &consumed);
    if (consumed != raw.size() || !std::isfinite(value)) {
      return std::nullopt;
    }
    return value;
  } catch (...) {
    return std::nullopt;
  }
}
materialdft::Mat3d parse_lattice_ang(const py::dict& structure) {
  py::list lattice_ang = require_list(structure, "lattice", "input.structure");
  if (py::len(lattice_ang) != 3) {
    throw std::invalid_argument("input.structure.lattice must contain 3 rows");
  }
  materialdft::Mat3d R_ang;
  for (int r = 0; r < 3; ++r) {
    if (!py::isinstance<py::list>(lattice_ang[r])) {
      throw std::invalid_argument("input.structure.lattice rows must be lists");
    }
    py::list row = py::cast<py::list>(lattice_ang[r]);
    if (py::len(row) != 3) {
      throw std::invalid_argument("input.structure.lattice rows must each contain 3 numbers");
    }
    for (int c = 0; c < 3; ++c) {
      R_ang[r][c] = py::cast<double>(row[c]);
    }
  }
  return R_ang;
}

ParsedKpoints parse_supported_kpoints(const py::dict& settings) {
  py::dict kpoints = require_dict(settings, "kpoints", "input.settings");
  if (!kpoints.contains("scheme")) {
    throw std::invalid_argument("input.settings.kpoints.scheme is required");
  }
  const std::string scheme = py::cast<std::string>(kpoints["scheme"]);

  std::array<int, 3> grid{1, 1, 1};
  if (kpoints.contains("grid")) {
    if (!py::isinstance<py::list>(kpoints["grid"])) {
      throw std::invalid_argument("input.settings.kpoints.grid must be a list");
    }
    py::list grid_list = py::cast<py::list>(kpoints["grid"]);
    if (py::len(grid_list) != 3) {
      throw std::invalid_argument("input.settings.kpoints.grid must contain 3 integers");
    }
    for (int i = 0; i < 3; ++i) {
      grid[static_cast<std::size_t>(i)] = py::cast<int>(grid_list[i]);
    }
  }

  materialdft::Vec3d shift{0.0, 0.0, 0.0};
  if (kpoints.contains("shift")) {
    if (!py::isinstance<py::list>(kpoints["shift"])) {
      throw std::invalid_argument("input.settings.kpoints.shift must be a list");
    }
    py::list shift_list = py::cast<py::list>(kpoints["shift"]);
    if (py::len(shift_list) != 3) {
      throw std::invalid_argument("input.settings.kpoints.shift must contain 3 numbers");
    }
    for (int i = 0; i < 3; ++i) {
      shift[static_cast<std::size_t>(i)] = py::cast<double>(shift_list[i]);
    }
  }

  std::vector<materialdft::KPoint> generated;
  if (scheme == "Gamma") {
    generated = materialdft::gamma_centered_grid(grid, shift);
  } else if (scheme == "Monkhorst-Pack") {
    generated = materialdft::monkhorst_pack_grid(grid, shift);
  } else if (scheme == "Explicit") {
    if (!kpoints.contains("points") || !py::isinstance<py::list>(kpoints["points"])) {
      throw std::invalid_argument("input.settings.kpoints.points is required for Explicit scheme");
    }
    py::list points = py::cast<py::list>(kpoints["points"]);
    if (py::len(points) <= 0) {
      throw std::invalid_argument("input.settings.kpoints.points must not be empty");
    }

    std::vector<double> weights_explicit;
    if (kpoints.contains("weights")) {
      if (!py::isinstance<py::list>(kpoints["weights"])) {
        throw std::invalid_argument("input.settings.kpoints.weights must be a list for Explicit scheme");
      }
      py::list w_list = py::cast<py::list>(kpoints["weights"]);
      if (py::len(w_list) != py::len(points)) {
        throw std::invalid_argument("input.settings.kpoints.weights size mismatch with points for Explicit scheme");
      }
      weights_explicit.reserve(static_cast<std::size_t>(py::len(w_list)));
      for (const auto& item : w_list) {
        const double w = py::cast<double>(item);
        if (!(std::isfinite(w) && w >= 0.0)) {
          throw std::invalid_argument("input.settings.kpoints.weights entries must be finite and non-negative");
        }
        weights_explicit.push_back(w);
      }
    } else {
      const double w = 1.0 / static_cast<double>(py::len(points));
      weights_explicit.assign(static_cast<std::size_t>(py::len(points)), w);
    }

    double w_sum = 0.0;
    for (double w : weights_explicit) {
      w_sum += w;
    }
    if (!(w_sum > 0.0)) {
      throw std::invalid_argument("input.settings.kpoints.weights must sum to a positive value");
    }

    generated.reserve(static_cast<std::size_t>(py::len(points)));
    for (std::size_t i = 0; i < static_cast<std::size_t>(py::len(points)); ++i) {
      py::handle item = points[static_cast<py::ssize_t>(i)];
      if (!py::isinstance<py::list>(item)) {
        throw std::invalid_argument("input.settings.kpoints.points entries must be length-3 lists");
      }
      py::list p = py::cast<py::list>(item);
      if (py::len(p) != 3) {
        throw std::invalid_argument("input.settings.kpoints.points entries must be length-3 lists");
      }
      materialdft::Vec3d frac{
          py::cast<double>(p[0]),
          py::cast<double>(p[1]),
          py::cast<double>(p[2]),
      };
      generated.push_back(materialdft::KPoint{frac, weights_explicit[i] / w_sum});
    }
  } else {
    throw std::invalid_argument(
        "unsupported kpoints: supported schemes are Gamma, Monkhorst-Pack, and Explicit");
  }

  ParsedKpoints out;
  out.scheme = scheme;
  out.grid = grid;
  out.shift = shift;
  out.frac.reserve(generated.size());
  out.weights.reserve(generated.size());
  for (const auto& kp : generated) {
    out.frac.push_back(kp.frac);
    out.weights.push_back(kp.weight);
  }
  return out;
}

std::string parse_xc_functional(const py::dict& settings) {
  if (!settings.contains("xc")) {
    // Step 14 policy: default XC remains LDA when unspecified.
    return "LDA";
  }
  const std::string xc_raw = py::cast<std::string>(settings["xc"]);
  std::string normalized;
  normalized.reserve(xc_raw.size());
  for (char ch : xc_raw) {
    if (std::isalnum(static_cast<unsigned char>(ch)) != 0) {
      normalized.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    }
  }

  if (normalized.empty()) {
    return "LDA";
  }
  if (normalized == "NONE" || normalized == "NOXC" || normalized == "NOX" || normalized == "HARTREE") {
    return "NONE";
  }
  if (normalized.rfind("LDA", 0) == 0) {
    return "LDA";
  }
  if (normalized == "PBE") {
    return "PBE";
  }
  if (normalized == "PBESOL") {
    return "PBESOL";
  }
  if (normalized == "LIBXC" || normalized == "LI") {
    return "LIBXC";
  }

  throw std::invalid_argument(
      "unsupported xc: supported values are NONE, LDA*, PBE, PBESOL, LIBXC (or LI)");
}

std::string parse_algo_setting(const py::dict& settings) {
  if (!settings.contains("algo")) {
    return "Normal";
  }
  const std::string algo_raw = py::cast<std::string>(settings["algo"]);
  std::string normalized;
  normalized.reserve(algo_raw.size());
  for (char ch : algo_raw) {
    if (std::isalnum(static_cast<unsigned char>(ch)) != 0) {
      normalized.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    }
  }
  if (normalized.empty() || normalized == "NORMAL") {
    return "Normal";
  }
  if (normalized == "ALL") {
    return "All";
  }
  if (normalized == "FAST") {
    return "Fast";
  }
  if (normalized == "VERYFAST") {
    return "VeryFast";
  }
  throw std::invalid_argument(
      "unsupported algo: supported values are Normal, All, Fast, VeryFast");
}

std::string normalize_setting_token(const std::string& raw) {
  std::string normalized;
  normalized.reserve(raw.size());
  for (char ch : raw) {
    if (std::isalnum(static_cast<unsigned char>(ch)) != 0) {
      normalized.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    }
  }
  return normalized;
}

std::optional<py::handle> find_setting_handle(const py::dict& settings, const char* key) {
  if (settings.contains(key)) {
    return settings[key];
  }
  const std::string target = normalize_setting_token(key);
  for (const auto& item : settings) {
    if (!py::isinstance<py::str>(item.first)) {
      continue;
    }
    const std::string candidate_key = py::cast<std::string>(item.first);
    if (normalize_setting_token(candidate_key) == target) {
      return item.second;
    }
  }
  return std::nullopt;
}

std::string parse_prec_setting(const py::dict& settings) {
  const std::optional<py::handle> raw_value = find_setting_handle(settings, "prec");
  if (!raw_value.has_value()) {
    return "Normal";
  }
  if (!py::isinstance<py::str>(*raw_value)) {
    throw std::invalid_argument("input.settings.prec must be a string");
  }
  const std::string prec_raw = py::cast<std::string>(*raw_value);
  const std::string normalized = normalize_setting_token(prec_raw);
  if (normalized.empty() || normalized == "NORMAL") {
    return "Normal";
  }
  throw std::invalid_argument(
      "input.settings.prec currently supports only Normal in cpp_core");
}

std::string parse_lreal_setting(const py::dict& settings) {
  const std::optional<py::handle> raw_value = find_setting_handle(settings, "lreal");
  if (!raw_value.has_value()) {
    return "False";
  }
  if (py::isinstance<py::bool_>(*raw_value)) {
    if (!py::cast<bool>(*raw_value)) {
      return "False";
    }
    throw std::invalid_argument(
        "input.settings.lreal currently supports only False in cpp_core");
  }
  if (!py::isinstance<py::str>(*raw_value)) {
    throw std::invalid_argument(
        "input.settings.lreal must be a boolean or VASP logical string");
  }
  const std::string lreal_raw = py::cast<std::string>(*raw_value);
  const std::string normalized = normalize_setting_token(lreal_raw);
  if (normalized.empty() || normalized == "FALSE" || normalized == "F") {
    return "False";
  }
  if (normalized == "TRUE" || normalized == "T" || normalized == "AUTO" || normalized == "A") {
    throw std::invalid_argument(
        "input.settings.lreal currently supports only False in cpp_core");
  }
  throw std::invalid_argument(
      "input.settings.lreal must be False, .FALSE., F, True, .TRUE., T, or Auto");
}

bool parse_bool_setting(const py::dict& settings, const char* key, bool default_value) {
  if (!settings.contains(key)) {
    return default_value;
  }
  if (py::isinstance<py::bool_>(settings[key])) {
    return py::cast<bool>(settings[key]);
  }
  throw std::invalid_argument(std::string("input.settings.") + key + " must be a boolean");
}

int parse_int_setting_case_insensitive(const py::dict& settings, const char* key, int default_value) {
  const std::optional<py::handle> raw_value = find_setting_handle(settings, key);
  if (!raw_value.has_value()) {
    return default_value;
  }
  return py::cast<int>(*raw_value);
}

bool request_has_wavecar(const py::dict& request) {
  if (request.contains("input") && py::isinstance<py::dict>(request["input"])) {
    py::dict input = py::cast<py::dict>(request["input"]);
    if (input.contains("files") && py::isinstance<py::dict>(input["files"])) {
      py::dict files = py::cast<py::dict>(input["files"]);
      for (const auto& item : files) {
        if (!py::isinstance<py::str>(item.first)) {
          continue;
        }
        if (normalize_setting_token(py::cast<std::string>(item.first)) == "WAVECAR") {
          return true;
        }
      }
    }
  }
  if (request.contains("resources") && py::isinstance<py::dict>(request["resources"])) {
    py::dict resources = py::cast<py::dict>(request["resources"]);
    for (const auto& item : resources) {
      if (!py::isinstance<py::str>(item.first)) {
        continue;
      }
      const std::string normalized = normalize_setting_token(py::cast<std::string>(item.first));
      if (normalized == "WAVECAR" || normalized == "WAVECARPATH") {
        return true;
      }
    }
  }
  return false;
}

int resolve_nelmdl_default(const py::dict& request, const py::dict& settings) {
  const std::optional<py::handle> explicit_nelmdl = find_setting_handle(settings, "nelmdl");
  if (explicit_nelmdl.has_value()) {
    return py::cast<int>(*explicit_nelmdl);
  }
  if (request_has_wavecar(request)) {
    return 0;
  }
  const int istart = parse_int_setting_case_insensitive(settings, "istart", 0);
  const int iniwav = parse_int_setting_case_insensitive(settings, "iniwav", 1);
  const int ialgo = parse_int_setting_case_insensitive(settings, "ialgo", 0);
  if (istart == 0 && iniwav == 1 && (ialgo == 48 || ialgo == 50)) {
    return -12;
  }
  return -5;
}

std::vector<double> parse_optional_double_list_setting(
    const py::dict& settings,
    const char* key
) {
  if (!settings.contains(key)) {
    return {};
  }
  if (!py::isinstance<py::list>(settings[key])) {
    throw std::invalid_argument(std::string("input.settings.") + key + " must be a list of numbers");
  }
  py::list values = py::cast<py::list>(settings[key]);
  std::vector<double> out;
  out.reserve(static_cast<std::size_t>(py::len(values)));
  for (const auto& item : values) {
    out.push_back(py::cast<double>(item));
  }
  return out;
}

std::optional<int> parse_optional_positive_int_dict_entry(
    const py::dict& parent,
    const char* key,
    const std::string& where
) {
  if (!parent.contains(key)) {
    return std::nullopt;
  }
  const py::handle value = parent[key];
  if (value.is_none()) {
    return std::nullopt;
  }
  if (!py::isinstance<py::int_>(value)) {
    throw std::invalid_argument(where + "." + key + " must be a positive integer");
  }
  const long long parsed = py::cast<long long>(value);
  if (parsed <= 0 || parsed > static_cast<long long>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(where + "." + key + " must be a positive integer");
  }
  return static_cast<int>(parsed);
}

std::optional<int> parse_optional_positive_int_env(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') {
    return std::nullopt;
  }
  char* end = nullptr;
  errno = 0;
  const long value = std::strtol(raw, &end, 10);
  if (errno != 0 || end == raw || *end != '\0') {
    return std::nullopt;
  }
  if (value <= 0 || value > std::numeric_limits<int>::max()) {
    return std::nullopt;
  }
  return static_cast<int>(value);
}

bool parse_bool_env_flag(const char* name) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') {
    return false;
  }
  const std::string value = to_ascii_lower(std::string(raw));
  return value == "1" || value == "true" || value == "yes" || value == "on";
}
double clamp_double(double x, double lo, double hi) {
  return std::max(lo, std::min(hi, x));
}

double wrap_fractional_component(double x) {
  const double wrapped = x - std::floor(x);
  return (wrapped >= 1.0) ? (wrapped - 1.0) : wrapped;
}

materialdft::Vec3d wrap_fractional_position(const materialdft::Vec3d& frac) {
  return materialdft::Vec3d{
      wrap_fractional_component(frac[0]),
      wrap_fractional_component(frac[1]),
      wrap_fractional_component(frac[2]),
  };
}

double vec3_norm(const materialdft::Vec3d& v) {
  return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}
py::list lattice_ang_to_py_rows(const materialdft::Mat3d& lattice_ang) {
  py::list rows;
  for (int vec = 0; vec < 3; ++vec) {
    py::list row;
    for (int comp = 0; comp < 3; ++comp) {
      row.append(lattice_ang[vec][comp]);
    }
    rows.append(row);
  }
  return rows;
}

py::list mat3_to_py_rows(const materialdft::Mat3d& m, double scale) {
  py::list rows;
  for (int vec = 0; vec < 3; ++vec) {
    py::list row;
    for (int comp = 0; comp < 3; ++comp) {
      row.append(m[vec][comp] * scale);
    }
    rows.append(row);
  }
  return rows;
}

py::list mat3_column_norms_to_py_list(const materialdft::Mat3d& m, double scale) {
  py::list out;
  for (int c = 0; c < 3; ++c) {
    out.append(vec3_norm(materialdft::Vec3d{m[c][0], m[c][1], m[c][2]}) * scale);
  }
  return out;
}

bool is_simple_cubic_lattice_ang(const materialdft::Mat3d& r_ang) {
  constexpr double tol = 1e-8;
  const materialdft::Vec3d a1{r_ang[0][0], r_ang[0][1], r_ang[0][2]};
  const materialdft::Vec3d a2{r_ang[1][0], r_ang[1][1], r_ang[1][2]};
  const materialdft::Vec3d a3{r_ang[2][0], r_ang[2][1], r_ang[2][2]};
  const double n1 = vec3_norm(a1);
  const double n2 = vec3_norm(a2);
  const double n3 = vec3_norm(a3);
  if (n1 <= tol || n2 <= tol || n3 <= tol) {
    return false;
  }
  if (std::abs(n1 - n2) > tol || std::abs(n1 - n3) > tol) {
    return false;
  }
  if (std::abs(materialdft::dot(a1, a2)) > tol) {
    return false;
  }
  if (std::abs(materialdft::dot(a1, a3)) > tol) {
    return false;
  }
  if (std::abs(materialdft::dot(a2, a3)) > tol) {
    return false;
  }
  return true;
}

void write_lattice_run_meta(
    py::dict& run_meta,
    const Mat3d& r_ang,
    const Lattice& lattice,
    const ParsedKpoints& parsed_kpoints
) {
  Mat3d reciprocal_ang_inv{};
  for (int c = 0; c < 3; ++c) {
    for (int r = 0; r < 3; ++r) {
      reciprocal_ang_inv[c][r] =
          lattice.G[c][r] * ANG_TO_BOHR / TWO_PI;
    }
  }
  run_meta["outcar_lattice_direct_vectors_ang"] = mat3_to_py_rows(r_ang);
  run_meta["outcar_lattice_reciprocal_vectors_ang_inv"] = mat3_to_py_rows(reciprocal_ang_inv);
  run_meta["outcar_lattice_direct_lengths_ang"] = mat3_column_norms_to_py_list(r_ang);
  run_meta["outcar_lattice_reciprocal_lengths_ang_inv"] =
      mat3_column_norms_to_py_list(reciprocal_ang_inv);
  run_meta["outcar_lattice_volume_ang3"] =
      lattice.volume * BOHR_TO_ANG * BOHR_TO_ANG * BOHR_TO_ANG;
  run_meta["outcar_lattice_alat_ang"] =
      vec3_norm(Vec3d{r_ang[0][0], r_ang[0][1], r_ang[0][2]});
  run_meta["outcar_lattice_type_label"] = is_simple_cubic_lattice_ang(r_ang)
      ? py::str("Found a simple cubic cell.")
      : py::str("Found a general cell.");
  if (parsed_kpoints.scheme != "Explicit") {
    py::list k_lattice_cart_vectors_ang_inv;
    py::list k_lattice_frac_vectors;
    py::list k_lattice_cart_lengths_ang_inv;
    for (int d = 0; d < 3; ++d) {
      const double gd = std::max(1, parsed_kpoints.grid[d]);
      Vec3d frac_step{0.0, 0.0, 0.0};
      frac_step[d] = 1.0 / static_cast<double>(gd);
      Vec3d cart_step{
          reciprocal_ang_inv[0][d] / static_cast<double>(gd),
          reciprocal_ang_inv[1][d] / static_cast<double>(gd),
          reciprocal_ang_inv[2][d] / static_cast<double>(gd)};
      k_lattice_frac_vectors.append(py::make_tuple(frac_step[0], frac_step[1], frac_step[2]));
      k_lattice_cart_vectors_ang_inv.append(py::make_tuple(cart_step[0], cart_step[1], cart_step[2]));
      k_lattice_cart_lengths_ang_inv.append(vec3_norm(cart_step));
    }
    run_meta["k_lattice_frac_vectors"] = k_lattice_frac_vectors;
    run_meta["k_lattice_cart_vectors_ang_inv"] = k_lattice_cart_vectors_ang_inv;
    run_meta["k_lattice_cart_lengths_ang_inv"] = k_lattice_cart_lengths_ang_inv;
  }
}

std::string electronic_convergence_metric_label(const materialdft::ScfSettings& settings) {
  return (settings.ediff_ha > 0.0 && !settings.use_rho_tol_primary)
      ? "ediff"
      : "rho_tol_inf";
}

std::string contract_electronic_stop_reason(const materialdft::ScfResult& scf) {
  if (!scf.converged) {
    return "nelm_reached_unconverged";
  }
  return scf.stop_reason == "ediff_reached"
      ? "ediff_reached"
      : "other";
}

double max_q_for_pw_and_kpoints(
    const materialdft::PlaneWaveBasis& pw,
    const std::vector<materialdft::Vec3d>& kpoints_frac
) {
  double q_max = 0.0;
  for (const auto& k_frac : kpoints_frac) {
    const materialdft::Vec3d k_cart = materialdft::matvec(pw.lattice.G, k_frac);
    for (const auto& g_int : pw.gvecs) {
      const materialdft::Vec3d g_cart = materialdft::matvec(pw.lattice.G, g_int);
      const materialdft::Vec3d gk{
          g_cart[0] + k_cart[0],
          g_cart[1] + k_cart[1],
          g_cart[2] + k_cart[2]};
      q_max = std::max(q_max, std::sqrt(materialdft::norm2(gk)));
    }
  }
  return q_max;
}

}  // namespace materialdft
