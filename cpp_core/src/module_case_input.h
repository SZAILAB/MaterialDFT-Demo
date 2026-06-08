#pragma once

#include "module_case_types.h"
#include "lattice.h"
#include "pw_basis.h"
#include "scf.h"
#include "types.h"

#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace materialdft {
namespace py = pybind11;

py::dict require_dict(const py::dict& parent, const char* key, const std::string& where);
py::list require_list(const py::dict& parent, const char* key, const std::string& where);
std::string to_ascii_upper(std::string value);
std::string to_ascii_lower(std::string value);
std::string trim_ascii(std::string value);
std::optional<int> atomic_number_from_symbol(const std::string& symbol_raw);
std::optional<double> parse_finite_double(std::string raw);

Mat3d parse_lattice_ang(const py::dict& structure);
ParsedKpoints parse_supported_kpoints(const py::dict& settings);
std::string parse_xc_functional(const py::dict& settings);
std::string parse_algo_setting(const py::dict& settings);
std::string normalize_setting_token(const std::string& raw);
std::optional<py::handle> find_setting_handle(const py::dict& settings, const char* key);
std::string parse_prec_setting(const py::dict& settings);
std::string parse_lreal_setting(const py::dict& settings);
bool parse_bool_setting(const py::dict& settings, const char* key, bool default_value);
int parse_int_setting_case_insensitive(const py::dict& settings, const char* key, int default_value);
bool request_has_wavecar(const py::dict& request);
int resolve_nelmdl_default(const py::dict& request, const py::dict& settings);
std::vector<double> parse_optional_double_list_setting(const py::dict& settings, const char* key);
std::optional<int> parse_optional_positive_int_dict_entry(
    const py::dict& parent,
    const char* key,
    const std::string& where);
std::optional<int> parse_optional_positive_int_env(const char* name);
bool parse_bool_env_flag(const char* name);

double clamp_double(double x, double lo, double hi);
double wrap_fractional_component(double x);
Vec3d wrap_fractional_position(const Vec3d& frac);
double vec3_norm(const Vec3d& v);
py::list lattice_ang_to_py_rows(const Mat3d& lattice_ang);
py::list mat3_to_py_rows(const Mat3d& m, double scale = 1.0);
py::list mat3_column_norms_to_py_list(const Mat3d& m, double scale = 1.0);
bool is_simple_cubic_lattice_ang(const Mat3d& r_ang);
void write_lattice_run_meta(
    py::dict& run_meta,
    const Mat3d& r_ang,
    const Lattice& lattice,
    const ParsedKpoints& parsed_kpoints);
std::string electronic_convergence_metric_label(const ScfSettings& settings);
std::string contract_electronic_stop_reason(const ScfResult& scf);
double max_q_for_pw_and_kpoints(const PlaneWaveBasis& pw, const std::vector<Vec3d>& kpoints_frac);

}  // namespace materialdft
