#include <string>
#include <random>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <memory>
#include <utility>
#include <vector>
#include <functional>
#include <regex>

#include <pybind11/complex.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#ifdef MaterialDFT_HAS_LIBXC
#include <xc.h>
#endif

#include "types.h"
#include "lattice.h"
#include "pw_basis.h"
#include "kpoints.h"
#include "symmetry.h"
#include "fft3d.h"
#include "pseudo_upf.h"
#include "potcar_parser.h"
#include "module_potcar_density.h"
#include "module_potcar_io.h"
#include "module_potential_prepare.h"
#include "module_case_types.h"
#include "paw_projector.h"
#include "paw_runtime.h"
#include "paw_one_center.h"
#include "paw_initial_density.h"
#include "paw_energy_terms.h"
#include "paw_runtime_options.h"
#include "paw_onsite_hamiltonian_runtime.h"
#include "paw_nonlocal_runtime.h"
#include "paw_augmentation_runtime.h"
#include "paw_overlap_runtime.h"
#include "paw_hamiltonian.h"
#include "paw_force_stress_driver.h"
#include "potential.h"
#include "ewald.h"
#include "hamiltonian.h"
#include "nonlocal.h"
#include "occupations.h"
#include "davidson.h"
#include "rmmdiis.h"
#include "eigensolver.h"
#include "scf.h"
#include "pw_index.h"
#include "module_py_utils.h"
#include "module_output_io.h"
#include "module_case_input.h"
#include "module_energy_output.h"
#include "module_initial_density.h"
#include "module_relax_helpers.h"
#include "module_relax_driver.h"

#ifdef MaterialDFT_HAS_OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
using namespace pybind11::literals;
using namespace materialdft;

namespace {

constexpr double FORCE_HA_PER_BOHR_TO_EV_PER_ANG = materialdft::HA_TO_EV / materialdft::BOHR_TO_ANG;
constexpr double STRESS_HA_PER_BOHR3_TO_KBAR = 29421.02648438959;
using PawAtomRadialInterpolation = materialdft::PawAtomRadialInterpolation;
using PawSpeciesRadialRuntimeData = materialdft::PawSpeciesRadialRuntimeData;
using namespace materialdft;
using materialdft::build_natural_cubic_second_derivatives;
using materialdft::build_paw_atom_radial_interpolation;
using materialdft::deposit_compensation_channel_density_to_grid;
using materialdft::deposit_radial_profile_to_grid;
using materialdft::evaluate_runtime_compensation_shape;
using materialdft::expand_projector_matrix_to_channels;
using materialdft::integrate_radial_profile_against_field_on_grid;
using materialdft::interpolated_radial_profile_value;
using materialdft::projector_matrix_from_channel_coupling;
using materialdft::real_spherical_harmonic_runtime;
using materialdft::spherical_average_field_on_radial_grid;

int lm_l_quantum_from_flat_index(int lm) {
  int l = 0;
  while ((l + 1) * (l + 1) <= lm) {
    ++l;
  }
  return l;
}

bool append_lmaxmix_lm_tail(
    const std::vector<std::vector<double>>& atom_lm_rows,
    const std::vector<int>& atom_species,
    const std::vector<PawSpeciesRadialRuntimeData>& species_data,
    int lmaxmix,
    std::vector<double>* packed
) {
  if (packed == nullptr
      || atom_lm_rows.size() != atom_species.size()
      || lmaxmix < 0) {
    return false;
  }
  for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || static_cast<std::size_t>(is) >= species_data.size()) {
      return false;
    }
    const auto& species = species_data[static_cast<std::size_t>(is)];
    const int nproj = static_cast<int>(species.projector_l.size());
    const int expected = onsite_density_moment_carrier_size(species);
    if (nproj <= 0 || expected <= 0 || static_cast<int>(atom_lm_rows[ia].size()) < expected) {
      return false;
    }
    const int nlm = expected / (nproj * nproj);
    for (int ip = 0; ip < nproj; ++ip) {
      for (int jp = 0; jp < nproj; ++jp) {
        const std::size_t base =
            (static_cast<std::size_t>(ip) * static_cast<std::size_t>(nproj)
             + static_cast<std::size_t>(jp))
            * static_cast<std::size_t>(nlm);
        for (int lm = 0; lm < nlm; ++lm) {
          if (lm_l_quantum_from_flat_index(lm) <= lmaxmix) {
            packed->push_back(atom_lm_rows[ia][base + static_cast<std::size_t>(lm)]);
          }
        }
      }
    }
  }
  return true;
}

bool apply_lmaxmix_lm_tail(
    const std::vector<double>& packed,
    const std::vector<int>& atom_species,
    const std::vector<PawSpeciesRadialRuntimeData>& species_data,
    int lmaxmix,
    std::vector<std::vector<double>>* mixed_lm_rows,
    const std::vector<std::vector<double>>& current_lm_rows
) {
  if (mixed_lm_rows == nullptr
      || current_lm_rows.size() != atom_species.size()
      || lmaxmix < 0) {
    return false;
  }
  std::vector<std::vector<double>> next = current_lm_rows;
  std::size_t offset = 0;
  for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
    const int is = atom_species[ia];
    if (is < 0 || static_cast<std::size_t>(is) >= species_data.size()) {
      return false;
    }
    const auto& species = species_data[static_cast<std::size_t>(is)];
    const int nproj = static_cast<int>(species.projector_l.size());
    const int expected = onsite_density_moment_carrier_size(species);
    if (nproj <= 0 || expected <= 0 || static_cast<int>(next[ia].size()) < expected) {
      return false;
    }
    const int nlm = expected / (nproj * nproj);
    for (int ip = 0; ip < nproj; ++ip) {
      for (int jp = 0; jp < nproj; ++jp) {
        const std::size_t base =
            (static_cast<std::size_t>(ip) * static_cast<std::size_t>(nproj)
             + static_cast<std::size_t>(jp))
            * static_cast<std::size_t>(nlm);
        for (int lm = 0; lm < nlm; ++lm) {
          if (lm_l_quantum_from_flat_index(lm) <= lmaxmix) {
            if (offset >= packed.size()) {
              return false;
            }
            next[ia][base + static_cast<std::size_t>(lm)] = packed[offset++];
          }
        }
      }
    }
  }
  if (offset != packed.size()) {
    return false;
  }
  *mixed_lm_rows = std::move(next);
  return true;
}

int count_lmaxmix_lm_tail_size(
    const std::vector<int>& atom_species,
    const std::vector<PawSpeciesRadialRuntimeData>& species_data,
    int lmaxmix
) {
  if (lmaxmix < 0) {
    return 0;
  }
  int count = 0;
  for (int is : atom_species) {
    if (is < 0 || static_cast<std::size_t>(is) >= species_data.size()) {
      return 0;
    }
    const auto& species = species_data[static_cast<std::size_t>(is)];
    const int nproj = static_cast<int>(species.projector_l.size());
    const int expected = onsite_density_moment_carrier_size(species);
    if (nproj <= 0 || expected <= 0) {
      return 0;
    }
    const int nlm = expected / (nproj * nproj);
    for (int lm = 0; lm < nlm; ++lm) {
      if (lm_l_quantum_from_flat_index(lm) <= lmaxmix) {
        count += nproj * nproj;
      }
    }
  }
  return count;
}

}  // namespace

std::optional<int> read_optional_int_setting_any(
    const py::dict& settings,
    std::initializer_list<const char*> keys) {
  for (const char* key : keys) {
    if (settings.contains(key)) {
      return py::cast<int>(settings[key]);
    }
  }
  return std::nullopt;
}

std::optional<std::array<int, 3>> read_optional_fft_size_setting(
    const py::dict& settings,
    std::initializer_list<const char*> vector_keys,
    std::initializer_list<std::array<const char*, 2>> axis_keys) {
  for (const char* key : vector_keys) {
    if (!settings.contains(key)) {
      continue;
    }
    if (!py::isinstance<py::list>(settings[key]) && !py::isinstance<py::tuple>(settings[key])) {
      throw std::invalid_argument(std::string("input.settings.") + key + " must be a 3-item list/tuple");
    }
    py::sequence seq = py::cast<py::sequence>(settings[key]);
    if (py::len(seq) != 3) {
      throw std::invalid_argument(std::string("input.settings.") + key + " must contain exactly 3 values");
    }
    return std::array<int, 3>{
        py::cast<int>(seq[0]),
        py::cast<int>(seq[1]),
        py::cast<int>(seq[2])};
  }

  std::array<int, 3> values{0, 0, 0};
  bool any = false;
  int axis = 0;
  for (const auto& keys : axis_keys) {
    const auto value = read_optional_int_setting_any(settings, {keys[0], keys[1]});
    if (value.has_value()) {
      any = true;
      values[axis] = *value;
    }
    ++axis;
  }
  if (!any) {
    return std::nullopt;
  }
  for (int d = 0; d < 3; ++d) {
    if (values[d] <= 0) {
      throw std::invalid_argument(
          "input.settings FFT grid override must provide all three positive axis values");
    }
  }
  return values;
}

std::optional<py::dict> apply_fft_grid_overrides_from_settings(
    materialdft::PlaneWaveBasis& pw,
    const py::dict& settings) {
  const auto soft_override = read_optional_fft_size_setting(
      settings,
      {"fft_size_soft", "FFT_SIZE_SOFT"},
      {
          std::array<const char*, 2>{"ngx", "NGX"},
          std::array<const char*, 2>{"ngy", "NGY"},
          std::array<const char*, 2>{"ngz", "NGZ"},
      });
  const auto fine_override = read_optional_fft_size_setting(
      settings,
      {"fft_size_fine", "FFT_SIZE_FINE"},
      {
          std::array<const char*, 2>{"ngxf", "NGXF"},
          std::array<const char*, 2>{"ngyf", "NGYF"},
          std::array<const char*, 2>{"ngzf", "NGZF"},
      });

  if (!soft_override.has_value() && !fine_override.has_value()) {
    return std::nullopt;
  }

  auto validate_positive = [](const std::array<int, 3>& dims, const char* label) {
    for (int value : dims) {
      if (value <= 0) {
        throw std::invalid_argument(std::string("input.settings.") + label + " values must be positive");
      }
    }
  };

  if (soft_override.has_value()) {
    validate_positive(*soft_override, "NGX/NGY/NGZ");
    pw.fft_size_soft = *soft_override;
  }
  if (fine_override.has_value()) {
    validate_positive(*fine_override, "NGXF/NGYF/NGZF");
    pw.fft_size_fine = *fine_override;
    if (!soft_override.has_value()) {
      for (int d = 0; d < 3; ++d) {
        if (pw.fft_size_fine[d] % 2 != 0) {
          throw std::invalid_argument(
              "input.settings.NGXF/NGYF/NGZF must be even when NGX/NGY/NGZ are omitted");
        }
        pw.fft_size_soft[d] = pw.fft_size_fine[d] / 2;
      }
    }
  } else {
    for (int d = 0; d < 3; ++d) {
      pw.fft_size_fine[d] = 2 * pw.fft_size_soft[d];
    }
  }
  pw.fft_size = pw.fft_size_fine;

  py::dict meta;
  meta["fft_grid_override"] = true;
  meta["fft_size_soft"] = py::make_tuple(
      pw.fft_size_soft[0], pw.fft_size_soft[1], pw.fft_size_soft[2]);
  meta["fft_size_fine"] = py::make_tuple(
      pw.fft_size_fine[0], pw.fft_size_fine[1], pw.fft_size_fine[2]);
  return meta;
}

py::dict execute_case(const py::dict &request) {
  const auto execute_case_wall_start = std::chrono::steady_clock::now();
  py::dict run_meta;
  run_meta["backend"] = "cpp_core";
  run_meta["cpp_core_version"] = "0.1.0";

  std::string mode = "unknown";
  try {
    if (!request.contains("mode")) {
      return make_error_result(
          "INPUT_INVALID", "PREPARE", "mode is required", run_meta, "other", 0);
    }
    mode = py::cast<std::string>(request["mode"]);
    run_meta["mode"] = mode;

    std::optional<int> omp_threads_resources;
    if (request.contains("resources") && py::isinstance<py::dict>(request["resources"])) {
      const py::dict resources = py::cast<py::dict>(request["resources"]);
      omp_threads_resources = parse_optional_positive_int_dict_entry(
          resources, "omp_num_threads", "request.resources");
    }
    std::optional<int> omp_threads_runtime_policy;
    if (request.contains("runtime_policy") && py::isinstance<py::dict>(request["runtime_policy"])) {
      const py::dict runtime_policy = py::cast<py::dict>(request["runtime_policy"]);
      omp_threads_runtime_policy = parse_optional_positive_int_dict_entry(
          runtime_policy, "omp_num_threads", "request.runtime_policy");
    }
    const std::optional<int> omp_threads_env = parse_optional_positive_int_env("OMP_NUM_THREADS");

    int omp_threads_target = 1;
    std::string omp_threads_source = "default";
    if (omp_threads_resources.has_value()) {
      omp_threads_target = *omp_threads_resources;
      omp_threads_source = "resources";
    } else if (omp_threads_runtime_policy.has_value()) {
      omp_threads_target = *omp_threads_runtime_policy;
      omp_threads_source = "runtime_policy";
    } else if (omp_threads_env.has_value()) {
      omp_threads_target = *omp_threads_env;
      omp_threads_source = "env";
    }

#ifdef MaterialDFT_HAS_OPENMP
    omp_set_num_threads(omp_threads_target);
    const int omp_threads_actual = std::max(1, omp_get_max_threads());
#else
    const int omp_threads_actual = 1;
#endif
    run_meta["omp_num_threads_requested"] = omp_threads_target;
    run_meta["omp_num_threads_source"] = omp_threads_source;
    run_meta["omp_num_threads_actual"] = omp_threads_actual;

    if (mode == "relax") {
      return execute_relax_case(
          request,
          run_meta,
          [](const py::dict& step_request) { return execute_case(step_request); });
    }

    if (mode != "static") {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "unsupported mode: cpp_core currently supports only mode=static or mode=relax",
          run_meta,
          "other",
          0);
    }

    py::dict input = require_dict(request, "input", "request");
    py::dict structure = require_dict(input, "structure", "input");
    py::dict settings = require_dict(input, "settings", "input");
    py::list atoms = require_list(structure, "atoms", "input.structure");
    if (py::len(atoms) <= 0) {
      return make_error_result(
          "INPUT_INVALID", "PREPARE", "input.structure.atoms must not be empty", run_meta, "other", 0);
    }

    ParsedKpoints parsed_kpoints = parse_supported_kpoints(settings);
    int raw_ismear_for_kpoints = -1;
    if (settings.contains("ismear")) {
      raw_ismear_for_kpoints = py::cast<int>(settings["ismear"]);
    }
    std::vector<int> occupation_full_to_reduced_kpoint;
    run_meta["kpoints_scheme"] = parsed_kpoints.scheme;
    run_meta["kpoints_grid"] = py::make_tuple(
        parsed_kpoints.grid[0], parsed_kpoints.grid[1], parsed_kpoints.grid[2]);
    run_meta["kpoints_shift"] = py::make_tuple(
        parsed_kpoints.shift[0], parsed_kpoints.shift[1], parsed_kpoints.shift[2]);
    run_meta["n_kpoints_full"] = static_cast<int>(parsed_kpoints.frac.size());

    // --- Symmetry pipeline ---
    auto get_setting_int = [&](const char* lower, const char* upper, int default_val) -> int {
        if (settings.contains(lower)) return py::cast<int>(settings[lower]);
        if (settings.contains(upper)) return py::cast<int>(settings[upper]);
        return default_val;
    };
    const int isym = get_setting_int("isym", "ISYM", 2);
    const int ispin = get_setting_int("ispin", "ISPIN", 1);
    const bool include_time_reversal = (ispin == 1);

    materialdft::SymmetryInfo sym_info;
    bool symmetry_applied = false;
    int n_kpoints_ibz = 0;

    if (isym == 1 || isym == 2) {
        materialdft::Mat3d sym_lattice = parse_lattice_ang(structure);

        // Stage 1: basic k-lattice compatibility check (before symmetry detection)
        if (parsed_kpoints.scheme != "Explicit") {
            materialdft::check_klattice_basic(sym_lattice, parsed_kpoints.grid);
        }

        std::vector<std::string> sym_elements;
        for (const auto& atom_obj : atoms) {
            py::dict atom = py::cast<py::dict>(atom_obj);
            if (atom.contains("element")) {
                sym_elements.push_back(py::cast<std::string>(atom["element"]));
            }
        }

        const materialdft::Mat3d inv_lat = materialdft::inv3(sym_lattice);
        std::string coord_mode = "Direct";
        if (structure.contains("coordinate_mode") && py::isinstance<py::str>(structure["coordinate_mode"])) {
            coord_mode = py::cast<std::string>(structure["coordinate_mode"]);
        }
        std::vector<materialdft::Vec3d> sym_frac_positions;
        for (const auto& atom_obj : atoms) {
            py::dict atom = py::cast<py::dict>(atom_obj);
            py::list pos = py::cast<py::list>(atom["position"]);
            materialdft::Vec3d frac;
            if (coord_mode == "Cartesian") {
                materialdft::Vec3d cart{py::cast<double>(pos[0]), py::cast<double>(pos[1]), py::cast<double>(pos[2])};
                frac = materialdft::matvec(inv_lat, cart);
            } else {
                frac = materialdft::Vec3d{py::cast<double>(pos[0]), py::cast<double>(pos[1]), py::cast<double>(pos[2])};
            }
            sym_frac_positions.push_back(frac);
        }

        try {
            sym_info = materialdft::detect_symmetry_operations(
                sym_lattice, sym_elements, sym_frac_positions);

            // Stage 2: full rotation-grid compatibility check
            if (parsed_kpoints.scheme != "Explicit") {
                materialdft::check_grid_rotation_compatibility(
                    parsed_kpoints.grid, parsed_kpoints.scheme,
                    parsed_kpoints.shift, sym_info.operations);
            }

            std::vector<materialdft::KPoint> full_kpoints;
            for (std::size_t i = 0; i < parsed_kpoints.frac.size(); ++i) {
                full_kpoints.push_back(materialdft::KPoint{
                    parsed_kpoints.frac[i], parsed_kpoints.weights[i]});
            }

            auto ibz = materialdft::reduce_kmesh_to_ibz(
                full_kpoints, parsed_kpoints.grid, parsed_kpoints.scheme,
                parsed_kpoints.shift, sym_info.operations, include_time_reversal);
            if (raw_ismear_for_kpoints == -5) {
                occupation_full_to_reduced_kpoint = ibz.full_to_ibz;
            }

            if (!ibz.ibz_points.empty() &&
                ibz.ibz_points.size() < full_kpoints.size()) {
                parsed_kpoints.frac.clear();
                parsed_kpoints.weights.clear();
                for (const auto& kp : ibz.ibz_points) {
                    parsed_kpoints.frac.push_back(kp.frac);
                    parsed_kpoints.weights.push_back(kp.weight);
                }
                symmetry_applied = true;
                n_kpoints_ibz = static_cast<int>(ibz.ibz_points.size());
            }
        } catch (const std::invalid_argument&) {
            throw;  // Compatibility errors propagate to user
        } catch (...) {
            // Other symmetry failures: proceed without symmetry
        }
    }

    run_meta["n_kpoints"] = static_cast<int>(parsed_kpoints.frac.size());
    if (raw_ismear_for_kpoints == -5 && occupation_full_to_reduced_kpoint.empty()
        && parsed_kpoints.scheme != "Explicit") {
      const int n_full = parsed_kpoints.grid[0] * parsed_kpoints.grid[1] * parsed_kpoints.grid[2];
      if (n_full == static_cast<int>(parsed_kpoints.frac.size())) {
        occupation_full_to_reduced_kpoint.resize(static_cast<std::size_t>(n_full));
        for (int ik = 0; ik < n_full; ++ik) {
          occupation_full_to_reduced_kpoint[static_cast<std::size_t>(ik)] = ik;
        }
      }
    }
    run_meta["isym"] = isym;
    run_meta["symmetry_applied"] = symmetry_applied;
    if (symmetry_applied) {
        run_meta["n_kpoints_ibz"] = n_kpoints_ibz;
        run_meta["symmetry_operation_count"] = static_cast<int>(sym_info.operations.size());
        run_meta["symmetry_include_time_reversal"] = include_time_reversal;
    }

    const bool skip_scf = parse_bool_setting(settings, "skip_scf", false);
    const std::string xc_functional_requested = parse_xc_functional(settings);
    const std::string xc_functional = skip_scf ? std::string("NONE") : xc_functional_requested;
    const std::string algo = parse_algo_setting(settings);
    const std::string prec_effective = parse_prec_setting(settings);
    const std::string lreal_effective = parse_lreal_setting(settings);
    if (algo != "Normal" && algo != "All" && algo != "Fast" && algo != "VeryFast") {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.algo supports Normal, All, Fast, or VeryFast in cpp_core",
          run_meta,
          "other",
          0);
    }
    auto get_setting_positive_int = [&](const char* lower, const char* upper, int default_val, bool* explicit_out) -> int {
      if (explicit_out != nullptr) {
        *explicit_out = false;
      }
      if (settings.contains(lower)) {
        if (explicit_out != nullptr) {
          *explicit_out = true;
        }
        const int value = py::cast<int>(settings[lower]);
        if (value <= 0) {
          throw std::invalid_argument(std::string("input.settings.") + lower + " must be positive when provided");
        }
        return value;
      }
      if (settings.contains(upper)) {
        if (explicit_out != nullptr) {
          *explicit_out = true;
        }
        const int value = py::cast<int>(settings[upper]);
        if (value <= 0) {
          throw std::invalid_argument(std::string("input.settings.") + upper + " must be positive when provided");
        }
        return value;
      }
      return default_val;
    };

    int nbands = 0;
    if (settings.contains("nbands")) {
      nbands = py::cast<int>(settings["nbands"]);
      if (nbands <= 0) {
        return make_error_result(
            "INPUT_INVALID",
            "PREPARE",
            "input.settings.nbands must be positive when provided",
            run_meta,
            "other",
            0);
      }
    }
    int nsim = 0;
    if (settings.contains("nsim")) {
      nsim = py::cast<int>(settings["nsim"]);
    } else if (settings.contains("NSIM")) {
      nsim = py::cast<int>(settings["NSIM"]);
    }
    if (nsim < 0) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.NSIM/nsim must be non-negative when provided",
          run_meta,
          "other",
          0);
    }
    bool ldiag = true;
    if (settings.contains("ldiag")) {
      ldiag = py::cast<bool>(settings["ldiag"]);
    } else if (settings.contains("LDIAG")) {
      ldiag = py::cast<bool>(settings["LDIAG"]);
    }
    double weimin = 0.0;
    if (settings.contains("weimin")) {
      weimin = py::cast<double>(settings["weimin"]);
    } else if (settings.contains("WEIMIN")) {
      weimin = py::cast<double>(settings["WEIMIN"]);
    }
    if (weimin < 0.0) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.WEIMIN/weimin must be non-negative when provided",
          run_meta,
          "other",
          0);
    }
    int davidson_nrmm = 0;
    if (settings.contains("nrmm")) {
      davidson_nrmm = py::cast<int>(settings["nrmm"]);
    } else if (settings.contains("NDAV")) {
      davidson_nrmm = py::cast<int>(settings["NDAV"]);
    } else if (settings.contains("NRMM")) {
      davidson_nrmm = py::cast<int>(settings["NRMM"]);
    }
    if (davidson_nrmm < 0) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.NRMM/NDAV/nrmm must be non-negative when provided",
          run_meta,
          "other",
          0);
    }
    double davidson_deper = 0.0;
    if (settings.contains("deper")) {
      davidson_deper = py::cast<double>(settings["deper"]);
    } else if (settings.contains("DEPER")) {
      davidson_deper = py::cast<double>(settings["DEPER"]);
    }
    if (davidson_deper < 0.0) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.DEPER/deper must be non-negative when provided",
          run_meta,
          "other",
          0);
    }
    double davidson_ebreak_ev = 0.0;
    if (settings.contains("ebreak")) {
      davidson_ebreak_ev = py::cast<double>(settings["ebreak"]);
    } else if (settings.contains("EBREAK")) {
      davidson_ebreak_ev = py::cast<double>(settings["EBREAK"]);
    }
    if (davidson_ebreak_ev < 0.0) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.EBREAK/ebreak must be non-negative when provided",
          run_meta,
          "other",
          0);
    }
    const int istart = get_setting_int("istart", "ISTART", 0);
    if (istart != 0) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "cpp_core currently supports only ISTART=0 scratch starts; WAVECAR restart is not implemented",
          run_meta,
          "other",
          0);
    }
    const int iniwav = get_setting_int("iniwav", "INIWAV", 1);
    if (iniwav != 0 && iniwav != 1) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.INIWAV/iniwav must be 0 or 1",
          run_meta,
          "other",
          0);
    }
    std::string random_generator = "default";
    if (settings.contains("random_generator")) {
      random_generator = py::cast<std::string>(settings["random_generator"]);
    } else if (settings.contains("RANDOM_GENERATOR")) {
      random_generator = py::cast<std::string>(settings["RANDOM_GENERATOR"]);
    }
    std::vector<int> random_seed;
    auto parse_random_seed = [&](const char* key) {
      if (!settings.contains(key)) {
        return false;
      }
      if (py::isinstance<py::list>(settings[key]) || py::isinstance<py::tuple>(settings[key])) {
        py::sequence seq = py::cast<py::sequence>(settings[key]);
        if (py::len(seq) < 3) {
          throw std::invalid_argument(std::string("input.settings.") + key + " must contain at least 3 integers");
        }
        random_seed = {
            py::cast<int>(seq[0]),
            py::cast<int>(seq[1]),
            py::cast<int>(seq[2])};
      } else {
        random_seed = {py::cast<int>(settings[key]), 0, 0};
      }
      return true;
    };
    try {
      if (!parse_random_seed("random_seed")) {
        (void)parse_random_seed("RANDOM_SEED");
      }
    } catch (const std::invalid_argument& exc) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          exc.what(),
          run_meta,
          "other",
          0);
    }
    double iniwav_random_kinetic_damping = 4.0;
    if (settings.contains("iniwav_random_kinetic_damping")) {
      iniwav_random_kinetic_damping = py::cast<double>(settings["iniwav_random_kinetic_damping"]);
    } else if (settings.contains("INIWAV_RANDOM_KINETIC_DAMPING")) {
      iniwav_random_kinetic_damping = py::cast<double>(settings["INIWAV_RANDOM_KINETIC_DAMPING"]);
    }
    if (!std::isfinite(iniwav_random_kinetic_damping) || iniwav_random_kinetic_damping < 0.0) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.INIWAV_RANDOM_KINETIC_DAMPING/iniwav_random_kinetic_damping must be finite and non-negative",
          run_meta,
          "other",
          0);
    }
    bool dump_celtot_iter = false;
    if (settings.contains("dump_celtot_iter")) {
      dump_celtot_iter = py::cast<bool>(settings["dump_celtot_iter"]);
    } else if (settings.contains("DUMP_CELTOT_ITER")) {
      dump_celtot_iter = py::cast<bool>(settings["DUMP_CELTOT_ITER"]);
    }
    bool total_ranks_explicit = false;
    bool ncore_explicit = false;
    bool kpar_explicit = false;
    bool npar_explicit = false;
    int total_ranks = 1;
    int ncore = 1;
    int kpar = 1;
    int npar = 1;
    try {
      total_ranks = get_setting_positive_int("total_ranks", "TOTAL_RANKS", 1, &total_ranks_explicit);
      ncore = get_setting_positive_int("ncore", "NCORE", 1, &ncore_explicit);
      kpar = get_setting_positive_int("kpar", "KPAR", 1, &kpar_explicit);
      npar = get_setting_positive_int("npar", "NPAR", 1, &npar_explicit);
    } catch (const std::invalid_argument& exc) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          exc.what(),
          run_meta,
          "other",
          0);
    }
    const bool paw_mode = request_prefers_paw(request);
    const bool use_nonlocal = parse_bool_setting(settings, "use_nonlocal", paw_mode);
    const bool compute_stress = parse_bool_setting(settings, "compute_stress", false);
    const bool xc_requires_libxc = (
        xc_functional == "PBE" || xc_functional == "PBESOL" || xc_functional == "LIBXC" || xc_functional == "LI");
    if (xc_requires_libxc && !materialdft::libxc_available()) {
      return make_error_result(
          "RUNTIME_ERROR",
          "PREPARE",
          "XC requested but cpp_core was built without Libxc support",
          run_meta,
          "other",
          0);
    }
    run_meta["xc_requested"] = xc_functional_requested;
    run_meta["xc_effective_for_run"] = xc_functional;
    run_meta["algo"] = algo;
    run_meta["prec_effective"] = prec_effective;
    run_meta["lreal_effective"] = lreal_effective;
    run_meta["nbands"] = nbands;
    run_meta["nsim_input"] = nsim;
    run_meta["ldiag"] = ldiag;
    run_meta["weimin_input"] = weimin;
    run_meta["davidson_nrmm_input"] = davidson_nrmm;
    run_meta["davidson_deper_input"] = davidson_deper;
    run_meta["davidson_ebreak_input_ev"] = davidson_ebreak_ev;
    run_meta["istart"] = istart;
    run_meta["iniwav"] = iniwav;
    run_meta["random_generator"] = random_generator;
    run_meta["random_seed_provided"] = !random_seed.empty();
    run_meta["iniwav_random_kinetic_damping"] = iniwav_random_kinetic_damping;
    run_meta["dump_celtot_iter"] = dump_celtot_iter;
    run_meta["total_ranks"] = total_ranks;
    run_meta["ncore"] = ncore;
    run_meta["kpar"] = kpar;
    run_meta["npar"] = npar;
    run_meta["use_nonlocal"] = use_nonlocal;
    run_meta["compute_stress"] = compute_stress;

    if (!settings.contains("encut_ev")) {
      return make_error_result(
          "INPUT_INVALID", "PREPARE", "input.settings.encut_ev is required", run_meta, "other", 0);
    }
    const double ecut_ev = py::cast<double>(settings["encut_ev"]);
    if (!(ecut_ev > 0.0)) {
      return make_error_result(
          "INPUT_INVALID", "PREPARE", "input.settings.encut_ev must be positive", run_meta, "other", 0);
    }
    int max_iter = 60;
    if (settings.contains("nelm")) {
      max_iter = py::cast<int>(settings["nelm"]);
    }
    if (max_iter <= 0) {
      return make_error_result(
          "INPUT_INVALID", "PREPARE", "input.settings.nelm must be positive", run_meta, "other", 0);
    }
    const int nelmdl = resolve_nelmdl_default(request, settings);
    int nelmin = 2;
    if (settings.contains("nelmin")) {
      nelmin = py::cast<int>(settings["nelmin"]);
    } else if (settings.contains("NELMIN")) {
      nelmin = py::cast<int>(settings["NELMIN"]);
    }
    if (nelmin <= 0) {
      return make_error_result(
          "INPUT_INVALID", "PREPARE", "input.settings.NELMIN/nelmin must be positive", run_meta, "other", 0);
    }
    const bool mix_beta_provided = settings.contains("mix_beta");
    double mix_beta = 0.5;
    if (mix_beta_provided) {
      mix_beta = py::cast<double>(settings["mix_beta"]);
    }
    if (!(mix_beta > 0.0 && mix_beta <= 1.0)) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.mix_beta must be in (0, 1]",
          run_meta,
          "other",
          0);
    }
    int imix = -1;
    if (settings.contains("imix")) {
      imix = py::cast<int>(settings["imix"]);
    } else if (settings.contains("IMIX")) {
      imix = py::cast<int>(settings["IMIX"]);
    }
    if (imix != -1 && imix != 0 && imix != 1 && imix != 2 && imix != 4 && imix != 5) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.IMIX/imix supports -1, 0, 1, 2, 4, or 5",
          run_meta,
          "other",
          0);
    }
    int lmaxmix = 2;
    if (settings.contains("lmaxmix")) {
      lmaxmix = py::cast<int>(settings["lmaxmix"]);
    } else if (settings.contains("LMAXMIX")) {
      lmaxmix = py::cast<int>(settings["LMAXMIX"]);
    }
    if (lmaxmix < 0) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.LMAXMIX/lmaxmix must be non-negative",
          run_meta,
          "other",
          0);
    }
    const double amix_vasp_default = (paw_mode || ispin == 2) ? 0.4 : 0.8;
    double amix = amix_vasp_default;
    if (settings.contains("amix")) {
      amix = py::cast<double>(settings["amix"]);
    } else if (settings.contains("AMIX")) {
      amix = py::cast<double>(settings["AMIX"]);
    } else if (mix_beta_provided) {
      amix = mix_beta;
    }
    if (!(amix > 0.0 && amix <= 1.0)) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.AMIX/amix must be in (0, 1]",
          run_meta,
          "other",
          0);
    }
    double bmix = -1.0;
    bool bmix_provided = false;
    if (settings.contains("bmix")) {
      bmix = py::cast<double>(settings["bmix"]);
      bmix_provided = true;
    } else if (settings.contains("BMIX")) {
      bmix = py::cast<double>(settings["BMIX"]);
      bmix_provided = true;
    }
    if (bmix_provided && !(bmix >= 0.0)) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.BMIX/bmix must be non-negative when provided",
          run_meta,
          "other",
          0);
    }
    double ediff_ev = 1.0e-4; // VASP default EDIFF in eV.
    if (settings.contains("ediff")) {
      ediff_ev = py::cast<double>(settings["ediff"]);
    }
    if (!(ediff_ev > 0.0)) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.ediff must be positive when provided",
          run_meta,
          "other",
          0);
    }
    const bool rho_tol_inf_provided = settings.contains("rho_tol_inf");
    double rho_tol_inf = 1e-8;
    if (rho_tol_inf_provided) {
      rho_tol_inf = py::cast<double>(settings["rho_tol_inf"]);
    }
    if (rho_tol_inf_provided && !(rho_tol_inf > 0.0)) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.rho_tol_inf must be positive when provided",
          run_meta,
          "other",
          0);
    }
    double smearing_sigma_ha = xc_requires_libxc ? 1e-3 : 0.0;
    if (settings.contains("sigma_ha")) {
      smearing_sigma_ha = py::cast<double>(settings["sigma_ha"]);
    } else if (settings.contains("sigma_ev")) {
      smearing_sigma_ha = py::cast<double>(settings["sigma_ev"]) * materialdft::EV_TO_HA;
    }
    if (!(smearing_sigma_ha >= 0.0)) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.sigma_ha/sigma_ev must be non-negative",
          run_meta,
          "other",
          0);
    }
    int ismear = -1;
    if (settings.contains("ismear")) {
      ismear = py::cast<int>(settings["ismear"]);
    }
    if (ismear != -5 && ismear != -1 && ismear != 0 && ismear != 1) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.ismear must be -5, -1, 0, or 1",
          run_meta,
          "other",
          0);
    }
    double pstress_kbar = 0.0;
    if (settings.contains("pstress_kbar")) {
      pstress_kbar = py::cast<double>(settings["pstress_kbar"]);
    } else if (settings.contains("pstress")) {
      pstress_kbar = py::cast<double>(settings["pstress"]);
    }
    run_meta["smearing_sigma_ha"] = smearing_sigma_ha;
    run_meta["smearing_sigma_ev"] = smearing_sigma_ha * materialdft::HA_TO_EV;
    run_meta["ismear"] = ismear;
    run_meta["ispin"] = ispin;
    run_meta["pstress_kbar"] = pstress_kbar;
    const bool use_anderson = parse_bool_setting(settings, "use_anderson", true);
    int anderson_memory = 5;
    if (settings.contains("anderson_memory")) {
      anderson_memory = py::cast<int>(settings["anderson_memory"]);
    }
    if (anderson_memory <= 0) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.anderson_memory must be positive",
          run_meta,
          "other",
          0);
    }
    double anderson_regularization = 1e-10;
    if (settings.contains("anderson_regularization")) {
      anderson_regularization = py::cast<double>(settings["anderson_regularization"]);
    }
    if (!(anderson_regularization >= 0.0)) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.settings.anderson_regularization must be non-negative",
          run_meta,
          "other",
          0);
    }
    run_meta["use_anderson"] = use_anderson;
    run_meta["skip_scf"] = skip_scf;
    // When skip_scf is true, automatically enable return_density to get initial density
    const bool return_density = skip_scf || parse_bool_setting(settings, "return_density", false);
    run_meta["return_density"] = return_density;
    bool return_first_step_spectrum_on_nonconvergence = false;
    double requested_timeout_sec = 0.0;
    double scf_wall_time_limit_sec = 0.0;
    if (request.contains("runtime_policy") && py::isinstance<py::dict>(request["runtime_policy"])) {
      const py::dict runtime_policy = py::cast<py::dict>(request["runtime_policy"]);
      if (runtime_policy.contains("timeout_sec")) {
        if (!(py::isinstance<py::int_>(runtime_policy["timeout_sec"])
              || py::isinstance<py::float_>(runtime_policy["timeout_sec"]))) {
          return make_error_result(
              "INPUT_INVALID",
              "PREPARE",
              "runtime_policy.timeout_sec must be a positive number",
              run_meta,
              "other",
              0);
        }
        requested_timeout_sec = py::cast<double>(runtime_policy["timeout_sec"]);
        if (!(requested_timeout_sec > 0.0)) {
          return make_error_result(
              "INPUT_INVALID",
              "PREPARE",
              "runtime_policy.timeout_sec must be positive",
              run_meta,
              "other",
              0);
        }
      }
      if (runtime_policy.contains("return_first_step_spectrum_on_nonconvergence")) {
        if (!py::isinstance<py::bool_>(
                runtime_policy["return_first_step_spectrum_on_nonconvergence"])) {
          return make_error_result(
              "INPUT_INVALID",
              "PREPARE",
              "runtime_policy.return_first_step_spectrum_on_nonconvergence must be a boolean",
              run_meta,
              "other",
              0);
        }
        return_first_step_spectrum_on_nonconvergence =
            py::cast<bool>(runtime_policy["return_first_step_spectrum_on_nonconvergence"]);
      }
    }
    run_meta["return_first_step_spectrum_on_nonconvergence"] =
        return_first_step_spectrum_on_nonconvergence;
    run_meta["timeout_sec_requested"] = requested_timeout_sec;
    const bool use_atomic_superposition_initial_density = parse_bool_setting(
        settings,
        "use_atomic_superposition_initial_density",
        paw_mode);
    run_meta["use_atomic_superposition_initial_density"] =
        use_atomic_superposition_initial_density;
    const double bmix_effective = bmix_provided ? bmix : 1.0;
    const int nelmdl_delay_steps_requested = nelmdl == std::numeric_limits<int>::min()
        ? std::numeric_limits<int>::max()
        : std::abs(nelmdl);
    run_meta["nelmdl"] = nelmdl;
    run_meta["nelm"] = max_iter;
    run_meta["nelmin"] = nelmin;
    run_meta["nelmdl_delay_steps_requested"] = nelmdl_delay_steps_requested;
    run_meta["imix"] = imix;
    run_meta["lmaxmix"] = lmaxmix;
    run_meta["amix"] = amix;
    run_meta["bmix_ang_inv"] = bmix_effective;
    run_meta["kerker_enabled"] = (bmix_effective > 0.0);

    const materialdft::Mat3d R_ang = parse_lattice_ang(structure);
    const materialdft::Lattice lattice = materialdft::Lattice::from_angstrom(R_ang);
    write_lattice_run_meta(run_meta, R_ang, lattice, parsed_kpoints);

    if (!structure.contains("coordinate_mode")) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "input.structure.coordinate_mode is required",
          run_meta,
          "other",
          0);
    }
    const std::string coordinate_mode = py::cast<std::string>(structure["coordinate_mode"]);
    if (coordinate_mode != "Direct" && coordinate_mode != "Cartesian") {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "unsupported coordinate_mode: expected Direct or Cartesian",
          run_meta,
          "other",
          0);
    }

    std::vector<materialdft::Vec3d> atom_frac_positions;
    std::vector<int> atom_species;
    std::vector<std::string> species_elements;
    atom_frac_positions.reserve(static_cast<std::size_t>(py::len(atoms)));
    atom_species.reserve(static_cast<std::size_t>(py::len(atoms)));
    const materialdft::Mat3d inv_r = materialdft::inv3(lattice.R);
    for (const auto& atom_obj : atoms) {
      if (!py::isinstance<py::dict>(atom_obj)) {
        return make_error_result(
            "INPUT_INVALID", "PREPARE", "input.structure.atoms entries must be objects", run_meta, "other", 0);
      }
      py::dict atom = py::cast<py::dict>(atom_obj);
      if (!atom.contains("element") || !py::isinstance<py::str>(atom["element"])) {
        return make_error_result(
            "INPUT_INVALID", "PREPARE", "each atom must contain string field element", run_meta, "other", 0);
      }
      const std::string atom_element = py::cast<std::string>(atom["element"]);
      if (atom_element.empty()) {
        return make_error_result(
            "INPUT_INVALID", "PREPARE", "atom.element must not be empty", run_meta, "other", 0);
      }
      int species_idx = -1;
      for (std::size_t is = 0; is < species_elements.size(); ++is) {
        if (species_elements[is] == atom_element) {
          species_idx = static_cast<int>(is);
          break;
        }
      }
      if (species_idx < 0) {
        species_idx = static_cast<int>(species_elements.size());
        species_elements.push_back(atom_element);
      }

      if (!atom.contains("position") || !py::isinstance<py::list>(atom["position"])) {
        return make_error_result(
            "INPUT_INVALID", "PREPARE", "each atom must contain position=[x,y,z]", run_meta, "other", 0);
      }
      py::list pos = py::cast<py::list>(atom["position"]);
      if (py::len(pos) != 3) {
        return make_error_result(
            "INPUT_INVALID", "PREPARE", "atom.position must contain exactly 3 values", run_meta, "other", 0);
      }

      materialdft::Vec3d frac{0.0, 0.0, 0.0};
      if (coordinate_mode == "Direct") {
        frac = materialdft::Vec3d{
            py::cast<double>(pos[0]),
            py::cast<double>(pos[1]),
            py::cast<double>(pos[2])};
      } else {
        const materialdft::Vec3d cart_ang{
            py::cast<double>(pos[0]),
            py::cast<double>(pos[1]),
            py::cast<double>(pos[2])};
        const materialdft::Vec3d cart_bohr{
            cart_ang[0] * materialdft::ANG_TO_BOHR,
            cart_ang[1] * materialdft::ANG_TO_BOHR,
            cart_ang[2] * materialdft::ANG_TO_BOHR};
        frac = materialdft::matvec(inv_r, cart_bohr);
      }
      atom_frac_positions.push_back(frac);
      atom_species.push_back(species_idx);
    }

    std::vector<double> initial_magmom_by_atom;
    double initial_magnetization = 0.0;
    if (ispin == 2 && settings.contains("magmom")) {
      const int n_atoms = static_cast<int>(py::len(atoms));
      auto set_uniform_magmom = [&](double value) {
        initial_magmom_by_atom.assign(static_cast<std::size_t>(n_atoms), value);
      };
      if (py::isinstance<py::list>(settings["magmom"])) {
        py::list magmom = py::cast<py::list>(settings["magmom"]);
        if (py::len(magmom) == py::len(atoms)) {
          initial_magmom_by_atom.reserve(static_cast<std::size_t>(n_atoms));
          for (const auto& m : magmom) {
            initial_magmom_by_atom.push_back(py::cast<double>(m));
          }
        } else if (py::len(magmom) == 1) {
          set_uniform_magmom(py::cast<double>(magmom[0]));
        } else {
          return make_error_result(
              "INPUT_INVALID",
              "PREPARE",
              "input.settings.magmom list must have length 1 or equal to atom count",
              run_meta,
              "other",
              0);
        }
      } else if (py::isinstance<py::float_>(settings["magmom"]) || py::isinstance<py::int_>(settings["magmom"])) {
        set_uniform_magmom(py::cast<double>(settings["magmom"]));
      } else {
        return make_error_result(
            "INPUT_INVALID",
            "PREPARE",
            "input.settings.magmom must be a number or list of numbers",
            run_meta,
            "other",
            0);
      }
      for (double magmom_value : initial_magmom_by_atom) {
        if (!std::isfinite(magmom_value)) {
          return make_error_result(
              "INPUT_INVALID",
              "PREPARE",
              "input.settings.magmom must contain only finite numeric values",
              run_meta,
              "other",
              0);
        }
        initial_magnetization += magmom_value;
      }
    }
    run_meta["initial_magnetization"] = initial_magnetization;
    if (!initial_magmom_by_atom.empty()) {
      py::list initial_magmom_list;
      for (double magmom_value : initial_magmom_by_atom) {
        initial_magmom_list.append(magmom_value);
      }
      run_meta["initial_magmom_by_atom"] = initial_magmom_list;
    }

    py::list species_order;
    for (const auto& element : species_elements) {
      species_order.append(element);
    }
    run_meta["species_order"] = species_order;
    PawRuntimeOptions paw_options;
    if (auto paw_options_error = parse_paw_runtime_options(
            request, run_meta, paw_mode, ispin, &paw_options)) {
      return *paw_options_error;
    }
    PreparedCasePotentials prepared_potentials;
    if (auto potential_error = prepare_case_potentials(
            request,
            run_meta,
            species_elements,
            paw_mode,
            ecut_ev,
            paw_options,
            &prepared_potentials)) {
      return *potential_error;
    }
    std::vector<materialdft::UpfPseudoData> pseudos = std::move(prepared_potentials.pseudos);
    std::vector<materialdft::PotcarDataset> paw_datasets = std::move(prepared_potentials.paw_datasets);

    double nelect_real = 0.0;
    for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
      const int is = atom_species[ia];
      nelect_real += pseudos[static_cast<std::size_t>(is)].z_valence;
    }
    const int n_electrons = static_cast<int>(std::llround(nelect_real));
    if (std::abs(nelect_real - static_cast<double>(n_electrons)) > 1e-9) {
      return make_error_result(
          "INPUT_INVALID",
          "PREPARE",
          "unsupported electron count: non-integer valence electron total from UPF z_valence",
          run_meta,
          "other",
          0);
    }
    run_meta["n_electrons"] = n_electrons;
    run_meta["encut_ev"] = ecut_ev;

    const double ecut_ha = ecut_ev * materialdft::EV_TO_HA;
    materialdft::PlaneWaveBasis pw = materialdft::build_pw_basis_superset(
        lattice, ecut_ha, parsed_kpoints.frac);
    if (const auto override_meta = apply_fft_grid_overrides_from_settings(pw, settings)) {
      run_meta["fft_grid_override"] = true;
      run_meta["fft_grid_override_soft"] = (*override_meta)["fft_size_soft"];
      run_meta["fft_grid_override_fine"] = (*override_meta)["fft_size_fine"];
    }
    const auto kpoint_pw_mappings = materialdft::build_kpoint_pw_mappings(
        pw, parsed_kpoints.frac, pw.fft_size);
    materialdft::PlaneWaveBasis pw_soft = pw;
    pw_soft.fft_size = pw.fft_size_soft;
    const int n_grid_fft = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
    const int n_grid_fft_soft = pw.fft_size_soft[0] * pw.fft_size_soft[1] * pw.fft_size_soft[2];
    run_meta["fft_size_soft"] = py::make_tuple(
        pw.fft_size_soft[0], pw.fft_size_soft[1], pw.fft_size_soft[2]);
    run_meta["fft_size_fine"] = py::make_tuple(
        pw.fft_size_fine[0], pw.fft_size_fine[1], pw.fft_size_fine[2]);
    run_meta["support_fft_size"] = py::make_tuple(
        pw.fft_size_fine[0], pw.fft_size_fine[1], pw.fft_size_fine[2]);
    run_meta["n_pw_superset"] = pw.n_pw;
    run_meta["n_grid_fft"] = n_grid_fft;
    run_meta["n_grid_fft_soft"] = n_grid_fft_soft;
    run_meta["n_ions"] = static_cast<int>(atom_frac_positions.size());
    // Per-k NPWK for OUTCAR output
    {
        py::list npwk_list;
        for (const auto& m : kpoint_pw_mappings) npwk_list.append(m.n_pw_k);
        run_meta["n_pw_per_k"] = npwk_list;
    }
    const std::vector<double> v_ext_r = paw_mode
        ? materialdft::local_potential_r_from_potcar(
              paw_datasets,
              atom_species,
              pw,
              atom_frac_positions)
        : potential_ha_to_ev(
              materialdft::local_potential_r_multi_species(
                  pseudos,
                  atom_species,
                  pw,
                  atom_frac_positions));

    std::vector<double> ion_charges(atom_frac_positions.size(), 0.0);
    for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
      const int is = atom_species[ia];
      ion_charges[ia] = pseudos[static_cast<std::size_t>(is)].z_valence;
    }
    materialdft::EwaldOptions ewald_options;
    ewald_options.compute_stress = compute_stress;
    const materialdft::EwaldResult ewald = materialdft::compute_ewald_ion_ion(
        lattice,
        atom_frac_positions,
        ion_charges,
        ewald_options
    );

    PawNonlocalRuntimeSetup paw_nonlocal_runtime = prepare_paw_nonlocal_runtime(
        use_nonlocal,
        pw,
        kpoint_pw_mappings,
        parsed_kpoints.frac,
        pseudos,
        atom_species,
        atom_frac_positions);
    const bool nonlocal_active = paw_nonlocal_runtime.nonlocal_active;
    std::vector<std::vector<materialdft::Complex>> h_nonlocal_by_k =
        std::move(paw_nonlocal_runtime.h_nonlocal_by_k);
    std::vector<materialdft::NonlocalMatvecOp> h_nonlocal_ops_by_k =
        std::move(paw_nonlocal_runtime.h_nonlocal_ops_by_k);
    std::vector<materialdft::NonLocalFormFactorCache> h_nonlocal_caches =
        std::move(paw_nonlocal_runtime.h_nonlocal_caches);
    std::vector<materialdft::NonlocalMatvecOp> overlap_ops_by_k;

    std::vector<std::vector<std::vector<double>>> paw_d0_by_species;
    std::vector<std::vector<std::vector<double>>> paw_qij_by_species;
    std::vector<std::vector<std::vector<double>>> paw_qij_potcar_by_species;
    std::vector<PawSpeciesRadialRuntimeData> paw_species_radial_data;
    std::vector<PawAtomRadialInterpolation> paw_atom_radial_interp;
    std::vector<std::vector<int>> paw_species_atom_indices;
    std::vector<int> paw_species_term_indices;
    std::vector<std::shared_ptr<materialdft::NonLocalHamiltonianOperatorData>> paw_q_op_data_by_k;
    if (nonlocal_active && paw_mode) {
      PawOverlapRuntimeSetup paw_overlap_runtime;
      PawAugmentationRuntimeSetup paw_aug_runtime = prepare_paw_augmentation_runtime(
          pseudos,
          paw_datasets,
          species_elements,
          atom_species,
          atom_frac_positions,
          pw,
          kpoint_pw_mappings,
          parsed_kpoints.frac,
          paw_nonlocal_runtime.nonlocal_q_max,
          paw_options,
          xc_functional,
          run_meta,
          &paw_overlap_runtime);
      paw_d0_by_species = std::move(paw_aug_runtime.paw_d0_by_species);
      paw_qij_by_species = std::move(paw_aug_runtime.paw_qij_by_species);
      paw_qij_potcar_by_species = std::move(paw_aug_runtime.paw_qij_potcar_by_species);
      paw_species_radial_data = std::move(paw_aug_runtime.paw_species_radial_data);
      paw_atom_radial_interp = std::move(paw_aug_runtime.paw_atom_radial_interp);
      paw_species_atom_indices = std::move(paw_aug_runtime.paw_species_atom_indices);
      paw_species_term_indices = std::move(paw_aug_runtime.paw_species_term_indices);
      paw_q_op_data_by_k = std::move(paw_aug_runtime.paw_q_op_data_by_k);
      overlap_ops_by_k = std::move(paw_overlap_runtime.overlap_ops_by_k);
    }

    ensure_paw_initial_density_runtime_data(
        paw_mode,
        pseudos,
        paw_datasets,
        atom_species,
        atom_frac_positions,
        pw,
        paw_options,
        xc_functional,
        &paw_species_radial_data,
        &paw_atom_radial_interp);

    std::vector<double> rho_core_frozen_r = build_module_frozen_core_density(
        paw_mode,
        pw,
        lattice,
        paw_datasets,
        species_elements,
        atom_species,
        atom_frac_positions,
        paw_species_radial_data,
        paw_atom_radial_interp,
        paw_options,
        run_meta);

    ModuleInitialDensityResult initial_density = prepare_module_initial_density(
        paw_mode,
        use_atomic_superposition_initial_density,
        settings,
        pw,
        pw_soft,
        lattice,
        paw_datasets,
        species_elements,
        atom_species,
        atom_frac_positions,
        rho_core_frozen_r,
        run_meta);
    std::vector<double> initial_rho_r = std::move(initial_density.initial_rho_r);
    std::vector<double> initial_rho_soft_r = std::move(initial_density.initial_rho_soft_r);
    std::vector<double> initial_rho_up_r = std::move(initial_density.initial_rho_up_r);
    std::vector<double> initial_rho_dn_r = std::move(initial_density.initial_rho_dn_r);

    const double initial_magnetization_effective = clamp_double(
        initial_magnetization,
        -static_cast<double>(n_electrons),
        static_cast<double>(n_electrons));
    run_meta["initial_magnetization_effective"] = initial_magnetization_effective;
    std::vector<double> initial_magmom_by_atom_effective = initial_magmom_by_atom;
    if (!initial_magmom_by_atom_effective.empty() && std::abs(initial_magnetization) > 1e-12) {
      const double magmom_scale = initial_magnetization_effective / initial_magnetization;
      if (std::abs(magmom_scale - 1.0) > 1e-12) {
        for (double& magmom_value : initial_magmom_by_atom_effective) {
          magmom_value *= magmom_scale;
        }
      }
    }
    if (!initial_magmom_by_atom_effective.empty()) {
      py::list initial_magmom_effective_list;
      for (double magmom_value : initial_magmom_by_atom_effective) {
        initial_magmom_effective_list.append(magmom_value);
      }
      run_meta["initial_magmom_by_atom_effective"] = initial_magmom_effective_list;
    }

    bool initial_spin_density_generated = false;
    std::string initial_spin_seed_mode = "none";
    std::string initial_spin_seed_localization = "none";
    double initial_spin_seed_lambda = 0.0;
    if (ispin == 2 && (!initial_rho_up_r.empty() || !initial_rho_dn_r.empty())) {
      initial_spin_seed_mode = "user_provided_spin_density";
    } else if (ispin == 2 && !initial_magmom_by_atom_effective.empty()) {
      try {
        const auto seed = build_spin_seeded_initial_densities(
            pw,
            initial_rho_r,
            static_cast<double>(n_electrons),
            initial_magnetization_effective,
            atom_frac_positions,
            atom_species,
            initial_magmom_by_atom_effective,
            paw_mode ? &paw_datasets : nullptr);
        initial_rho_up_r = seed.rho_up_r;
        initial_rho_dn_r = seed.rho_dn_r;
        initial_spin_density_generated = true;
        initial_spin_seed_mode = initial_rho_r.empty()
            ? "atomwise_magmom_seed_uniform_total_density"
            : "atomwise_magmom_seed_total_density_split";
        initial_spin_seed_localization = seed.localization_source;
        initial_spin_seed_lambda = seed.localization_lambda;
        if (!seed.localization_warning.empty()) {
          run_meta["initial_spin_seed_localization_warning"] = seed.localization_warning;
        }
      } catch (const std::exception& exc) {
        initial_spin_seed_mode = "fallback_total_magnetization_only";
        run_meta["initial_spin_seed_generation_error"] = exc.what();
      }
    }
    run_meta["initial_spin_density_generated"] = initial_spin_density_generated;
    run_meta["initial_spin_seed_mode"] = initial_spin_seed_mode;
    run_meta["initial_spin_seed_localization"] = initial_spin_seed_localization;
    run_meta["initial_spin_seed_lambda"] = initial_spin_seed_lambda;

    if (requested_timeout_sec > 0.0) {
      const double elapsed_before_scf_sec = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - execute_case_wall_start).count();
      scf_wall_time_limit_sec = requested_timeout_sec - elapsed_before_scf_sec;
      run_meta["elapsed_before_scf_sec"] = elapsed_before_scf_sec;
      if (!(scf_wall_time_limit_sec > 0.0)) {
        std::ostringstream msg;
        msg << "cpp_core timed out before SCF start"
            << " (timeout_sec=" << requested_timeout_sec << ")";
        return make_error_result(
            "TIMEOUT", "PREPARE", msg.str(), run_meta, "timeout", 0);
      }
    }
    run_meta["scf_wall_time_limit_sec"] = scf_wall_time_limit_sec;

    materialdft::ScfSettings scf_settings;
    scf_settings.paw_density_pair_mixing =
        paw_mode && nonlocal_active && paw_options.paw_enable_augmentation;
    scf_settings.n_electrons = n_electrons;
    scf_settings.n_ions = static_cast<int>(atom_frac_positions.size());
    scf_settings.max_iter = max_iter;
    scf_settings.nelmdl = nelmdl;
    scf_settings.nelmin = nelmin;
    scf_settings.ediff_ha = ediff_ev * materialdft::EV_TO_HA;
    scf_settings.rho_tol_inf = rho_tol_inf;
    scf_settings.use_rho_tol_primary = rho_tol_inf_provided;
    scf_settings.mix_beta = mix_beta;
    scf_settings.imix = imix;
    scf_settings.amix = amix;
    scf_settings.bmix = bmix;
    scf_settings.use_anderson = use_anderson;
    scf_settings.anderson_memory = anderson_memory;
    scf_settings.anderson_regularization = anderson_regularization;
    scf_settings.xc_functional = xc_functional;
    scf_settings.smearing_sigma_ha = smearing_sigma_ha;
    scf_settings.ismear = ismear;
    scf_settings.occupation_kpoint_grid = parsed_kpoints.grid;
    scf_settings.occupation_full_to_reduced_kpoint = occupation_full_to_reduced_kpoint;
    scf_settings.ispin = ispin;
    scf_settings.initial_magnetization = initial_magnetization_effective;
    scf_settings.initial_magmom_by_atom = initial_magmom_by_atom;
    scf_settings.algo = algo;
    scf_settings.istart = istart;
    scf_settings.iniwav = iniwav;
    scf_settings.random_seed = random_seed;
    scf_settings.random_generator = random_generator;
    scf_settings.iniwav_random_kinetic_damping = iniwav_random_kinetic_damping;
    scf_settings.nbands = nbands;
    scf_settings.nsim = nsim;
    scf_settings.ldiag = ldiag;
    scf_settings.weimin = weimin;
    scf_settings.davidson_nrmm = davidson_nrmm;
    scf_settings.davidson_deper = davidson_deper;
    scf_settings.davidson_ebreak_ha = davidson_ebreak_ev * materialdft::EV_TO_HA;
    scf_settings.dump_celtot_iter = dump_celtot_iter;
    scf_settings.total_ranks = total_ranks;
    scf_settings.ncore_explicit = ncore_explicit;
    scf_settings.kpar_explicit = kpar_explicit;
    scf_settings.npar_explicit = npar_explicit;
    scf_settings.ncore = ncore;
    scf_settings.kpar = kpar;
    scf_settings.npar = npar;
    scf_settings.initial_rho_r = initial_rho_r;
    scf_settings.initial_rho_up_r = initial_rho_up_r;
    scf_settings.initial_rho_dn_r = initial_rho_dn_r;
    scf_settings.xc_potential_zero_mean_by_density = paw_mode
        ? paw_options.paw_xc_potential_zero_mean_by_density
        : false;
    scf_settings.paw_overlap_residual_fallback_threshold = paw_mode
        ? paw_options.paw_overlap_residual_fallback_threshold
        : 0.0;
    scf_settings.skip_scf = skip_scf;
    scf_settings.rho_core_r = rho_core_frozen_r;
    scf_settings.wall_time_limit_sec = scf_wall_time_limit_sec;
    {
      const auto oszicar_species_counts =
          count_atoms_by_species(atom_species, static_cast<int>(species_elements.size()));
      const bool oszicar_paw_has_any_pscenc = paw_mode
          && std::any_of(
              paw_datasets.begin(),
              paw_datasets.end(),
              [](const materialdft::PotcarDataset& ds) { return ds.has_pscenc; });
      const double oszicar_paw_alpha_z_from_potcar_raw_ha = paw_mode
          ? sum_species_weighted_potcar_field_ha(
                paw_datasets,
                oszicar_species_counts,
                [](const materialdft::PotcarDataset& ds) { return ds.has_pscenc ? ds.pscenc_ev : 0.0; })
          : 0.0;
      const double oszicar_paw_alpha_z_from_local_q0_raw_ha = paw_mode
          ? paw_alpha_z_raw_from_local_q0_ha(
                paw_datasets,
                oszicar_species_counts,
                scf_settings.n_electrons,
                lattice.volume)
          : 0.0;
      double oszicar_paw_alpha_z_raw_ha = 0.0;
      if (paw_mode) {
        if (oszicar_paw_has_any_pscenc) {
          oszicar_paw_alpha_z_raw_ha = oszicar_paw_alpha_z_from_potcar_raw_ha;
        } else if (std::abs(oszicar_paw_alpha_z_from_local_q0_raw_ha) > 0.0) {
          oszicar_paw_alpha_z_raw_ha = oszicar_paw_alpha_z_from_local_q0_raw_ha;
        }
      }
      const double oszicar_paw_eatom_sum_raw_ha = paw_mode
          ? sum_species_weighted_potcar_field_ha(
                paw_datasets,
                oszicar_species_counts,
                [](const materialdft::PotcarDataset& ds) { return ds.has_eatom ? ds.eatom_ev : 0.0; })
          : 0.0;
      const double oszicar_paw_kinetic_error_sum_raw_ha = paw_mode
          ? sum_species_weighted_potcar_field_ha(
                paw_datasets,
                oszicar_species_counts,
                [ecut_ev](const materialdft::PotcarDataset& ds) {
                  return materialdft::interpolate_potcar_kinetic_error_ev(ds, ecut_ev);
                })
          : 0.0;
      const double oszicar_paw_alpha_z_ha =
          (paw_mode && paw_options.paw_apply_alpha_z_correction)
              ? -oszicar_paw_alpha_z_raw_ha
              : 0.0;
      const double oszicar_paw_eatom_shift_ha =
          (paw_mode && paw_options.paw_apply_eatom_reference_shift)
              ? oszicar_paw_eatom_sum_raw_ha - oszicar_paw_kinetic_error_sum_raw_ha
              : 0.0;
      scf_settings.oszicar_static_energy_shift_ha =
          oszicar_paw_alpha_z_ha + ewald.energy_ha + oszicar_paw_eatom_shift_ha;
      const std::string oszicar_xc_upper = to_ascii_upper(xc_functional);
      scf_settings.oszicar_use_smooth_pbe_xcenc =
          paw_mode
          && ispin == 1
          && (oszicar_xc_upper == "PBE" || oszicar_xc_upper == "LIBXC");
    }

    // Parse density symmetry operations (rotation matrices + fractional translations).
    if (settings.contains("density_symmetry_rotations")
        && settings.contains("density_symmetry_translations")) {
      py::list rot_list = py::cast<py::list>(settings["density_symmetry_rotations"]);
      py::list trans_list = py::cast<py::list>(settings["density_symmetry_translations"]);
      const auto n_sym = py::len(rot_list);
      if (py::len(trans_list) == n_sym) {
        scf_settings.density_symmetry_ops.reserve(n_sym);
        for (py::size_t s = 0; s < n_sym; ++s) {
          py::list rot_rows = py::cast<py::list>(rot_list[s]);
          py::list t_vec = py::cast<py::list>(trans_list[s]);
          if (py::len(rot_rows) == 3 && py::len(t_vec) == 3) {
            materialdft::DensitySymmetryOp op;
            bool valid = true;
            for (int r = 0; r < 3 && valid; ++r) {
              py::list row = py::cast<py::list>(rot_rows[r]);
              if (py::len(row) != 3) { valid = false; break; }
              for (int c = 0; c < 3; ++c) {
                op.rot[r][c] = py::cast<int>(row[c]);
              }
            }
            if (valid) {
              for (int d = 0; d < 3; ++d) {
                op.t_frac[d] = py::cast<double>(t_vec[d]);
              }
              scf_settings.density_symmetry_ops.push_back(op);
            }
          }
        }
      }
    }

    auto paw_last_atom_veff_stddev = std::make_shared<double>(0.0);
    auto paw_last_dij_trace_d0_total = std::make_shared<double>(0.0);
    auto paw_last_dij_trace_runtime_total = std::make_shared<double>(0.0);
    auto paw_last_dij_trace_delta_total = std::make_shared<double>(0.0);
    auto paw_last_dij_frob_d0_total = std::make_shared<double>(0.0);
    auto paw_last_dij_frob_runtime_total = std::make_shared<double>(0.0);
    auto paw_last_dij_frob_delta_total = std::make_shared<double>(0.0);
    auto paw_last_dij_abs_max_runtime = std::make_shared<double>(0.0);
    auto paw_last_dij_abs_max_delta = std::make_shared<double>(0.0);
    auto paw_last_dij_trace_d0_by_species = std::make_shared<std::vector<double>>();
    auto paw_last_dij_trace_runtime_by_species = std::make_shared<std::vector<double>>();
    auto paw_last_dij_trace_delta_by_species = std::make_shared<std::vector<double>>();
    auto paw_last_dij_frob_delta_by_species = std::make_shared<std::vector<double>>();
    auto paw_last_dij_trace_runtime_history = std::make_shared<std::vector<double>>();
    auto paw_last_dij_trace_delta_history = std::make_shared<std::vector<double>>();
    auto paw_last_dij_frob_delta_history = std::make_shared<std::vector<double>>();
    auto paw_last_dij_abs_max_delta_history = std::make_shared<std::vector<double>>();
    auto paw_last_dij_runtime_by_species =
        std::make_shared<std::vector<std::vector<std::vector<double>>>>();
    auto paw_last_dij_runtime_by_atom =
        std::make_shared<std::vector<std::vector<std::vector<double>>>>();
    auto paw_last_dij_integral_by_atom =
        std::make_shared<std::vector<std::vector<std::vector<double>>>>();
    auto paw_last_dij_runtime_channels_by_atom =
        std::make_shared<std::vector<std::vector<std::vector<double>>>>();
    auto paw_last_dij_integral_channels_by_atom =
        std::make_shared<std::vector<std::vector<std::vector<double>>>>();
    auto paw_last_onsite_hamiltonian_correction_channels_by_atom =
        std::make_shared<std::vector<std::vector<std::vector<double>>>>();
    auto paw_last_dij_ref_channels_by_species =
        std::make_shared<std::vector<std::vector<std::vector<double>>>>();
    auto paw_onsite_hamiltonian_matrix_history_scf_steps =
        std::make_shared<std::vector<int>>();
    auto paw_onsite_hamiltonian_runtime_channels_by_atom_history =
        std::make_shared<PawRuntimeMatrixHistory>();
    auto paw_onsite_hamiltonian_integral_channels_by_atom_history =
        std::make_shared<PawRuntimeMatrixHistory>();
    auto paw_onsite_hamiltonian_correction_channels_by_atom_history =
        std::make_shared<PawRuntimeMatrixHistory>();
    auto paw_last_aug_matrix_charge = std::make_shared<double>(0.0);
    auto paw_last_aug_profile_charge = std::make_shared<double>(0.0);
    auto paw_last_aug_charge_closure_abs = std::make_shared<double>(0.0);
    auto paw_last_one_center_symmetry_operation_count = std::make_shared<int>(0);
    auto paw_last_one_center_symmetry_max_delta = std::make_shared<double>(0.0);
    auto paw_last_onsite_ae_kinetic_ha = std::make_shared<double>(0.0);
    auto paw_last_onsite_ps_kinetic_ha = std::make_shared<double>(0.0);
    auto paw_last_onsite_ae_hartree_ha = std::make_shared<double>(0.0);
    auto paw_last_onsite_ps_hartree_ha = std::make_shared<double>(0.0);
    auto paw_last_onsite_ae_nuclear_ha = std::make_shared<double>(0.0);
    auto paw_last_onsite_ps_local_potential_ha = std::make_shared<double>(0.0);
    auto paw_last_onsite_ae_xc_ha = std::make_shared<double>(0.0);
    auto paw_last_onsite_ps_xc_ha = std::make_shared<double>(0.0);
    auto paw_last_onsite_atom_ae_kinetic_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ps_kinetic_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ae_hartree_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ps_hartree_base_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ps_hartree_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_hartree_comp_self_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_hartree_comp_cross_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_hartree_comp_total_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ae_nuclear_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ae_nuclear_ref_shift_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ps_local_potential_base_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ps_local_potential_comp_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ps_local_ref_shift_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ps_local_potential_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_smooth_electro_ps_base_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_smooth_electro_comp_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_smooth_electro_ps_total_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_smooth_electro_ae_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ae_xc_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ps_xc_ha = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_valence_charge_ae = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_valence_charge_ps = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_charge_delta = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_comp_charge = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_comp_charge_minus_q = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_q_contract_total = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_q_contract_active = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_q_contract_raw = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_q_contract_reference_contrib = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_q_contract_active_raw = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_q_contract_active_reference_contrib =
        std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_charge_delta_minus_q = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_rho_diag0 = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_rho_trace = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_rho_trace_with_ref = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_rho_trace_reference_contrib = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_nproj = std::make_shared<std::vector<int>>();
    auto paw_last_onsite_atom_n_active = std::make_shared<std::vector<int>>();
    auto paw_last_onsite_atom_rho_matrix_flat = std::make_shared<std::vector<std::vector<double>>>();
    auto paw_last_onsite_atom_rho_matrix_with_ref_flat = std::make_shared<std::vector<std::vector<double>>>();
    auto paw_last_onsite_atom_rho_channel_flat = std::make_shared<std::vector<std::vector<double>>>();
    auto paw_last_onsite_atom_rho_channel_with_ref_flat = std::make_shared<std::vector<std::vector<double>>>();
    auto paw_last_onsite_atom_rho_lm_flat = std::make_shared<std::vector<std::vector<double>>>();
    auto paw_last_onsite_atom_rho_lm_with_ref_flat = std::make_shared<std::vector<std::vector<double>>>();
    auto paw_hamiltonian_atom_rho_matrix_with_ref_flat =
        std::make_shared<std::vector<std::vector<double>>>();
    auto paw_hamiltonian_atom_rho_channel_with_ref_flat =
        std::make_shared<std::vector<std::vector<double>>>();
    auto paw_hamiltonian_atom_rho_lm_with_ref_flat =
        std::make_shared<std::vector<std::vector<double>>>();
    auto paw_hamiltonian_outcar_dc_terms =
        std::make_shared<PawOutcarDoubleCountingTerms>();
    auto paw_hamiltonian_outcar_dc_available = std::make_shared<bool>(false);
    auto paw_hamiltonian_outcar_dc_left_history = std::make_shared<std::vector<double>>();
    auto paw_hamiltonian_outcar_dc_right_history = std::make_shared<std::vector<double>>();
    auto paw_last_one_center_occupancy_source =
        std::make_shared<std::string>("unavailable");
    auto paw_last_one_center_occupancy_generation =
        std::make_shared<int>(0);
    auto paw_hamiltonian_outcar_dc_occupancy_source =
        std::make_shared<std::string>("unavailable");
    auto paw_last_onsite_atom_hartree_core_shift_ae = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_hartree_core_shift_ps = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_xc_core_shift_ae = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_xc_core_shift_ps = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ref_norm_ratio = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ref_norm_scale = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_occ_ref_scale = std::make_shared<std::vector<double>>();
    auto paw_last_onsite_atom_ebar_compensation_ha = std::make_shared<std::vector<double>>();
    auto paw_last_runtime_hartree_matrix_by_species =
        std::make_shared<std::vector<std::vector<std::vector<double>>>>();
    auto paw_last_runtime_hartree_trace_by_species =
        std::make_shared<std::vector<double>>();
    auto paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom =
        std::make_shared<std::vector<double>>();
    auto paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom =
        std::make_shared<std::vector<double>>();
    auto paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom =
        std::make_shared<std::vector<double>>();
    auto paw_last_runtime_nuclear_ae_matrix_contraction_by_atom =
        std::make_shared<std::vector<double>>();
    auto paw_last_runtime_local_ps_base_matrix_contraction_by_atom =
        std::make_shared<std::vector<double>>();
    auto paw_last_runtime_local_ps_comp_matrix_contraction_by_atom =
        std::make_shared<std::vector<double>>();
    auto paw_last_runtime_local_ps_total_matrix_contraction_by_atom =
        std::make_shared<std::vector<double>>();
    PawInitialReferenceSeed initial_paw_atomic_state;
    bool initial_paw_atomic_state_available = false;
    if (paw_mode && nonlocal_active && !paw_atom_radial_interp.empty()) {
      initial_paw_atomic_state = build_paw_initial_atomic_density_state(
          paw_species_radial_data,
          paw_atom_radial_interp,
          atom_species,
          lattice.volume / static_cast<double>(n_grid_fft));
      initial_paw_atomic_state_available = true;
      *paw_last_onsite_atom_rho_matrix_with_ref_flat =
          initial_paw_atomic_state.atom_rho_matrix_with_ref_flat;
      *paw_last_onsite_atom_rho_channel_with_ref_flat =
          initial_paw_atomic_state.atom_rho_channel_with_ref_flat;
      paw_last_onsite_atom_rho_lm_with_ref_flat->assign(
          atom_species.size(),
          std::vector<double>{});
      for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
        const int is = atom_species[ia];
        if (is >= 0
            && static_cast<std::size_t>(is) < paw_species_radial_data.size()
            && ia < paw_last_onsite_atom_rho_channel_with_ref_flat->size()
            && !(*paw_last_onsite_atom_rho_channel_with_ref_flat)[ia].empty()) {
          (*paw_last_onsite_atom_rho_lm_with_ref_flat)[ia] =
              build_projection_density_moments_from_matrix(
                  paw_species_radial_data[static_cast<std::size_t>(is)],
                  (*paw_last_onsite_atom_rho_channel_with_ref_flat)[ia],
                  "execute_case: initial PAW projection-density moments");
        }
      }
      const bool initial_one_center_occupancy_complete =
          paw_last_onsite_atom_rho_matrix_with_ref_flat->size() == atom_species.size()
          && !paw_last_onsite_atom_rho_matrix_with_ref_flat->empty()
          && std::all_of(
              paw_last_onsite_atom_rho_matrix_with_ref_flat->begin(),
              paw_last_onsite_atom_rho_matrix_with_ref_flat->end(),
              [](const std::vector<double>& row) { return !row.empty(); });
      if (initial_one_center_occupancy_complete) {
        *paw_last_one_center_occupancy_source =
            "initial_atomic_one_center_occupancy";
        *paw_last_one_center_occupancy_generation = 1;
      }
      run_meta["paw_initial_one_center_occupancy_constructed"] =
          initial_one_center_occupancy_complete;
    } else {
      run_meta["paw_initial_one_center_occupancy_constructed"] = false;
    }
    run_meta["paw_initial_reference_seed_applied"] = false;
    const bool apply_initial_atomic_paw_state =
        initial_paw_atomic_state_available
        && paw_options.paw_runtime_experimental
        && paw_options.paw_enable_augmentation
        && !initial_paw_atomic_state.rho_aug_r.empty()
        && std::abs(initial_paw_atomic_state.rho_aug_integral) > 1e-14;
    run_meta["paw_initial_atomic_density_applied"] =
        apply_initial_atomic_paw_state;
    auto paw_compact_lm_mix_previous_history =
        std::make_shared<std::vector<std::vector<double>>>();
    auto paw_compact_lm_mix_current_history =
        std::make_shared<std::vector<std::vector<double>>>();
    auto paw_compact_lm_mix_mixed_history =
        std::make_shared<std::vector<std::vector<double>>>();
    if (apply_initial_atomic_paw_state) {
      if (static_cast<int>(initial_paw_atomic_state.rho_aug_r.size()) != n_grid_fft) {
        throw std::runtime_error(
            "execute_case: initial PAW atomic augmentation size mismatch with FFT grid");
      }
      const double dv_initial = lattice.volume / static_cast<double>(n_grid_fft);
      auto integrate_initial_density = [dv_initial](const std::vector<double>& rho) {
        double integral = 0.0;
        for (double value : rho) {
          integral += value * dv_initial;
        }
        return integral;
      };
      auto subtract_initial_augmentation = [&](
          std::vector<double>* rho,
          const char* label,
          double scale) {
        if (rho == nullptr || rho->empty()) {
          return;
        }
        if (static_cast<int>(rho->size()) != n_grid_fft) {
          std::ostringstream msg;
          msg << "execute_case: " << label
              << " size mismatch with initial PAW augmentation";
          throw std::runtime_error(msg.str());
        }
        for (std::size_t i = 0; i < rho->size(); ++i) {
          (*rho)[i] -= scale * initial_paw_atomic_state.rho_aug_r[i];
        }
      };
      const double initial_total_integral_before_split =
          scf_settings.initial_rho_r.empty()
              ? std::numeric_limits<double>::quiet_NaN()
              : integrate_initial_density(scf_settings.initial_rho_r);
      subtract_initial_augmentation(
          &scf_settings.initial_rho_r,
          "initial_rho_r",
          1.0);
      if (!scf_settings.initial_rho_up_r.empty()
          || !scf_settings.initial_rho_dn_r.empty()) {
        subtract_initial_augmentation(
            &scf_settings.initial_rho_up_r,
            "initial_rho_up_r",
            0.5);
        subtract_initial_augmentation(
            &scf_settings.initial_rho_dn_r,
            "initial_rho_dn_r",
            0.5);
      }
      const double initial_tilde_integral_after_split =
          scf_settings.initial_rho_r.empty()
              ? std::numeric_limits<double>::quiet_NaN()
              : integrate_initial_density(scf_settings.initial_rho_r);
      if (std::isfinite(initial_total_integral_before_split)
          && std::isfinite(initial_tilde_integral_after_split)) {
        run_meta["paw_initial_atomic_total_density_integral_before_split"] =
            initial_total_integral_before_split;
        run_meta["paw_initial_atomic_tilde_density_integral_after_split"] =
            initial_tilde_integral_after_split;
        run_meta["paw_initial_atomic_total_density_closure_error"] =
            (initial_tilde_integral_after_split
             + initial_paw_atomic_state.rho_aug_integral)
            - initial_total_integral_before_split;
      }

      scf_settings.initial_paw_rho_aug_r = initial_paw_atomic_state.rho_aug_r;
      scf_settings.initial_paw_rho_aug_integral =
          initial_paw_atomic_state.rho_aug_integral;
      scf_settings.initial_paw_rho_aug_abs_max =
          initial_paw_atomic_state.rho_aug_abs_max;
      scf_settings.initial_paw_rho_matrix_abs_max =
          initial_paw_atomic_state.rho_matrix_abs_max;
      scf_settings.initial_paw_onsite_total_ha =
          initial_paw_atomic_state.onsite_total_ha;
      scf_settings.initial_paw_onsite_kin_ha =
          initial_paw_atomic_state.onsite_kinetic_ha;
      scf_settings.initial_paw_onsite_hartree_ha =
          initial_paw_atomic_state.onsite_hartree_ha;
      scf_settings.initial_paw_onsite_xc_ha =
          initial_paw_atomic_state.onsite_xc_ha;

      *paw_last_aug_matrix_charge = initial_paw_atomic_state.aug_matrix_charge;
      *paw_last_aug_profile_charge = initial_paw_atomic_state.aug_profile_charge;
      *paw_last_aug_charge_closure_abs =
          initial_paw_atomic_state.aug_charge_closure_abs;
      *paw_last_onsite_ae_kinetic_ha = initial_paw_atomic_state.ae_kinetic_ha;
      *paw_last_onsite_ps_kinetic_ha = initial_paw_atomic_state.ps_kinetic_ha;
      *paw_last_onsite_ae_hartree_ha = initial_paw_atomic_state.ae_hartree_ha;
      *paw_last_onsite_ps_hartree_ha = initial_paw_atomic_state.ps_hartree_ha;
      *paw_last_onsite_ae_xc_ha = initial_paw_atomic_state.ae_xc_ha;
      *paw_last_onsite_ps_xc_ha = initial_paw_atomic_state.ps_xc_ha;
      *paw_last_onsite_atom_ae_kinetic_ha =
          initial_paw_atomic_state.atom_ae_kinetic_ha;
      *paw_last_onsite_atom_ps_kinetic_ha =
          initial_paw_atomic_state.atom_ps_kinetic_ha;
      *paw_last_onsite_atom_ae_hartree_ha =
          initial_paw_atomic_state.atom_ae_hartree_ha;
      *paw_last_onsite_atom_ps_hartree_base_ha =
          initial_paw_atomic_state.atom_ps_hartree_ha;
      *paw_last_onsite_atom_ps_hartree_ha =
          initial_paw_atomic_state.atom_ps_hartree_ha;
      *paw_last_onsite_atom_ae_xc_ha =
          initial_paw_atomic_state.atom_ae_xc_ha;
      *paw_last_onsite_atom_ps_xc_ha =
          initial_paw_atomic_state.atom_ps_xc_ha;
      *paw_last_onsite_atom_q_contract_total =
          initial_paw_atomic_state.atom_q_contract_total;
      *paw_last_onsite_atom_q_contract_active =
          initial_paw_atomic_state.atom_q_contract_total;
      *paw_last_onsite_atom_comp_charge =
          initial_paw_atomic_state.atom_comp_charge;

      run_meta["paw_initial_atomic_rho_aug_integral"] =
          initial_paw_atomic_state.rho_aug_integral;
      run_meta["paw_initial_atomic_aug_matrix_charge"] =
          initial_paw_atomic_state.aug_matrix_charge;
      run_meta["paw_initial_atomic_onsite_total_ha"] =
          initial_paw_atomic_state.onsite_total_ha;
    }
    if (paw_mode && nonlocal_active) {
      auto paw_mixed_one_center_matrix_with_ref =
          std::make_shared<std::vector<std::vector<double>>>(
              *paw_last_onsite_atom_rho_matrix_with_ref_flat);
      auto paw_mixed_one_center_channel_with_ref =
          std::make_shared<std::vector<std::vector<double>>>(
              *paw_last_onsite_atom_rho_channel_with_ref_flat);
      auto paw_mixed_one_center_lm_with_ref =
          std::make_shared<std::vector<std::vector<double>>>(
              *paw_last_onsite_atom_rho_lm_with_ref_flat);
      const int paw_lmaxmix_effective = lmaxmix;
      const int paw_lmaxmix_tail_size = count_lmaxmix_lm_tail_size(
          atom_species,
          paw_species_radial_data,
          paw_lmaxmix_effective);
      run_meta["paw_one_center_mix_carrier"] =
          paw_lmaxmix_tail_size > 0
              ? "compact_lm_one_center_LMAXMIX"
              : "linear_one_center_occupancy";
      run_meta["paw_one_center_lmaxmix"] = paw_lmaxmix_effective;
      run_meta["paw_one_center_mix_metric_size"] = paw_lmaxmix_tail_size;
      run_meta["paw_one_center_broyden_side_channel"] = paw_lmaxmix_tail_size > 0;
      auto paw_mixed_rho_aug_r =
          std::make_shared<std::vector<double>>(
              apply_initial_atomic_paw_state
                  ? initial_paw_atomic_state.rho_aug_r
                  : std::vector<double>{});
      scf_settings.paw_one_center_mix_callback =
          [paw_last_onsite_atom_rho_matrix_with_ref_flat,
           paw_last_onsite_atom_rho_channel_with_ref_flat,
           paw_last_onsite_atom_rho_lm_with_ref_flat,
           paw_last_one_center_occupancy_source,
           paw_last_one_center_occupancy_generation,
           paw_mixed_one_center_matrix_with_ref,
           paw_mixed_one_center_channel_with_ref,
           paw_mixed_one_center_lm_with_ref,
           paw_mixed_rho_aug_r](double alpha, std::vector<double>* rho_aug_r) {
            const double clamped_alpha = std::clamp(alpha, 0.0, 1.0);
            auto mix_buffer = [clamped_alpha](
                std::vector<std::vector<double>>* previous_mixed,
                std::vector<std::vector<double>>* current) {
              if (previous_mixed == nullptr || current == nullptr) {
                return;
              }
              if (previous_mixed->size() != current->size()) {
                *previous_mixed = *current;
                return;
              }
              for (std::size_t row = 0; row < current->size(); ++row) {
                auto& current_row = (*current)[row];
                auto& previous_row = (*previous_mixed)[row];
                if (previous_row.size() != current_row.size()) {
                  previous_row = current_row;
                  continue;
                }
                for (std::size_t col = 0; col < current_row.size(); ++col) {
                  current_row[col] =
                      previous_row[col]
                      + clamped_alpha * (current_row[col] - previous_row[col]);
                }
                previous_row = current_row;
              }
            };
            auto mix_vector = [clamped_alpha](
                std::vector<double>* previous_mixed,
                std::vector<double>* current) {
              if (previous_mixed == nullptr || current == nullptr) {
                return;
              }
              if (previous_mixed->size() != current->size()) {
                *previous_mixed = *current;
                return;
              }
              for (std::size_t idx = 0; idx < current->size(); ++idx) {
                (*current)[idx] =
                    (*previous_mixed)[idx]
                    + clamped_alpha * ((*current)[idx] - (*previous_mixed)[idx]);
              }
              *previous_mixed = *current;
            };
            mix_buffer(
                paw_mixed_one_center_matrix_with_ref.get(),
                paw_last_onsite_atom_rho_matrix_with_ref_flat.get());
            mix_buffer(
                paw_mixed_one_center_channel_with_ref.get(),
                paw_last_onsite_atom_rho_channel_with_ref_flat.get());
            mix_buffer(
                paw_mixed_one_center_lm_with_ref.get(),
                paw_last_onsite_atom_rho_lm_with_ref_flat.get());
            mix_vector(paw_mixed_rho_aug_r.get(), rho_aug_r);
            *paw_last_one_center_occupancy_source =
                "mixed_runtime_augmentation_one_center_occupancy";
            *paw_last_one_center_occupancy_generation =
                std::max(1, *paw_last_one_center_occupancy_generation);
          };
      if (paw_lmaxmix_tail_size > 0) {
        scf_settings.paw_one_center_mix_metric.assign(
            static_cast<std::size_t>(paw_lmaxmix_tail_size), 1.0);
        scf_settings.paw_one_center_mix_pack_callback =
            [paw_last_onsite_atom_rho_lm_with_ref_flat,
             paw_mixed_one_center_lm_with_ref,
             paw_compact_lm_mix_previous_history,
             paw_compact_lm_mix_current_history,
             atom_species,
             paw_species_radial_data,
             paw_lmaxmix_effective](
                std::vector<double>* previous_mixed,
                std::vector<double>* current_out) {
              if (previous_mixed == nullptr || current_out == nullptr) {
                return false;
              }
              previous_mixed->clear();
              current_out->clear();
              if (!append_lmaxmix_lm_tail(
                      *paw_mixed_one_center_lm_with_ref,
                      atom_species,
                      paw_species_radial_data,
                      paw_lmaxmix_effective,
                      previous_mixed)) {
                return false;
              }
              if (!append_lmaxmix_lm_tail(
                      *paw_last_onsite_atom_rho_lm_with_ref_flat,
                      atom_species,
                      paw_species_radial_data,
                      paw_lmaxmix_effective,
                      current_out)) {
                previous_mixed->clear();
                current_out->clear();
                return false;
              }
              paw_compact_lm_mix_previous_history->push_back(*previous_mixed);
              paw_compact_lm_mix_current_history->push_back(*current_out);
              return true;
            };
        scf_settings.paw_one_center_mix_apply_callback =
            [paw_last_onsite_atom_rho_lm_with_ref_flat,
             paw_last_one_center_occupancy_source,
             paw_last_one_center_occupancy_generation,
             paw_mixed_one_center_lm_with_ref,
             paw_compact_lm_mix_mixed_history,
             atom_species,
             paw_species_radial_data,
             paw_lmaxmix_effective](
                double alpha,
                const std::vector<double>& mixed,
                std::vector<double>* rho_aug_r) {
              (void)alpha;
              (void)rho_aug_r;
              if (!apply_lmaxmix_lm_tail(
                      mixed,
                      atom_species,
                      paw_species_radial_data,
                      paw_lmaxmix_effective,
                      paw_mixed_one_center_lm_with_ref.get(),
                      *paw_last_onsite_atom_rho_lm_with_ref_flat)) {
                return;
              }
              *paw_last_onsite_atom_rho_lm_with_ref_flat =
                  *paw_mixed_one_center_lm_with_ref;
              paw_compact_lm_mix_mixed_history->push_back(mixed);
              *paw_last_one_center_occupancy_source =
                  "mixed_runtime_augmentation_one_center_LM_occupancy";
              *paw_last_one_center_occupancy_generation =
                  std::max(1, *paw_last_one_center_occupancy_generation);
            };
      }
    }
    if (paw_mode && nonlocal_active) {
      PawOnsiteHamiltonianRuntimeConfig paw_onsite_hamiltonian_runtime_config;
      paw_onsite_hamiltonian_runtime_config.base_pseudos = pseudos;
      paw_onsite_hamiltonian_runtime_config.paw_d0_capture = paw_d0_by_species;
      paw_onsite_hamiltonian_runtime_config.paw_species_radial_capture = paw_species_radial_data;
      paw_onsite_hamiltonian_runtime_config.paw_overlap_ops_capture = overlap_ops_by_k;
      paw_onsite_hamiltonian_runtime_config.pw_capture = pw;
      paw_onsite_hamiltonian_runtime_config.kpoint_pw_mappings_capture = kpoint_pw_mappings;
      paw_onsite_hamiltonian_runtime_config.atom_species_capture = atom_species;
      paw_onsite_hamiltonian_runtime_config.atom_pos_capture = atom_frac_positions;
      paw_onsite_hamiltonian_runtime_config.atom_interp_capture = paw_atom_radial_interp;
      paw_onsite_hamiltonian_runtime_config.species_atom_indices_capture = paw_species_atom_indices;
      paw_onsite_hamiltonian_runtime_config.kpoints_capture = parsed_kpoints.frac;
      paw_onsite_hamiltonian_runtime_config.h_caches_capture = h_nonlocal_caches;
      paw_onsite_hamiltonian_runtime_config.initial_rho_r_capture = initial_rho_r;
      paw_onsite_hamiltonian_runtime_config.xc_functional_buildops_capture = xc_functional;
      paw_onsite_hamiltonian_runtime_config.pawaedc_core_xc_shift_source_buildops_capture =
          paw_options.paw_pawaedc_core_xc_shift_source;
      paw_onsite_hamiltonian_runtime_config.paw_enable_dij_update_capture = paw_options.paw_enable_dij_update;
      paw_onsite_hamiltonian_runtime_config.paw_enable_overlap_capture = paw_options.paw_enable_overlap;

      PawOnsiteHamiltonianRuntimeState paw_onsite_hamiltonian_runtime_state;
      paw_onsite_hamiltonian_runtime_state.paw_last_atom_veff_stddev = paw_last_atom_veff_stddev;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_trace_d0_total = paw_last_dij_trace_d0_total;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_trace_runtime_total = paw_last_dij_trace_runtime_total;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_trace_delta_total = paw_last_dij_trace_delta_total;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_frob_d0_total = paw_last_dij_frob_d0_total;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_frob_runtime_total = paw_last_dij_frob_runtime_total;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_frob_delta_total = paw_last_dij_frob_delta_total;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_abs_max_runtime = paw_last_dij_abs_max_runtime;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_abs_max_delta = paw_last_dij_abs_max_delta;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_trace_d0_by_species = paw_last_dij_trace_d0_by_species;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_trace_runtime_by_species = paw_last_dij_trace_runtime_by_species;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_trace_delta_by_species = paw_last_dij_trace_delta_by_species;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_frob_delta_by_species = paw_last_dij_frob_delta_by_species;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_trace_runtime_history = paw_last_dij_trace_runtime_history;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_trace_delta_history = paw_last_dij_trace_delta_history;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_frob_delta_history = paw_last_dij_frob_delta_history;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_abs_max_delta_history = paw_last_dij_abs_max_delta_history;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_runtime_by_species = paw_last_dij_runtime_by_species;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_runtime_by_atom = paw_last_dij_runtime_by_atom;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_integral_by_atom = paw_last_dij_integral_by_atom;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_runtime_channels_by_atom = paw_last_dij_runtime_channels_by_atom;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_integral_channels_by_atom = paw_last_dij_integral_channels_by_atom;
      paw_onsite_hamiltonian_runtime_state.paw_last_onsite_hamiltonian_correction_channels_by_atom = paw_last_onsite_hamiltonian_correction_channels_by_atom;
      paw_onsite_hamiltonian_runtime_state.paw_last_dij_ref_channels_by_species = paw_last_dij_ref_channels_by_species;
      paw_onsite_hamiltonian_runtime_state.paw_onsite_hamiltonian_matrix_history_scf_steps =
          paw_onsite_hamiltonian_matrix_history_scf_steps;
      paw_onsite_hamiltonian_runtime_state.paw_onsite_hamiltonian_runtime_channels_by_atom_history =
          paw_onsite_hamiltonian_runtime_channels_by_atom_history;
      paw_onsite_hamiltonian_runtime_state.paw_onsite_hamiltonian_integral_channels_by_atom_history =
          paw_onsite_hamiltonian_integral_channels_by_atom_history;
      paw_onsite_hamiltonian_runtime_state.paw_onsite_hamiltonian_correction_channels_by_atom_history =
          paw_onsite_hamiltonian_correction_channels_by_atom_history;
      paw_onsite_hamiltonian_runtime_state.paw_last_onsite_atom_rho_matrix_with_ref_flat = paw_last_onsite_atom_rho_matrix_with_ref_flat;
      paw_onsite_hamiltonian_runtime_state.paw_last_onsite_atom_rho_channel_with_ref_flat = paw_last_onsite_atom_rho_channel_with_ref_flat;
      paw_onsite_hamiltonian_runtime_state.paw_last_onsite_atom_rho_lm_with_ref_flat = paw_last_onsite_atom_rho_lm_with_ref_flat;
      paw_onsite_hamiltonian_runtime_state.paw_last_one_center_occupancy_source = paw_last_one_center_occupancy_source;
      paw_onsite_hamiltonian_runtime_state.paw_last_one_center_occupancy_generation = paw_last_one_center_occupancy_generation;
      paw_onsite_hamiltonian_runtime_state.paw_hamiltonian_atom_rho_matrix_with_ref_flat = paw_hamiltonian_atom_rho_matrix_with_ref_flat;
      paw_onsite_hamiltonian_runtime_state.paw_hamiltonian_atom_rho_channel_with_ref_flat = paw_hamiltonian_atom_rho_channel_with_ref_flat;
      paw_onsite_hamiltonian_runtime_state.paw_hamiltonian_atom_rho_lm_with_ref_flat = paw_hamiltonian_atom_rho_lm_with_ref_flat;
      paw_onsite_hamiltonian_runtime_state.paw_hamiltonian_outcar_dc_terms = paw_hamiltonian_outcar_dc_terms;
      paw_onsite_hamiltonian_runtime_state.paw_hamiltonian_outcar_dc_available = paw_hamiltonian_outcar_dc_available;
      paw_onsite_hamiltonian_runtime_state.paw_hamiltonian_outcar_dc_occupancy_source = paw_hamiltonian_outcar_dc_occupancy_source;
      paw_onsite_hamiltonian_runtime_state.paw_hamiltonian_outcar_dc_left_history =
          paw_hamiltonian_outcar_dc_left_history;
      paw_onsite_hamiltonian_runtime_state.paw_hamiltonian_outcar_dc_right_history =
          paw_hamiltonian_outcar_dc_right_history;
      scf_settings.paw_build_ops_callback = make_paw_onsite_hamiltonian_build_ops_callback(
          std::move(paw_onsite_hamiltonian_runtime_config),
          std::move(paw_onsite_hamiltonian_runtime_state));

      PawAugmentationRuntimeConfig paw_aug_runtime_config;
      paw_aug_runtime_config.q_op_data_capture = paw_q_op_data_by_k;
      paw_aug_runtime_config.paw_qij_capture = paw_qij_by_species;
      paw_aug_runtime_config.paw_species_radial_capture = paw_species_radial_data;
      paw_aug_runtime_config.atom_species_capture = atom_species;
      paw_aug_runtime_config.atom_interp_capture = paw_atom_radial_interp;
      paw_aug_runtime_config.species_atom_indices_capture = paw_species_atom_indices;
      paw_aug_runtime_config.paw_species_term_indices = paw_species_term_indices;
      paw_aug_runtime_config.dv_capture = lattice.volume / static_cast<double>(n_grid_fft);
      paw_aug_runtime_config.paw_enable_augmentation_capture = paw_options.paw_enable_augmentation;
      paw_aug_runtime_config.paw_enable_onsite_correction_capture = paw_options.paw_enable_onsite_correction;
      paw_aug_runtime_config.paw_use_radial_onsite_energy_model_capture =
          paw_options.paw_use_radial_onsite_energy_model;
      paw_aug_runtime_config.paw_onsite_hamiltonian_use_runtime_hartree_matrix_aug_capture =
          paw_options.paw_onsite_hamiltonian_use_runtime_hartree_matrix;
      paw_aug_runtime_config.paw_apply_onsite_nuclear_local_terms_capture =
          paw_options.paw_apply_onsite_nuclear_local_terms;
      paw_aug_runtime_config.paw_apply_onsite_ebar_compensation_term_capture =
          paw_options.paw_apply_onsite_ebar_compensation_term;
      paw_aug_runtime_config.paw_radial_onsite_hartree_include_core_ae_capture =
          paw_options.paw_radial_onsite_hartree_include_core_ae;
      paw_aug_runtime_config.paw_radial_onsite_hartree_include_core_ps_capture =
          paw_options.paw_radial_onsite_hartree_include_core_ps;
      paw_aug_runtime_config.paw_radial_onsite_core_mode_capture = paw_options.paw_radial_onsite_core_mode;
      paw_aug_runtime_config.xc_functional_capture = xc_functional;
      paw_aug_runtime_config.paw_one_center_symmetrize_density_matrix_capture =
          paw_options.paw_one_center_symmetrize_density_matrix;
      paw_aug_runtime_config.paw_one_center_symmetry_ops_capture =
          paw_options.paw_one_center_symmetrize_density_matrix
              ? sym_info.operations
              : std::vector<materialdft::SymmetryOperation>{};
      paw_aug_runtime_config.paw_onsite_reference_occupancy_scale_capture =
          paw_options.paw_onsite_reference_occupancy_scale;
      paw_aug_runtime_config.paw_onsite_reference_occupancy_auto_capture =
          paw_options.paw_onsite_reference_occupancy_auto;
      paw_aug_runtime_config.paw_onsite_reference_occupancy_auto_max_capture =
          paw_options.paw_onsite_reference_occupancy_auto_max;
      paw_aug_runtime_config.paw_onsite_nuclear_local_reference_subtraction_scale_capture =
          paw_options.paw_onsite_nuclear_local_reference_subtraction_scale;

      PawAugmentationRuntimeState paw_aug_runtime_state;
      paw_aug_runtime_state.paw_last_aug_matrix_charge = paw_last_aug_matrix_charge;
      paw_aug_runtime_state.paw_last_aug_profile_charge = paw_last_aug_profile_charge;
      paw_aug_runtime_state.paw_last_aug_charge_closure_abs = paw_last_aug_charge_closure_abs;
      paw_aug_runtime_state.paw_last_one_center_symmetry_operation_count = paw_last_one_center_symmetry_operation_count;
      paw_aug_runtime_state.paw_last_one_center_symmetry_max_delta = paw_last_one_center_symmetry_max_delta;
      paw_aug_runtime_state.paw_last_onsite_ae_kinetic_ha = paw_last_onsite_ae_kinetic_ha;
      paw_aug_runtime_state.paw_last_onsite_ps_kinetic_ha = paw_last_onsite_ps_kinetic_ha;
      paw_aug_runtime_state.paw_last_onsite_ae_hartree_ha = paw_last_onsite_ae_hartree_ha;
      paw_aug_runtime_state.paw_last_onsite_ps_hartree_ha = paw_last_onsite_ps_hartree_ha;
      paw_aug_runtime_state.paw_last_onsite_ae_nuclear_ha = paw_last_onsite_ae_nuclear_ha;
      paw_aug_runtime_state.paw_last_onsite_ps_local_potential_ha = paw_last_onsite_ps_local_potential_ha;
      paw_aug_runtime_state.paw_last_onsite_ae_xc_ha = paw_last_onsite_ae_xc_ha;
      paw_aug_runtime_state.paw_last_onsite_ps_xc_ha = paw_last_onsite_ps_xc_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ae_kinetic_ha = paw_last_onsite_atom_ae_kinetic_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ps_kinetic_ha = paw_last_onsite_atom_ps_kinetic_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ae_hartree_ha = paw_last_onsite_atom_ae_hartree_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ps_hartree_base_ha = paw_last_onsite_atom_ps_hartree_base_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ps_hartree_ha = paw_last_onsite_atom_ps_hartree_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_hartree_comp_self_ha = paw_last_onsite_atom_hartree_comp_self_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_hartree_comp_cross_ha = paw_last_onsite_atom_hartree_comp_cross_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_hartree_comp_total_ha = paw_last_onsite_atom_hartree_comp_total_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha = paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ae_nuclear_ha = paw_last_onsite_atom_ae_nuclear_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ae_nuclear_ref_shift_ha = paw_last_onsite_atom_ae_nuclear_ref_shift_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ps_local_potential_base_ha = paw_last_onsite_atom_ps_local_potential_base_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ps_local_potential_comp_ha = paw_last_onsite_atom_ps_local_potential_comp_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ps_local_ref_shift_ha = paw_last_onsite_atom_ps_local_ref_shift_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ps_local_potential_ha = paw_last_onsite_atom_ps_local_potential_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_smooth_electro_ps_base_ha = paw_last_onsite_atom_smooth_electro_ps_base_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_smooth_electro_comp_ha = paw_last_onsite_atom_smooth_electro_comp_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_smooth_electro_ps_total_ha = paw_last_onsite_atom_smooth_electro_ps_total_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_smooth_electro_ae_ha = paw_last_onsite_atom_smooth_electro_ae_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ae_xc_ha = paw_last_onsite_atom_ae_xc_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_ps_xc_ha = paw_last_onsite_atom_ps_xc_ha;
      paw_aug_runtime_state.paw_last_onsite_atom_valence_charge_ae = paw_last_onsite_atom_valence_charge_ae;
      paw_aug_runtime_state.paw_last_onsite_atom_valence_charge_ps = paw_last_onsite_atom_valence_charge_ps;
      paw_aug_runtime_state.paw_last_onsite_atom_charge_delta = paw_last_onsite_atom_charge_delta;
      paw_aug_runtime_state.paw_last_onsite_atom_comp_charge = paw_last_onsite_atom_comp_charge;
      paw_aug_runtime_state.paw_last_onsite_atom_comp_charge_minus_q = paw_last_onsite_atom_comp_charge_minus_q;
      paw_aug_runtime_state.paw_last_onsite_atom_q_contract_total = paw_last_onsite_atom_q_contract_total;
      paw_aug_runtime_state.paw_last_onsite_atom_q_contract_active = paw_last_onsite_atom_q_contract_active;
      paw_aug_runtime_state.paw_last_onsite_atom_q_contract_raw = paw_last_onsite_atom_q_contract_raw;
      paw_aug_runtime_state.paw_last_onsite_atom_q_contract_reference_contrib = paw_last_onsite_atom_q_contract_reference_contrib;
      paw_aug_runtime_state.paw_last_onsite_atom_q_contract_active_raw = paw_last_onsite_atom_q_contract_active_raw;
      paw_aug_runtime_state.paw_last_onsite_atom_q_contract_active_reference_contrib = paw_last_onsite_atom_q_contract_active_reference_contrib;
      paw_aug_runtime_state.paw_last_onsite_atom_charge_delta_minus_q = paw_last_onsite_atom_charge_delta_minus_q;
      paw_aug_runtime_state.paw_last_onsite_atom_rho_diag0 = paw_last_onsite_atom_rho_diag0;
      paw_aug_runtime_state.paw_last_onsite_atom_rho_trace = paw_last_onsite_atom_rho_trace;
      paw_aug_runtime_state.paw_last_onsite_atom_rho_trace_with_ref = paw_last_onsite_atom_rho_trace_with_ref;
      paw_aug_runtime_state.paw_last_onsite_atom_rho_trace_reference_contrib = paw_last_onsite_atom_rho_trace_reference_contrib;
      paw_aug_runtime_state.paw_last_onsite_atom_nproj = paw_last_onsite_atom_nproj;
      paw_aug_runtime_state.paw_last_onsite_atom_n_active = paw_last_onsite_atom_n_active;
      paw_aug_runtime_state.paw_last_onsite_atom_rho_matrix_flat = paw_last_onsite_atom_rho_matrix_flat;
      paw_aug_runtime_state.paw_last_onsite_atom_rho_matrix_with_ref_flat = paw_last_onsite_atom_rho_matrix_with_ref_flat;
      paw_aug_runtime_state.paw_last_onsite_atom_rho_channel_flat = paw_last_onsite_atom_rho_channel_flat;
      paw_aug_runtime_state.paw_last_onsite_atom_rho_channel_with_ref_flat = paw_last_onsite_atom_rho_channel_with_ref_flat;
      paw_aug_runtime_state.paw_last_onsite_atom_rho_lm_flat = paw_last_onsite_atom_rho_lm_flat;
      paw_aug_runtime_state.paw_last_onsite_atom_rho_lm_with_ref_flat = paw_last_onsite_atom_rho_lm_with_ref_flat;
      paw_aug_runtime_state.paw_last_one_center_occupancy_source = paw_last_one_center_occupancy_source;
      paw_aug_runtime_state.paw_last_one_center_occupancy_generation = paw_last_one_center_occupancy_generation;
      paw_aug_runtime_state.paw_last_onsite_atom_hartree_core_shift_ae = paw_last_onsite_atom_hartree_core_shift_ae;
      paw_aug_runtime_state.paw_last_onsite_atom_hartree_core_shift_ps = paw_last_onsite_atom_hartree_core_shift_ps;
      paw_aug_runtime_state.paw_last_onsite_atom_xc_core_shift_ae = paw_last_onsite_atom_xc_core_shift_ae;
      paw_aug_runtime_state.paw_last_onsite_atom_xc_core_shift_ps = paw_last_onsite_atom_xc_core_shift_ps;
      paw_aug_runtime_state.paw_last_onsite_atom_ref_norm_ratio = paw_last_onsite_atom_ref_norm_ratio;
      paw_aug_runtime_state.paw_last_onsite_atom_ref_norm_scale = paw_last_onsite_atom_ref_norm_scale;
      paw_aug_runtime_state.paw_last_onsite_atom_occ_ref_scale = paw_last_onsite_atom_occ_ref_scale;
      paw_aug_runtime_state.paw_last_onsite_atom_ebar_compensation_ha = paw_last_onsite_atom_ebar_compensation_ha;
      paw_aug_runtime_state.paw_last_runtime_hartree_matrix_by_species = paw_last_runtime_hartree_matrix_by_species;
      paw_aug_runtime_state.paw_last_runtime_hartree_trace_by_species = paw_last_runtime_hartree_trace_by_species;
      paw_aug_runtime_state.paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom = paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom;
      paw_aug_runtime_state.paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom = paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom;
      paw_aug_runtime_state.paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom = paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom;
      paw_aug_runtime_state.paw_last_runtime_nuclear_ae_matrix_contraction_by_atom = paw_last_runtime_nuclear_ae_matrix_contraction_by_atom;
      paw_aug_runtime_state.paw_last_runtime_local_ps_base_matrix_contraction_by_atom = paw_last_runtime_local_ps_base_matrix_contraction_by_atom;
      paw_aug_runtime_state.paw_last_runtime_local_ps_comp_matrix_contraction_by_atom = paw_last_runtime_local_ps_comp_matrix_contraction_by_atom;
      paw_aug_runtime_state.paw_last_runtime_local_ps_total_matrix_contraction_by_atom = paw_last_runtime_local_ps_total_matrix_contraction_by_atom;
      scf_settings.paw_augmentation_callback = make_paw_augmentation_callback(
          std::move(paw_aug_runtime_config),
          std::move(paw_aug_runtime_state));
    }

    materialdft::ScfSettings scf_settings_effective = scf_settings;
    const bool pure_local_none_xc = !nonlocal_active
        && !paw_mode
        && to_ascii_upper(scf_settings_effective.xc_functional) == "NONE";
    if (pure_local_none_xc
        && electronic_convergence_metric_label(scf_settings_effective) == "rho_tol_inf"
        && scf_settings_effective.max_iter >= 80
        && scf_settings_effective.rho_tol_inf > 1e-7) {
      scf_settings_effective.rho_tol_inf = 1e-7;
    }
    const bool allow_scf_retry = !paw_mode && scf_settings_effective.nelmdl == 0;
    bool scf_retry_used = false;
    const materialdft::ScfResult scf = materialdft::run_scf_kpoints_hartree_with_retry(
        pw,
        v_ext_r,
        parsed_kpoints.frac,
        parsed_kpoints.weights,
        scf_settings_effective,
        h_nonlocal_by_k,
        h_nonlocal_ops_by_k,
        overlap_ops_by_k,
        kpoint_pw_mappings,
        true,
        allow_scf_retry,
        &scf_retry_used
    );
    run_meta["scf_retry_allowed"] = allow_scf_retry;
    run_meta["scf_retry_used"] = scf_retry_used;
    run_meta["electronic_convergence_metric"] = electronic_convergence_metric_label(scf_settings_effective);
    run_meta["ediff_ev_input"] = ediff_ev;
    run_meta["ediff_ha_effective"] = scf_settings_effective.ediff_ha;
    run_meta["rho_tol_inf_explicit"] = rho_tol_inf_provided;
    run_meta["rho_tol_inf_effective"] = scf_settings_effective.rho_tol_inf;
    run_meta["scf_stop_reason_internal"] = scf.stop_reason;
    run_meta["nelmdl_delay_steps_performed"] = scf.nelmdl_delay_steps_performed;
    run_meta["delta_e_ha_final"] = scf.delta_e_ha;
    run_meta["eigensolver"] = scf.eigensolver;
    run_meta["n_bands"] = scf.n_bands;
    run_meta["nbands_input"] = scf.nbands_input;
    run_meta["nbands_vasp_base"] = scf.nbands_vasp_base;
    run_meta["nbands_parallel_divisor"] = scf.nbands_parallel_divisor;
    run_meta["nbands_parallel_adjusted"] = scf.nbands_parallel_adjusted;
    run_meta["nbands_effective"] = scf.n_bands;
    run_meta["nbands_capacity_capped"] = scf.nbands_capacity_capped;
    run_meta["nbands_additional"] = scf.nbands_additional;
    const bool smooth_density_energy_components_available =
        ispin == 1
        && !scf.rho_tilde_r.empty()
        && scf.rho_tilde_r.size() == scf.rho_r.size();
    std::optional<materialdft::DensityFunctionalComponents> smooth_density_terms;
    if (smooth_density_energy_components_available) {
      smooth_density_terms = materialdft::evaluate_density_functional_components_unpolarized(
          pw,
          scf.rho_tilde_r,
          xc_functional,
          scf_settings_effective.xc_potential_zero_mean_by_density);
    }
    std::optional<SmoothPbeXcencComponents> smooth_pbe_xcenc_terms;
    const std::string xc_functional_upper = to_ascii_upper(xc_functional);
    const auto n_grid_fft_size = static_cast<std::size_t>(
        pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2]);
    const bool smooth_pbe_xcenc_accounting_density_available =
        ispin == 1
        && !scf.rho_energy_r.empty()
        && scf.rho_energy_r.size() == n_grid_fft_size;
    const bool smooth_pbe_xcenc_supported =
        paw_mode
        && smooth_pbe_xcenc_accounting_density_available
        && (xc_functional_upper == "PBE" || xc_functional_upper == "LIBXC");
    if (smooth_pbe_xcenc_supported) {
      smooth_pbe_xcenc_terms = materialdft::smooth_pbe_xcenc_unpolarized(
          pw,
          scf.rho_energy_r,
          scf_settings_effective.rho_core_r,
          "module smooth PBE XCENC");
      run_meta["smooth_pbe_xcenc_status"] = "computed";
    } else {
      run_meta["smooth_pbe_xcenc_status"] =
          "unavailable: requires PAW, ISPIN=1, rho_energy_r density, and PBE/LibXC";
    }
    run_meta["smooth_pbe_xcenc_density_available"] = smooth_pbe_xcenc_accounting_density_available;
    run_meta["smooth_pbe_xcenc_density_source"] =
        smooth_pbe_xcenc_supported ? "scf.rho_energy_r" : "none";
    run_meta["smooth_pbe_xcenc_density_semantics"] =
        smooth_pbe_xcenc_supported
            ? "energy-step valence accounting density on FFT grid: rho_tilde + rho_aug"
            : "none";
    const auto env_or_default = [](const char* name, const char* default_value) {
      const char* raw = std::getenv(name);
      return (raw != nullptr && *raw != '\0') ? std::string(raw) : std::string(default_value);
    };
    run_meta["smooth_pbe_xcenc_rho_mode"] =
        env_or_default("MaterialDFT_SMOOTH_PBE_RHO_MODE", "MAX0");
    run_meta["smooth_pbe_xcenc_guard_mode"] =
        env_or_default("MaterialDFT_SMOOTH_PBE_GUARD_MODE", "NONE");
    run_meta["smooth_pbe_xcenc_rho_guard"] =
        env_or_default("MaterialDFT_SMOOTH_PBE_RHO_GUARD", "0");
    run_meta["smooth_pbe_xcenc_sigma_guard"] =
        env_or_default("MaterialDFT_SMOOTH_PBE_SIGMA_GUARD", "0");
    run_meta["density_symmetrization_requested_ops"] = scf.density_symmetrization_requested;
    run_meta["density_symmetrization_applied_ops"] = scf.density_symmetrization_applied;
    run_meta["density_symmetrization_skipped_ops"] = scf.density_symmetrization_skipped;
    run_meta["density_mixed_symmetrization_applied_ops"] =
        scf.density_mixed_symmetrization_applied;
    run_meta["paw_onsite_hamiltonian_update_abs_max"] = scf.paw_onsite_hamiltonian_update_abs_max;
    run_meta["paw_onsite_hamiltonian_symmetry_max_abs"] = scf.paw_onsite_hamiltonian_symmetry_max_abs;
    run_meta["paw_overlap_residual_max"] = scf.paw_overlap_residual_max;
    run_meta["paw_rho_aug_integral"] = scf.paw_rho_aug_integral;
    run_meta["paw_rho_aug_abs_max"] = scf.paw_rho_aug_abs_max;
    run_meta["paw_projector_overlap_abs_max"] = scf.paw_projector_overlap_abs_max;
    run_meta["paw_rho_matrix_abs_max"] = scf.paw_rho_matrix_abs_max;
    run_meta["e_band_raw_ha"] = scf.e_band_raw_ha;
    run_meta["e_band_xc_shift_ha"] = scf.e_band_xc_shift_ha;
    run_meta["e_band_xc_shift_correction_ha"] = scf.e_band_xc_shift_correction_ha;
    run_meta["e_band_occupied_electron_sum"] = scf.e_band_occupied_electron_sum;
    run_meta["paw_overlap_snorm_weighted_sum"] = scf.paw_overlap_snorm_weighted_sum;
    run_meta["paw_overlap_euclid_norm_weighted_sum"] = scf.paw_overlap_euclid_norm_weighted_sum;
    run_meta["paw_overlap_snorm_weighted_delta"] = scf.paw_overlap_snorm_weighted_delta;
    run_meta["paw_overlap_snorm_max_abs_minus_one"] = scf.paw_overlap_snorm_max_abs_minus_one;
    run_meta["paw_overlap_euclid_norm_max_abs_minus_one"] =
        scf.paw_overlap_euclid_norm_max_abs_minus_one;
    run_meta["paw_overlap_snorm_minus_euclid_max_abs"] =
        scf.paw_overlap_snorm_minus_euclid_max_abs;
    run_meta["smooth_density_energy_components_available"] =
        smooth_density_energy_components_available;
    run_meta["paw_onsite_hamiltonian_trace_d0_total_ha"] = *paw_last_dij_trace_d0_total;
    run_meta["paw_onsite_hamiltonian_trace_runtime_total_ha"] = *paw_last_dij_trace_runtime_total;
    run_meta["paw_onsite_hamiltonian_trace_delta_total_ha"] = *paw_last_dij_trace_delta_total;
    run_meta["paw_onsite_hamiltonian_frob_d0_total_ha"] = *paw_last_dij_frob_d0_total;
    run_meta["paw_onsite_hamiltonian_frob_runtime_total_ha"] = *paw_last_dij_frob_runtime_total;
    run_meta["paw_onsite_hamiltonian_frob_delta_total_ha"] = *paw_last_dij_frob_delta_total;
    run_meta["paw_onsite_hamiltonian_abs_max_runtime_ha"] = *paw_last_dij_abs_max_runtime;
    run_meta["paw_onsite_hamiltonian_abs_max_delta_ha"] = *paw_last_dij_abs_max_delta;
    run_meta["paw_onsite_energy_ha"] = scf.paw_onsite_energy_ha;
    run_meta["paw_onsite_kinetic_ha"] = scf.paw_onsite_kinetic_ha;
    run_meta["paw_onsite_hartree_ha"] = scf.paw_onsite_hartree_ha;
    run_meta["paw_onsite_xc_ha"] = scf.paw_onsite_xc_ha;
    run_meta["paw_onsite_ae_kinetic_ha"] = *paw_last_onsite_ae_kinetic_ha;
    run_meta["paw_onsite_ps_kinetic_ha"] = *paw_last_onsite_ps_kinetic_ha;
    run_meta["paw_onsite_ae_hartree_ha"] = *paw_last_onsite_ae_hartree_ha;
    run_meta["paw_onsite_ps_hartree_ha"] = *paw_last_onsite_ps_hartree_ha;
    run_meta["paw_onsite_ae_nuclear_ha"] = *paw_last_onsite_ae_nuclear_ha;
    run_meta["paw_onsite_ps_local_potential_ha"] = *paw_last_onsite_ps_local_potential_ha;
    run_meta["paw_onsite_ae_xc_ha"] = *paw_last_onsite_ae_xc_ha;
    run_meta["paw_onsite_ps_xc_ha"] = *paw_last_onsite_ps_xc_ha;
    run_meta["paw_onsite_ae_total_ha"] =
        *paw_last_onsite_ae_kinetic_ha + *paw_last_onsite_ae_hartree_ha + *paw_last_onsite_ae_xc_ha;
    run_meta["paw_onsite_ps_total_ha"] =
        *paw_last_onsite_ps_kinetic_ha + *paw_last_onsite_ps_hartree_ha + *paw_last_onsite_ps_xc_ha;
    run_meta["paw_onsite_double_counting_delta_ha"] =
        (*paw_last_onsite_ae_kinetic_ha - *paw_last_onsite_ps_kinetic_ha)
        + (*paw_last_onsite_ae_hartree_ha - *paw_last_onsite_ps_hartree_ha)
        + (*paw_last_onsite_ae_xc_ha - *paw_last_onsite_ps_xc_ha);
    run_meta["paw_overlap_fallback_count"] = scf.paw_overlap_fallback_count;
    run_meta["paw_atom_veff_stddev_last"] = *paw_last_atom_veff_stddev;
    run_meta["paw_aug_matrix_charge_last"] = *paw_last_aug_matrix_charge;
    run_meta["paw_aug_profile_charge_last"] = *paw_last_aug_profile_charge;
    run_meta["paw_aug_charge_closure_abs_last"] = *paw_last_aug_charge_closure_abs;
    run_meta["paw_one_center_symmetrize_density_matrix"] =
        paw_options.paw_one_center_symmetrize_density_matrix;
    run_meta["paw_one_center_symmetry_operation_count"] =
        *paw_last_one_center_symmetry_operation_count;
    run_meta["paw_one_center_symmetry_applied"] =
        *paw_last_one_center_symmetry_operation_count > 1;
    run_meta["paw_one_center_symmetry_max_delta"] =
        *paw_last_one_center_symmetry_max_delta;
    auto vec_to_pylist = [](const std::vector<double>& values) {
      py::list out;
      for (double v : values) {
        out.append(v);
      }
      return out;
    };
    auto int_vec_to_pylist = [](const std::vector<int>& values) {
      py::list out;
      for (int v : values) {
        out.append(v);
      }
      return out;
    };
    auto matrix_vec_to_pylist = [](const std::vector<std::vector<double>>& rows) {
      py::list out;
      for (const auto& row : rows) {
        py::list row_py;
        for (double v : row) {
          row_py.append(v);
        }
        out.append(row_py);
      }
      return out;
    };
    run_meta["paw_onsite_atom_ae_kinetic_ha"] = vec_to_pylist(*paw_last_onsite_atom_ae_kinetic_ha);
    run_meta["paw_onsite_atom_ps_kinetic_ha"] = vec_to_pylist(*paw_last_onsite_atom_ps_kinetic_ha);
    run_meta["paw_onsite_atom_ae_hartree_ha"] = vec_to_pylist(*paw_last_onsite_atom_ae_hartree_ha);
    run_meta["paw_onsite_atom_ps_hartree_base_ha"] = vec_to_pylist(*paw_last_onsite_atom_ps_hartree_base_ha);
    run_meta["paw_onsite_atom_ps_hartree_ha"] = vec_to_pylist(*paw_last_onsite_atom_ps_hartree_ha);
    run_meta["paw_onsite_atom_hartree_comp_self_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_hartree_comp_self_ha);
    run_meta["paw_onsite_atom_hartree_comp_cross_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_hartree_comp_cross_ha);
    run_meta["paw_onsite_atom_hartree_comp_total_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_hartree_comp_total_ha);
    run_meta["paw_onsite_atom_ps_hartree_comp_decomp_residual_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha);
    run_meta["paw_onsite_atom_ae_nuclear_ha"] = vec_to_pylist(*paw_last_onsite_atom_ae_nuclear_ha);
    run_meta["paw_onsite_atom_ae_nuclear_ref_shift_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_ae_nuclear_ref_shift_ha);
    run_meta["paw_onsite_atom_ps_local_potential_base_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_ps_local_potential_base_ha);
    run_meta["paw_onsite_atom_ps_local_potential_comp_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_ps_local_potential_comp_ha);
    run_meta["paw_onsite_atom_ps_local_ref_shift_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_ps_local_ref_shift_ha);
    run_meta["paw_onsite_atom_ps_local_potential_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_ps_local_potential_ha);
    run_meta["paw_onsite_atom_smooth_electro_ps_base_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_smooth_electro_ps_base_ha);
    run_meta["paw_onsite_atom_smooth_electro_comp_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_smooth_electro_comp_ha);
    run_meta["paw_onsite_atom_smooth_electro_ps_total_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_smooth_electro_ps_total_ha);
    run_meta["paw_onsite_atom_smooth_electro_ae_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_smooth_electro_ae_ha);
    run_meta["paw_onsite_atom_ae_xc_ha"] = vec_to_pylist(*paw_last_onsite_atom_ae_xc_ha);
    run_meta["paw_onsite_atom_ps_xc_ha"] = vec_to_pylist(*paw_last_onsite_atom_ps_xc_ha);
    run_meta["paw_onsite_atom_valence_charge_ae"] = vec_to_pylist(*paw_last_onsite_atom_valence_charge_ae);
    run_meta["paw_onsite_atom_valence_charge_ps"] = vec_to_pylist(*paw_last_onsite_atom_valence_charge_ps);
    run_meta["paw_onsite_atom_charge_delta"] = vec_to_pylist(*paw_last_onsite_atom_charge_delta);
    run_meta["paw_onsite_atom_comp_charge"] = vec_to_pylist(*paw_last_onsite_atom_comp_charge);
    run_meta["paw_onsite_atom_comp_charge_minus_q"] = vec_to_pylist(*paw_last_onsite_atom_comp_charge_minus_q);
    run_meta["paw_onsite_atom_q_contract_raw"] = vec_to_pylist(*paw_last_onsite_atom_q_contract_raw);
    run_meta["paw_onsite_atom_q_contract_total"] = vec_to_pylist(*paw_last_onsite_atom_q_contract_total);
    run_meta["paw_onsite_atom_q_contract_reference_contrib"] =
        vec_to_pylist(*paw_last_onsite_atom_q_contract_reference_contrib);
    run_meta["paw_onsite_atom_q_contract_active_raw"] =
        vec_to_pylist(*paw_last_onsite_atom_q_contract_active_raw);
    run_meta["paw_onsite_atom_q_contract_active"] = vec_to_pylist(*paw_last_onsite_atom_q_contract_active);
    run_meta["paw_onsite_atom_q_contract_active_reference_contrib"] =
        vec_to_pylist(*paw_last_onsite_atom_q_contract_active_reference_contrib);
    run_meta["paw_onsite_atom_charge_delta_minus_q"] =
        vec_to_pylist(*paw_last_onsite_atom_charge_delta_minus_q);
    run_meta["paw_onsite_atom_rho_diag0"] = vec_to_pylist(*paw_last_onsite_atom_rho_diag0);
    run_meta["paw_onsite_atom_rho_trace"] = vec_to_pylist(*paw_last_onsite_atom_rho_trace);
    run_meta["paw_onsite_atom_rho_trace_with_ref"] =
        vec_to_pylist(*paw_last_onsite_atom_rho_trace_with_ref);
    run_meta["paw_onsite_atom_rho_trace_reference_contrib"] =
        vec_to_pylist(*paw_last_onsite_atom_rho_trace_reference_contrib);
    run_meta["paw_onsite_atom_nproj"] = int_vec_to_pylist(*paw_last_onsite_atom_nproj);
    run_meta["paw_onsite_atom_n_active"] = int_vec_to_pylist(*paw_last_onsite_atom_n_active);
    run_meta["paw_onsite_atom_rho_matrix_flat"] =
        matrix_vec_to_pylist(*paw_last_onsite_atom_rho_matrix_flat);
    run_meta["paw_onsite_atom_rho_matrix_with_ref_flat"] =
        matrix_vec_to_pylist(*paw_last_onsite_atom_rho_matrix_with_ref_flat);
    run_meta["paw_onsite_atom_rho_channel_flat"] =
        matrix_vec_to_pylist(*paw_last_onsite_atom_rho_channel_flat);
    run_meta["paw_onsite_atom_rho_channel_with_ref_flat"] =
        matrix_vec_to_pylist(*paw_last_onsite_atom_rho_channel_with_ref_flat);
    run_meta["paw_onsite_atom_rho_lm_flat"] =
        matrix_vec_to_pylist(*paw_last_onsite_atom_rho_lm_flat);
    run_meta["paw_onsite_atom_rho_lm_with_ref_flat"] =
        matrix_vec_to_pylist(*paw_last_onsite_atom_rho_lm_with_ref_flat);
    run_meta["paw_hamiltonian_atom_rho_matrix_with_ref_flat"] =
        matrix_vec_to_pylist(*paw_hamiltonian_atom_rho_matrix_with_ref_flat);
    run_meta["paw_hamiltonian_atom_rho_channel_with_ref_flat"] =
        matrix_vec_to_pylist(*paw_hamiltonian_atom_rho_channel_with_ref_flat);
    run_meta["paw_one_center_occupancy_source"] =
        *paw_last_one_center_occupancy_source;
    run_meta["paw_one_center_occupancy_generation"] =
        *paw_last_one_center_occupancy_generation;
    run_meta["paw_hamiltonian_outcar_dc_occupancy_source"] =
        *paw_hamiltonian_outcar_dc_occupancy_source;
    run_meta["paw_runtime_hartree_trace_by_species_ha"] =
        vec_to_pylist(*paw_last_runtime_hartree_trace_by_species);
    run_meta["paw_runtime_hartree_ae_matrix_half_contraction_by_atom_ha"] =
        vec_to_pylist(*paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom);
    run_meta["paw_runtime_hartree_ps_matrix_half_contraction_by_atom_ha"] =
        vec_to_pylist(*paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom);
    run_meta["paw_runtime_hartree_delta_matrix_half_contraction_by_atom_ha"] =
        vec_to_pylist(*paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom);
    run_meta["paw_runtime_nuclear_ae_matrix_contraction_by_atom_ha"] =
        vec_to_pylist(*paw_last_runtime_nuclear_ae_matrix_contraction_by_atom);
    run_meta["paw_runtime_local_ps_base_matrix_contraction_by_atom_ha"] =
        vec_to_pylist(*paw_last_runtime_local_ps_base_matrix_contraction_by_atom);
    run_meta["paw_runtime_local_ps_comp_matrix_contraction_by_atom_ha"] =
        vec_to_pylist(*paw_last_runtime_local_ps_comp_matrix_contraction_by_atom);
    run_meta["paw_runtime_local_ps_total_matrix_contraction_by_atom_ha"] =
        vec_to_pylist(*paw_last_runtime_local_ps_total_matrix_contraction_by_atom);
    run_meta["paw_onsite_atom_hartree_core_shift_ae"] =
        vec_to_pylist(*paw_last_onsite_atom_hartree_core_shift_ae);
    run_meta["paw_onsite_atom_hartree_core_shift_ps"] =
        vec_to_pylist(*paw_last_onsite_atom_hartree_core_shift_ps);
    run_meta["paw_onsite_atom_xc_core_shift_ae"] =
        vec_to_pylist(*paw_last_onsite_atom_xc_core_shift_ae);
    run_meta["paw_onsite_atom_xc_core_shift_ps"] =
        vec_to_pylist(*paw_last_onsite_atom_xc_core_shift_ps);
    run_meta["paw_onsite_atom_ref_norm_ratio"] =
        vec_to_pylist(*paw_last_onsite_atom_ref_norm_ratio);
    run_meta["paw_onsite_atom_ref_norm_scale"] =
        vec_to_pylist(*paw_last_onsite_atom_ref_norm_scale);
    run_meta["paw_onsite_atom_occ_ref_scale"] =
        vec_to_pylist(*paw_last_onsite_atom_occ_ref_scale);
    run_meta["paw_onsite_atom_ebar_compensation_ha"] =
        vec_to_pylist(*paw_last_onsite_atom_ebar_compensation_ha);
    run_meta["paw_onsite_hamiltonian_trace_d0_by_species_ha"] =
        vec_to_pylist(*paw_last_dij_trace_d0_by_species);
    run_meta["paw_onsite_hamiltonian_trace_runtime_by_species_ha"] =
        vec_to_pylist(*paw_last_dij_trace_runtime_by_species);
    run_meta["paw_onsite_hamiltonian_trace_delta_by_species_ha"] =
        vec_to_pylist(*paw_last_dij_trace_delta_by_species);
    run_meta["paw_onsite_hamiltonian_frob_delta_by_species_ha"] =
        vec_to_pylist(*paw_last_dij_frob_delta_by_species);
    py::list paw_onsite_per_atom_meta;
    double paw_exact_hartree_elec_delta_total_ha = 0.0;
    double paw_exact_hartree_elec_base_delta_total_ha = 0.0;
    double paw_runtime_hartree_matrix_contraction_raw_total_ha = 0.0;
    double paw_runtime_hartree_matrix_contraction_with_ref_total_ha = 0.0;
    double paw_runtime_hartree_matrix_half_contraction_raw_total_ha = 0.0;
    double paw_runtime_hartree_matrix_half_contraction_with_ref_total_ha = 0.0;
    double paw_runtime_hartree_scalar_lambda_q_total_ha = 0.0;
    double paw_runtime_nuclear_ae_matrix_contraction_total_ha = 0.0;
    double paw_runtime_local_ps_base_matrix_contraction_total_ha = 0.0;
    double paw_runtime_local_ps_comp_matrix_contraction_total_ha = 0.0;
    double paw_runtime_local_ps_total_matrix_contraction_total_ha = 0.0;
    int paw_runtime_hartree_matrix_available_atom_count = 0;
    const std::size_t n_onsite_atoms = std::min({
        paw_last_onsite_atom_ae_kinetic_ha->size(),
        paw_last_onsite_atom_ps_kinetic_ha->size(),
        paw_last_onsite_atom_ae_hartree_ha->size(),
        paw_last_onsite_atom_ps_hartree_base_ha->size(),
        paw_last_onsite_atom_ps_hartree_ha->size(),
        paw_last_onsite_atom_hartree_comp_self_ha->size(),
        paw_last_onsite_atom_hartree_comp_cross_ha->size(),
        paw_last_onsite_atom_hartree_comp_total_ha->size(),
        paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha->size(),
        paw_last_onsite_atom_ae_nuclear_ha->size(),
        paw_last_onsite_atom_ae_nuclear_ref_shift_ha->size(),
        paw_last_onsite_atom_ps_local_potential_base_ha->size(),
        paw_last_onsite_atom_ps_local_potential_comp_ha->size(),
        paw_last_onsite_atom_ps_local_ref_shift_ha->size(),
        paw_last_onsite_atom_ps_local_potential_ha->size(),
        paw_last_onsite_atom_smooth_electro_ps_base_ha->size(),
        paw_last_onsite_atom_smooth_electro_comp_ha->size(),
        paw_last_onsite_atom_smooth_electro_ps_total_ha->size(),
        paw_last_onsite_atom_smooth_electro_ae_ha->size(),
        paw_last_onsite_atom_ae_xc_ha->size(),
        paw_last_onsite_atom_ps_xc_ha->size(),
        paw_last_onsite_atom_comp_charge->size(),
        paw_last_onsite_atom_comp_charge_minus_q->size(),
        paw_last_onsite_atom_q_contract_raw->size(),
        paw_last_onsite_atom_q_contract_total->size(),
        paw_last_onsite_atom_q_contract_reference_contrib->size(),
        paw_last_onsite_atom_q_contract_active_raw->size(),
        paw_last_onsite_atom_q_contract_active->size(),
        paw_last_onsite_atom_q_contract_active_reference_contrib->size(),
        paw_last_onsite_atom_rho_diag0->size(),
        paw_last_onsite_atom_rho_trace->size(),
        paw_last_onsite_atom_rho_trace_with_ref->size(),
        paw_last_onsite_atom_rho_trace_reference_contrib->size(),
        paw_last_onsite_atom_nproj->size(),
        paw_last_onsite_atom_n_active->size(),
        paw_last_onsite_atom_rho_matrix_flat->size(),
        paw_last_onsite_atom_rho_matrix_with_ref_flat->size(),
        paw_last_onsite_atom_rho_channel_flat->size(),
        paw_last_onsite_atom_rho_channel_with_ref_flat->size(),
        paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom->size(),
        paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom->size(),
        paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom->size(),
        paw_last_runtime_nuclear_ae_matrix_contraction_by_atom->size(),
        paw_last_runtime_local_ps_base_matrix_contraction_by_atom->size(),
        paw_last_runtime_local_ps_comp_matrix_contraction_by_atom->size(),
        paw_last_runtime_local_ps_total_matrix_contraction_by_atom->size(),
        paw_last_onsite_atom_ref_norm_ratio->size(),
        paw_last_onsite_atom_ref_norm_scale->size(),
        paw_last_onsite_atom_occ_ref_scale->size(),
        paw_last_onsite_atom_ebar_compensation_ha->size(),
        atom_species.size()});
    for (std::size_t ia = 0; ia < n_onsite_atoms; ++ia) {
      const int is = atom_species[ia];
      const double ae_kin = (*paw_last_onsite_atom_ae_kinetic_ha)[ia];
      const double ps_kin = (*paw_last_onsite_atom_ps_kinetic_ha)[ia];
      const double ae_h = (*paw_last_onsite_atom_ae_hartree_ha)[ia];
      const double ps_h_base = (*paw_last_onsite_atom_ps_hartree_base_ha)[ia];
      const double ps_h = (*paw_last_onsite_atom_ps_hartree_ha)[ia];
      const double ps_h_comp_self = (*paw_last_onsite_atom_hartree_comp_self_ha)[ia];
      const double ps_h_comp_cross = (*paw_last_onsite_atom_hartree_comp_cross_ha)[ia];
      const double ps_h_comp_total = (*paw_last_onsite_atom_hartree_comp_total_ha)[ia];
      const double ps_h_comp_residual = (*paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha)[ia];
      const double ae_nuclear = (*paw_last_onsite_atom_ae_nuclear_ha)[ia];
      const double ae_nuclear_ref_shift = (*paw_last_onsite_atom_ae_nuclear_ref_shift_ha)[ia];
      const double ps_local_potential_base =
          (*paw_last_onsite_atom_ps_local_potential_base_ha)[ia];
      const double ps_local_potential_comp =
          (*paw_last_onsite_atom_ps_local_potential_comp_ha)[ia];
      const double ps_local_ref_shift = (*paw_last_onsite_atom_ps_local_ref_shift_ha)[ia];
      const double ps_local_potential = (*paw_last_onsite_atom_ps_local_potential_ha)[ia];
      const double ae_xc = (*paw_last_onsite_atom_ae_xc_ha)[ia];
      const double ps_xc = (*paw_last_onsite_atom_ps_xc_ha)[ia];
      const double ae_hartree_elec = paw_options.paw_apply_onsite_nuclear_local_terms
          ? (ae_h - ae_nuclear)
          : ae_h;
      const double ps_hartree_elec_base = paw_options.paw_apply_onsite_nuclear_local_terms
          ? (ps_h_base - ps_local_potential_base)
          : ps_h_base;
      const double ps_hartree_elec = paw_options.paw_apply_onsite_nuclear_local_terms
          ? (ps_h - ps_local_potential)
          : ps_h;
      const double hartree_elec_exact_base_delta = ae_hartree_elec - ps_hartree_elec_base;
      const double hartree_elec_exact_delta = ae_hartree_elec - ps_hartree_elec;
      double runtime_hartree_matrix_contraction_raw = 0.0;
      double runtime_hartree_matrix_contraction_with_ref = 0.0;
      double runtime_hartree_matrix_half_contraction_raw = 0.0;
      double runtime_hartree_matrix_half_contraction_with_ref = 0.0;
      double runtime_hartree_scalar_lambda_q = 0.0;
      double runtime_nuclear_ae_matrix_contraction = 0.0;
      double runtime_local_ps_base_matrix_contraction = 0.0;
      double runtime_local_ps_comp_matrix_contraction = 0.0;
      double runtime_local_ps_total_matrix_contraction = 0.0;
      bool runtime_hartree_matrix_available = false;
      if (is >= 0 && static_cast<std::size_t>(is) < paw_species_radial_data.size()) {
        const auto& species_data = paw_species_radial_data[static_cast<std::size_t>(is)];
        runtime_hartree_scalar_lambda_q =
            species_data.onsite_lambda_h * (*paw_last_onsite_atom_q_contract_active)[ia];
        const int n_active = (*paw_last_onsite_atom_n_active)[ia];
        const auto& rho_matrix_flat = (*paw_last_onsite_atom_rho_matrix_flat)[ia];
        if (n_active > 0 && static_cast<int>(rho_matrix_flat.size()) >= n_active * n_active) {
          if (static_cast<int>(species_data.onsite_nuclear_ae_matrix_no_core_ha.size()) >= n_active) {
            runtime_nuclear_ae_matrix_contraction = contraction_flat_square_with_square(
                rho_matrix_flat,
                species_data.onsite_nuclear_ae_matrix_no_core_ha,
                n_active,
                "execute_case: paw runtime nuclear AE raw contraction");
          }
          if (static_cast<int>(species_data.onsite_local_ps_base_matrix_no_core_ha.size()) >= n_active) {
            runtime_local_ps_base_matrix_contraction = contraction_flat_square_with_square(
                rho_matrix_flat,
                species_data.onsite_local_ps_base_matrix_no_core_ha,
                n_active,
                "execute_case: paw runtime local PS base raw contraction");
          }
          if (static_cast<int>(species_data.onsite_local_ps_comp_matrix_no_core_ha.size()) >= n_active) {
            runtime_local_ps_comp_matrix_contraction = contraction_flat_square_with_square(
                rho_matrix_flat,
                species_data.onsite_local_ps_comp_matrix_no_core_ha,
                n_active,
                "execute_case: paw runtime local PS comp raw contraction");
          }
          if (static_cast<int>(species_data.onsite_local_ps_total_matrix_no_core_ha.size()) >= n_active) {
            runtime_local_ps_total_matrix_contraction = contraction_flat_square_with_square(
                rho_matrix_flat,
                species_data.onsite_local_ps_total_matrix_no_core_ha,
                n_active,
                "execute_case: paw runtime local PS total raw contraction");
          }
        }
        if (n_active > 0
            && static_cast<std::size_t>(is) < paw_last_runtime_hartree_matrix_by_species->size()) {
          const auto& runtime_hartree_matrix =
              (*paw_last_runtime_hartree_matrix_by_species)[static_cast<std::size_t>(is)];
          const auto& rho_matrix_with_ref_flat =
              (*paw_last_onsite_atom_rho_matrix_with_ref_flat)[ia];
          if (static_cast<int>(runtime_hartree_matrix.size()) >= n_active
              && static_cast<int>(rho_matrix_flat.size()) >= n_active * n_active
              && static_cast<int>(rho_matrix_with_ref_flat.size()) >= n_active * n_active) {
            runtime_hartree_matrix_available = true;
            runtime_hartree_matrix_contraction_raw = contraction_flat_square_with_square(
                rho_matrix_flat,
                runtime_hartree_matrix,
                n_active,
                "execute_case: paw runtime Hartree raw contraction");
            runtime_hartree_matrix_contraction_with_ref = contraction_flat_square_with_square(
                rho_matrix_with_ref_flat,
                runtime_hartree_matrix,
                n_active,
                "execute_case: paw runtime Hartree with-ref contraction");
            runtime_hartree_matrix_half_contraction_raw =
                0.5 * runtime_hartree_matrix_contraction_raw;
            runtime_hartree_matrix_half_contraction_with_ref =
                0.5 * runtime_hartree_matrix_contraction_with_ref;
            ++paw_runtime_hartree_matrix_available_atom_count;
          }
        }
      }
      paw_exact_hartree_elec_delta_total_ha += hartree_elec_exact_delta;
      paw_exact_hartree_elec_base_delta_total_ha += hartree_elec_exact_base_delta;
      paw_runtime_hartree_matrix_contraction_raw_total_ha +=
          runtime_hartree_matrix_contraction_raw;
      paw_runtime_hartree_matrix_contraction_with_ref_total_ha +=
          runtime_hartree_matrix_contraction_with_ref;
      paw_runtime_hartree_matrix_half_contraction_raw_total_ha +=
          runtime_hartree_matrix_half_contraction_raw;
      paw_runtime_hartree_matrix_half_contraction_with_ref_total_ha +=
          runtime_hartree_matrix_half_contraction_with_ref;
      paw_runtime_hartree_scalar_lambda_q_total_ha += runtime_hartree_scalar_lambda_q;
      paw_runtime_nuclear_ae_matrix_contraction_total_ha +=
          runtime_nuclear_ae_matrix_contraction;
      paw_runtime_local_ps_base_matrix_contraction_total_ha +=
          runtime_local_ps_base_matrix_contraction;
      paw_runtime_local_ps_comp_matrix_contraction_total_ha +=
          runtime_local_ps_comp_matrix_contraction;
      paw_runtime_local_ps_total_matrix_contraction_total_ha +=
          runtime_local_ps_total_matrix_contraction;
      (*paw_last_runtime_nuclear_ae_matrix_contraction_by_atom)[ia] =
          runtime_nuclear_ae_matrix_contraction;
      (*paw_last_runtime_local_ps_base_matrix_contraction_by_atom)[ia] =
          runtime_local_ps_base_matrix_contraction;
      (*paw_last_runtime_local_ps_comp_matrix_contraction_by_atom)[ia] =
          runtime_local_ps_comp_matrix_contraction;
      (*paw_last_runtime_local_ps_total_matrix_contraction_by_atom)[ia] =
          runtime_local_ps_total_matrix_contraction;
      py::dict item;
      item["atom_index"] = static_cast<int>(ia);
      item["species_index"] = is;
      item["element"] = (is >= 0 && is < static_cast<int>(species_elements.size()))
          ? py::str(species_elements[static_cast<std::size_t>(is)])
          : py::str("?");
      item["ae_kinetic_ha"] = ae_kin;
      item["ps_kinetic_ha"] = ps_kin;
      item["ae_hartree_ha"] = ae_h;
      item["ps_hartree_base_ha"] = ps_h_base;
      item["ps_hartree_ha"] = ps_h;
      item["ps_hartree_comp_self_ha"] = ps_h_comp_self;
      item["ps_hartree_comp_cross_ha"] = ps_h_comp_cross;
      item["ps_hartree_comp_total_ha"] = ps_h_comp_total;
      item["ps_hartree_comp_decomp_residual_ha"] = ps_h_comp_residual;
      item["ae_nuclear_ha"] = ae_nuclear;
      item["ae_nuclear_ref_shift_ha"] = ae_nuclear_ref_shift;
      item["ps_local_potential_base_ha"] = ps_local_potential_base;
      item["ps_local_potential_comp_ha"] = ps_local_potential_comp;
      item["ps_local_ref_shift_ha"] = ps_local_ref_shift;
      item["ps_local_potential_ha"] = ps_local_potential;
      item["smooth_electro_ps_base_ha"] = (*paw_last_onsite_atom_smooth_electro_ps_base_ha)[ia];
      item["smooth_electro_comp_ha"] = (*paw_last_onsite_atom_smooth_electro_comp_ha)[ia];
      item["smooth_electro_ps_total_ha"] = (*paw_last_onsite_atom_smooth_electro_ps_total_ha)[ia];
      item["smooth_electro_ae_ha"] = (*paw_last_onsite_atom_smooth_electro_ae_ha)[ia];
      item["ae_xc_ha"] = ae_xc;
      item["ps_xc_ha"] = ps_xc;
      item["ae_total_ha"] = ae_kin + ae_h + ae_xc;
      item["ps_total_ha"] = ps_kin + ps_h + ps_xc;
      item["delta_ha"] = (ae_kin - ps_kin) + (ae_h - ps_h) + (ae_xc - ps_xc);
      item["ae_hartree_elec_ha"] = ae_hartree_elec;
      item["ps_hartree_elec_base_ha"] = ps_hartree_elec_base;
      item["ps_hartree_elec_ha"] = ps_hartree_elec;
      item["hartree_elec_exact_base_delta_ha"] = hartree_elec_exact_base_delta;
      item["hartree_elec_exact_delta_ha"] = hartree_elec_exact_delta;
      item["runtime_hartree_matrix_available"] = runtime_hartree_matrix_available;
      item["runtime_hartree_scalar_lambda_q_ha"] = runtime_hartree_scalar_lambda_q;
      item["runtime_hartree_matrix_contraction_raw_ha"] =
          runtime_hartree_matrix_contraction_raw;
      item["runtime_hartree_matrix_contraction_with_ref_ha"] =
          runtime_hartree_matrix_contraction_with_ref;
      item["runtime_hartree_matrix_half_contraction_raw_ha"] =
          runtime_hartree_matrix_half_contraction_raw;
      item["runtime_hartree_matrix_half_contraction_with_ref_ha"] =
          runtime_hartree_matrix_half_contraction_with_ref;
      item["runtime_nuclear_ae_matrix_contraction_ha"] =
          runtime_nuclear_ae_matrix_contraction;
      item["runtime_nuclear_ae_matrix_residual_ha"] =
          ae_nuclear - runtime_nuclear_ae_matrix_contraction;
      item["runtime_local_ps_base_matrix_contraction_ha"] =
          runtime_local_ps_base_matrix_contraction;
      item["runtime_local_ps_base_matrix_residual_ha"] =
          ps_local_potential_base - runtime_local_ps_base_matrix_contraction;
      item["runtime_local_ps_comp_matrix_contraction_ha"] =
          runtime_local_ps_comp_matrix_contraction;
      item["runtime_local_ps_comp_matrix_residual_ha"] =
          ps_local_potential_comp - runtime_local_ps_comp_matrix_contraction;
      item["runtime_local_ps_total_matrix_contraction_ha"] =
          runtime_local_ps_total_matrix_contraction;
      item["runtime_local_ps_total_matrix_residual_ha"] =
          ps_local_potential - runtime_local_ps_total_matrix_contraction;
      item["runtime_hartree_ae_matrix_half_contraction_ha"] =
          (*paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom)[ia];
      item["runtime_hartree_ps_matrix_half_contraction_ha"] =
          (*paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom)[ia];
      item["runtime_hartree_delta_matrix_half_contraction_ha"] =
          (*paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom)[ia];
      item["valence_charge_ae"] = (*paw_last_onsite_atom_valence_charge_ae)[ia];
      item["valence_charge_ps"] = (*paw_last_onsite_atom_valence_charge_ps)[ia];
      item["charge_delta"] = (*paw_last_onsite_atom_charge_delta)[ia];
      item["comp_charge"] = (*paw_last_onsite_atom_comp_charge)[ia];
      item["comp_charge_minus_q"] = (*paw_last_onsite_atom_comp_charge_minus_q)[ia];
      item["q_contract_raw"] = (*paw_last_onsite_atom_q_contract_raw)[ia];
      item["q_contract_total"] = (*paw_last_onsite_atom_q_contract_total)[ia];
      item["q_contract_reference_contrib"] =
          (*paw_last_onsite_atom_q_contract_reference_contrib)[ia];
      item["q_contract_active_raw"] = (*paw_last_onsite_atom_q_contract_active_raw)[ia];
      item["q_contract_active"] = (*paw_last_onsite_atom_q_contract_active)[ia];
      item["q_contract_active_reference_contrib"] =
          (*paw_last_onsite_atom_q_contract_active_reference_contrib)[ia];
      item["charge_delta_minus_q"] = (*paw_last_onsite_atom_charge_delta_minus_q)[ia];
      item["rho_diag0"] = (*paw_last_onsite_atom_rho_diag0)[ia];
      item["rho_trace"] = (*paw_last_onsite_atom_rho_trace)[ia];
      item["rho_trace_with_ref"] = (*paw_last_onsite_atom_rho_trace_with_ref)[ia];
      item["rho_trace_reference_contrib"] =
          (*paw_last_onsite_atom_rho_trace_reference_contrib)[ia];
      item["nproj"] = (*paw_last_onsite_atom_nproj)[ia];
      item["n_active"] = (*paw_last_onsite_atom_n_active)[ia];
      item["hartree_core_shift_ae"] = (*paw_last_onsite_atom_hartree_core_shift_ae)[ia];
      item["hartree_core_shift_ps"] = (*paw_last_onsite_atom_hartree_core_shift_ps)[ia];
      item["xc_core_shift_ae"] = (*paw_last_onsite_atom_xc_core_shift_ae)[ia];
      item["xc_core_shift_ps"] = (*paw_last_onsite_atom_xc_core_shift_ps)[ia];
      item["reference_norm_ratio"] = (*paw_last_onsite_atom_ref_norm_ratio)[ia];
      item["reference_norm_scale"] = (*paw_last_onsite_atom_ref_norm_scale)[ia];
      item["occupancy_reference_scale"] = (*paw_last_onsite_atom_occ_ref_scale)[ia];
      item["ebar_compensation_ha"] = (*paw_last_onsite_atom_ebar_compensation_ha)[ia];
      paw_onsite_per_atom_meta.append(item);
    }
    run_meta["paw_onsite_per_atom"] = paw_onsite_per_atom_meta;
    run_meta["paw_runtime_nuclear_ae_matrix_contraction_by_atom_ha"] =
        vec_to_pylist(*paw_last_runtime_nuclear_ae_matrix_contraction_by_atom);
    run_meta["paw_runtime_local_ps_base_matrix_contraction_by_atom_ha"] =
        vec_to_pylist(*paw_last_runtime_local_ps_base_matrix_contraction_by_atom);
    run_meta["paw_runtime_local_ps_comp_matrix_contraction_by_atom_ha"] =
        vec_to_pylist(*paw_last_runtime_local_ps_comp_matrix_contraction_by_atom);
    run_meta["paw_runtime_local_ps_total_matrix_contraction_by_atom_ha"] =
        vec_to_pylist(*paw_last_runtime_local_ps_total_matrix_contraction_by_atom);
    run_meta["paw_exact_hartree_elec_delta_total_ha"] = paw_exact_hartree_elec_delta_total_ha;
    run_meta["paw_exact_hartree_elec_base_delta_total_ha"] =
        paw_exact_hartree_elec_base_delta_total_ha;
    run_meta["paw_runtime_hartree_matrix_contraction_raw_total_ha"] =
        paw_runtime_hartree_matrix_contraction_raw_total_ha;
    run_meta["paw_runtime_hartree_matrix_contraction_with_ref_total_ha"] =
        paw_runtime_hartree_matrix_contraction_with_ref_total_ha;
    run_meta["paw_runtime_hartree_matrix_half_contraction_raw_total_ha"] =
        paw_runtime_hartree_matrix_half_contraction_raw_total_ha;
    run_meta["paw_runtime_hartree_matrix_half_contraction_with_ref_total_ha"] =
        paw_runtime_hartree_matrix_half_contraction_with_ref_total_ha;
    run_meta["paw_runtime_hartree_scalar_lambda_q_total_ha"] =
        paw_runtime_hartree_scalar_lambda_q_total_ha;
    run_meta["paw_runtime_nuclear_ae_matrix_contraction_total_ha"] =
        paw_runtime_nuclear_ae_matrix_contraction_total_ha;
    run_meta["paw_runtime_local_ps_base_matrix_contraction_total_ha"] =
        paw_runtime_local_ps_base_matrix_contraction_total_ha;
    run_meta["paw_runtime_local_ps_comp_matrix_contraction_total_ha"] =
        paw_runtime_local_ps_comp_matrix_contraction_total_ha;
    run_meta["paw_runtime_local_ps_total_matrix_contraction_total_ha"] =
        paw_runtime_local_ps_total_matrix_contraction_total_ha;
    run_meta["paw_runtime_hartree_matrix_available_atom_count"] =
        paw_runtime_hartree_matrix_available_atom_count;
    run_meta["paw_runtime_hartree_matrix_available_for_all_atoms"] =
        paw_runtime_hartree_matrix_available_atom_count == static_cast<int>(n_onsite_atoms);
    py::list paw_onsite_hamiltonian_update_history_meta;
    for (double value : scf.paw_onsite_hamiltonian_update_history_abs_max) {
      paw_onsite_hamiltonian_update_history_meta.append(value);
    }
    py::list paw_overlap_history_meta;
    for (double value : scf.paw_overlap_residual_history) {
      paw_overlap_history_meta.append(value);
    }
    py::list paw_overlap_norm_weighted_delta_history_meta;
    for (double value : scf.paw_overlap_snorm_weighted_delta_history) {
      paw_overlap_norm_weighted_delta_history_meta.append(value);
    }
    py::list paw_overlap_norm_max_abs_minus_one_history_meta;
    for (double value : scf.paw_overlap_snorm_max_abs_minus_one_history) {
      paw_overlap_norm_max_abs_minus_one_history_meta.append(value);
    }
    py::list paw_overlap_norm_s_minus_euclid_max_abs_history_meta;
    for (double value : scf.paw_overlap_snorm_minus_euclid_max_abs_history) {
      paw_overlap_norm_s_minus_euclid_max_abs_history_meta.append(value);
    }
    py::list paw_aug_history_meta;
    for (double value : scf.paw_rho_aug_integral_history) {
      paw_aug_history_meta.append(value);
    }
    py::list paw_onsite_hamiltonian_trace_runtime_history_meta;
    for (double value : *paw_last_dij_trace_runtime_history) {
      paw_onsite_hamiltonian_trace_runtime_history_meta.append(value);
    }
    py::list paw_onsite_hamiltonian_trace_delta_history_meta;
    for (double value : *paw_last_dij_trace_delta_history) {
      paw_onsite_hamiltonian_trace_delta_history_meta.append(value);
    }
    py::list paw_onsite_hamiltonian_frob_delta_history_meta;
    for (double value : *paw_last_dij_frob_delta_history) {
      paw_onsite_hamiltonian_frob_delta_history_meta.append(value);
    }
    py::list paw_onsite_hamiltonian_abs_max_delta_history_meta;
    for (double value : *paw_last_dij_abs_max_delta_history) {
      paw_onsite_hamiltonian_abs_max_delta_history_meta.append(value);
    }
    py::list paw_onsite_history_meta;
    for (double value : scf.paw_onsite_energy_history_ha) {
      paw_onsite_history_meta.append(value);
    }
    py::list paw_overlap_fallback_iters_meta;
    for (int iter : scf.paw_overlap_fallback_event_iterations) {
      paw_overlap_fallback_iters_meta.append(iter);
    }
    run_meta["paw_onsite_hamiltonian_update_history_abs_max"] = paw_onsite_hamiltonian_update_history_meta;
    run_meta["paw_overlap_residual_history"] = paw_overlap_history_meta;
    run_meta["paw_overlap_snorm_weighted_delta_history"] = paw_overlap_norm_weighted_delta_history_meta;
    run_meta["paw_overlap_snorm_max_abs_minus_one_history"] = paw_overlap_norm_max_abs_minus_one_history_meta;
    run_meta["paw_overlap_snorm_minus_euclid_max_abs_history"] =
        paw_overlap_norm_s_minus_euclid_max_abs_history_meta;
    run_meta["paw_rho_aug_integral_history"] = paw_aug_history_meta;
    run_meta["paw_onsite_hamiltonian_trace_runtime_history_ha"] = paw_onsite_hamiltonian_trace_runtime_history_meta;
    run_meta["paw_onsite_hamiltonian_trace_delta_history_ha"] = paw_onsite_hamiltonian_trace_delta_history_meta;
    run_meta["paw_onsite_hamiltonian_frob_delta_history_ha"] = paw_onsite_hamiltonian_frob_delta_history_meta;
    run_meta["paw_onsite_hamiltonian_abs_max_delta_history_ha"] = paw_onsite_hamiltonian_abs_max_delta_history_meta;
    py::list paw_onsite_hamiltonian_matrix_history_steps_meta;
    for (int value : *paw_onsite_hamiltonian_matrix_history_scf_steps) {
      paw_onsite_hamiltonian_matrix_history_steps_meta.append(value);
    }
    run_meta["paw_onsite_hamiltonian_matrix_history_scf_steps"] =
        paw_onsite_hamiltonian_matrix_history_steps_meta;
    run_meta["paw_onsite_hamiltonian_runtime_matrix_history_size"] =
        static_cast<int>(paw_onsite_hamiltonian_runtime_channels_by_atom_history->size());
    run_meta["paw_onsite_hamiltonian_integral_matrix_history_size"] =
        static_cast<int>(paw_onsite_hamiltonian_integral_channels_by_atom_history->size());
    run_meta["paw_onsite_hamiltonian_correction_matrix_history_size"] =
        static_cast<int>(paw_onsite_hamiltonian_correction_channels_by_atom_history->size());
    run_meta["paw_onsite_energy_history_ha"] = paw_onsite_history_meta;
    run_meta["paw_overlap_fallback_event_iterations"] = paw_overlap_fallback_iters_meta;
    run_meta["paw_compact_lm_mix_previous_history"] =
        matrix_vec_to_pylist(*paw_compact_lm_mix_previous_history);
    run_meta["paw_compact_lm_mix_current_history"] =
        matrix_vec_to_pylist(*paw_compact_lm_mix_current_history);
    run_meta["paw_compact_lm_mix_mixed_history"] =
        matrix_vec_to_pylist(*paw_compact_lm_mix_mixed_history);
    if (scf.stopped_after_hamiltonian_assembly) {
      run_meta["scf_truncated_before_diagonalization"] = true;

    py::dict output;
      output["status"] = "ok";
      output["fft_size"] = py::make_tuple(pw.fft_size[0], pw.fft_size[1], pw.fft_size[2]);
      output["fft_size_soft"] = py::make_tuple(
          pw.fft_size_soft[0], pw.fft_size_soft[1], pw.fft_size_soft[2]);
      output["fft_size_fine"] = py::make_tuple(
          pw.fft_size_fine[0], pw.fft_size_fine[1], pw.fft_size_fine[2]);
      output["converged_electronic"] = false;
      output["electronic_stop_reason"] = scf.stop_reason;
      output["scf_steps"] = scf.iterations;
      output["scf_truncated_before_diagonalization"] = true;

      if (!scf.v_eff_r.empty()) {
        py::list v_eff_r_list;
        for (double v_eff : scf.v_eff_r) {
          v_eff_r_list.append(v_eff);
        }
        output["v_eff_r"] = v_eff_r_list;
      }
      if (paw_mode && nonlocal_active) {
        auto matrix_to_pylist = [](const std::vector<std::vector<double>>& rows) {
          py::list out;
          for (const auto& row : rows) {
            py::list row_py;
            for (double value : row) {
              row_py.append(value);
            }
            out.append(row_py);
          }
          return out;
        };
        auto qij_from_species_targets = [&](std::size_t is) {
          if (is >= paw_qij_by_species.size()) {
            return std::vector<std::vector<double>>{};
          }
          return paw_qij_by_species[is];
        };
        auto expanded_projector_matrix_or_empty = [&](
            const std::vector<std::vector<double>>& matrix,
            std::size_t is,
            const char* context) {
          if (matrix.empty() || is >= paw_species_radial_data.size()) {
            return std::vector<std::vector<double>>{};
          }
          return expand_projector_matrix_to_channels(
              matrix,
              paw_species_radial_data[is],
              context);
        };

        py::dict paw_qij_by_element;
        py::dict paw_onsite_hamiltonian_ref_by_element;
        py::dict paw_onsite_hamiltonian_integral_by_element;
        py::dict paw_onsite_hamiltonian_correction_by_element;
        py::dict paw_onsite_hamiltonian_by_element;
        auto matrix_history_to_pylist =
            [&](const PawRuntimeMatrixHistory& history) {
              py::list history_py;
              for (std::size_t ih = 0; ih < history.size(); ++ih) {
                const auto& matrices_by_atom = history[ih];
                py::dict step_item;
                const int scf_step =
                    ih < paw_onsite_hamiltonian_matrix_history_scf_steps->size()
                        ? (*paw_onsite_hamiltonian_matrix_history_scf_steps)[ih]
                        : static_cast<int>(ih + 1);
                py::dict by_element;
                for (std::size_t is = 0; is < species_elements.size(); ++is) {
                  const py::str element_key(species_elements[is]);
                  py::list atom_entries;
                  for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
                    if (atom_species[ia] != static_cast<int>(is)
                        || ia >= matrices_by_atom.size()
                        || matrices_by_atom[ia].empty()) {
                      continue;
                    }
                    py::dict item;
                    item["atom_index"] = static_cast<int>(ia);
                    item["matrix"] = matrix_to_pylist(matrices_by_atom[ia]);
                    atom_entries.append(item);
                  }
                  if (atom_entries.size() > 0) {
                    by_element[element_key] = atom_entries;
                  }
                }
                if (by_element.size() == 0) {
                  continue;
                }
                step_item["scf_step"] = scf_step;
                step_item["by_element"] = by_element;
                history_py.append(step_item);
              }
              return history_py;
            };
        for (std::size_t is = 0; is < species_elements.size(); ++is) {
          const py::str element_key(species_elements[is]);
          py::list qij_atom_entries;
          py::list dij_ref_atom_entries;
          py::list dij_integral_atom_entries;
          py::list onsite_hamiltonian_correction_atom_entries;
          py::list dij_atom_entries;
          const auto qij_matrix = qij_from_species_targets(is);
          for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
            if (atom_species[ia] != static_cast<int>(is)) {
              continue;
            }
            py::dict qij_item;
            qij_item["atom_index"] = static_cast<int>(ia);
            qij_item["matrix"] = matrix_to_pylist(
                expanded_projector_matrix_or_empty(
                    qij_matrix,
                    is,
                    "output: Qij channel expansion"));
            qij_atom_entries.append(qij_item);

            py::dict dij_ref_item;
            dij_ref_item["atom_index"] = static_cast<int>(ia);
            if (is < paw_last_dij_ref_channels_by_species->size()
                && !(*paw_last_dij_ref_channels_by_species)[is].empty()) {
              dij_ref_item["matrix"] =
                  matrix_to_pylist((*paw_last_dij_ref_channels_by_species)[is]);
            } else if (is < paw_d0_by_species.size()) {
              dij_ref_item["matrix"] = matrix_to_pylist(
                  expanded_projector_matrix_or_empty(
                      paw_d0_by_species[is],
                      is,
                      "output: D0 channel expansion"));
            } else {
              dij_ref_item["matrix"] = py::list();
            }
            dij_ref_atom_entries.append(dij_ref_item);

            py::dict dij_integral_item;
            dij_integral_item["atom_index"] = static_cast<int>(ia);
            if (ia < paw_last_dij_integral_channels_by_atom->size()
                && !(*paw_last_dij_integral_channels_by_atom)[ia].empty()) {
              dij_integral_item["matrix"] =
                  matrix_to_pylist((*paw_last_dij_integral_channels_by_atom)[ia]);
            } else if (ia < paw_last_dij_integral_by_atom->size()
                && !(*paw_last_dij_integral_by_atom)[ia].empty()) {
              dij_integral_item["matrix"] = matrix_to_pylist(
                  expanded_projector_matrix_or_empty(
                      (*paw_last_dij_integral_by_atom)[ia],
                      is,
                      "output: Dij integral channel expansion"));
            } else if (is < paw_d0_by_species.size()) {
              const int nchan = static_cast<int>(
                  is < paw_species_radial_data.size()
                      ? paw_species_radial_data[is].channel_to_projector.size()
                      : paw_d0_by_species[is].size());
              dij_integral_item["matrix"] = matrix_to_pylist(
                  make_zero_square_matrix(nchan, "output: zero Dij integral"));
            } else {
              dij_integral_item["matrix"] = py::list();
            }
            dij_integral_atom_entries.append(dij_integral_item);

            py::dict onsite_hamiltonian_correction_item;
            onsite_hamiltonian_correction_item["atom_index"] = static_cast<int>(ia);
            if (ia < paw_last_onsite_hamiltonian_correction_channels_by_atom->size()
                && !(*paw_last_onsite_hamiltonian_correction_channels_by_atom)[ia].empty()) {
              onsite_hamiltonian_correction_item["matrix"] =
                  matrix_to_pylist((*paw_last_onsite_hamiltonian_correction_channels_by_atom)[ia]);
            } else if (is < paw_d0_by_species.size()) {
              const int nchan = static_cast<int>(
                  is < paw_species_radial_data.size()
                      ? paw_species_radial_data[is].channel_to_projector.size()
                      : paw_d0_by_species[is].size());
              onsite_hamiltonian_correction_item["matrix"] = matrix_to_pylist(
                  make_zero_square_matrix(nchan, "output: zero onsite Hamiltonian correction"));
            } else {
              onsite_hamiltonian_correction_item["matrix"] = py::list();
            }
            onsite_hamiltonian_correction_atom_entries.append(onsite_hamiltonian_correction_item);

            py::dict dij_item;
            dij_item["atom_index"] = static_cast<int>(ia);
            if (ia < paw_last_dij_runtime_channels_by_atom->size()
                && !(*paw_last_dij_runtime_channels_by_atom)[ia].empty()) {
              dij_item["matrix"] =
                  matrix_to_pylist((*paw_last_dij_runtime_channels_by_atom)[ia]);
            } else if (ia < paw_last_dij_runtime_by_atom->size()
                && !(*paw_last_dij_runtime_by_atom)[ia].empty()) {
              dij_item["matrix"] = matrix_to_pylist(
                  expanded_projector_matrix_or_empty(
                      (*paw_last_dij_runtime_by_atom)[ia],
                      is,
                      "output: Dij channel expansion"));
            } else if (is < paw_d0_by_species.size()) {
              dij_item["matrix"] = matrix_to_pylist(
                  expanded_projector_matrix_or_empty(
                      paw_d0_by_species[is],
                      is,
                      "output: D0 fallback channel expansion"));
            } else {
              dij_item["matrix"] = py::list();
            }
            dij_atom_entries.append(dij_item);
          }
          paw_qij_by_element[element_key] = qij_atom_entries;
          paw_onsite_hamiltonian_ref_by_element[element_key] = dij_ref_atom_entries;
          paw_onsite_hamiltonian_integral_by_element[element_key] = dij_integral_atom_entries;
          paw_onsite_hamiltonian_correction_by_element[element_key] = onsite_hamiltonian_correction_atom_entries;
          paw_onsite_hamiltonian_by_element[element_key] = dij_atom_entries;
        }
        output["paw_qij_by_element"] = paw_qij_by_element;
        output["paw_qij_partial_wave_l0_diagnostic_by_element"] =
            build_paw_qij_partial_wave_l0_diagnostics_by_element(
                paw_datasets,
                pseudos,
                paw_qij_potcar_by_species,
                species_elements);
        output["paw_onsite_hamiltonian_ref_by_element"] = paw_onsite_hamiltonian_ref_by_element;
        output["paw_onsite_hamiltonian_integral_by_element"] = paw_onsite_hamiltonian_integral_by_element;
        output["paw_onsite_hamiltonian_correction_by_element"] = paw_onsite_hamiltonian_correction_by_element;
        output["paw_onsite_hamiltonian_by_element"] = paw_onsite_hamiltonian_by_element;
        if (!paw_onsite_hamiltonian_runtime_channels_by_atom_history->empty()) {
          output["paw_onsite_hamiltonian_by_element_history"] =
              matrix_history_to_pylist(*paw_onsite_hamiltonian_runtime_channels_by_atom_history);
        }
        if (!paw_onsite_hamiltonian_integral_channels_by_atom_history->empty()) {
          output["paw_onsite_hamiltonian_integral_by_element_history"] =
              matrix_history_to_pylist(*paw_onsite_hamiltonian_integral_channels_by_atom_history);
        }
        if (!paw_onsite_hamiltonian_correction_channels_by_atom_history->empty()) {
          output["paw_onsite_hamiltonian_correction_by_element_history"] =
              matrix_history_to_pylist(*paw_onsite_hamiltonian_correction_channels_by_atom_history);
        }
      }
      if (return_density) {
        py::list rho_r_list;
        py::list rho_tilde_r_list;
        py::list rho_aug_r_list;
        for (double rho : scf.rho_r) {
          rho_r_list.append(rho);
        }
        for (double rho : scf.rho_tilde_r) {
          rho_tilde_r_list.append(rho);
        }
        for (double rho : scf.rho_aug_r) {
          rho_aug_r_list.append(rho);
        }
        output["rho_r"] = rho_r_list;
        output["rho_tilde_r"] = rho_tilde_r_list;
        output["rho_aug_r"] = rho_aug_r_list;
        if (ispin == 2) {
          py::list rho_up_list;
          py::list rho_dn_list;
          for (double rho : scf.rho_up_r) {
            rho_up_list.append(rho);
          }
          for (double rho : scf.rho_dn_r) {
            rho_dn_list.append(rho);
          }
          output["rho_up_r"] = rho_up_list;
          output["rho_dn_r"] = rho_dn_list;
        }
      }
      output["warnings"] = py::list();

      py::dict diagnostics;
      diagnostics["scf"] = py::dict(
          "steps"_a = scf.iterations,
          "converged"_a = false,
          "stop_reason"_a = scf.stop_reason,
          "truncated_before_diagonalization"_a = true,
          "algo"_a = algo,
          "eigensolver"_a = scf.eigensolver);
      diagnostics["ionic"] = py::dict("available"_a = false, "reason"_a = "mode_is_static");
      diagnostics["stress"] = py::dict("available"_a = false, "reason"_a = "truncated_before_diagonalization");
      diagnostics["errors"] = py::list();
      return make_result(output, diagnostics, run_meta);
    }
    const bool return_unconverged_static_step =
        !scf.converged
        && py::len(build_end_of_step_raw_spectrum_rows(scf, ispin)) > 0;
    if (!scf.converged && !return_unconverged_static_step) {
      std::ostringstream msg;
      if (scf.stop_reason == "timeout") {
        msg << "SCF timed out after " << scf.iterations
            << " iterations";
        if (scf_wall_time_limit_sec > 0.0) {
          msg << " (timeout_sec=" << scf_wall_time_limit_sec << ")";
        }
        return make_error_result(
            "TIMEOUT", "SCF", msg.str(), run_meta, "timeout", scf.iterations);
      }
      msg << "SCF not converged after " << scf.iterations
          << " iterations (residual_inf=" << scf.residual_inf << ")";
      return make_error_result(
          "SCF_NOT_CONVERGED", "SCF", msg.str(), run_meta, "nelm_reached_unconverged", scf.iterations);
    }

    bool gamma_only_forces = (parsed_kpoints.frac.size() == 1)
        && (std::abs(parsed_kpoints.frac[0][0]) < 1e-12)
        && (std::abs(parsed_kpoints.frac[0][1]) < 1e-12)
        && (std::abs(parsed_kpoints.frac[0][2]) < 1e-12);
    const bool paw_nonlocal_force_stress_disabled = false;

    const ModuleEnergyBuildContext energy_context{
        pseudos,
        atom_species,
        species_elements,
        scf_settings,
        lattice,
        paw_mode,
        paw_datasets,
        paw_options,
        ecut_ev,
        scf,
        ewald,
        smooth_density_terms,
        smooth_density_energy_components_available,
        smooth_pbe_xcenc_terms,
        ispin,
        ismear,
        paw_last_onsite_ae_kinetic_ha,
        paw_last_onsite_ps_kinetic_ha,
        paw_last_onsite_ae_hartree_ha,
        paw_last_onsite_ps_hartree_ha,
        paw_last_onsite_ae_xc_ha,
        paw_last_onsite_ps_xc_ha,
        paw_last_onsite_atom_ps_hartree_base_ha,
        paw_last_onsite_atom_hartree_comp_self_ha,
        paw_last_onsite_atom_hartree_comp_cross_ha,
        paw_last_onsite_atom_hartree_comp_total_ha,
        paw_last_onsite_atom_ps_hartree_comp_decomp_residual_ha,
        paw_last_onsite_atom_ae_nuclear_ha,
        paw_last_onsite_atom_ae_nuclear_ref_shift_ha,
        paw_last_onsite_atom_ps_local_potential_base_ha,
        paw_last_onsite_atom_ps_local_potential_comp_ha,
        paw_last_onsite_atom_ps_local_ref_shift_ha,
        paw_last_onsite_atom_ps_local_potential_ha,
        paw_last_onsite_atom_smooth_electro_ps_base_ha,
        paw_last_onsite_atom_smooth_electro_comp_ha,
        paw_last_onsite_atom_smooth_electro_ps_total_ha,
        paw_last_onsite_atom_smooth_electro_ae_ha,
        paw_last_onsite_atom_ebar_compensation_ha,
        paw_last_onsite_atom_comp_charge,
        paw_last_onsite_atom_comp_charge_minus_q,
        paw_last_runtime_hartree_ae_matrix_half_contraction_by_atom,
        paw_last_runtime_hartree_ps_matrix_half_contraction_by_atom,
        paw_last_runtime_hartree_delta_matrix_half_contraction_by_atom,
        paw_last_onsite_atom_hartree_core_shift_ae,
        paw_last_onsite_atom_hartree_core_shift_ps,
        paw_last_onsite_atom_xc_core_shift_ae,
        paw_last_onsite_atom_xc_core_shift_ps,
        paw_hamiltonian_outcar_dc_available,
        paw_hamiltonian_outcar_dc_terms};
    const ModuleEnergySummary energy_summary = build_module_energy_summary(energy_context);
    append_module_energy_run_meta(run_meta, energy_summary);
    const auto& species_counts = energy_summary.species_counts;
    const auto& atom_count_by_species = energy_summary.atom_count_by_species;
    const auto& e_psp_correction_ha = energy_summary.e_psp_correction_ha;
    const auto& e_paw_psp_correction_candidate_ha = energy_summary.e_paw_psp_correction_candidate_ha;
    const auto& paw_has_any_pscenc = energy_summary.paw_has_any_pscenc;
    const auto& e_paw_alpha_z_from_potcar_raw_ha = energy_summary.e_paw_alpha_z_from_potcar_raw_ha;
    const auto& e_paw_alpha_z_from_local_q0_raw_ha = energy_summary.e_paw_alpha_z_from_local_q0_raw_ha;
    const auto& paw_alpha_z_raw_source = energy_summary.paw_alpha_z_raw_source;
    const auto& e_paw_alpha_z_raw_ha = energy_summary.e_paw_alpha_z_raw_ha;
    const auto& e_paw_eatom_sum_raw_ha = energy_summary.e_paw_eatom_sum_raw_ha;
    const auto& e_paw_kinetic_error_sum_raw_ha = energy_summary.e_paw_kinetic_error_sum_raw_ha;
    const auto& e_paw_eatom_sum_corrected_ha = energy_summary.e_paw_eatom_sum_corrected_ha;
    const auto& e_paw_dexc_sum_raw_ha = energy_summary.e_paw_dexc_sum_raw_ha;
    const auto& e_paw_onsite_hartree_ps_base_total_ha = energy_summary.e_paw_onsite_hartree_ps_base_total_ha;
    const auto& e_paw_onsite_hartree_comp_self_total_ha = energy_summary.e_paw_onsite_hartree_comp_self_total_ha;
    const auto& e_paw_onsite_hartree_comp_cross_total_ha = energy_summary.e_paw_onsite_hartree_comp_cross_total_ha;
    const auto& e_paw_onsite_hartree_comp_total_ha = energy_summary.e_paw_onsite_hartree_comp_total_ha;
    const auto& e_paw_onsite_hartree_comp_decomp_residual_sum_ha = energy_summary.e_paw_onsite_hartree_comp_decomp_residual_sum_ha;
    const auto& e_paw_onsite_hartree_comp_decomp_residual_max_ha = energy_summary.e_paw_onsite_hartree_comp_decomp_residual_max_ha;
    const auto& e_paw_onsite_ae_nuclear_total_ha = energy_summary.e_paw_onsite_ae_nuclear_total_ha;
    const auto& e_paw_onsite_ae_nuclear_ref_shift_total_ha = energy_summary.e_paw_onsite_ae_nuclear_ref_shift_total_ha;
    const auto& e_paw_onsite_ps_local_potential_base_total_ha = energy_summary.e_paw_onsite_ps_local_potential_base_total_ha;
    const auto& e_paw_onsite_ps_local_potential_comp_total_ha = energy_summary.e_paw_onsite_ps_local_potential_comp_total_ha;
    const auto& e_paw_onsite_ps_local_ref_shift_total_ha = energy_summary.e_paw_onsite_ps_local_ref_shift_total_ha;
    const auto& e_paw_onsite_ps_local_potential_total_ha = energy_summary.e_paw_onsite_ps_local_potential_total_ha;
    const auto& e_paw_onsite_smooth_electro_ps_base_total_ha = energy_summary.e_paw_onsite_smooth_electro_ps_base_total_ha;
    const auto& e_paw_onsite_smooth_electro_comp_total_ha = energy_summary.e_paw_onsite_smooth_electro_comp_total_ha;
    const auto& e_paw_onsite_smooth_electro_ps_total_total_ha = energy_summary.e_paw_onsite_smooth_electro_ps_total_total_ha;
    const auto& e_paw_onsite_smooth_electro_ae_total_ha = energy_summary.e_paw_onsite_smooth_electro_ae_total_ha;
    const auto& e_paw_onsite_ebar_compensation_total_ha = energy_summary.e_paw_onsite_ebar_compensation_total_ha;
    const auto& e_paw_onsite_comp_charge_total = energy_summary.e_paw_onsite_comp_charge_total;
    const auto& e_paw_onsite_comp_charge_minus_q_total = energy_summary.e_paw_onsite_comp_charge_minus_q_total;
    const auto& e_paw_runtime_hartree_ae_matrix_half_contraction_total_ha = energy_summary.e_paw_runtime_hartree_ae_matrix_half_contraction_total_ha;
    const auto& e_paw_runtime_hartree_ps_matrix_half_contraction_total_ha = energy_summary.e_paw_runtime_hartree_ps_matrix_half_contraction_total_ha;
    const auto& e_paw_runtime_hartree_delta_matrix_half_contraction_total_ha = energy_summary.e_paw_runtime_hartree_delta_matrix_half_contraction_total_ha;
    const auto& e_paw_onsite_hartree_core_shift_ae_total_ha = energy_summary.e_paw_onsite_hartree_core_shift_ae_total_ha;
    const auto& e_paw_onsite_hartree_core_shift_ps_total_ha = energy_summary.e_paw_onsite_hartree_core_shift_ps_total_ha;
    const auto& e_paw_onsite_hartree_core_shift_delta_ha = energy_summary.e_paw_onsite_hartree_core_shift_delta_ha;
    const auto& e_paw_onsite_xc_core_shift_ae_total_ha = energy_summary.e_paw_onsite_xc_core_shift_ae_total_ha;
    const auto& e_paw_onsite_xc_core_shift_ps_total_ha = energy_summary.e_paw_onsite_xc_core_shift_ps_total_ha;
    const auto& e_paw_onsite_xc_core_shift_delta_ha = energy_summary.e_paw_onsite_xc_core_shift_delta_ha;
    const auto& e_paw_onsite_xc_core_shift_applied_ha = energy_summary.e_paw_onsite_xc_core_shift_applied_ha;
    const auto& e_paw_alpha_z_ha = energy_summary.e_paw_alpha_z_ha;
    const auto& e_paw_kinetic_error_shift_ha = energy_summary.e_paw_kinetic_error_shift_ha;
    const auto& e_paw_eatom_shift_ha = energy_summary.e_paw_eatom_shift_ha;
    const auto& e_paw_dexc_shift_ha = energy_summary.e_paw_dexc_shift_ha;
    const auto& e_paw_bookkeeping_correction_ha = energy_summary.e_paw_bookkeeping_correction_ha;
    const auto& e_vh_rho_ev = energy_summary.e_vh_rho_ev;
    const auto& e_vxc_rho_ha = energy_summary.e_vxc_rho_ha;
    const auto& e_denc_like_ev = energy_summary.e_denc_like_ev;
    const auto& e_xcenc_like_ha = energy_summary.e_xcenc_like_ha;
    const auto& e_vxc_rho_unshifted_ha = energy_summary.e_vxc_rho_unshifted_ha;
    const auto& e_xcenc_unshifted_like_ha = energy_summary.e_xcenc_unshifted_like_ha;
    const auto& e_hartree_smooth_ev = energy_summary.e_hartree_smooth_ev;
    const auto& e_vh_rho_smooth_ev = energy_summary.e_vh_rho_smooth_ev;
    const auto& e_xc_smooth_ha = energy_summary.e_xc_smooth_ha;
    const auto& e_vxc_rho_smooth_ha = energy_summary.e_vxc_rho_smooth_ha;
    const auto& e_denc_smooth_like_ev = energy_summary.e_denc_smooth_like_ev;
    const auto& e_xcenc_smooth_like_ha = energy_summary.e_xcenc_smooth_like_ha;
    const auto& e_denc_aug_delta_ev = energy_summary.e_denc_aug_delta_ev;
    const auto& e_xcenc_aug_delta_ha = energy_summary.e_xcenc_aug_delta_ha;
    const auto& e_paw_outcar_pscenc_like_ha = energy_summary.e_paw_outcar_pscenc_like_ha;
    const auto& e_paw_outcar_tewen_core_core_offset_ha = energy_summary.e_paw_outcar_tewen_core_core_offset_ha;
    const auto& e_paw_outcar_tewen_like_ha = energy_summary.e_paw_outcar_tewen_like_ha;
    const auto& e_paw_outcar_denc_like_ha = energy_summary.e_paw_outcar_denc_like_ha;
    const auto& e_paw_outcar_denc_smooth_like_ha = energy_summary.e_paw_outcar_denc_smooth_like_ha;
    const auto& e_paw_outcar_pscenc_residual_ha = energy_summary.e_paw_outcar_pscenc_residual_ha;
    const auto& e_paw_outcar_tewen_residual_ha = energy_summary.e_paw_outcar_tewen_residual_ha;
    const auto& e_paw_outcar_denc_residual_ha = energy_summary.e_paw_outcar_denc_residual_ha;
    const auto& e_paw_outcar_denc_smooth_residual_ha = energy_summary.e_paw_outcar_denc_smooth_residual_ha;
    const auto& e_paw_onsite_ae_total_ha = energy_summary.e_paw_onsite_ae_total_ha;
    const auto& e_paw_onsite_ps_total_ha = energy_summary.e_paw_onsite_ps_total_ha;
    const auto& e_paw_onsite_double_counting_delta_legacy_ha = energy_summary.e_paw_onsite_double_counting_delta_legacy_ha;
    const auto& e_paw_onsite_kinetic_delta_ha = energy_summary.e_paw_onsite_kinetic_delta_ha;
    const auto& e_paw_onsite_ae_hartree_elec_total_ha = energy_summary.e_paw_onsite_ae_hartree_elec_total_ha;
    const auto& e_paw_onsite_ps_hartree_elec_total_ha = energy_summary.e_paw_onsite_ps_hartree_elec_total_ha;
    const auto& e_paw_onsite_hartree_elec_delta_ha = energy_summary.e_paw_onsite_hartree_elec_delta_ha;
    const auto& e_paw_onsite_xc_delta_ha = energy_summary.e_paw_onsite_xc_delta_ha;
    const auto& e_paw_onsite_double_counting_delta_ha = energy_summary.e_paw_onsite_double_counting_delta_ha;
    const auto& paw_runtime_onsite_terms_available = energy_summary.paw_runtime_onsite_terms_available;
    const auto& e_paw_runtime_occupancy_dc_terms = energy_summary.e_paw_runtime_occupancy_dc_terms;
    const auto& e_paw_outcar_dc_left_computed_ha = energy_summary.e_paw_outcar_dc_left_computed_ha;
    const auto& e_paw_outcar_dc_right_computed_ha = energy_summary.e_paw_outcar_dc_right_computed_ha;
    const auto& e_paw_outcar_dc_total_computed_ha = energy_summary.e_paw_outcar_dc_total_computed_ha;
    const auto& e_paw_outcar_dc_source = energy_summary.e_paw_outcar_dc_source;
    const auto& e_smooth_pbe_xcenc_ha = energy_summary.e_smooth_pbe_xcenc_ha;
    const auto& paw_outcar_xcenc_selection = energy_summary.paw_outcar_xcenc_selection;
    const auto& e_paw_outcar_xcenc_base_ha = energy_summary.e_paw_outcar_xcenc_base_ha;
    const auto& e_paw_outcar_xcenc_like_ha = energy_summary.e_paw_outcar_xcenc_like_ha;
    const auto& e_paw_outcar_paw_dc_like_ha = energy_summary.e_paw_outcar_paw_dc_like_ha;
    const auto& e_paw_onsite_nuclear_local_delta_ha = energy_summary.e_paw_onsite_nuclear_local_delta_ha;
    const auto& e_paw_onsite_nuclear_local_embedded_delta_ha = energy_summary.e_paw_onsite_nuclear_local_embedded_delta_ha;
    const auto& e_paw_onsite_correction_runtime_legacy_ha = energy_summary.e_paw_onsite_correction_runtime_legacy_ha;
    const auto& e_paw_onsite_correction_raw_ha = energy_summary.e_paw_onsite_correction_raw_ha;
    const auto& e_paw_onsite_correction_ha = energy_summary.e_paw_onsite_correction_ha;
    const auto& e_paw_onsite_channel_reconstruct_ha = energy_summary.e_paw_onsite_channel_reconstruct_ha;
    const auto& e_paw_onsite_channel_reconstruct_residual_ha = energy_summary.e_paw_onsite_channel_reconstruct_residual_ha;
    const auto& e_paw_onsite_hartree_split_residual_ha = energy_summary.e_paw_onsite_hartree_split_residual_ha;
    const auto& e_paw_onsite_e1_delta_from_split_ha = energy_summary.e_paw_onsite_e1_delta_from_split_ha;
    const auto& e_paw_onsite_e1_delta_runtime_raw_ha = energy_summary.e_paw_onsite_e1_delta_runtime_raw_ha;
    const auto& e_paw_onsite_e1_delta_closure_abs_ha = energy_summary.e_paw_onsite_e1_delta_closure_abs_ha;
    const auto& e_paw_onsite_minus_eatom_raw_ha = energy_summary.e_paw_onsite_minus_eatom_raw_ha;
    const auto& e_paw_onsite_minus_eatom_applied_ha = energy_summary.e_paw_onsite_minus_eatom_applied_ha;
    const auto& e_paw_onsite_plus_alpha_z_ha = energy_summary.e_paw_onsite_plus_alpha_z_ha;
    const auto& e_paw_eatom_sum_raw_ev = energy_summary.e_paw_eatom_sum_raw_ev;
    const auto& e_paw_kinetic_error_sum_raw_ev = energy_summary.e_paw_kinetic_error_sum_raw_ev;
    const auto& e_paw_eatom_sum_corrected_ev = energy_summary.e_paw_eatom_sum_corrected_ev;
    const auto& e_paw_onsite_double_counting_delta_ev = energy_summary.e_paw_onsite_double_counting_delta_ev;
    const auto& e_paw_onsite_ps_total_ev = energy_summary.e_paw_onsite_ps_total_ev;
    const auto& e_paw_onsite_ae_total_ev = energy_summary.e_paw_onsite_ae_total_ev;
    const auto& e_paw_outcar_xcenc_residual_ha = energy_summary.e_paw_outcar_xcenc_residual_ha;
    const auto& e_paw_outcar_paw_dc_residual_ha = energy_summary.e_paw_outcar_paw_dc_residual_ha;
    const auto& n_atoms_total = energy_summary.n_atoms_total;
    const auto& inv_atoms_total = energy_summary.inv_atoms_total;
    const auto& e_paw_onsite_per_atom_ha = energy_summary.e_paw_onsite_per_atom_ha;
    const auto& e_paw_eatom_sum_raw_per_atom_ha = energy_summary.e_paw_eatom_sum_raw_per_atom_ha;
    const auto& e_paw_kinetic_error_sum_raw_per_atom_ha = energy_summary.e_paw_kinetic_error_sum_raw_per_atom_ha;
    const auto& e_paw_eatom_sum_corrected_per_atom_ha = energy_summary.e_paw_eatom_sum_corrected_per_atom_ha;
    const auto& e_paw_onsite_minus_eatom_raw_per_atom_ha = energy_summary.e_paw_onsite_minus_eatom_raw_per_atom_ha;
    const auto& vasp_alpha_z_term_ha = energy_summary.vasp_alpha_z_term_ha;
    const auto& vasp_ewald_term_ha = energy_summary.vasp_ewald_term_ha;
    const auto& vasp_hartree_denc_term_ha = energy_summary.vasp_hartree_denc_term_ha;
    const auto& vasp_xcenc_term_ha = energy_summary.vasp_xcenc_term_ha;
    const auto& vasp_paw_dc_term_ha = energy_summary.vasp_paw_dc_term_ha;
    const auto& energy_total_outcar_terms_ha = energy_summary.energy_total_outcar_terms_ha;
    const auto& energy_total_density_path_ha = energy_summary.energy_total_density_path_ha;
    const auto& energy_total_band_dc_path_ha = energy_summary.energy_total_band_dc_path_ha;
    const auto& use_vasp_eigenvalue_free_energy_assembly = energy_summary.use_vasp_eigenvalue_free_energy_assembly;
    const auto& energy_total_path1_ha = energy_summary.energy_total_path1_ha;
    const auto& energy_total_path2_ha = energy_summary.energy_total_path2_ha;
    const auto& energy_total_free_ha = energy_summary.energy_total_free_ha;
    const auto& energy_total_components_sum_ha = energy_summary.energy_total_components_sum_ha;
    const auto& energy_component_sum_diff_ha = energy_summary.energy_component_sum_diff_ha;
    const auto& energy_closure_diff_ha = energy_summary.energy_closure_diff_ha;
    const auto& sigma0_entropy_divisor = energy_summary.sigma0_entropy_divisor;
    const auto& energy_sigma0_ha = energy_summary.energy_sigma0_ha;
    const auto& energy_total_ev = energy_summary.energy_total_ev;
    const auto& energy_free_ev = energy_summary.energy_free_ev;
    const auto& energy_sigma0_ev = energy_summary.energy_sigma0_ev;
    if (paw_options.energy_probe_only) {
      run_meta["energy_probe_only"] = true;
      py::dict probe_output;
      probe_output["status"] = "ok";
      probe_output["energy_no_entropy_ev"] = energy_total_ev;
      probe_output["energy_sigma0_ev"] = energy_sigma0_ev;
      probe_output["energy_components_ha"] = py::dict(
          "e_total_path1"_a = energy_total_path1_ha,
          "e_total_free"_a = energy_total_free_ha,
          "e_paw_bookkeeping_correction"_a = e_paw_bookkeeping_correction_ha,
          "e_paw_onsite_correction"_a = e_paw_onsite_correction_ha);
      py::dict probe_diagnostics;
      probe_diagnostics["scf"] = py::dict(
          "steps"_a = scf.iterations,
          "converged"_a = true,
          "stop_reason"_a = scf.stop_reason,
          "residual_inf"_a = scf.residual_inf,
          "delta_e_ha"_a = scf.delta_e_ha,
          "energy_converged"_a = scf.energy_converged,
          "density_converged"_a = scf.density_converged);
      probe_diagnostics["ionic"] = py::dict("available"_a = false, "reason"_a = "energy_probe_only");
      probe_diagnostics["stress"] = py::dict("available"_a = false, "reason"_a = "energy_probe_only");
      probe_diagnostics["errors"] = py::list();
      return make_result(probe_output, probe_diagnostics, run_meta);
    }
    const int atom_count = static_cast<int>(atom_frac_positions.size());
    const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
    const double dv = lattice.volume / static_cast<double>(n_grid);
    const auto [rho_min_it, rho_max_it] = std::minmax_element(scf.rho_r.begin(), scf.rho_r.end());
    double electron_count_final = 0.0;
    for (double rho : scf.rho_r) {
      electron_count_final += rho * dv;
    }

    PawForceStressRuntimePolicy force_stress_policy;
    force_stress_policy.paw_force_fd_on_overlap_fallback =
        paw_options.paw_force_fd_on_overlap_fallback;
    force_stress_policy.paw_force_fd_projector_overlap_threshold =
        paw_options.paw_force_fd_projector_overlap_threshold;
    force_stress_policy.force_fd_local_only_protection_mode =
        paw_options.force_fd_local_only_protection_mode;

    const PawForceEvaluationData force_data = compute_paw_force_evaluation_data(
        lattice,
        pw,
        pseudos,
        atom_species,
        atom_frac_positions,
        h_nonlocal_caches,
        scf,
        scf_settings,
        parsed_kpoints,
        ewald,
        force_stress_policy,
        ispin,
        paw_mode,
        nonlocal_active,
        use_nonlocal,
        compute_stress,
        gamma_only_forces,
        ecut_ha);
    const auto& forces_total_ha_per_bohr = force_data.forces_total_ha_per_bohr;
    const auto& stress_nl_ha_per_bohr3 = force_data.stress_nl_ha_per_bohr3;
    const bool stress_nl_available = force_data.stress_nl_available;
    const bool paw_force_fd_guard_by_overlap = force_data.paw_force_fd_guard_by_overlap;
    const bool paw_force_fd_guard_by_overlap_fallback = force_data.paw_force_fd_guard_by_overlap_fallback;
    const bool paw_force_fd_guard_triggered = force_data.paw_force_fd_guard_triggered;
    const bool force_fd_fallback_used = force_data.force_fd_fallback_used;
    const bool force_fd_use_nonlocal = force_data.force_fd_use_nonlocal;
    const int n_fd_tasks_force = force_data.n_fd_tasks_force;
    const double wall_fd_force_s = force_data.wall_fd_force_s;

    py::list forces_ev_per_a;
    for (const auto& force : forces_total_ha_per_bohr) {
      py::list force_vec;
      force_vec.append(force[0] * FORCE_HA_PER_BOHR_TO_EV_PER_ANG);
      force_vec.append(force[1] * FORCE_HA_PER_BOHR_TO_EV_PER_ANG);
      force_vec.append(force[2] * FORCE_HA_PER_BOHR_TO_EV_PER_ANG);
      forces_ev_per_a.append(force_vec);
    }

    auto evaluate_total_path1_stress_probe = [&](const materialdft::Mat3d& strained_r_bohr) {
      materialdft::Mat3d strained_r_ang{};
      for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
          strained_r_ang[col][row] = strained_r_bohr[col][row] * materialdft::BOHR_TO_ANG;
        }
      }

      py::dict probe_request = py::dict(request);
      probe_request["mode"] = py::str("static");
      py::dict probe_input = require_dict(probe_request, "input", "request");
      py::dict probe_settings = require_dict(probe_input, "settings", "request.input");
      py::dict probe_structure = require_dict(probe_input, "structure", "request.input");
      py::dict probe_runtime_policy =
          (probe_request.contains("runtime_policy") && py::isinstance<py::dict>(probe_request["runtime_policy"]))
              ? py::cast<py::dict>(probe_request["runtime_policy"])
              : py::dict();
      probe_settings["compute_stress"] = false;
      probe_settings["encut_ev"] = ecut_ev;
      probe_structure["lattice"] = lattice_ang_to_py_rows(strained_r_ang);
      probe_runtime_policy["energy_probe_only"] = true;
      probe_input["settings"] = probe_settings;
      probe_input["structure"] = probe_structure;
      probe_request["input"] = probe_input;
      probe_request["runtime_policy"] = probe_runtime_policy;

      const py::dict probe_result = execute_case(probe_request);
      const py::dict probe_output = require_dict(probe_result, "output", "stress_total_path1_probe");
      if (!probe_output.contains("status")
          || py::cast<std::string>(probe_output["status"]) != "ok") {
        std::ostringstream oss;
        oss << "stress_total_path1_probe failed for ENCUT=" << ecut_ev << " eV";
        if (probe_output.contains("message")) {
          oss << ": " << py::cast<std::string>(probe_output["message"]);
        }
        throw std::runtime_error(oss.str());
      }
      const py::dict probe_energy =
          require_dict(probe_output, "energy_components_ha", "stress_total_path1_probe.output");
      if (!probe_energy.contains("e_total_path1")) {
        throw std::runtime_error(
            "stress_total_path1_probe.output.energy_components_ha.e_total_path1 is required");
      }
      return py::cast<double>(probe_energy["e_total_path1"]);
    };
    const PawStressDriverResult stress_driver = compute_paw_stress_driver(
        lattice,
        pseudos,
        atom_species,
        atom_frac_positions,
        parsed_kpoints,
        scf_settings,
        force_stress_policy,
        stress_nl_ha_per_bohr3,
        ecut_ha,
        pstress_kbar,
        paw_mode,
        nonlocal_active,
        gamma_only_forces,
        compute_stress,
        evaluate_total_path1_stress_probe);
    const StressBreakdown stress_breakdown = stress_driver.stress_breakdown;
    const materialdft::Mat3d stress_nl_analytic_ha_per_bohr3 =
        stress_driver.stress_nl_analytic_ha_per_bohr3;
    const materialdft::Mat3d pstress_offset_ha_per_bohr3 =
        stress_driver.pstress_offset_ha_per_bohr3;
    const bool paw_stress_fd_nonlocal_disabled = stress_driver.paw_stress_fd_nonlocal_disabled;
    const bool stress_fd_use_nonlocal = stress_driver.stress_fd_use_nonlocal;
    const bool paw_stress_fd_pulay_disabled = stress_driver.paw_stress_fd_pulay_disabled;
    const bool stress_fd_use_pulay = stress_driver.stress_fd_use_pulay;
    const bool paw_stress_fd_callbacks_cleared = stress_driver.paw_stress_fd_callbacks_cleared;
    const bool paw_stress_total_full_energy_override_applied =
        stress_driver.paw_stress_total_full_energy_override_applied;
    const int n_fd_tasks_stress = stress_driver.n_fd_tasks_stress;
    const double wall_fd_stress_s = stress_driver.wall_fd_stress_s;
    const bool stress_available = stress_driver.stress_available;
    auto record_stress_run_meta = [&]() {
      run_meta["paw_stress_fd_nonlocal_disabled"] = paw_stress_fd_nonlocal_disabled;
      run_meta["stress_fd_use_nonlocal"] = stress_fd_use_nonlocal;
      run_meta["paw_stress_fd_pulay_disabled"] = paw_stress_fd_pulay_disabled;
      run_meta["stress_fd_use_pulay"] = stress_fd_use_pulay;
      run_meta["paw_stress_fd_callbacks_cleared"] = paw_stress_fd_callbacks_cleared;
      run_meta["paw_stress_total_full_energy_override_applied"] =
          paw_stress_total_full_energy_override_applied;
      run_meta["wall_fd_stress_s"] = wall_fd_stress_s;
      run_meta["n_fd_tasks_stress"] = n_fd_tasks_stress;
      run_meta["stress_available"] = stress_available;
      if (!stress_driver.stress_failure_reason.empty()) {
        run_meta["stress_failure_reason"] = stress_driver.stress_failure_reason;
      }
      if (!stress_driver.stress_path1_disabled_reason.empty()) {
        run_meta["paw_stress_path1_disabled_reason"] =
            stress_driver.stress_path1_disabled_reason;
      }
    };
    record_stress_run_meta();
    if (compute_stress && !stress_available) {
      std::ostringstream msg;
      msg << "cpp_core stress calculation failed";
      if (!stress_driver.stress_failure_reason.empty()) {
        msg << ": " << stress_driver.stress_failure_reason;
      }
      py::dict diagnostics;
      diagnostics["scf"] = py::dict(
          "steps"_a = scf.iterations,
          "converged"_a = scf.converged,
          "stop_reason"_a = scf.stop_reason,
          "residual_inf"_a = scf.residual_inf);
      diagnostics["ionic"] = py::dict("available"_a = false, "reason"_a = "mode_is_static");
      diagnostics["stress"] = py::dict(
          "available"_a = false,
          "reason"_a = "stress_fd_failed",
          "message"_a = stress_driver.stress_failure_reason);
      py::list errors;
      errors.append(py::dict(
          "type"_a = "RUNTIME_ERROR",
          "stage"_a = "POSTPROCESS",
          "message"_a = msg.str()));
      diagnostics["errors"] = errors;
      return make_result(
          make_error_output("RUNTIME_ERROR", "POSTPROCESS", msg.str()),
          diagnostics,
          run_meta);
    }

    const double rho_min_value = *rho_min_it;
    const double rho_max_value = *rho_max_it;
    const ModuleStaticOutputContext output_context{
        pw,
        scf,
        return_unconverged_static_step,
        energy_summary,
        atom_count,
        ispin,
        ismear,
        smearing_sigma_ha,
        parsed_kpoints,
        forces_ev_per_a,
        ewald,
        paw_mode,
        nonlocal_active,
        paw_datasets,
        species_elements,
        atom_frac_positions,
        atom_species,
        pseudos,
        paw_species_radial_data,
        paw_qij_by_species,
        paw_d0_by_species,
        paw_qij_potcar_by_species,
        paw_last_dij_ref_channels_by_species,
        paw_last_dij_integral_channels_by_atom,
        paw_last_onsite_hamiltonian_correction_channels_by_atom,
        paw_last_dij_runtime_channels_by_atom,
        paw_last_dij_integral_by_atom,
        paw_last_dij_runtime_by_atom,
        paw_onsite_hamiltonian_matrix_history_scf_steps,
        paw_onsite_hamiltonian_runtime_channels_by_atom_history,
        paw_onsite_hamiltonian_integral_channels_by_atom_history,
        paw_onsite_hamiltonian_correction_channels_by_atom_history,
        return_density,
        initial_rho_soft_r,
        rho_core_frozen_r,
        stress_available,
        stress_breakdown,
        stress_nl_analytic_ha_per_bohr3,
        pstress_offset_ha_per_bohr3,
        gamma_only_forces,
        paw_nonlocal_force_stress_disabled,
        paw_stress_fd_nonlocal_disabled,
        paw_stress_fd_pulay_disabled,
        paw_stress_fd_callbacks_cleared,
        paw_stress_total_full_energy_override_applied,
        force_fd_fallback_used,
        paw_force_fd_guard_triggered,
        compute_stress,
        paw_options,
        smooth_density_energy_components_available,
        electron_count_final,
        algo,
        rho_min_value,
        rho_max_value,
        paw_last_dij_trace_d0_total,
        paw_last_dij_trace_runtime_total,
        paw_last_dij_trace_delta_total,
        paw_last_dij_frob_d0_total,
        paw_last_dij_frob_runtime_total,
        paw_last_dij_frob_delta_total,
        paw_last_dij_abs_max_runtime,
        paw_last_dij_abs_max_delta,
        paw_last_dij_trace_d0_by_species,
        paw_last_dij_trace_runtime_by_species,
        paw_last_dij_trace_delta_by_species,
        paw_last_dij_frob_delta_by_species,
        paw_last_dij_trace_runtime_history,
        paw_last_dij_trace_delta_history,
        paw_last_dij_frob_delta_history,
        paw_last_dij_abs_max_delta_history,
        paw_last_onsite_ae_kinetic_ha,
        paw_last_onsite_ps_kinetic_ha,
        paw_last_onsite_ae_hartree_ha,
        paw_last_onsite_ps_hartree_ha,
        paw_last_onsite_ae_xc_ha,
        paw_last_onsite_ps_xc_ha,
        paw_last_onsite_atom_rho_trace,
        paw_last_onsite_atom_rho_trace_with_ref,
        paw_last_onsite_atom_q_contract_raw,
        paw_last_onsite_atom_q_contract_total,
        paw_exact_hartree_elec_delta_total_ha,
        paw_exact_hartree_elec_base_delta_total_ha,
        paw_runtime_hartree_matrix_contraction_raw_total_ha,
        paw_runtime_hartree_matrix_contraction_with_ref_total_ha,
        paw_runtime_hartree_matrix_half_contraction_raw_total_ha,
        paw_runtime_hartree_matrix_half_contraction_with_ref_total_ha,
        paw_runtime_hartree_scalar_lambda_q_total_ha,
        paw_runtime_nuclear_ae_matrix_contraction_total_ha,
        paw_runtime_local_ps_base_matrix_contraction_total_ha,
        paw_runtime_local_ps_comp_matrix_contraction_total_ha,
        paw_runtime_local_ps_total_matrix_contraction_total_ha,
        paw_runtime_hartree_matrix_available_atom_count,
        n_onsite_atoms,
        paw_last_atom_veff_stddev,
        paw_last_aug_matrix_charge,
        paw_last_aug_profile_charge,
        paw_last_aug_charge_closure_abs,
        paw_last_one_center_symmetry_operation_count,
        paw_last_one_center_symmetry_max_delta,
        stress_fd_use_pulay,
        pstress_kbar,
        stress_nl_available};
    const ModuleStaticOutputPayload output_payload = build_module_static_output_payload(output_context);
    py::dict output = output_payload.output;
    py::dict diagnostics = output_payload.diagnostics;
    std::vector<double> oszicar_free_energy_history_ha;
    const std::size_t oszicar_steps = std::min(
        scf.e_band_raw_history_ha.size(),
        scf.entropy_history_ha.size());
    oszicar_free_energy_history_ha.reserve(oszicar_steps);
    auto history_value = [](const std::vector<double>& values, std::size_t index, double fallback) {
      if (values.empty()) {
        return fallback;
      }
      const std::size_t safe_index = std::min(index, values.size() - 1);
      const double value = values[safe_index];
      return std::isfinite(value) ? value : fallback;
    };
    auto append_outcar_energy_row = [](
        py::list& rows,
        int scf_step,
        double free_energy_ha,
        double no_entropy_ha,
        double sigma0_ha,
        double eentro_ha,
        double ebands_ha,
        double pscenc_ha,
        double tewen_ha,
        double denc_ha,
        double xcenc_ha,
        double paw_dc_left_ha,
        double paw_dc_right_ha,
        double eatom_ha) {
      const double paw_dc_total_ha = paw_dc_left_ha + paw_dc_right_ha;
      rows.append(py::dict(
          "scf_step"_a = scf_step,
          "energy_free_ev"_a = free_energy_ha * materialdft::HA_TO_EV,
          "energy_no_entropy_ev"_a = no_entropy_ha * materialdft::HA_TO_EV,
          "energy_sigma0_ev"_a = sigma0_ha * materialdft::HA_TO_EV,
          "entropy_t_s_eentro_ev"_a = -eentro_ha * materialdft::HA_TO_EV,
          "eigenvalues_ebands_ev"_a = ebands_ha * materialdft::HA_TO_EV,
          "vasp_energy_terms_ev"_a = py::dict(
              "source"_a = "scf_iteration_history",
              "alpha_z_pscenc"_a = pscenc_ha * materialdft::HA_TO_EV,
              "ewald_tewen"_a = tewen_ha * materialdft::HA_TO_EV,
              "hartree_denc"_a = denc_ha * materialdft::HA_TO_EV,
              "exchange_exhf"_a = 0.0,
              "xcenc"_a = xcenc_ha * materialdft::HA_TO_EV,
              "paw_double_counting_left"_a = paw_dc_left_ha * materialdft::HA_TO_EV,
              "paw_double_counting_right"_a = paw_dc_right_ha * materialdft::HA_TO_EV,
              "paw_double_counting_total"_a = paw_dc_total_ha * materialdft::HA_TO_EV,
              "entropy_t_s_eentro"_a = -eentro_ha * materialdft::HA_TO_EV,
              "eigenvalues_ebands"_a = ebands_ha * materialdft::HA_TO_EV,
              "atomic_energy_eatom"_a = eatom_ha * materialdft::HA_TO_EV,
              "solvation_ediel_sol"_a = 0.0,
              "free_energy_toten"_a = free_energy_ha * materialdft::HA_TO_EV,
              "energy_without_entropy"_a = no_entropy_ha * materialdft::HA_TO_EV,
              "energy_sigma0"_a = sigma0_ha * materialdft::HA_TO_EV)));
    };
    auto paw_dc_history_index = [&](std::size_t scf_index) {
      if (paw_hamiltonian_outcar_dc_left_history->empty()) {
        return static_cast<std::size_t>(0);
      }
      const int delay_steps = std::max(0, scf.nelmdl_delay_steps_requested);
      std::size_t mapped = scf_index;
      if (delay_steps > 0) {
        mapped = scf_index < static_cast<std::size_t>(delay_steps)
            ? 0
            : scf_index - static_cast<std::size_t>(delay_steps) + 1;
      }
      return std::min(mapped, paw_hamiltonian_outcar_dc_left_history->size() - 1);
    };
    py::list outcar_energy_rows_ev;
    for (std::size_t i = 0; i < oszicar_steps; ++i) {
      const double e_denc_history_ha =
          history_value(scf.e_hartree_history_ha, i, scf.e_hartree_ha)
          - history_value(scf.e_vh_rho_history_ha, i, scf.e_vh_rho_ha);
      const double e_vxc_unshifted_history_ha =
          history_value(scf.e_vxc_rho_history_ha, i, scf.e_vxc_rho_ha)
          + history_value(scf.e_band_xc_shift_history_ha, i, scf.e_band_xc_shift_ha)
              * history_value(
                  scf.e_band_occupied_electron_sum_history,
                  i,
                  scf.e_band_occupied_electron_sum);
      double e_xcenc_history_ha =
          history_value(scf.e_xc_history_ha, i, scf.e_xc_ha) - e_vxc_unshifted_history_ha;
      if (smooth_pbe_xcenc_supported
          && i < scf.rho_total_input_history.size()
          && scf.rho_total_input_history[i].size() == n_grid_fft_size) {
        e_xcenc_history_ha = materialdft::smooth_pbe_xcenc_unpolarized(
            pw,
            scf.rho_total_input_history[i],
            scf_settings_effective.rho_core_r,
            "module OUTCAR row smooth PBE XCENC")
            .total_ha;
      }
      double e_paw_dc_history_ha = 0.0;
      double e_paw_dc_left_history_ha = 0.0;
      double e_paw_dc_right_history_ha = 0.0;
      if (!paw_hamiltonian_outcar_dc_left_history->empty()
          && !paw_hamiltonian_outcar_dc_right_history->empty()) {
        const std::size_t dc_index = paw_dc_history_index(i);
        e_paw_dc_left_history_ha =
            history_value(*paw_hamiltonian_outcar_dc_left_history, dc_index, 0.0);
        e_paw_dc_right_history_ha =
            history_value(*paw_hamiltonian_outcar_dc_right_history, dc_index, 0.0);
        e_paw_dc_history_ha = e_paw_dc_left_history_ha + e_paw_dc_right_history_ha;
      }
      const double oszicar_total_no_entropy_ha =
          scf.e_band_raw_history_ha[i]
          + vasp_alpha_z_term_ha
          + vasp_ewald_term_ha
          + e_denc_history_ha
          + e_xcenc_history_ha
          + e_paw_dc_history_ha
          + e_paw_eatom_shift_ha;
      oszicar_free_energy_history_ha.push_back(
          oszicar_total_no_entropy_ha - scf.entropy_history_ha[i]);
      const double outcar_sigma0_ha =
          (ismear == -1 || ismear >= 0)
              ? oszicar_free_energy_history_ha.back() + scf.entropy_history_ha[i] / sigma0_entropy_divisor
              : oszicar_total_no_entropy_ha;
      append_outcar_energy_row(
          outcar_energy_rows_ev,
          static_cast<int>(i + 1),
          oszicar_free_energy_history_ha.back(),
          oszicar_total_no_entropy_ha,
          outcar_sigma0_ha,
          scf.entropy_history_ha[i],
          scf.e_band_raw_history_ha[i],
          vasp_alpha_z_term_ha,
          vasp_ewald_term_ha,
          e_denc_history_ha,
          e_xcenc_history_ha,
          e_paw_dc_left_history_ha,
          e_paw_dc_right_history_ha,
          e_paw_eatom_shift_ha);
    }
    diagnostics["scf"].cast<py::dict>()["outcar_energy_rows_ev"] = outcar_energy_rows_ev;
    const OszicarWriteResult oszicar_write = maybe_finalize_oszicar_from_scf(
        scf,
        oszicar_free_energy_history_ha,
        energy_total_free_ha,
        energy_sigma0_ha,
        -scf.e_entropy_ha);
    run_meta["oszicar_write_attempted"] = oszicar_write.attempted;
    run_meta["oszicar_written"] = oszicar_write.written;
    if (!oszicar_write.path.empty()) {
      run_meta["oszicar_path"] = oszicar_write.path;
    }
    if (!oszicar_write.error.empty()) {
      run_meta["oszicar_write_error"] = oszicar_write.error;
    }

    int n_projectors_total = 0;
    py::dict n_projectors_by_species;
    for (std::size_t is = 0; is < species_elements.size(); ++is) {
      const int nproj = pseudos[is].n_projectors;
      n_projectors_total += nproj;
      n_projectors_by_species[py::str(species_elements[is])] = nproj;
    }
    int lmdim_total = 0;
    for (const auto& pseudo : pseudos) {
      for (int l_value : pseudo.projector_l) {
        lmdim_total += 2 * l_value + 1;
      }
    }

    run_meta["model"] = "kpoint_local_plus_nonlocal_multi_species";
    run_meta["n_atoms"] = atom_count;
    run_meta["n_pw"] = pw.n_pw;
    run_meta["n_grid"] = n_grid;
    run_meta["xc_used"] = scf.xc_used;
    run_meta["xc_functional"] = scf.xc_functional;
    run_meta["nonlocal_active"] = nonlocal_active;
    run_meta["n_projectors"] = n_projectors_total;
    run_meta["n_projectors_by_species"] = n_projectors_by_species;
    run_meta["ldim"] = n_projectors_total;
    if (!run_meta.contains("lmdim")) {
      run_meta["lmdim"] = lmdim_total;
    }
    if (!run_meta.contains("irmax")) {
      run_meta["irmax"] = 1;
    }
    if (run_meta.contains("fft_size_soft")) {
      const double a0 = vec3_norm(materialdft::Vec3d{lattice.R[0][0], lattice.R[0][1], lattice.R[0][2]});
      const double a1 = vec3_norm(materialdft::Vec3d{lattice.R[1][0], lattice.R[1][1], lattice.R[1][2]});
      const double a2 = vec3_norm(materialdft::Vec3d{lattice.R[2][0], lattice.R[2][1], lattice.R[2][2]});
      py::tuple soft = py::cast<py::tuple>(run_meta["fft_size_soft"]);
      py::tuple fine = py::cast<py::tuple>(run_meta["fft_size_fine"]);
      run_meta["fft_cutoff_equiv_soft_au"] = py::make_tuple(
          materialdft::PI * py::cast<int>(soft[0]) / a0,
          materialdft::PI * py::cast<int>(soft[1]) / a1,
          materialdft::PI * py::cast<int>(soft[2]) / a2);
      run_meta["fft_cutoff_equiv_fine_au"] = py::make_tuple(
          materialdft::PI * py::cast<int>(fine[0]) / a0,
          materialdft::PI * py::cast<int>(fine[1]) / a1,
          materialdft::PI * py::cast<int>(fine[2]) / a2);
    }
    run_meta["ewald_alpha_bohr_inv"] = ewald.alpha_bohr_inv;
    run_meta["ewald_real_terms"] = ewald.n_real_vectors;
    run_meta["ewald_recip_terms"] = ewald.n_recip_vectors;
    run_meta["stress_nonlocal_analytic_available"] = stress_nl_available;
    run_meta["paw_nonlocal_force_stress_disabled"] = paw_nonlocal_force_stress_disabled;
    run_meta["paw_stress_fd_nonlocal_disabled"] = paw_stress_fd_nonlocal_disabled;
    run_meta["paw_stress_fd_pulay_disabled"] = paw_stress_fd_pulay_disabled;
    run_meta["paw_stress_fd_callbacks_cleared"] = paw_stress_fd_callbacks_cleared;
    run_meta["paw_stress_total_full_energy_override_applied"] =
        paw_stress_total_full_energy_override_applied;
    run_meta["stress_fd_use_nonlocal"] = stress_fd_use_nonlocal;
    run_meta["stress_fd_use_pulay"] = stress_fd_use_pulay;
    run_meta["forces_fd_fallback_used"] = force_fd_fallback_used;
    run_meta["force_fd_use_nonlocal"] = force_fd_use_nonlocal;
    run_meta["wall_fd_force_s"] = wall_fd_force_s;
    run_meta["n_fd_tasks_force"] = n_fd_tasks_force;
    record_stress_run_meta();
    run_meta["paw_force_fd_guard_triggered"] = paw_force_fd_guard_triggered;
    run_meta["paw_force_fd_guard_by_overlap"] = paw_force_fd_guard_by_overlap;
    run_meta["paw_force_fd_guard_by_overlap_fallback"] = paw_force_fd_guard_by_overlap_fallback;
    run_meta["paw_force_fd_on_overlap_fallback"] = paw_options.paw_force_fd_on_overlap_fallback;
    run_meta["paw_force_fd_projector_overlap_threshold"] = paw_options.paw_force_fd_projector_overlap_threshold;
    run_meta["force_fd_local_only_protection_mode"] = paw_options.force_fd_local_only_protection_mode;
    run_meta["ismear"] = ismear;
    run_meta["ispin"] = ispin;
    run_meta["smearing_method"] = materialdft::smearing_name(ismear);
    run_meta["fermi_level_ha"] = scf.fermi_level_ha;
    run_meta["electronic_entropy_ha"] = scf.e_entropy_ha;
    run_meta["magnetization_mu_b"] = scf.magnetization;
    run_meta["energy_total_path1_ha"] = energy_total_path1_ha;
    run_meta["energy_total_free_ha"] = energy_total_free_ha;
    run_meta["energy_total_path2_ha"] = energy_total_path2_ha;
    run_meta["energy_total_components_sum_ha"] = energy_total_components_sum_ha;
    run_meta["energy_component_sum_diff_ha"] = energy_component_sum_diff_ha;
    run_meta["paw_alpha_z_from_potcar_raw_ha"] = e_paw_alpha_z_from_potcar_raw_ha;
    run_meta["paw_alpha_z_from_local_q0_raw_ha"] = e_paw_alpha_z_from_local_q0_raw_ha;
    run_meta["paw_alpha_z_raw_ha"] = e_paw_alpha_z_raw_ha;
    run_meta["paw_alpha_z_correction_ha"] = e_paw_alpha_z_ha;
    run_meta["paw_alpha_z_raw_source"] = paw_alpha_z_raw_source;
    run_meta["paw_eatom_sum_raw_ha"] = e_paw_eatom_sum_raw_ha;
    run_meta["paw_eatom_sum_raw_ev"] = e_paw_eatom_sum_raw_ev;
    run_meta["paw_kinetic_error_sum_raw_ha"] = e_paw_kinetic_error_sum_raw_ha;
    run_meta["paw_kinetic_error_sum_raw_ev"] = e_paw_kinetic_error_sum_raw_ev;
    run_meta["paw_eatom_sum_corrected_ha"] = e_paw_eatom_sum_corrected_ha;
    run_meta["paw_eatom_sum_corrected_ev"] = e_paw_eatom_sum_corrected_ev;
    run_meta["paw_kinetic_error_shift_ha"] = e_paw_kinetic_error_shift_ha;
    run_meta["paw_eatom_shift_ha"] = e_paw_eatom_shift_ha;
    run_meta["paw_onsite_energy_correction_raw_ha"] = e_paw_onsite_correction_raw_ha;
    run_meta["paw_onsite_correction_runtime_legacy_ha"] = e_paw_onsite_correction_runtime_legacy_ha;
    run_meta["paw_onsite_minus_eatom_raw_ha"] = e_paw_onsite_minus_eatom_raw_ha;
    run_meta["paw_onsite_minus_eatom_applied_ha"] = e_paw_onsite_minus_eatom_applied_ha;
    run_meta["paw_onsite_plus_alpha_z_ha"] = e_paw_onsite_plus_alpha_z_ha;
    run_meta["paw_onsite_double_counting_delta_ev"] = e_paw_onsite_double_counting_delta_ev;
    run_meta["paw_onsite_double_counting_delta_formal_ha"] = e_paw_onsite_double_counting_delta_ha;
    run_meta["paw_onsite_double_counting_delta_legacy_ha"] =
        e_paw_onsite_double_counting_delta_legacy_ha;
    run_meta["paw_onsite_double_counting_delta_legacy_ev"] =
        e_paw_onsite_double_counting_delta_legacy_ha * materialdft::HA_TO_EV;
    run_meta["paw_onsite_e1_delta_from_split_ha"] = e_paw_onsite_e1_delta_from_split_ha;
    run_meta["paw_onsite_e1_delta_runtime_raw_ha"] = e_paw_onsite_e1_delta_runtime_raw_ha;
    run_meta["paw_onsite_e1_delta_closure_abs_ha"] = e_paw_onsite_e1_delta_closure_abs_ha;
    run_meta["paw_onsite_kinetic_delta_ha"] = e_paw_onsite_kinetic_delta_ha;
    run_meta["paw_onsite_xc_delta_ha"] = e_paw_onsite_xc_delta_ha;
    run_meta["paw_onsite_nuclear_local_embedded_delta_ha"] =
        e_paw_onsite_nuclear_local_embedded_delta_ha;
    run_meta["paw_onsite_per_atom_ha"] = e_paw_onsite_per_atom_ha;
    run_meta["paw_eatom_sum_raw_per_atom_ha"] = e_paw_eatom_sum_raw_per_atom_ha;
    run_meta["paw_kinetic_error_sum_raw_per_atom_ha"] = e_paw_kinetic_error_sum_raw_per_atom_ha;
    run_meta["paw_eatom_sum_corrected_per_atom_ha"] = e_paw_eatom_sum_corrected_per_atom_ha;
    run_meta["paw_onsite_minus_eatom_raw_per_atom_ha"] = e_paw_onsite_minus_eatom_raw_per_atom_ha;
    run_meta["paw_onsite_hartree_ps_base_total_ha"] = e_paw_onsite_hartree_ps_base_total_ha;
    run_meta["paw_onsite_hartree_comp_self_total_ha"] = e_paw_onsite_hartree_comp_self_total_ha;
    run_meta["paw_onsite_hartree_comp_cross_total_ha"] = e_paw_onsite_hartree_comp_cross_total_ha;
    run_meta["paw_onsite_hartree_comp_total_ha"] = e_paw_onsite_hartree_comp_total_ha;
    run_meta["paw_onsite_ae_nuclear_total_ha"] = e_paw_onsite_ae_nuclear_total_ha;
    run_meta["paw_onsite_ae_nuclear_ref_shift_total_ha"] =
        e_paw_onsite_ae_nuclear_ref_shift_total_ha;
    run_meta["paw_onsite_ps_local_potential_base_total_ha"] =
        e_paw_onsite_ps_local_potential_base_total_ha;
    run_meta["paw_onsite_ps_local_potential_comp_total_ha"] =
        e_paw_onsite_ps_local_potential_comp_total_ha;
    run_meta["paw_onsite_ps_local_ref_shift_total_ha"] =
        e_paw_onsite_ps_local_ref_shift_total_ha;
    run_meta["paw_onsite_ps_local_potential_total_ha"] = e_paw_onsite_ps_local_potential_total_ha;
    run_meta["paw_onsite_smooth_electro_ps_base_total_ha"] =
        e_paw_onsite_smooth_electro_ps_base_total_ha;
    run_meta["paw_onsite_smooth_electro_comp_total_ha"] =
        e_paw_onsite_smooth_electro_comp_total_ha;
    run_meta["paw_onsite_smooth_electro_ps_total_total_ha"] =
        e_paw_onsite_smooth_electro_ps_total_total_ha;
    run_meta["paw_onsite_smooth_electro_ae_total_ha"] =
        e_paw_onsite_smooth_electro_ae_total_ha;
    run_meta["paw_onsite_ae_hartree_elec_total_ha"] = e_paw_onsite_ae_hartree_elec_total_ha;
    run_meta["paw_onsite_ps_hartree_elec_total_ha"] = e_paw_onsite_ps_hartree_elec_total_ha;
    run_meta["paw_onsite_hartree_elec_delta_ha"] = e_paw_onsite_hartree_elec_delta_ha;
    run_meta["paw_onsite_nuclear_local_delta_ha"] = e_paw_onsite_nuclear_local_delta_ha;
    run_meta["paw_onsite_channel_reconstruct_ha"] = e_paw_onsite_channel_reconstruct_ha;
    run_meta["paw_onsite_channel_reconstruct_residual_ha"] =
        e_paw_onsite_channel_reconstruct_residual_ha;
    run_meta["paw_onsite_hartree_split_residual_ha"] = e_paw_onsite_hartree_split_residual_ha;
    run_meta["paw_onsite_ebar_compensation_total_ha"] = e_paw_onsite_ebar_compensation_total_ha;
    run_meta["paw_onsite_hartree_comp_decomp_residual_sum_ha"] =
        e_paw_onsite_hartree_comp_decomp_residual_sum_ha;
    run_meta["paw_onsite_hartree_comp_decomp_residual_max_ha"] =
        e_paw_onsite_hartree_comp_decomp_residual_max_ha;
    run_meta["paw_onsite_comp_charge_total"] = e_paw_onsite_comp_charge_total;
    run_meta["paw_onsite_comp_charge_minus_q_total"] = e_paw_onsite_comp_charge_minus_q_total;
    run_meta["paw_runtime_hartree_ae_matrix_half_contraction_total_ha"] =
        e_paw_runtime_hartree_ae_matrix_half_contraction_total_ha;
    run_meta["paw_runtime_hartree_ps_matrix_half_contraction_total_ha"] =
        e_paw_runtime_hartree_ps_matrix_half_contraction_total_ha;
    run_meta["paw_runtime_hartree_delta_matrix_half_contraction_total_ha"] =
        e_paw_runtime_hartree_delta_matrix_half_contraction_total_ha;
    run_meta["paw_outcar_pscenc_like_ha"] = e_paw_outcar_pscenc_like_ha;
    run_meta["paw_outcar_tewen_core_core_offset_ha"] = e_paw_outcar_tewen_core_core_offset_ha;
    run_meta["paw_outcar_tewen_like_ha"] = e_paw_outcar_tewen_like_ha;
    run_meta["paw_outcar_denc_like_ha"] = e_paw_outcar_denc_like_ha;
    run_meta["paw_outcar_xcenc_base_ha"] = e_paw_outcar_xcenc_base_ha;
    run_meta["paw_outcar_xcenc_like_ha"] = e_paw_outcar_xcenc_like_ha;
    run_meta["paw_outcar_xcenc_source"] = paw_outcar_xcenc_selection.source;
    run_meta["paw_outcar_xcenc_uses_smooth_pbe"] =
        paw_outcar_xcenc_selection.source == "smooth_pbe_xcenc";
    run_meta["smooth_pbe_xcenc_available"] = smooth_pbe_xcenc_terms.has_value();
    run_meta["smooth_pbe_xcenc_e_xc_total_ha"] =
        smooth_pbe_xcenc_terms.has_value() ? smooth_pbe_xcenc_terms->e_xc_total_ha : 0.0;
    run_meta["smooth_pbe_xcenc_vxc_valence_expectation_ha"] =
        smooth_pbe_xcenc_terms.has_value() ? smooth_pbe_xcenc_terms->vxc_valence_expectation_ha : 0.0;
    run_meta["smooth_pbe_xcenc_vxc_abs_max_ha"] =
        smooth_pbe_xcenc_terms.has_value() ? smooth_pbe_xcenc_terms->vxc_abs_max_ha : 0.0;
    run_meta["smooth_pbe_xcenc_total_ha"] = e_smooth_pbe_xcenc_ha;
    run_meta["smooth_pbe_xcenc_delta_vs_libxc_unshifted_ha"] =
        smooth_pbe_xcenc_terms.has_value()
            ? (e_smooth_pbe_xcenc_ha - e_xcenc_unshifted_like_ha)
            : 0.0;
    run_meta["smooth_pbe_xcenc_valence_integral"] =
        smooth_pbe_xcenc_terms.has_value()
            ? smooth_pbe_xcenc_terms->integral_valence_electrons
            : 0.0;
    run_meta["smooth_pbe_xcenc_core_integral"] =
        smooth_pbe_xcenc_terms.has_value()
            ? smooth_pbe_xcenc_terms->integral_core_electrons
            : 0.0;
    run_meta["paw_outcar_paw_dc_like_ha"] = e_paw_outcar_paw_dc_like_ha;
    run_meta["paw_outcar_paw_dc_source"] = e_paw_outcar_dc_source;
    run_meta["paw_outcar_pscenc_residual_ha"] = e_paw_outcar_pscenc_residual_ha;
    run_meta["paw_outcar_tewen_residual_ha"] = e_paw_outcar_tewen_residual_ha;
    run_meta["paw_outcar_denc_residual_ha"] = e_paw_outcar_denc_residual_ha;
    run_meta["paw_outcar_xcenc_residual_ha"] = e_paw_outcar_xcenc_residual_ha;
    run_meta["paw_outcar_paw_dc_residual_ha"] = e_paw_outcar_paw_dc_residual_ha;
    run_meta["paw_onsite_hartree_core_shift_ae_total_ha"] = e_paw_onsite_hartree_core_shift_ae_total_ha;
    run_meta["paw_onsite_hartree_core_shift_ps_total_ha"] = e_paw_onsite_hartree_core_shift_ps_total_ha;
    run_meta["paw_onsite_hartree_core_shift_delta_ha"] = e_paw_onsite_hartree_core_shift_delta_ha;
    run_meta["paw_onsite_xc_core_shift_ae_total_ha"] = e_paw_onsite_xc_core_shift_ae_total_ha;
    run_meta["paw_onsite_xc_core_shift_ps_total_ha"] = e_paw_onsite_xc_core_shift_ps_total_ha;
    run_meta["paw_onsite_xc_core_shift_delta_ha"] = e_paw_onsite_xc_core_shift_delta_ha;
    run_meta["paw_onsite_xc_core_shift_applied_ha"] = e_paw_onsite_xc_core_shift_applied_ha;
    run_meta["paw_dexc_sum_raw_ha"] = e_paw_dexc_sum_raw_ha;
    run_meta["paw_dexc_shift_ha"] = e_paw_dexc_shift_ha;
    run_meta["paw_bookkeeping_correction_ha"] = e_paw_bookkeeping_correction_ha;
    run_meta["paw_onsite_energy_correction_ha"] = e_paw_onsite_correction_ha;
    run_meta["paw_psp_correction_candidate_ha"] = e_paw_psp_correction_candidate_ha;
    run_meta["e_vh_rho_ev"] = e_vh_rho_ev;
    run_meta["e_vxc_rho_ha"] = e_vxc_rho_ha;
    run_meta["e_vxc_rho_unshifted_ha"] = e_vxc_rho_unshifted_ha;
    run_meta["denc_like_ev"] = e_denc_like_ev;
    run_meta["xcenc_like_ha"] = e_xcenc_like_ha;
    run_meta["xcenc_unshifted_like_ha"] = e_xcenc_unshifted_like_ha;
    run_meta["e_hartree_smooth_ev"] = e_hartree_smooth_ev;
    run_meta["e_vh_rho_smooth_ev"] = e_vh_rho_smooth_ev;
    run_meta["denc_smooth_like_ev"] = e_denc_smooth_like_ev;
    run_meta["e_xc_smooth_ha"] = e_xc_smooth_ha;
    run_meta["e_vxc_rho_smooth_ha"] = e_vxc_rho_smooth_ha;
    run_meta["xcenc_smooth_like_ha"] = e_xcenc_smooth_like_ha;
    run_meta["denc_aug_delta_ha"] = e_denc_aug_delta_ev;
    run_meta["xcenc_aug_delta_ha"] = e_xcenc_aug_delta_ha;
    run_meta["paw_outcar_denc_smooth_like_ha"] = e_paw_outcar_denc_smooth_like_ha;
    run_meta["paw_outcar_denc_smooth_residual_ha"] = e_paw_outcar_denc_smooth_residual_ha;
    run_meta["energy_closure_diff_ha"] = energy_closure_diff_ha;

    // --- Symmetry info for Python post-processing ---
    if (symmetry_applied) {
        py::dict sym_dict;
        sym_dict["operation_count"] = static_cast<int>(sym_info.operations.size());
        sym_dict["n_kpoints_full"] = run_meta["n_kpoints_full"];
        sym_dict["n_kpoints_ibz"] = n_kpoints_ibz;
        sym_dict["include_time_reversal"] = include_time_reversal;

        py::list ops_list;
        for (const auto& op : sym_info.operations) {
            py::dict op_dict;
            // rot_frac: col-major C++ -> row-major Python
            py::list rot;
            for (int row = 0; row < 3; ++row) {
                py::list r;
                for (int col = 0; col < 3; ++col) {
                    r.append(op.rot_frac[col][row]);
                }
                rot.append(r);
            }
            op_dict["rot_frac"] = rot;

            op_dict["translation_frac"] = py::make_tuple(
                op.translation_frac[0], op.translation_frac[1], op.translation_frac[2]);

            // cart_rotation: col-major C++ -> row-major Python
            py::list cart;
            for (int row = 0; row < 3; ++row) {
                py::list r;
                for (int col = 0; col < 3; ++col) {
                    r.append(op.cart_rotation[col][row]);
                }
                cart.append(r);
            }
            op_dict["cart_rotation"] = cart;

            py::list perm;
            for (int p : op.permutation) perm.append(p);
            op_dict["permutation"] = perm;

            ops_list.append(op_dict);
        }
        sym_dict["operations"] = ops_list;

        py::list groups;
        for (const auto& g : sym_info.equivalent_groups) {
            py::list pg;
            for (int idx : g) pg.append(idx);
            groups.append(pg);
        }
        sym_dict["equivalent_groups"] = groups;

        py::list ibz_frac, ibz_wts;
        for (std::size_t i = 0; i < parsed_kpoints.frac.size(); ++i) {
            const auto& f = parsed_kpoints.frac[i];
            ibz_frac.append(py::make_tuple(f[0], f[1], f[2]));
            ibz_wts.append(parsed_kpoints.weights[i]);
        }

        output["kpoints_ibz_frac"] = ibz_frac;
        output["kpoint_weights_ibz"] = ibz_wts;
        diagnostics["symmetry"] = sym_dict;
    }

    return make_result(output, diagnostics, run_meta);
  } catch (const py::cast_error& exc) {
    return make_error_result(
        "INPUT_INVALID",
        "PREPARE",
        std::string("input type error: ") + exc.what(),
        run_meta,
        "other",
        0);
  } catch (const std::invalid_argument& exc) {
    return make_error_result("INPUT_INVALID", "PREPARE", exc.what(), run_meta, "other", 0);
  } catch (const std::runtime_error& exc) {
    const std::string stage = (mode == "static") ? "SCF" : "POSTPROCESS";
    return make_error_result("RUNTIME_ERROR", stage, exc.what(), run_meta, "other", 0);
  } catch (const std::exception& exc) {
    return make_error_result("RUNTIME_ERROR", "POSTPROCESS", exc.what(), run_meta, "other", 0);
  }
}
