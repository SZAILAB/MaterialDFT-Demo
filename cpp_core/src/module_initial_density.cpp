#include "module_initial_density.h"

#include "module_case_input.h"
#include "module_potcar_density.h"
#include "paw_initial_density.h"
#include "paw_one_center.h"
#include "pw_index.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace materialdft {

namespace {

void validate_density_size(
    const std::vector<double>& rho,
    const char* key_name,
    int n_grid_fft) {
  if (!rho.empty() && static_cast<int>(rho.size()) != n_grid_fft) {
    std::ostringstream msg;
    msg << "input.settings." << key_name
        << " size mismatch with FFT grid (expected " << n_grid_fft
        << ", got " << rho.size() << ")";
    throw std::invalid_argument(msg.str());
  }
}

void append_density_element_dict(
    const std::vector<std::string>& species_elements,
    const std::vector<double>& values,
    const char* key,
    py::dict& run_meta) {
  py::dict by_element;
  for (std::size_t is = 0; is < species_elements.size() && is < values.size(); ++is) {
    by_element[py::str(species_elements[is])] = values[is];
  }
  run_meta[key] = by_element;
}

}  // namespace

void ensure_paw_initial_density_runtime_data(
    bool paw_mode,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<PotcarDataset>& paw_datasets,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const PlaneWaveBasis& pw,
    const PawRuntimeOptions& paw_options,
    const std::string& xc_functional,
    std::vector<PawSpeciesRadialRuntimeData>* paw_species_radial_data,
    std::vector<PawAtomRadialInterpolation>* paw_atom_radial_interp) {
  if (!paw_mode) {
    return;
  }
  if (paw_species_radial_data == nullptr || paw_atom_radial_interp == nullptr) {
    throw std::invalid_argument("ensure_paw_initial_density_runtime_data: null output pointer");
  }
  if (!paw_species_radial_data->empty()
      && paw_atom_radial_interp->size() == atom_frac_positions.size()) {
    return;
  }

  paw_species_radial_data->clear();
  paw_species_radial_data->reserve(pseudos.size());
  for (std::size_t is = 0; is < pseudos.size(); ++is) {
    const auto qij_potcar = parse_paw_qij_matrix_for_projectors(
        paw_datasets[is],
        pseudos[is].n_projectors);
    auto qij = qij_potcar;
    try {
      const auto qij_l0_diag = compute_paw_qij_partial_wave_l0_diagnostic(
          paw_datasets[is],
          pseudos[is],
          qij_potcar);
      merge_paw_qij_partial_wave_l0_with_potcar_fallback(&qij, qij_l0_diag);
    } catch (const std::exception&) {
      qij = qij_potcar;
    }
    paw_species_radial_data->push_back(build_paw_species_radial_runtime_data(
        paw_datasets[is],
        pseudos[is],
        qij,
        paw_options.paw_radial_onsite_core_density_mode == "fourpi_r2_rho",
        paw_options.paw_radial_onsite_core_density_mode == "y00_r2_rho",
        paw_options.paw_radial_onsite_core_density_mode == "y00_r2_rho_ang",
        xc_functional,
        paw_options.paw_radial_onsite_local_subtract_z_over_r,
        paw_options.paw_radial_onsite_hartree_ps_use_ae_core));
  }
  *paw_atom_radial_interp = build_paw_atom_radial_interpolation(
      pw,
      atom_frac_positions,
      atom_species,
      *paw_species_radial_data);
}

std::vector<double> build_module_frozen_core_density(
    bool paw_mode,
    const PlaneWaveBasis& pw,
    const Lattice& lattice,
    const std::vector<PotcarDataset>& paw_datasets,
    const std::vector<std::string>& species_elements,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<PawSpeciesRadialRuntimeData>& paw_species_radial_data,
    const std::vector<PawAtomRadialInterpolation>& paw_atom_radial_interp,
    const PawRuntimeOptions& paw_options,
    py::dict& run_meta) {
  std::vector<double> rho_core_frozen_r;
  if (!paw_mode) {
    return rho_core_frozen_r;
  }

  const int n_grid_fft = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
  try {
    std::vector<double> species_core_charges;
    std::vector<std::string> species_core_sources;
    std::vector<double> species_core_qmax;
    bool used_reciprocal_core = false;

    try {
      rho_core_frozen_r = build_potcar_core_partial_reciprocal_density(
          pw,
          paw_datasets,
          atom_frac_positions,
          atom_species,
          &species_core_charges,
          &species_core_qmax);
      if (!rho_core_frozen_r.empty()) {
        used_reciprocal_core = true;
        species_core_sources.assign(
            species_core_charges.size(), "potcar_core_partial_reciprocal");
        append_density_element_dict(
            species_elements,
            species_core_qmax,
            "rho_core_frozen_qmax_by_element",
            run_meta);
      }
    } catch (const std::exception& exc) {
      run_meta["rho_core_frozen_reciprocal_generation_error"] = exc.what();
    }

    if (!used_reciprocal_core) {
      species_core_charges.clear();
      species_core_sources.clear();
      rho_core_frozen_r = build_paw_frozen_core_density(
          paw_species_radial_data,
          paw_atom_radial_interp,
          &species_core_charges,
          &species_core_sources);
    }

    if (!rho_core_frozen_r.empty()) {
      if (static_cast<int>(rho_core_frozen_r.size()) != n_grid_fft) {
        throw std::invalid_argument("rho_core_frozen_r size mismatch with FFT grid");
      }
      const double dv = lattice.volume / static_cast<double>(n_grid_fft);
      double frozen_core_integral = 0.0;
      double frozen_core_min = std::numeric_limits<double>::infinity();
      double frozen_core_max = -std::numeric_limits<double>::infinity();
      for (double value : rho_core_frozen_r) {
        frozen_core_integral += value * dv;
        frozen_core_min = std::min(frozen_core_min, value);
        frozen_core_max = std::max(frozen_core_max, value);
      }
      run_meta["rho_core_frozen_integral"] = frozen_core_integral;
      run_meta["rho_core_frozen_min"] =
          std::isfinite(frozen_core_min) ? frozen_core_min : 0.0;
      run_meta["rho_core_frozen_max"] =
          std::isfinite(frozen_core_max) ? frozen_core_max : 0.0;

      append_density_element_dict(
          species_elements,
          species_core_charges,
          "rho_core_frozen_charge_by_element",
          run_meta);
      py::dict core_source_by_element;
      for (std::size_t is = 0; is < species_elements.size()
          && is < species_core_sources.size(); ++is) {
        core_source_by_element[py::str(species_elements[is])] = species_core_sources[is];
      }
      run_meta["rho_core_frozen_source_by_element"] = core_source_by_element;
    }
  } catch (const std::exception& exc) {
    rho_core_frozen_r.clear();
    run_meta["rho_core_frozen_generation_error"] = exc.what();
  }

  if (paw_options.debug_core_dump_enabled) {
    try {
      std::error_code mkdir_ec;
      std::filesystem::create_directories(paw_options.debug_core_dump_dir, mkdir_ec);
      if (mkdir_ec) {
        throw std::runtime_error(
            "failed to create debug_core_dump_dir: " + mkdir_ec.message());
      }

      const std::filesystem::path rho_core_path =
          (paw_options.debug_core_dump_dir / "rho_core_frozen_r.txt").lexically_normal();
      std::ofstream rho_core_out(rho_core_path);
      if (!rho_core_out) {
        throw std::runtime_error("failed to open file for rho_core_frozen_r dump");
      }
      rho_core_out << "# index rho_core_frozen_r_bohr^-3\n";
      rho_core_out << std::scientific << std::setprecision(17);
      for (std::size_t i = 0; i < rho_core_frozen_r.size(); ++i) {
        rho_core_out << i << " " << rho_core_frozen_r[i] << "\n";
      }

      const std::filesystem::path onsite_core_path =
          (paw_options.debug_core_dump_dir / "onsite_core_channels.txt").lexically_normal();
      std::ofstream onsite_core_out(onsite_core_path);
      if (!onsite_core_out) {
        throw std::runtime_error("failed to open file for onsite_core_channels dump");
      }
      onsite_core_out
          << "# species_index element ir r_bohr onsite_core_ae onsite_core_ps onsite_core_ps_hartree\n";
      onsite_core_out << std::scientific << std::setprecision(17);
      for (std::size_t is = 0; is < paw_species_radial_data.size(); ++is) {
        const auto& species_data = paw_species_radial_data[is];
        const std::string element = is < species_elements.size()
            ? species_elements[is]
            : std::string("UNKNOWN");
        const std::size_t nr = species_data.radial_grid_bohr.size();
        for (std::size_t ir = 0; ir < nr; ++ir) {
          const double core_ae =
              ir < species_data.onsite_core_ae.size() ? species_data.onsite_core_ae[ir] : 0.0;
          const double core_ps =
              ir < species_data.onsite_core_ps.size() ? species_data.onsite_core_ps[ir] : 0.0;
          const double core_ps_hartree = ir < species_data.onsite_core_ps_hartree.size()
              ? species_data.onsite_core_ps_hartree[ir]
              : 0.0;
          onsite_core_out
              << is << " "
              << element << " "
              << ir << " "
              << species_data.radial_grid_bohr[ir] << " "
              << core_ae << " "
              << core_ps << " "
              << core_ps_hartree << "\n";
        }
      }

      run_meta["debug_core_dump_rho_core_frozen_path"] = rho_core_path.string();
      run_meta["debug_core_dump_onsite_core_path"] = onsite_core_path.string();
      run_meta["debug_core_dump_rho_core_frozen_size"] =
          static_cast<int>(rho_core_frozen_r.size());
      run_meta["debug_core_dump_species_count"] =
          static_cast<int>(paw_species_radial_data.size());
    } catch (const std::exception& exc) {
      run_meta["debug_core_dump_error"] = exc.what();
    }
  }
  return rho_core_frozen_r;
}

ModuleInitialDensityResult prepare_module_initial_density(
    bool paw_mode,
    bool use_atomic_superposition_initial_density,
    const py::dict& settings,
    const PlaneWaveBasis& pw,
    const PlaneWaveBasis& pw_soft,
    const Lattice& lattice,
    const std::vector<PotcarDataset>& paw_datasets,
    const std::vector<std::string>& species_elements,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<double>& rho_core_frozen_r,
    py::dict& run_meta) {
  ModuleInitialDensityResult result;
  result.rho_core_frozen_r = rho_core_frozen_r;
  result.initial_rho_r = parse_optional_double_list_setting(settings, "initial_rho_r");
  result.initial_rho_up_r = parse_optional_double_list_setting(settings, "initial_rho_up_r");
  result.initial_rho_dn_r = parse_optional_double_list_setting(settings, "initial_rho_dn_r");

  const int n_grid_fft = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
  const int n_grid_fft_soft =
      pw_soft.fft_size[0] * pw_soft.fft_size[1] * pw_soft.fft_size[2];
  validate_density_size(result.initial_rho_r, "initial_rho_r", n_grid_fft);
  validate_density_size(result.initial_rho_up_r, "initial_rho_up_r", n_grid_fft);
  validate_density_size(result.initial_rho_dn_r, "initial_rho_dn_r", n_grid_fft);

  result.initial_density_guess_provided =
      (!result.initial_rho_r.empty()
       || !result.initial_rho_up_r.empty()
       || !result.initial_rho_dn_r.empty());
  result.initial_density_guess_mode =
      result.initial_density_guess_provided ? "user_provided" : "uniform_default";

  if (!result.initial_density_guess_provided
      && paw_mode
      && use_atomic_superposition_initial_density) {
    auto finalize_generated_initial_density =
        [&](const std::vector<double>& species_reference_charges,
            const std::vector<double>* species_qmax,
            const char* mode_name,
            const char* reference_charge_meta_key,
            const char* qmax_meta_key) -> bool {
      validate_density_size(result.initial_rho_r, "initial_rho_r", n_grid_fft);
      if (result.initial_rho_r.empty()) {
        return false;
      }
      const double dv = lattice.volume / static_cast<double>(n_grid_fft);
      double initial_density_integral = 0.0;
      double initial_density_min = std::numeric_limits<double>::infinity();
      double initial_density_max = -std::numeric_limits<double>::infinity();
      for (double value : result.initial_rho_r) {
        initial_density_integral += value * dv;
        initial_density_min = std::min(initial_density_min, value);
        initial_density_max = std::max(initial_density_max, value);
      }
      if (!(std::isfinite(initial_density_integral) && initial_density_integral > 1e-12)) {
        return false;
      }

      result.initial_density_guess_generated = true;
      result.initial_density_guess_mode = mode_name;
      run_meta["initial_density_guess_generated_integral"] = initial_density_integral;
      run_meta["initial_density_guess_generated_min"] =
          std::isfinite(initial_density_min) ? initial_density_min : 0.0;
      run_meta["initial_density_guess_generated_max"] =
          std::isfinite(initial_density_max) ? initial_density_max : 0.0;
      append_density_element_dict(
          species_elements,
          species_reference_charges,
          reference_charge_meta_key,
          run_meta);
      if (species_qmax != nullptr) {
        append_density_element_dict(species_elements, *species_qmax, qmax_meta_key, run_meta);
      }
      return true;
    };

    bool reciprocal_generated = false;
    try {
      std::vector<double> species_reference_charges;
      std::vector<double> species_qmax;
      result.initial_rho_r = build_potcar_atomic_rho_reciprocal_initial_density(
          pw,
          paw_datasets,
          atom_frac_positions,
          atom_species,
          &species_reference_charges,
          &species_qmax);
      result.initial_rho_soft_r = build_potcar_atomic_rho_reciprocal_initial_density(
          pw_soft,
          paw_datasets,
          atom_frac_positions,
          atom_species,
          nullptr,
          nullptr);
      reciprocal_generated = finalize_generated_initial_density(
          species_reference_charges,
          &species_qmax,
          "potcar_atomic_rho_reciprocal",
          "potcar_atomic_rho_reference_charge_by_element",
          "potcar_atomic_rho_qmax_by_element");
      if (!reciprocal_generated) {
        result.initial_rho_r.clear();
        result.initial_rho_soft_r.clear();
        run_meta["initial_density_guess_primary_generation_error"] =
            std::string("generated reciprocal-space atomic_rho density has non-positive integral");
      } else if (!result.initial_rho_soft_r.empty()) {
        const double dv_soft = lattice.volume / static_cast<double>(n_grid_fft_soft);
        double initial_density_soft_integral = 0.0;
        double initial_density_soft_min = std::numeric_limits<double>::infinity();
        double initial_density_soft_max = -std::numeric_limits<double>::infinity();
        for (double value : result.initial_rho_soft_r) {
          initial_density_soft_integral += value * dv_soft;
          initial_density_soft_min = std::min(initial_density_soft_min, value);
          initial_density_soft_max = std::max(initial_density_soft_max, value);
        }
        run_meta["initial_density_guess_soft_generated_integral"] =
            initial_density_soft_integral;
        run_meta["initial_density_guess_soft_generated_min"] =
            std::isfinite(initial_density_soft_min) ? initial_density_soft_min : 0.0;
        run_meta["initial_density_guess_soft_generated_max"] =
            std::isfinite(initial_density_soft_max) ? initial_density_soft_max : 0.0;
      }
    } catch (const std::exception& exc) {
      result.initial_rho_r.clear();
      result.initial_rho_soft_r.clear();
      run_meta["initial_density_guess_primary_generation_error"] = exc.what();
    }
  }

  run_meta["initial_density_guess_provided"] = result.initial_density_guess_provided;
  run_meta["initial_density_guess_generated"] = result.initial_density_guess_generated;
  run_meta["initial_density_guess_mode"] = result.initial_density_guess_mode;

  if (parse_bool_env_flag("MaterialDFT_DEBUG_DUMP_INITIAL_RHO_AND_EXIT")) {
    if (result.initial_rho_r.empty()) {
      std::cerr << "[MaterialDFT_DEBUG] initial_rho_r is empty; cannot dump initial guess density."
                << std::endl;
      throw std::runtime_error(
          "MaterialDFT debug stop requested, but initial_rho_r is empty");
    }

    std::filesystem::path dump_path = "/tmp/materialdft_initial_rho_dump.txt";
    const char* dump_path_raw = std::getenv("MaterialDFT_DEBUG_INITIAL_RHO_DUMP_PATH");
    if (dump_path_raw != nullptr && dump_path_raw[0] != '\0') {
      dump_path = std::filesystem::path(dump_path_raw);
    }

    std::ofstream dump_file(dump_path);
    if (!dump_file.is_open()) {
      throw std::runtime_error(
          "MaterialDFT debug stop: failed to open initial density dump path: "
          + dump_path.string());
    }
    dump_file.precision(17);
    dump_file << "# initial_rho_r (bohr^-3)\n";
    dump_file << "# fft_size " << pw.fft_size[0] << " " << pw.fft_size[1] << " "
              << pw.fft_size[2] << "\n";
    dump_file << "# index rho\n";
    for (std::size_t i = 0; i < result.initial_rho_r.size(); ++i) {
      dump_file << i << " " << result.initial_rho_r[i] << "\n";
    }
    dump_file.flush();

    std::filesystem::path dump_g_path = "/tmp/materialdft_initial_rho_g_dump.txt";
    const char* dump_g_path_raw = std::getenv("MaterialDFT_DEBUG_INITIAL_RHO_G_DUMP_PATH");
    if (dump_g_path_raw != nullptr && dump_g_path_raw[0] != '\0') {
      dump_g_path = std::filesystem::path(dump_g_path_raw);
    }

    bool dumped_initial_rho_g = false;
    if (paw_mode
        && result.initial_density_guess_generated
        && result.initial_density_guess_mode == "potcar_atomic_rho_reciprocal") {
      try {
        std::vector<Complex> initial_rho_g;
        (void)build_potcar_atomic_rho_reciprocal_initial_density(
            pw,
            paw_datasets,
            atom_frac_positions,
            atom_species,
            nullptr,
            nullptr,
            &initial_rho_g);
        if (initial_rho_g.size() != result.initial_rho_r.size()) {
          run_meta["debug_initial_density_g_dump_error"] =
              "initial_rho_g size mismatch with initial_rho_r";
        } else {
          std::ofstream dump_g_file(dump_g_path);
          if (!dump_g_file.is_open()) {
            throw std::runtime_error(
                "failed to open initial density G-space dump path: "
                + dump_g_path.string());
          }
          dump_g_file.precision(17);
          dump_g_file << "# initial_rho_g (complex, bohr^-3)\n";
          dump_g_file << "# fft_size " << pw.fft_size[0] << " " << pw.fft_size[1] << " "
                      << pw.fft_size[2] << "\n";
          dump_g_file << "# columns: index ix iy iz gx gy gz re im abs\n";
          for (int ix = 0; ix < pw.fft_size[0]; ++ix) {
            const int gx = signed_miller_from_fft_index(ix, pw.fft_size[0]);
            for (int iy = 0; iy < pw.fft_size[1]; ++iy) {
              const int gy = signed_miller_from_fft_index(iy, pw.fft_size[1]);
              for (int iz = 0; iz < pw.fft_size[2]; ++iz) {
                const int gz = signed_miller_from_fft_index(iz, pw.fft_size[2]);
                const int idx = flat_index_3d(ix, iy, iz, pw.fft_size[1], pw.fft_size[2]);
                const Complex z = initial_rho_g[static_cast<std::size_t>(idx)];
                dump_g_file << idx
                            << " " << ix
                            << " " << iy
                            << " " << iz
                            << " " << gx
                            << " " << gy
                            << " " << gz
                            << " " << std::real(z)
                            << " " << std::imag(z)
                            << " " << std::abs(z)
                            << "\n";
              }
            }
          }
          dump_g_file.flush();
          dumped_initial_rho_g = true;
          run_meta["debug_initial_density_g_dump_path"] = dump_g_path.string();
          run_meta["debug_initial_density_g_dump_points"] =
              static_cast<long long>(initial_rho_g.size());
          run_meta["debug_initial_density_g0_re"] = std::real(initial_rho_g[0]);
          run_meta["debug_initial_density_g0_im"] = std::imag(initial_rho_g[0]);
          std::cerr << "[MaterialDFT_DEBUG] full initial_rho_g dumped to: "
                    << dump_g_path.string() << std::endl;
        }
      } catch (const std::exception& exc) {
        run_meta["debug_initial_density_g_dump_error"] = exc.what();
      }
    }
    if (!dumped_initial_rho_g) {
      std::cerr << "[MaterialDFT_DEBUG] initial_rho_g dump skipped (mode or data not available)."
                << std::endl;
    }

    double rho_sum = 0.0;
    double rho_min = std::numeric_limits<double>::infinity();
    double rho_max = -std::numeric_limits<double>::infinity();
    for (double rho : result.initial_rho_r) {
      rho_sum += rho;
      rho_min = std::min(rho_min, rho);
      rho_max = std::max(rho_max, rho);
    }
    const double dv = lattice.volume / static_cast<double>(n_grid_fft);
    const double rho_integral = rho_sum * dv;
    const std::size_t preview_count =
        std::min<std::size_t>(32, result.initial_rho_r.size());

    std::cerr << "[MaterialDFT_DEBUG] initial_rho_r summary: n_grid="
              << result.initial_rho_r.size()
              << ", fft_size=(" << pw.fft_size[0] << "," << pw.fft_size[1] << ","
              << pw.fft_size[2] << "), integral=" << rho_integral
              << ", min=" << rho_min
              << ", max=" << rho_max << std::endl;
    for (std::size_t i = 0; i < preview_count; ++i) {
      std::cerr << "[MaterialDFT_DEBUG] initial_rho_r[" << i << "]="
                << result.initial_rho_r[i] << std::endl;
    }
    std::cerr << "[MaterialDFT_DEBUG] full initial_rho_r dumped to: "
              << dump_path.string() << std::endl;

    run_meta["debug_initial_density_dump_path"] = dump_path.string();
    run_meta["debug_initial_density_dump_points"] =
        static_cast<long long>(result.initial_rho_r.size());
    run_meta["debug_initial_density_dump_integral"] = rho_integral;
    throw std::runtime_error(
        "MaterialDFT debug stop: dumped initial guess density and terminated as requested");
  }
  return result;
}

}  // namespace materialdft
