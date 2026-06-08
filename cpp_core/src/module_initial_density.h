#pragma once

#include "paw_runtime.h"
#include "paw_runtime_options.h"
#include "potcar_parser.h"
#include "pw_basis.h"
#include "lattice.h"

#include <string>
#include <vector>

#include <pybind11/pybind11.h>

namespace materialdft {
namespace py = pybind11;

struct ModuleInitialDensityResult {
  std::vector<double> rho_core_frozen_r;
  std::vector<double> initial_rho_r;
  std::vector<double> initial_rho_soft_r;
  std::vector<double> initial_rho_up_r;
  std::vector<double> initial_rho_dn_r;
  bool initial_density_guess_provided = false;
  bool initial_density_guess_generated = false;
  std::string initial_density_guess_mode = "uniform_default";
};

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
    std::vector<PawAtomRadialInterpolation>* paw_atom_radial_interp);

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
    py::dict& run_meta);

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
    py::dict& run_meta);

}  // namespace materialdft
