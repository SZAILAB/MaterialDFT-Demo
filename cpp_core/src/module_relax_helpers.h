#pragma once

#include "types.h"

#include <array>
#include <optional>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace materialdft {
namespace py = pybind11;

extern const double RELAX_DEFAULT_FORCE_TOL_EV_PER_ANG;
extern const double RELAX_DEFAULT_CELL_TOL_KBAR;
using StressKbarRows = std::array<std::array<double, 3>, 3>;

struct RelaxStructureState {
  Mat3d lattice_ang{};
  std::vector<Vec3d> atom_frac_positions;
  std::vector<std::array<bool, 3>> selective_mask;
  std::vector<py::dict> atom_meta;
};

StressKbarRows zero_stress_rows();
RelaxStructureState parse_relax_structure_state(const py::dict& structure, int isif);
py::dict build_relax_structure_dict(
    const Mat3d& lattice_ang,
    const std::vector<py::dict>& atom_meta,
    const std::vector<Vec3d>& atom_frac_positions,
    bool wrap_positions);
std::optional<std::vector<Vec3d>> parse_output_forces_ev_per_ang(const py::dict& output, int expected_atoms);
std::optional<StressKbarRows> parse_output_stress_kbar_rows(const py::dict& output);
double relax_cell_metric_kbar(const StressKbarRows& stress_kbar, int isif);
Mat3d update_lattice_from_relax_stress(const Mat3d& lattice_ang, const StressKbarRows& stress_kbar, int isif, double potim_ang);

}  // namespace materialdft
