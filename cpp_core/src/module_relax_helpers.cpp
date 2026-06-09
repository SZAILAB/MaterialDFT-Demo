#include "module_relax_helpers.h"

#include "lattice.h"
#include "module_case_input.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace materialdft {

const double RELAX_DEFAULT_FORCE_TOL_EV_PER_ANG = 0.02;
const double RELAX_DEFAULT_CELL_TOL_KBAR = 1.0;

StressKbarRows zero_stress_rows() {
  StressKbarRows out{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out[r][c] = 0.0;
    }
  }
  return out;
}

RelaxStructureState parse_relax_structure_state(
    const py::dict& structure,
    int isif
) {
  RelaxStructureState out;
  out.lattice_ang = parse_lattice_ang(structure);
  const materialdft::Mat3d inv_r_ang = materialdft::inv3(out.lattice_ang);

  if (!structure.contains("coordinate_mode") || !py::isinstance<py::str>(structure["coordinate_mode"])) {
    throw std::invalid_argument("input.structure.coordinate_mode is required");
  }
  const std::string coordinate_mode = py::cast<std::string>(structure["coordinate_mode"]);
  if (coordinate_mode != "Direct" && coordinate_mode != "Cartesian") {
    throw std::invalid_argument("unsupported coordinate_mode: expected Direct or Cartesian");
  }

  py::list atoms = require_list(structure, "atoms", "input.structure");
  if (py::len(atoms) <= 0) {
    throw std::invalid_argument("input.structure.atoms must not be empty");
  }
  out.atom_frac_positions.reserve(static_cast<std::size_t>(py::len(atoms)));
  out.selective_mask.reserve(static_cast<std::size_t>(py::len(atoms)));
  out.atom_meta.reserve(static_cast<std::size_t>(py::len(atoms)));

  for (const auto& atom_obj : atoms) {
    if (!py::isinstance<py::dict>(atom_obj)) {
      throw std::invalid_argument("input.structure.atoms entries must be objects");
    }
    py::dict atom = py::cast<py::dict>(atom_obj);
    if (!atom.contains("position") || !py::isinstance<py::list>(atom["position"])) {
      throw std::invalid_argument("each atom must contain position=[x,y,z]");
    }
    py::list pos = py::cast<py::list>(atom["position"]);
    if (py::len(pos) != 3) {
      throw std::invalid_argument("atom.position must contain exactly 3 values");
    }

    materialdft::Vec3d frac{0.0, 0.0, 0.0};
    if (coordinate_mode == "Direct") {
      frac = materialdft::Vec3d{
          py::cast<double>(pos[0]),
          py::cast<double>(pos[1]),
          py::cast<double>(pos[2]),
      };
    } else {
      const materialdft::Vec3d cart_ang{
          py::cast<double>(pos[0]),
          py::cast<double>(pos[1]),
          py::cast<double>(pos[2]),
      };
      frac = materialdft::matvec(inv_r_ang, cart_ang);
    }
    out.atom_frac_positions.push_back(frac);

    std::array<bool, 3> mask{true, true, true};
    if (atom.contains("selective_dynamics") && py::isinstance<py::list>(atom["selective_dynamics"])) {
      py::list sd = py::cast<py::list>(atom["selective_dynamics"]);
      if (py::len(sd) == 3) {
        mask[0] = py::cast<bool>(sd[0]);
        mask[1] = py::cast<bool>(sd[1]);
        mask[2] = py::cast<bool>(sd[2]);
      }
    }
    if (isif == 7) {
      mask = {false, false, false};
    }
    out.selective_mask.push_back(mask);
    out.atom_meta.push_back(atom);
  }

  return out;
}
py::dict build_relax_structure_dict(
    const materialdft::Mat3d& lattice_ang,
    const std::vector<py::dict>& atom_meta,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    bool wrap_positions
) {
  if (atom_meta.size() != atom_frac_positions.size()) {
    throw std::invalid_argument("build_relax_structure_dict: atom/meta size mismatch");
  }
  py::dict structure;
  structure["lattice"] = lattice_ang_to_py_rows(lattice_ang);
  structure["coordinate_mode"] = "Direct";
  py::list atoms;
  for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
    py::dict atom = py::dict(atom_meta[ia]);
    materialdft::Vec3d frac = atom_frac_positions[ia];
    if (wrap_positions) {
      frac = wrap_fractional_position(frac);
    }
    py::list pos;
    pos.append(frac[0]);
    pos.append(frac[1]);
    pos.append(frac[2]);
    atom["position"] = pos;
    atoms.append(atom);
  }
  structure["atoms"] = atoms;
  return structure;
}

std::optional<std::vector<materialdft::Vec3d>> parse_output_forces_ev_per_ang(
    const py::dict& output,
    int expected_atoms
) {
  if (!output.contains("forces_ev_per_a") || !py::isinstance<py::list>(output["forces_ev_per_a"])) {
    return std::nullopt;
  }
  py::list forces_obj = py::cast<py::list>(output["forces_ev_per_a"]);
  if (expected_atoms >= 0 && py::len(forces_obj) != expected_atoms) {
    return std::nullopt;
  }
  std::vector<materialdft::Vec3d> forces;
  forces.reserve(static_cast<std::size_t>(py::len(forces_obj)));
  for (const auto& row_obj : forces_obj) {
    if (!py::isinstance<py::list>(row_obj)) {
      return std::nullopt;
    }
    py::list row = py::cast<py::list>(row_obj);
    if (py::len(row) != 3) {
      return std::nullopt;
    }
    const materialdft::Vec3d force{
        py::cast<double>(row[0]),
        py::cast<double>(row[1]),
        py::cast<double>(row[2]),
    };
    if (!std::isfinite(force[0]) || !std::isfinite(force[1]) || !std::isfinite(force[2])) {
      return std::nullopt;
    }
    forces.push_back(force);
  }
  return forces;
}

std::optional<StressKbarRows> parse_output_stress_kbar_rows(const py::dict& output) {
  if (!output.contains("stress_kbar") || !py::isinstance<py::list>(output["stress_kbar"])) {
    return std::nullopt;
  }
  py::list sigma_rows = py::cast<py::list>(output["stress_kbar"]);
  if (py::len(sigma_rows) != 3) {
    return std::nullopt;
  }
  StressKbarRows sigma = zero_stress_rows();
  for (int r = 0; r < 3; ++r) {
    if (!py::isinstance<py::list>(sigma_rows[r])) {
      return std::nullopt;
    }
    py::list row = py::cast<py::list>(sigma_rows[r]);
    if (py::len(row) != 3) {
      return std::nullopt;
    }
    for (int c = 0; c < 3; ++c) {
      sigma[r][c] = py::cast<double>(row[c]);
      if (!std::isfinite(sigma[r][c])) {
        return std::nullopt;
      }
    }
  }
  return sigma;
}

double relax_cell_metric_kbar(const StressKbarRows& stress_kbar, int isif) {
  if (isif <= 2) {
    return 0.0;
  }
  const double hydro = (stress_kbar[0][0] + stress_kbar[1][1] + stress_kbar[2][2]) / 3.0;
  if (isif == 7) {
    return std::abs(hydro);
  }
  if (isif == 4) {
    double max_dev = 0.0;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        const double target = (r == c) ? hydro : 0.0;
        max_dev = std::max(max_dev, std::abs(stress_kbar[r][c] - target));
      }
    }
    return max_dev;
  }
  double max_abs = 0.0;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      max_abs = std::max(max_abs, std::abs(stress_kbar[r][c]));
    }
  }
  return max_abs;
}

materialdft::Mat3d update_lattice_from_relax_stress(
    const materialdft::Mat3d& lattice_ang,
    const StressKbarRows& stress_kbar,
    int isif,
    double potim_ang
) {
  if (isif <= 2) {
    return lattice_ang;
  }
  const double hydro = (stress_kbar[0][0] + stress_kbar[1][1] + stress_kbar[2][2]) / 3.0;
  StressKbarRows target = zero_stress_rows();
  if (isif == 7) {
    target[0][0] = hydro;
    target[1][1] = hydro;
    target[2][2] = hydro;
  } else if (isif == 4) {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        target[r][c] = stress_kbar[r][c] - ((r == c) ? hydro : 0.0);
      }
    }
  } else {
    target = stress_kbar;
  }

  const double strain_scale = clamp_double(5.0e-4 * potim_ang, 1.0e-6, 5.0e-3);
  StressKbarRows deformation = zero_stress_rows();
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      deformation[r][c] = ((r == c) ? 1.0 : 0.0) - strain_scale * target[r][c];
    }
  }

  materialdft::Mat3d updated{};
  for (int col = 0; col < 3; ++col) {
    const double v0 = lattice_ang[col][0];
    const double v1 = lattice_ang[col][1];
    const double v2 = lattice_ang[col][2];
    updated[col][0] = deformation[0][0] * v0 + deformation[0][1] * v1 + deformation[0][2] * v2;
    updated[col][1] = deformation[1][0] * v0 + deformation[1][1] * v1 + deformation[1][2] * v2;
    updated[col][2] = deformation[2][0] * v0 + deformation[2][1] * v1 + deformation[2][2] * v2;
  }

  if (isif == 4) {
    const double vol_old = std::abs(materialdft::det3(lattice_ang));
    const double vol_new = std::abs(materialdft::det3(updated));
    if (vol_old > 0.0 && vol_new > 1e-18) {
      const double scale = std::pow(vol_old / vol_new, 1.0 / 3.0);
      for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
          updated[col][row] *= scale;
        }
      }
    }
  }

  return updated;
}

}  // namespace materialdft
