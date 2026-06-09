#include "module_relax_driver.h"

#include "lattice.h"
#include "module_case_input.h"
#include "module_output_io.h"
#include "module_relax_helpers.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <optional>
#include <string>
#include <vector>

#include <pybind11/stl.h>

namespace materialdft {
using namespace pybind11::literals;

py::dict execute_relax_case(
    const py::dict& request,
    const py::dict& run_meta,
    const ExecuteCaseFn& execute_static_case
) {
py::dict input = require_dict(request, "input", "request");
py::dict settings = require_dict(input, "settings", "input");
py::dict structure = require_dict(input, "structure", "input");

int nsw = 60;
if (settings.contains("nsw")) {
  nsw = std::max(0, py::cast<int>(settings["nsw"]));
}
int ibrion = 2;
if (settings.contains("ibrion")) {
  ibrion = py::cast<int>(settings["ibrion"]);
}
int isif = 2;
if (settings.contains("isif")) {
  isif = py::cast<int>(settings["isif"]);
}
double potim_ang = 0.5;
if (settings.contains("potim")) {
  potim_ang = py::cast<double>(settings["potim"]);
}
bool has_ediffg = false;
double ediffg = 0.0;
if (settings.contains("ediffg")) {
  ediffg = py::cast<double>(settings["ediffg"]);
  has_ediffg = true;
}
if (!(potim_ang > 0.0) || !std::isfinite(potim_ang)) {
  return make_error_result(
      "INPUT_INVALID",
      "PREPARE",
      "input.settings.potim must be a positive finite number for relax mode",
      run_meta,
      "other",
      0);
}
if (isif != 2 && isif != 3 && isif != 4 && isif != 7) {
  return make_error_result(
      "INPUT_INVALID",
      "PREPARE",
      "input.settings.isif for relax supports only 2, 3, 4, or 7",
      run_meta,
      "other",
      0);
}
int optimizer_ibrion = ibrion;
py::list relax_warnings;
if (optimizer_ibrion != 1 && optimizer_ibrion != 2) {
  optimizer_ibrion = 2;
  relax_warnings.append(
      "unsupported IBRION in cpp_core relax; falling back to conjugate-gradient ionic optimizer");
}
const bool compute_stress = (isif == 3 || isif == 4 || isif == 7);

RelaxStructureState relax_state;
try {
  relax_state = parse_relax_structure_state(structure, isif);
} catch (const std::exception& exc) {
  return make_error_result("INPUT_INVALID", "PREPARE", exc.what(), run_meta, "other", 0);
}

py::dict static_request_base = py::dict(request);
static_request_base["mode"] = py::str("static");
py::dict static_input_base = require_dict(static_request_base, "input", "request");
py::dict static_settings_base = require_dict(static_input_base, "settings", "input");
int nelm = 0;
if (static_settings_base.contains("nelm")) {
  nelm = py::cast<int>(static_settings_base["nelm"]);
}
if (nelm <= 0 || nelm < 60) {
  static_settings_base["nelm"] = 60;
}
if (compute_stress) {
  static_settings_base["compute_stress"] = true;
}
static_input_base["settings"] = static_settings_base;
static_request_base["input"] = static_input_base;

py::dict last_output;
py::dict last_diagnostics;
py::dict last_run_meta;
bool have_last_payload = false;
py::list ionic_trace;

bool converged_ionic = false;
std::string ionic_stop_reason = "other";
int ionic_steps = 0;
int scf_evaluations = 0;
std::optional<double> prev_energy_free_ev;

const int n_atoms = static_cast<int>(relax_state.atom_frac_positions.size());
const int n_iter = (nsw > 0) ? nsw : 1;
for (int ionic_step = 1; ionic_step <= n_iter; ++ionic_step) {
  py::dict step_request = py::dict(static_request_base);
  py::dict step_input = require_dict(step_request, "input", "request");
  step_input["structure"] = build_relax_structure_dict(
      relax_state.lattice_ang,
      relax_state.atom_meta,
      relax_state.atom_frac_positions,
      true);
  step_request["input"] = step_input;

  py::dict step_result = execute_static_case(step_request);
  ++scf_evaluations;

  py::dict output = (step_result.contains("output") && py::isinstance<py::dict>(step_result["output"]))
      ? py::cast<py::dict>(step_result["output"])
      : make_error_output(
          "RUNTIME_ERROR",
          "POSTPROCESS",
          "cpp_core relax driver received malformed static output");
  py::dict diagnostics = (step_result.contains("diagnostics")
          && py::isinstance<py::dict>(step_result["diagnostics"]))
      ? py::cast<py::dict>(step_result["diagnostics"])
      : py::dict();
  py::dict run_meta_step = (step_result.contains("run_meta")
          && py::isinstance<py::dict>(step_result["run_meta"]))
      ? py::cast<py::dict>(step_result["run_meta"])
      : py::dict(run_meta);

  last_output = output;
  last_diagnostics = diagnostics;
  last_run_meta = run_meta_step;
  have_last_payload = true;
  ionic_steps = ionic_step;

  if (!output.contains("status") || py::cast<std::string>(output["status"]) != "ok") {
    break;
  }

  const auto forces_opt = parse_output_forces_ev_per_ang(output, n_atoms);
  if (!forces_opt.has_value()) {
    last_output = make_error_output(
        "RUNTIME_ERROR",
        "POSTPROCESS",
        "cpp_core relax driver requires well-formed forces_ev_per_a from static output");
    break;
  }
  const std::vector<materialdft::Vec3d>& forces_raw = *forces_opt;

  std::optional<StressKbarRows> stress_kbar;
  if (compute_stress) {
    stress_kbar = parse_output_stress_kbar_rows(output);
    if (!stress_kbar.has_value()) {
      last_output = make_error_output(
          "RUNTIME_ERROR",
          "IONIC",
          "ISIF=3/4/7 requires stress_kbar in cpp_core relax driver");
      break;
    }
  }

  std::vector<materialdft::Vec3d> forces_projected = forces_raw;
  for (int ia = 0; ia < n_atoms; ++ia) {
    for (int dim = 0; dim < 3; ++dim) {
      if (!relax_state.selective_mask[static_cast<std::size_t>(ia)][static_cast<std::size_t>(dim)]) {
        forces_projected[static_cast<std::size_t>(ia)][static_cast<std::size_t>(dim)] = 0.0;
      }
    }
  }

  double max_force_ev_per_ang = 0.0;
  for (const auto& force : forces_projected) {
    max_force_ev_per_ang = std::max(max_force_ev_per_ang, vec3_norm(force));
  }
  if (isif == 7) {
    max_force_ev_per_ang = 0.0;
  }

  const double cell_metric_kbar = compute_stress
      ? relax_cell_metric_kbar(*stress_kbar, isif)
      : 0.0;
  const bool cell_converged = (!compute_stress) || (cell_metric_kbar <= RELAX_DEFAULT_CELL_TOL_KBAR);

  double energy_free_ev = 0.0;
  if (output.contains("energy_free_ev")) {
    energy_free_ev = py::cast<double>(output["energy_free_ev"]);
  } else {
    last_output = make_error_output(
        "RUNTIME_ERROR",
        "POSTPROCESS",
        "cpp_core relax driver requires energy_free_ev in static output");
    break;
  }

  const py::dict step_structure = build_relax_structure_dict(
      relax_state.lattice_ang,
      relax_state.atom_meta,
      relax_state.atom_frac_positions,
      true);
  py::dict step_trace = py::dict(
      "ionic_step"_a = ionic_step,
      "energy_free_ev"_a = energy_free_ev,
      "max_force_ev_per_a"_a = max_force_ev_per_ang,
      "scf_steps"_a = output.contains("scf_steps")
          ? py::reinterpret_borrow<py::object>(output["scf_steps"])
          : py::none(),
      "positions_direct"_a = step_structure["atoms"],
      "lattice_ang"_a = step_structure["lattice"],
      "forces_ev_per_a"_a = output["forces_ev_per_a"]);
  if (compute_stress && stress_kbar.has_value()) {
    step_trace["stress_kbar"] = output["stress_kbar"];
    step_trace["cell_metric_kbar"] = cell_metric_kbar;
  }
  ionic_trace.append(step_trace);

  bool ionic_converged = false;
  std::string stop_reason = "force_threshold";
  if (!has_ediffg || ediffg < 0.0) {
    const double force_tol = has_ediffg ? std::abs(ediffg) : RELAX_DEFAULT_FORCE_TOL_EV_PER_ANG;
    ionic_converged = (max_force_ev_per_ang <= force_tol);
    stop_reason = "force_threshold";
  } else {
    stop_reason = "energy_threshold";
    ionic_converged = prev_energy_free_ev.has_value()
        && (std::abs(energy_free_ev - *prev_energy_free_ev) <= ediffg);
  }
  if (compute_stress) {
    ionic_converged = ionic_converged && cell_converged;
  }
  if (ionic_converged) {
    converged_ionic = true;
    ionic_stop_reason = stop_reason;
    break;
  }
  if (ionic_step == n_iter) {
    ionic_stop_reason = "nsw_limit";
    break;
  }

  // Ions: simple force-aligned update in Cartesian space with POTIM-scaled max step.
  const materialdft::Mat3d inv_r_ang = materialdft::inv3(relax_state.lattice_ang);
  if (max_force_ev_per_ang > 1e-16) {
    const double step_scale = potim_ang / max_force_ev_per_ang;
    for (int ia = 0; ia < n_atoms; ++ia) {
      const auto& force = forces_projected[static_cast<std::size_t>(ia)];
      materialdft::Vec3d cart = materialdft::matvec(
          relax_state.lattice_ang,
          relax_state.atom_frac_positions[static_cast<std::size_t>(ia)]);
      cart[0] += step_scale * force[0];
      cart[1] += step_scale * force[1];
      cart[2] += step_scale * force[2];
      relax_state.atom_frac_positions[static_cast<std::size_t>(ia)] = materialdft::matvec(inv_r_ang, cart);
    }
  }

  // Cell: update lattice from stress for ISIF 3/4/7.
  if (compute_stress && stress_kbar.has_value()) {
    relax_state.lattice_ang = update_lattice_from_relax_stress(
        relax_state.lattice_ang,
        *stress_kbar,
        isif,
        potim_ang);
  }

  prev_energy_free_ev = energy_free_ev;
}

if (!have_last_payload) {
  return make_error_result(
      "RUNTIME_ERROR",
      "POSTPROCESS",
      "cpp_core relax execution produced no static payload",
      run_meta,
      "other",
      0);
}
if (!converged_ionic && ionic_stop_reason == "other") {
  ionic_stop_reason = "nsw_limit";
}

py::dict output = py::dict(last_output);
py::list output_warnings;
if (output.contains("warnings") && py::isinstance<py::list>(output["warnings"])) {
  output_warnings = py::cast<py::list>(output["warnings"]);
}
for (const auto& warning : relax_warnings) {
  output_warnings.append(warning);
}
if (py::len(output_warnings) > 0) {
  output["warnings"] = output_warnings;
}

output["converged_ionic"] = converged_ionic;
output["ionic_stop_reason"] = ionic_stop_reason;
output["ionic_steps"] = (nsw > 0) ? ionic_steps : 0;
output["final_structure"] = build_relax_structure_dict(
    relax_state.lattice_ang,
    relax_state.atom_meta,
    relax_state.atom_frac_positions,
    true);
output["ionic_trajectory"] = ionic_trace;

if (output.contains("status")
    && py::cast<std::string>(output["status"]) == "ok"
    && nsw > 0
    && !converged_ionic) {
  output["status"] = "error";
  output["error"] = py::dict(
      "type"_a = "IONIC_NOT_CONVERGED",
      "stage"_a = "IONIC",
      "message"_a = "Ionic optimization stopped before convergence criteria were met");
}

py::dict diagnostics = py::dict(last_diagnostics);
diagnostics["ionic"] = py::dict(
    "available"_a = true,
    "steps"_a = output["ionic_steps"],
    "converged"_a = converged_ionic,
    "stop_reason"_a = ionic_stop_reason,
    "algorithm"_a = (optimizer_ibrion == 1 ? "lbfgs" : "conjugate_gradient"),
    "ibrion"_a = ibrion,
    "isif"_a = isif,
    "ediffg"_a = has_ediffg ? py::object(py::float_(ediffg)) : py::none(),
    "potim_ang"_a = potim_ang,
    "cell_tol_kbar"_a = (isif > 2 ? py::object(py::float_(RELAX_DEFAULT_CELL_TOL_KBAR)) : py::none()),
    "scf_evaluations"_a = scf_evaluations,
    "trace"_a = ionic_trace);
diagnostics["relax_history"] = ionic_trace;

py::dict wrapped_run_meta = py::dict(last_run_meta);
wrapped_run_meta["mode"] = "relax";
wrapped_run_meta["relax_driver"] = "cpp_core_execute_case_ionic_loop";
wrapped_run_meta["ibrion"] = ibrion;
wrapped_run_meta["isif"] = isif;
wrapped_run_meta["nsw"] = nsw;
wrapped_run_meta["potim_ang"] = potim_ang;
wrapped_run_meta["ediffg"] = has_ediffg ? py::object(py::float_(ediffg)) : py::none();
wrapped_run_meta["ionic_steps"] = output["ionic_steps"];
wrapped_run_meta["converged_ionic"] = converged_ionic;
wrapped_run_meta["ionic_stop_reason"] = ionic_stop_reason;
wrapped_run_meta["scf_evaluations"] = scf_evaluations;

return make_result(output, diagnostics, wrapped_run_meta);

}

}  // namespace materialdft
