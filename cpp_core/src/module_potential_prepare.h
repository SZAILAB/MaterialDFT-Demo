#pragma once

#include "potcar_parser.h"
#include "pseudo_upf.h"
#include "paw_runtime_options.h"

#include <optional>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace materialdft {
namespace py = pybind11;

struct PreparedCasePotentials {
  std::vector<UpfPseudoData> pseudos;
  std::vector<PotcarDataset> paw_datasets;
};

std::optional<py::dict> prepare_case_potentials(
    const py::dict& request,
    py::dict& run_meta,
    const std::vector<std::string>& species_elements,
    bool paw_mode,
    double ecut_ev,
    const PawRuntimeOptions& paw_options,
    PreparedCasePotentials* out);

}  // namespace materialdft
