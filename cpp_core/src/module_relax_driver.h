#pragma once

#include <functional>

#include <pybind11/pybind11.h>

namespace materialdft {
namespace py = pybind11;

using ExecuteCaseFn = std::function<py::dict(const py::dict&)>;

py::dict execute_relax_case(
    const py::dict& request,
    const py::dict& run_meta,
    const ExecuteCaseFn& execute_static_case);

}  // namespace materialdft
