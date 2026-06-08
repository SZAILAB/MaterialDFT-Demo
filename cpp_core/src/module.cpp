#include <pybind11/pybind11.h>

namespace py = pybind11;

void bind_materialdft_cpp_core(py::module_& m);

PYBIND11_MODULE(_materialdft_cpp_core, m) {
  bind_materialdft_cpp_core(m);
}
