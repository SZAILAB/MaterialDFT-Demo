cmake_minimum_required(VERSION 3.20)

project(materialdft_cpp_core LANGUAGES CXX)

option(MaterialDFT_ALLOW_PYBIND11_FETCH "Allow downloading pybind11 if it is not available locally" ON)

find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  if(NOT MaterialDFT_ALLOW_PYBIND11_FETCH)
    message(
      FATAL_ERROR
      "pybind11 was not found in the local toolchain and MaterialDFT_ALLOW_PYBIND11_FETCH=OFF. "
      "Install pybind11 (e.g. pybind11-dev) or reconfigure with MaterialDFT_ALLOW_PYBIND11_FETCH=ON."
    )
  endif()
  include(FetchContent)
  FetchContent_Declare(
    pybind11
    URL https://github.com/pybind/pybind11/archive/refs/tags/v2.13.6.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(pybind11)
endif()

pybind11_add_module(_materialdft_cpp_core NO_EXTRAS
    cpp_core/src/module.cpp
    cpp_core/src/module_basic_tests.cpp
    cpp_core/src/module_bindings.cpp
    cpp_core/src/module_hamiltonian_tests.cpp
    cpp_core/src/module_impl.cpp
    cpp_core/src/module_paw_diagnostic_tests.cpp
    cpp_core/src/module_physics_tests.cpp
    cpp_core/src/module_case_input.cpp
    cpp_core/src/module_energy_output.cpp
    cpp_core/src/module_initial_density.cpp
    cpp_core/src/module_output_io.cpp
    cpp_core/src/oszicar_io.cpp
    cpp_core/src/module_potential_prepare.cpp
    cpp_core/src/module_potcar_density.cpp
    cpp_core/src/module_potcar_io.cpp
    cpp_core/src/module_py_utils.cpp
    cpp_core/src/module_relax_driver.cpp
    cpp_core/src/module_relax_helpers.cpp
    cpp_core/src/module_pseudopotential_tests.cpp
    cpp_core/src/module_scf_tests.cpp
    cpp_core/src/module_solver_tests.cpp
    cpp_core/src/lattice.cpp
    cpp_core/src/pw_basis.cpp
    cpp_core/src/kpoints.cpp
    cpp_core/src/symmetry.cpp
    cpp_core/src/fft3d.cpp
    cpp_core/src/pseudo_upf.cpp
    cpp_core/src/potcar_parser.cpp
    cpp_core/src/paw_projector.cpp
    cpp_core/src/paw_hamiltonian.cpp
    cpp_core/src/paw_forces_stress.cpp
    cpp_core/src/paw_runtime.cpp
    cpp_core/src/paw_one_center.cpp
    cpp_core/src/paw_initial_density.cpp
    cpp_core/src/paw_energy_terms.cpp
    cpp_core/src/paw_runtime_options.cpp
    cpp_core/src/paw_onsite_hamiltonian_runtime.cpp
    cpp_core/src/paw_nonlocal_runtime.cpp
    cpp_core/src/paw_augmentation_runtime.cpp
    cpp_core/src/paw_overlap_runtime.cpp
    cpp_core/src/potential.cpp
    cpp_core/src/ewald.cpp
    cpp_core/src/hamiltonian.cpp
    cpp_core/src/nonlocal.cpp
    cpp_core/src/eigensolver.cpp
    cpp_core/src/davidson.cpp
    cpp_core/src/rmmdiis.cpp
    cpp_core/src/mixing.cpp
    cpp_core/src/occupations.cpp
    cpp_core/src/scf.cpp
    cpp_core/src/density_symmetry.cpp
)
target_compile_features(_materialdft_cpp_core PRIVATE cxx_std_17)
target_include_directories(_materialdft_cpp_core PRIVATE cpp_core/src)

# --- OpenMP (optional) ---
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(_materialdft_cpp_core PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(_materialdft_cpp_core PRIVATE MaterialDFT_HAS_OPENMP)
endif()

# --- FFTW3 (required) ---
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3 REQUIRED fftw3)
target_include_directories(_materialdft_cpp_core PRIVATE ${FFTW3_INCLUDE_DIRS})
target_link_libraries(_materialdft_cpp_core PRIVATE ${FFTW3_LIBRARIES})
target_link_directories(_materialdft_cpp_core PRIVATE ${FFTW3_LIBRARY_DIRS})

# --- FFTW3 threads (optional) ---
pkg_check_modules(FFTW3_THREADS QUIET fftw3_threads)
if(FFTW3_THREADS_FOUND)
    target_include_directories(_materialdft_cpp_core PRIVATE ${FFTW3_THREADS_INCLUDE_DIRS})
    target_link_libraries(_materialdft_cpp_core PRIVATE ${FFTW3_THREADS_LIBRARIES})
    target_link_directories(_materialdft_cpp_core PRIVATE ${FFTW3_THREADS_LIBRARY_DIRS})
    target_compile_definitions(_materialdft_cpp_core PRIVATE MaterialDFT_HAS_FFTW_THREADS)
endif()

# --- LAPACK (enabled by default from Step 3 onwards for eigensolver) ---
option(MaterialDFT_USE_LAPACK "Enable LAPACK for dense eigensolvers" ON)
if(MaterialDFT_USE_LAPACK)
    find_package(LAPACK REQUIRED)
    target_link_libraries(_materialdft_cpp_core PRIVATE ${LAPACK_LIBRARIES})
    target_compile_definitions(_materialdft_cpp_core PRIVATE MaterialDFT_HAS_LAPACK)
endif()

# --- Libxc (optional, needed from Step 2 onwards) ---
option(MaterialDFT_USE_LIBXC "Enable Libxc for XC functionals" OFF)
set(MaterialDFT_LIBXC_PREFIX "" CACHE PATH "Custom install prefix for Libxc (adds to CMAKE_PREFIX_PATH)")
if(MaterialDFT_USE_LIBXC)
    if(MaterialDFT_LIBXC_PREFIX)
        list(APPEND CMAKE_PREFIX_PATH "${MaterialDFT_LIBXC_PREFIX}")
    endif()
    # Try cmake config first (installed via cmake), then fall back to pkg-config
    find_package(Libxc CONFIG QUIET)
    if(Libxc_FOUND)
        target_link_libraries(_materialdft_cpp_core PRIVATE Libxc::xc)
    else()
        pkg_check_modules(LIBXC REQUIRED libxc>=6.0)
        target_include_directories(_materialdft_cpp_core PRIVATE ${LIBXC_INCLUDE_DIRS})
        target_link_libraries(_materialdft_cpp_core PRIVATE ${LIBXC_LIBRARIES})
        target_link_directories(_materialdft_cpp_core PRIVATE ${LIBXC_LIBRARY_DIRS})
    endif()
    target_compile_definitions(_materialdft_cpp_core PRIVATE MaterialDFT_HAS_LIBXC)
endif()

set(MaterialDFT_PY_HEADERS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/python_headers/include")

find_package(Python3 COMPONENTS Interpreter Development.Module QUIET)
if(Python3_Development.Module_FOUND)
  target_include_directories(_materialdft_cpp_core PRIVATE ${Python3_INCLUDE_DIRS})
else()
  message(
    WARNING
    "Python3 development headers not found in system toolchain. Falling back to vendored headers under "
    "third_party/python_headers/."
  )

  file(GLOB MaterialDFT_VENDORED_PY_HEADERS "${MaterialDFT_PY_HEADERS_ROOT}/python*/Python.h")
  if(NOT MaterialDFT_VENDORED_PY_HEADERS)
    message(
      FATAL_ERROR
      "No vendored Python headers found under third_party/python_headers/include. "
      "Install python3-dev or provide vendored headers."
    )
  endif()
  list(GET MaterialDFT_VENDORED_PY_HEADERS 0 MaterialDFT_VENDORED_PY_HEADER)
  get_filename_component(MaterialDFT_PY_HEADERS "${MaterialDFT_VENDORED_PY_HEADER}" DIRECTORY)
  file(GLOB MaterialDFT_PY_HEADERS_ARCH "${MaterialDFT_PY_HEADERS_ROOT}/*/python*")

  target_include_directories(
    _materialdft_cpp_core
    PRIVATE
      "${MaterialDFT_PY_HEADERS}"
      "${MaterialDFT_PY_HEADERS_ROOT}"
      ${MaterialDFT_PY_HEADERS_ARCH}
  )
endif()
