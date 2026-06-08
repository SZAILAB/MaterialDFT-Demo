#pragma once

#include <string>
#include <sstream>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "scf.h"

namespace py = pybind11;

py::list double_matrix_to_pylist(const std::vector<std::vector<double>>& rows);

void append_raw_spectrum_channel_rows(
    py::list* rows_out,
    const std::vector<std::vector<double>>& eigenvalues_by_k_ha,
    const std::vector<std::vector<double>>& raw_occupations_by_k,
    int isp);

py::list build_end_of_step_raw_spectrum_rows(const materialdft::ScfResult& scf, int ispin);

std::string format_fortran_scientific(double value);

void append_celtot_iter_channel_text(
    std::ostringstream* out,
    const std::vector<std::vector<double>>& eigenvalues_by_k_ha,
    const std::vector<std::vector<double>>& raw_occupations_by_k,
    int isp);

std::string build_celtot_iter_text(const materialdft::ScfResult& scf, int ispin);

void append_raw_spectrum_surface_output(py::dict& output, const materialdft::ScfResult& scf, int ispin);

std::vector<double> potential_ha_to_ev(std::vector<double> potential_r_ha);
