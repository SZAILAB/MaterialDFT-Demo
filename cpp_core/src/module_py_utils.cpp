#include "module_py_utils.h"

#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "types.h"

using namespace pybind11::literals;

py::list double_matrix_to_pylist(const std::vector<std::vector<double>>& rows) {
  py::list out;
  for (const auto& row : rows) {
    py::list row_py;
    for (double value : row) {
      row_py.append(value);
    }
    out.append(row_py);
  }
  return out;
}

void append_raw_spectrum_channel_rows(
    py::list* rows_out,
    const std::vector<std::vector<double>>& eigenvalues_by_k_ha,
    const std::vector<std::vector<double>>& raw_occupations_by_k,
    int isp
) {
  if (rows_out == nullptr) {
    throw std::invalid_argument("append_raw_spectrum_channel_rows: rows_out must not be null");
  }
  if (eigenvalues_by_k_ha.empty() && raw_occupations_by_k.empty()) {
    return;
  }
  if (eigenvalues_by_k_ha.size() != raw_occupations_by_k.size()) {
    throw std::invalid_argument(
        "append_raw_spectrum_channel_rows: eigenvalue/raw occupation k-point size mismatch");
  }
  for (std::size_t ik = 0; ik < eigenvalues_by_k_ha.size(); ++ik) {
    const auto& evals_ha = eigenvalues_by_k_ha[ik];
    const auto& raw_occ = raw_occupations_by_k[ik];
    if (evals_ha.size() != raw_occ.size()) {
      throw std::invalid_argument(
          "append_raw_spectrum_channel_rows: eigenvalue/raw occupation band size mismatch");
    }
    for (std::size_t ib = 0; ib < evals_ha.size(); ++ib) {
      py::dict row;
      row["isp"] = isp;
      row["kpoint"] = static_cast<int>(ik) + 1;
      row["band"] = static_cast<int>(ib) + 1;
      row["celtot_real"] = evals_ha[ib] * materialdft::HA_TO_EV;
      row["celtot_imag"] = 0.0;
      row["fertot"] = raw_occ[ib];
      rows_out->append(row);
    }
  }
}

py::list build_end_of_step_raw_spectrum_rows(const materialdft::ScfResult& scf, int ispin) {
  py::list rows;
  if (ispin == 2
      && !scf.eigenvalues_by_k_up_ha.empty()
      && !scf.eigenvalues_by_k_dn_ha.empty()
      && !scf.raw_occupations_by_k_up.empty()
      && !scf.raw_occupations_by_k_dn.empty()) {
    append_raw_spectrum_channel_rows(
        &rows, scf.eigenvalues_by_k_up_ha, scf.raw_occupations_by_k_up, 1);
    append_raw_spectrum_channel_rows(
        &rows, scf.eigenvalues_by_k_dn_ha, scf.raw_occupations_by_k_dn, 2);
    return rows;
  }
  append_raw_spectrum_channel_rows(
      &rows, scf.eigenvalues_by_k_ha, scf.raw_occupations_by_k, 1);
  return rows;
}

std::string format_fortran_scientific(double value) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.16E", value);
  std::string raw(buffer);
  const std::size_t epos = raw.find('E');
  if (epos == std::string::npos) {
    return raw;
  }
  const std::string mantissa = raw.substr(0, epos);
  const int exponent = std::stoi(raw.substr(epos + 1));
  std::ostringstream out;
  out << mantissa << "E" << (exponent >= 0 ? "+" : "-")
      << std::setw(3) << std::setfill('0') << std::abs(exponent);
  return out.str();
}

void append_celtot_iter_channel_text(
    std::ostringstream* out,
    const std::vector<std::vector<double>>& eigenvalues_by_k_ha,
    const std::vector<std::vector<double>>& raw_occupations_by_k,
    int isp
) {
  if (out == nullptr) {
    throw std::invalid_argument("append_celtot_iter_channel_text: out must not be null");
  }
  if (eigenvalues_by_k_ha.size() != raw_occupations_by_k.size()) {
    throw std::invalid_argument(
        "append_celtot_iter_channel_text: eigenvalue/raw occupation k-point size mismatch");
  }
  for (std::size_t ik = 0; ik < eigenvalues_by_k_ha.size(); ++ik) {
    const auto& evals_ha = eigenvalues_by_k_ha[ik];
    const auto& raw_occ = raw_occupations_by_k[ik];
    if (evals_ha.size() != raw_occ.size()) {
      throw std::invalid_argument(
          "append_celtot_iter_channel_text: eigenvalue/raw occupation band size mismatch");
    }
    for (std::size_t ib = 0; ib < evals_ha.size(); ++ib) {
      (*out) << std::setw(8) << isp
             << std::setw(8) << (static_cast<int>(ik) + 1)
             << std::setw(8) << (static_cast<int>(ib) + 1)
             << " " << std::setw(27) << format_fortran_scientific(evals_ha[ib] * materialdft::HA_TO_EV)
             << " " << std::setw(27) << format_fortran_scientific(0.0)
             << " " << std::setw(27) << format_fortran_scientific(raw_occ[ib])
             << "\n";
    }
  }
}

std::string build_celtot_iter_text(const materialdft::ScfResult& scf, int ispin) {
  const bool have_spin_history = ispin == 2
      && !scf.eigenvalues_history_by_k_up_ha.empty()
      && !scf.eigenvalues_history_by_k_dn_ha.empty()
      && !scf.raw_occupations_history_by_k_up.empty()
      && !scf.raw_occupations_history_by_k_dn.empty();
  const bool have_scalar_history = !scf.eigenvalues_history_by_k_ha.empty()
      && !scf.raw_occupations_history_by_k.empty();
  if (!have_spin_history && !have_scalar_history) {
    return "";
  }

  std::ostringstream out;
  out << "# CELTOT and FERTOT for each SCF iteration\n";
  out << "# columns: isp kpoint band celtot_real celtot_imag fertot\n\n";

  if (ispin == 2
      && !scf.eigenvalues_history_by_k_up_ha.empty()
      && scf.eigenvalues_history_by_k_up_ha.size() == scf.eigenvalues_history_by_k_dn_ha.size()
      && scf.eigenvalues_history_by_k_up_ha.size() == scf.raw_occupations_history_by_k_up.size()
      && scf.eigenvalues_history_by_k_up_ha.size() == scf.raw_occupations_history_by_k_dn.size()) {
    for (std::size_t step = 0; step < scf.eigenvalues_history_by_k_up_ha.size(); ++step) {
      const auto& up_hist = scf.eigenvalues_history_by_k_up_ha[step];
      const auto& dn_hist = scf.eigenvalues_history_by_k_dn_ha[step];
      const int nkpts = static_cast<int>(up_hist.size());
      const int nb_tot = (nkpts > 0) ? static_cast<int>(up_hist[0].size()) : 0;
      out << "# ionic_step=" << std::setw(6) << 1
          << " scf_step=" << std::setw(6) << (static_cast<int>(step) + 1) << "\n";
      out << "# dims(nspin,nkpts,nb_tot)="
          << std::setw(8) << 2
          << std::setw(8) << nkpts
          << std::setw(8) << nb_tot << "\n";
      append_celtot_iter_channel_text(
          &out, up_hist, scf.raw_occupations_history_by_k_up[step], 1);
      append_celtot_iter_channel_text(
          &out, dn_hist, scf.raw_occupations_history_by_k_dn[step], 2);
    }
    return out.str();
  }

  for (std::size_t step = 0; step < scf.eigenvalues_history_by_k_ha.size(); ++step) {
    const auto& hist = scf.eigenvalues_history_by_k_ha[step];
    const int nkpts = static_cast<int>(hist.size());
    const int nb_tot = (nkpts > 0) ? static_cast<int>(hist[0].size()) : 0;
    out << "# ionic_step=" << std::setw(6) << 1
        << " scf_step=" << std::setw(6) << (static_cast<int>(step) + 1) << "\n";
    out << "# dims(nspin,nkpts,nb_tot)="
        << std::setw(8) << 1
        << std::setw(8) << nkpts
        << std::setw(8) << nb_tot << "\n";
    append_celtot_iter_channel_text(
        &out, hist, scf.raw_occupations_history_by_k[step], 1);
  }
  return out.str();
}

void append_raw_spectrum_surface_output(py::dict& output, const materialdft::ScfResult& scf, int ispin) {
  output["eigenvalues_by_k_ha"] = scf.eigenvalues_by_k_ha;
  output["occupations_by_k"] = scf.occupations_by_k;
  output["raw_occupations_by_k"] = double_matrix_to_pylist(scf.raw_occupations_by_k);
  if (ispin == 2) {
    output["eigenvalues_up_by_k_ha"] = scf.eigenvalues_by_k_up_ha;
    output["eigenvalues_dn_by_k_ha"] = scf.eigenvalues_by_k_dn_ha;
    output["occupations_up_by_k"] = scf.occupations_by_k_up;
    output["occupations_dn_by_k"] = scf.occupations_by_k_dn;
    output["raw_occupations_up_by_k"] = double_matrix_to_pylist(scf.raw_occupations_by_k_up);
    output["raw_occupations_dn_by_k"] = double_matrix_to_pylist(scf.raw_occupations_by_k_dn);
  }
  const py::list raw_spectrum_rows = build_end_of_step_raw_spectrum_rows(scf, ispin);
  output["end_of_step_raw_spectrum_rows"] = raw_spectrum_rows;
  output["end_of_step_raw_spectrum_row_count"] = py::len(raw_spectrum_rows);
  output["end_of_step_raw_spectrum_boundary"] = "post_occupation_recomputation";
  output["end_of_step_raw_spectrum_units"] = py::dict(
      "celtot_real"_a = "eV",
      "celtot_imag"_a = "eV",
      "fertot"_a = "raw_fraction");
  const std::string celtot_iter_text = build_celtot_iter_text(scf, ispin);
  if (!celtot_iter_text.empty()) {
    output["celtot_iter_text"] = celtot_iter_text;
  }
}

std::vector<double> potential_ha_to_ev(std::vector<double> potential_r_ha) {
  for (double& value : potential_r_ha) {
    value *= materialdft::HA_TO_EV;
  }
  return potential_r_ha;
}

