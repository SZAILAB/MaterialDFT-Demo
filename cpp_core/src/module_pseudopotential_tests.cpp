#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "types.h"
#include "lattice.h"
#include "pw_basis.h"
#include "pw_index.h"
#include "pseudo_upf.h"
#include "potcar_parser.h"
#include "module_potcar_density.h"

namespace py = pybind11;
using namespace pybind11::literals;

// test_upf_parse: parse a UPF file and return minimal metadata and array stats
// ---------------------------------------------------------------------------
py::dict test_upf_parse(const std::string& upf_path) {
    const auto pseudo = materialdft::parse_upf_minimal(upf_path);

    py::dict result;
    result["element"] = pseudo.element;
    result["z_valence"] = pseudo.z_valence;
    result["mesh_size"] = pseudo.mesh_size;
    result["r_size"] = static_cast<int>(pseudo.radial_grid_bohr.size());
    result["v_local_size"] = static_cast<int>(pseudo.local_potential_ha.size());
    result["r_min_bohr"] = pseudo.radial_grid_bohr.front();
    result["r_max_bohr"] = pseudo.radial_grid_bohr.back();
    result["v_local_min_ha"] = *std::min_element(pseudo.local_potential_ha.begin(), pseudo.local_potential_ha.end());
    result["v_local_max_ha"] = *std::max_element(pseudo.local_potential_ha.begin(), pseudo.local_potential_ha.end());
    result["n_projectors"] = pseudo.n_projectors;
    py::list projector_l;
    for (int l : pseudo.projector_l) {
        projector_l.append(l);
    }
    result["projector_l"] = projector_l;
    py::list projector_sizes;
    for (const auto& beta : pseudo.projector_beta_r) {
        projector_sizes.append(static_cast<int>(beta.size()));
    }
    result["projector_sizes"] = projector_sizes;
    py::list dij_rows;
    bool dij_symmetric = true;
    for (int i = 0; i < pseudo.n_projectors; ++i) {
        py::list row;
        for (int j = 0; j < pseudo.n_projectors; ++j) {
            const double value = pseudo.dij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            row.append(value);
            if (std::abs(value - pseudo.dij[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]) > 1e-12) {
                dij_symmetric = false;
            }
        }
        dij_rows.append(row);
    }
    result["dij"] = dij_rows;
    result["dij_ha"] = dij_rows;
    result["dij_symmetric"] = dij_symmetric;

    bool nondecreasing = true;
    for (std::size_t i = 1; i < pseudo.radial_grid_bohr.size(); ++i) {
        if (pseudo.radial_grid_bohr[i] < pseudo.radial_grid_bohr[i - 1]) {
            nondecreasing = false;
            break;
        }
    }
    result["r_nondecreasing"] = nondecreasing;
    return result;
}

// ---------------------------------------------------------------------------
// test_potcar_parse: parse POTCAR and return dataset-level PAW metadata.
// ---------------------------------------------------------------------------
py::dict test_potcar_parse(const std::string& potcar_path) {
    const auto datasets = materialdft::parse_potcar(potcar_path);

    py::list dataset_list;
    for (const auto& ds : datasets) {
        py::dict item;
        item["titel"] = ds.titel;
        item["element"] = ds.element;
        item["enmax_ev"] = ds.enmax_ev;
        item["zval"] = ds.zval;
        item["mass_amu"] = ds.mass_amu;
        item["eatom_ev"] = ds.eatom_ev;
        item["pscenc_ev"] = ds.pscenc_ev;
        item["dexc_ev"] = ds.dexc_ev;
        item["has_kinetic_error_table"] = ds.has_kinetic_error_table;
        item["kinetic_error_ndata"] = ds.kinetic_error_ndata;
        item["kinetic_error_step_start_ev"] = ds.kinetic_error_step_start_ev;
        item["kinetic_error_step_factor"] = ds.kinetic_error_step_factor;
        item["kinetic_error_values_size"] = static_cast<int>(ds.kinetic_error_values_ev.size());
        item["kinetic_error_first_ev"] = ds.kinetic_error_values_ev.empty()
            ? 0.0
            : ds.kinetic_error_values_ev.front();
        item["kinetic_error_last_ev"] = ds.kinetic_error_values_ev.empty()
            ? 0.0
            : ds.kinetic_error_values_ev.back();
        item["has_eatom"] = ds.has_eatom;
        item["has_pscenc"] = ds.has_pscenc;
        item["has_dexc"] = ds.has_dexc;
        item["local_potential_qmax_ang_inv"] = ds.local_potential_qmax_ang_inv;
        item["nonlocal_projector_qmax_ang_inv"] = ds.nonlocal_projector_qmax_ang_inv;
        item["rmax_bohr"] = ds.rmax_bohr;
        item["raug"] = ds.raug;
        item["rdep_bohr"] = ds.rdep_bohr;
        item["rdept_bohr"] = ds.rdept_bohr;
        item["paw_radial_sets_radius_ang"] = ds.paw_radial_sets_radius_ang;
        item["paw_radial_sets_radius_bohr"] = ds.paw_radial_sets_radius_bohr;
        item["radial_grid_size"] = ds.radial_grid_size;
        item["grid_size"] = static_cast<int>(ds.radial_grid.size());
        item["local_potential_size"] = static_cast<int>(ds.local_potential.size());
        item["augmentation_size"] = static_cast<int>(ds.augmentation_charges.size());
        item["atomic_occupancies_size"] = static_cast<int>(ds.atomic_occupancies.size());
        item["atomic_rho_size"] = static_cast<int>(ds.atomic_rho.size());
        item["atomic_rho_qmax"] = ds.atomic_rho_qmax;
        item["atomic_rho_has_uniform_q_grid"] = ds.atomic_rho_has_uniform_q_grid;
        item["atomic_rho_g0"] = ds.atomic_rho.empty() ? 0.0 : ds.atomic_rho.front();
        item["core_charge_size"] = static_cast<int>(ds.core_charge.size());
        item["core_charge_pseudized_size"] = static_cast<int>(ds.core_charge_pseudized.size());
        item["n_pseudo_partial_waves"] = static_cast<int>(ds.pseudo_partial_waves.size());
        item["n_ae_partial_waves"] = static_cast<int>(ds.ae_partial_waves.size());

        double core_max_abs = 0.0;
        for (double v : ds.core_charge) {
            core_max_abs = std::max(core_max_abs, std::abs(v));
        }
        item["core_charge_max_abs"] = core_max_abs;
        item["core_charge_nonzero"] = core_max_abs > 1e-14;

        int n_projectors_total = 0;
        py::list channels;
        for (const auto& channel : ds.nonlocal_channels) {
            py::dict ch;
            ch["l"] = channel.l;
            ch["n_projectors"] = channel.n_projectors;
            ch["radius"] = channel.radius;
            ch["d0_rows"] = static_cast<int>(channel.d0_matrix.size());
            int d0_cols = 0;
            if (!channel.d0_matrix.empty()) {
                d0_cols = static_cast<int>(channel.d0_matrix.front().size());
            }
            ch["d0_cols"] = d0_cols;
            ch["n_projector_real"] = static_cast<int>(channel.projector_real.size());
            ch["n_projector_reciprocal"] = static_cast<int>(channel.projector_reciprocal.size());
            channels.append(ch);
            n_projectors_total += channel.n_projectors;
        }
        item["nonlocal_channels"] = channels;
        item["n_nonlocal_channels"] = static_cast<int>(ds.nonlocal_channels.size());
        item["n_projectors_total"] = n_projectors_total;
        dataset_list.append(item);
    }

    py::dict out;
    out["n_datasets"] = static_cast<int>(datasets.size());
    out["datasets"] = dataset_list;
    return out;
}

// ---------------------------------------------------------------------------
// test_potcar_kinetic_error: interpolate kinetic-error table at ENCUT and
// expose VASP-style corrected EATOM magnitude.
// ---------------------------------------------------------------------------
py::dict test_potcar_kinetic_error(const std::string& potcar_path, double encut_ev, int dataset_index) {
    const auto datasets = materialdft::parse_potcar(potcar_path);
    if (datasets.empty()) {
        throw std::invalid_argument("test_potcar_kinetic_error: no datasets parsed from POTCAR");
    }
    if (dataset_index < 0 || dataset_index >= static_cast<int>(datasets.size())) {
        throw std::invalid_argument("test_potcar_kinetic_error: dataset_index out of range");
    }

    const auto& ds = datasets[static_cast<std::size_t>(dataset_index)];
    const double kinetic_error_ev = materialdft::interpolate_potcar_kinetic_error_ev(ds, encut_ev);

    py::dict out;
    out["element"] = ds.element;
    out["has_kinetic_error_table"] = ds.has_kinetic_error_table;
    out["kinetic_error_ndata"] = ds.kinetic_error_ndata;
    out["kinetic_error_step_start_ev"] = ds.kinetic_error_step_start_ev;
    out["kinetic_error_step_factor"] = ds.kinetic_error_step_factor;
    out["encut_ev"] = encut_ev;
    out["eatom_ev"] = ds.eatom_ev;
    out["kinetic_error_ev"] = kinetic_error_ev;
    out["eatom_corrected_ev"] = ds.eatom_ev - kinetic_error_ev;
    return out;
}

py::dict analyze_full_grid_hermitian_symmetry(
    const std::vector<materialdft::Complex>& values,
    int nx,
    int ny,
    int nz
) {
  if (static_cast<int>(values.size()) != nx * ny * nz) {
    throw std::invalid_argument("analyze_full_grid_hermitian_symmetry: grid/value size mismatch");
  }

  double max_pair_abs = 0.0;
  double max_real_even_abs = 0.0;
  double max_imag_odd_abs = 0.0;
  int pair_count = 0;
  for (int ix = 0; ix < nx; ++ix) {
    const int mx = materialdft::wrap_index(-materialdft::signed_miller_from_fft_index(ix, nx), nx);
    for (int iy = 0; iy < ny; ++iy) {
      const int my = materialdft::wrap_index(-materialdft::signed_miller_from_fft_index(iy, ny), ny);
      for (int iz = 0; iz < nz; ++iz) {
        const int mz = materialdft::wrap_index(-materialdft::signed_miller_from_fft_index(iz, nz), nz);
        const int idx = materialdft::flat_index_3d(ix, iy, iz, ny, nz);
        const int midx = materialdft::flat_index_3d(mx, my, mz, ny, nz);
        const materialdft::Complex pair_err =
            values[static_cast<std::size_t>(idx)]
            - std::conj(values[static_cast<std::size_t>(midx)]);
        max_pair_abs = std::max(max_pair_abs, std::abs(pair_err));
        max_real_even_abs = std::max(
            max_real_even_abs,
            std::abs(std::real(values[static_cast<std::size_t>(idx)])
                     - std::real(values[static_cast<std::size_t>(midx)])));
        max_imag_odd_abs = std::max(
            max_imag_odd_abs,
            std::abs(std::imag(values[static_cast<std::size_t>(idx)])
                     + std::imag(values[static_cast<std::size_t>(midx)])));
        pair_count += 1;
      }
    }
  }

  const int gamma_idx = materialdft::flat_index_3d(0, 0, 0, ny, nz);
  py::dict out;
  out["pair_count"] = pair_count;
  out["max_pair_abs"] = max_pair_abs;
  out["max_real_even_abs"] = max_real_even_abs;
  out["max_imag_odd_abs"] = max_imag_odd_abs;
  out["gamma_real"] = std::real(values[static_cast<std::size_t>(gamma_idx)]);
  out["gamma_imag"] = std::imag(values[static_cast<std::size_t>(gamma_idx)]);
  out["gamma_imag_abs"] = std::abs(std::imag(values[static_cast<std::size_t>(gamma_idx)]));
  return out;
}

py::dict test_potcar_atomic_rho_reciprocal_initial_density(
    const std::string& potcar_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev,
    int dataset_index
) {
    const auto datasets = materialdft::parse_potcar(potcar_path);
    if (datasets.empty()) {
        throw std::invalid_argument(
            "test_potcar_atomic_rho_reciprocal_initial_density: no datasets parsed from POTCAR");
    }
    if (dataset_index < 0 || dataset_index >= static_cast<int>(datasets.size())) {
        throw std::invalid_argument(
            "test_potcar_atomic_rho_reciprocal_initial_density: dataset_index out of range");
    }
    if (!(std::isfinite(ecut_ev) && ecut_ev > 0.0)) {
        throw std::invalid_argument(
            "test_potcar_atomic_rho_reciprocal_initial_density: ecut_ev must be positive and finite");
    }

    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }
    std::vector<materialdft::Vec3d> atoms_frac;
    atoms_frac.reserve(static_cast<std::size_t>(py::len(atom_frac_positions)));
    for (const auto& item : atom_frac_positions) {
        py::list p = py::cast<py::list>(item);
        atoms_frac.push_back(
            materialdft::Vec3d{
                py::cast<double>(p[0]),
                py::cast<double>(p[1]),
                py::cast<double>(p[2]),
            }
        );
    }
    if (atoms_frac.empty()) {
        throw std::invalid_argument(
            "test_potcar_atomic_rho_reciprocal_initial_density: atom_frac_positions must not be empty");
    }

    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);
    const auto pw = materialdft::PlaneWaveBasis::build(lattice, ecut_ev * materialdft::EV_TO_HA);
    const auto& dataset = datasets[static_cast<std::size_t>(dataset_index)];
    std::vector<double> species_reference_charges;
    std::vector<double> species_qmax;
    std::vector<materialdft::Complex> rho_g;
    const auto rho_r = build_potcar_atomic_rho_reciprocal_initial_density(
        pw,
        {dataset},
        atoms_frac,
        std::vector<int>(atoms_frac.size(), 0),
        &species_reference_charges,
        &species_qmax,
        &rho_g);

    const double dv = lattice.volume / static_cast<double>(rho_r.size());
    double integral = 0.0;
    double rho_min = std::numeric_limits<double>::infinity();
    double rho_max = -std::numeric_limits<double>::infinity();
    for (double value : rho_r) {
        integral += value * dv;
        rho_min = std::min(rho_min, value);
        rho_max = std::max(rho_max, value);
    }

    py::dict out;
    py::list rho_r_py;
    for (double value : rho_r) {
        rho_r_py.append(value);
    }
    out["element"] = dataset.element;
    out["n_atoms"] = static_cast<int>(atoms_frac.size());
    out["fft_size"] = py::make_tuple(pw.fft_size[0], pw.fft_size[1], pw.fft_size[2]);
    out["fft_size_soft"] = py::make_tuple(
        pw.fft_size_soft[0], pw.fft_size_soft[1], pw.fft_size_soft[2]);
    out["fft_size_fine"] = py::make_tuple(
        pw.fft_size_fine[0], pw.fft_size_fine[1], pw.fft_size_fine[2]);
    out["rho_r"] = rho_r_py;
    out["integral"] = integral;
    out["rho_min"] = std::isfinite(rho_min) ? rho_min : 0.0;
    out["rho_max"] = std::isfinite(rho_max) ? rho_max : 0.0;
    out["reference_charge_single_atom"] =
        species_reference_charges.empty() ? 0.0 : species_reference_charges.front();
    out["atomic_rho_qmax"] = species_qmax.empty() ? 0.0 : species_qmax.front();
    out["atomic_rho_size"] = static_cast<int>(dataset.atomic_rho.size());
    out["rho_g_hermitian"] = analyze_full_grid_hermitian_symmetry(
        rho_g, pw.fft_size[0], pw.fft_size[1], pw.fft_size[2]);
    return out;
}
