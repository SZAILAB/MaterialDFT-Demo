#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/complex.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "types.h"
#include "lattice.h"
#include "pw_basis.h"
#include "pseudo_upf.h"
#include "potcar_parser.h"
#include "potential.h"
#include "hamiltonian.h"
#include "nonlocal.h"
#include "eigensolver.h"

namespace py = pybind11;
using namespace pybind11::literals;

namespace materialdft {
std::vector<double> test_potcar_projector_cubic_lagrange_surface_values();
}

namespace {

double max_q_for_pw_and_kpoints(
    const materialdft::PlaneWaveBasis& pw,
    const std::vector<materialdft::Vec3d>& kpoints_frac
) {
  double q_max = 0.0;
  for (const auto& k_frac : kpoints_frac) {
    const materialdft::Vec3d k_cart = materialdft::matvec(pw.lattice.G, k_frac);
    for (const auto& g_int : pw.gvecs) {
      const materialdft::Vec3d g_cart = materialdft::matvec(pw.lattice.G, g_int);
      const materialdft::Vec3d gk{
          g_cart[0] + k_cart[0],
          g_cart[1] + k_cart[1],
          g_cart[2] + k_cart[2]};
      q_max = std::max(q_max, std::sqrt(materialdft::norm2(gk)));
    }
  }
  return q_max;
}

}  // namespace

py::dict test_local_potential_g(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    const py::list& gvec_list
) {
    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }
    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);
    const auto pseudo = materialdft::parse_upf_minimal(upf_path);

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

    std::vector<materialdft::Vec3i> gvecs;
    gvecs.reserve(static_cast<std::size_t>(py::len(gvec_list)));
    for (const auto& item : gvec_list) {
        py::list g = py::cast<py::list>(item);
        gvecs.push_back(
            materialdft::Vec3i{
                py::cast<int>(g[0]),
                py::cast<int>(g[1]),
                py::cast<int>(g[2]),
            }
        );
    }

    const auto values = materialdft::local_potential_g_single_species(pseudo, lattice, gvecs, atoms_frac);

    py::list values_out;
    py::list gnorms_out;
    bool has_gamma = false;
    py::object gamma_value = py::none();
    for (std::size_t i = 0; i < gvecs.size(); ++i) {
        values_out.append(values[i]);
        const materialdft::Vec3d gcart = materialdft::matvec(lattice.G, gvecs[i]);
        gnorms_out.append(materialdft::norm(gcart));
        if (gvecs[i][0] == 0 && gvecs[i][1] == 0 && gvecs[i][2] == 0) {
            has_gamma = true;
            gamma_value = py::cast(values[i]);
        }
    }

    py::dict result;
    result["element"] = pseudo.element;
    result["n_atoms"] = static_cast<int>(atoms_frac.size());
    result["n_g"] = static_cast<int>(gvecs.size());
    result["values"] = values_out;
    result["g_norms_bohr_inv"] = gnorms_out;
    result["has_gamma"] = has_gamma;
    result["gamma_value"] = gamma_value;
    return result;
}

// ---------------------------------------------------------------------------
// test_local_potential_g_from_potcar: test local potential from POTCAR
// q-table interpolation.
// ---------------------------------------------------------------------------
py::dict test_local_potential_g_from_potcar(
    const std::string& potcar_path,
    const py::list& lattice_ang,
    double ecut_ev,
    const py::list& atoms_frac,
    int dataset_index
) {
    const auto datasets = materialdft::parse_potcar(potcar_path);
    if (dataset_index < 0 || dataset_index >= static_cast<int>(datasets.size())) {
        throw std::invalid_argument("test_local_potential_g_from_potcar: dataset_index out of range");
    }
    const auto& ds = datasets[static_cast<std::size_t>(dataset_index)];

    materialdft::Mat3d R_ang{};
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }
    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);

    std::vector<materialdft::Vec3d> atom_frac_positions;
    for (const auto& item : atoms_frac) {
        py::list pos = py::cast<py::list>(item);
        atom_frac_positions.push_back(materialdft::Vec3d{
            py::cast<double>(pos[0]),
            py::cast<double>(pos[1]),
            py::cast<double>(pos[2])
        });
    }

    const double ecut_ha = ecut_ev * materialdft::EV_TO_HA;
    const auto pw = materialdft::PlaneWaveBasis::build(lattice, ecut_ha);

    std::vector<materialdft::PotcarDataset> single_ds{ds};
    std::vector<int> atom_species(atom_frac_positions.size(), 0);

    const auto v_g = materialdft::local_potential_g_from_potcar(
        single_ds, atom_species, lattice, pw.gvecs, atom_frac_positions);

    const auto v_r = materialdft::local_potential_r_from_potcar(
        single_ds, atom_species, pw, atom_frac_positions);

    py::dict result;
    result["n_gvecs"] = static_cast<int>(pw.gvecs.size());
    result["n_grid"] = static_cast<int>(v_r.size());
    result["local_potential_qmax_ang_inv"] = ds.local_potential_qmax_ang_inv;
    result["zval"] = ds.zval;
    result["local_potential_table_size"] = static_cast<int>(ds.local_potential.size());

    // V_ext(G) stats
    double vg_max_abs = 0.0;
    for (const auto& v : v_g) {
        vg_max_abs = std::max(vg_max_abs, std::abs(v));
    }
    result["vg_max_abs_ha_bohr3"] = vg_max_abs;

    // V_ext(r) stats
    double vr_min = v_r[0], vr_max = v_r[0], vr_sum = 0.0;
    for (double v : v_r) {
        vr_min = std::min(vr_min, v);
        vr_max = std::max(vr_max, v);
        vr_sum += v;
    }
    result["vr_min_ha"] = vr_min;
    result["vr_max_ha"] = vr_max;
    result["vr_mean_ha"] = vr_sum / static_cast<double>(v_r.size());

    return result;
}

// ---------------------------------------------------------------------------
// test_nonlocal_hamiltonian_stats: build Gamma/k nonlocal dense matrix and
// return summary statistics for diagnostics.
// ---------------------------------------------------------------------------
py::dict test_nonlocal_hamiltonian_stats(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev,
    const py::list& kpoint_frac
) {
    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }
    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);
    const auto pseudo = materialdft::parse_upf_minimal(upf_path);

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
        throw std::invalid_argument("test_nonlocal_hamiltonian_stats: atom_frac_positions must not be empty");
    }

    if (py::len(kpoint_frac) != 3) {
        throw std::invalid_argument("test_nonlocal_hamiltonian_stats: kpoint_frac must contain 3 values");
    }
    const materialdft::Vec3d kfrac{
        py::cast<double>(kpoint_frac[0]),
        py::cast<double>(kpoint_frac[1]),
        py::cast<double>(kpoint_frac[2]),
    };

    const double ecut_ha = ecut_ev * materialdft::EV_TO_HA;
    const auto pw = materialdft::PlaneWaveBasis::build(lattice, ecut_ha);
    const double q_max = max_q_for_pw_and_kpoints(pw, std::vector<materialdft::Vec3d>{kfrac});
    const auto cache = materialdft::build_nonlocal_form_factor_cache(pseudo, 1.05 * q_max, 8192);
    const auto h_nl = materialdft::build_nonlocal_hamiltonian_dense_single_species(
        pw, pseudo, atoms_frac, kfrac, cache
    );

    const int n_pw = static_cast<int>(pw.gvecs.size());
    if (static_cast<int>(h_nl.size()) != n_pw * n_pw) {
        throw std::runtime_error("test_nonlocal_hamiltonian_stats: unexpected nonlocal matrix size");
    }

    double fro2 = 0.0;
    double max_abs = 0.0;
    materialdft::Complex trace{0.0, 0.0};
    double hermitian_max_abs = 0.0;
    for (int col = 0; col < n_pw; ++col) {
        for (int row = 0; row < n_pw; ++row) {
            const materialdft::Complex hij = h_nl[static_cast<std::size_t>(row + n_pw * col)];
            const double ahij = std::abs(hij);
            fro2 += ahij * ahij;
            max_abs = std::max(max_abs, ahij);
            if (row == col) {
                trace += hij;
            }
            const materialdft::Complex hji = h_nl[static_cast<std::size_t>(col + n_pw * row)];
            hermitian_max_abs = std::max(hermitian_max_abs, std::abs(hij - std::conj(hji)));
        }
    }

    py::dict result;
    result["n_pw"] = n_pw;
    result["fro_norm"] = std::sqrt(fro2);
    result["max_abs"] = max_abs;
    result["trace_real"] = std::real(trace);
    result["trace_imag"] = std::imag(trace);
    result["hermitian_max_abs"] = hermitian_max_abs;
    result["q_max_bohr_inv"] = q_max;
    return result;
}

py::dict test_nonlocal_potcar_projector_interpolation(
    const py::list& beta_q,
    int l,
    double dq_bohr_inv,
    const py::list& q_samples_bohr_inv
) {
    if (!(dq_bohr_inv > 0.0) || !std::isfinite(dq_bohr_inv)) {
        throw std::invalid_argument("test_nonlocal_potcar_projector_interpolation: dq must be positive");
    }
    std::vector<double> values;
    values.reserve(static_cast<std::size_t>(py::len(beta_q)));
    for (const auto& item : beta_q) {
        values.push_back(py::cast<double>(item));
    }
    if (values.size() < 4) {
        throw std::invalid_argument("test_nonlocal_potcar_projector_interpolation: need at least 4 samples");
    }

    materialdft::NonLocalFormFactorCache potcar_cache;
    potcar_cache.beta_q.push_back(values);
    potcar_cache.projector_l.push_back(l);
    potcar_cache.q_grid_bohr_inv.resize(values.size(), 0.0);
    for (std::size_t i = 0; i < values.size(); ++i) {
        potcar_cache.q_grid_bohr_inv[i] = dq_bohr_inv * static_cast<double>(i);
    }

    materialdft::NonLocalFormFactorCache generic_cache = potcar_cache;

    py::list potcar_values;
    py::list generic_values;
    py::list q_values;
    for (const auto& item : q_samples_bohr_inv) {
        const double q = py::cast<double>(item);
        q_values.append(q);
        potcar_values.append(materialdft::interpolate_projector_form_factor(potcar_cache, 0, q));
        generic_values.append(materialdft::interpolate_projector_form_factor(generic_cache, 0, q));
    }

    py::dict result;
    result["l"] = l;
    result["dq_bohr_inv"] = dq_bohr_inv;
    result["q_samples_bohr_inv"] = q_values;
    result["potcar_values"] = potcar_values;
    result["generic_values"] = generic_values;
    return result;
}

py::dict test_potcar_projector_cubic_lagrange_surface() {
    const auto values = materialdft::test_potcar_projector_cubic_lagrange_surface_values();
    if (values.size() != 7) {
        throw std::runtime_error("test_potcar_projector_cubic_lagrange_surface: unexpected diagnostic size");
    }
    py::dict result;
    result["helper_value_max_abs_err"] = values[0];
    result["helper_derivative_max_abs_err"] = values[1];
    result["dispatch_value_max_abs_err"] = values[2];
    result["dispatch_derivative_max_abs_err"] = values[3];
    result["uniform_grid_accepted"] = values[4] > 0.5;
    result["uniform_dq_bohr_inv"] = values[5];
    result["perturbed_grid_rejected"] = values[6] > 0.5;
    return result;
}

// ---------------------------------------------------------------------------
// test_nonlocal_operator_vs_dense:
// Build both dense nonlocal Hamiltonian and matrix-free operator data, then
// compare H*X for random test vectors.
// ---------------------------------------------------------------------------
py::dict test_nonlocal_operator_vs_dense(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev,
    const py::list& kpoint_frac,
    int n_vec,
    int seed
) {
    if (n_vec <= 0) {
        throw std::invalid_argument("test_nonlocal_operator_vs_dense: n_vec must be positive");
    }

    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }
    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);
    const auto pseudo = materialdft::parse_upf_minimal(upf_path);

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
        throw std::invalid_argument("test_nonlocal_operator_vs_dense: atom_frac_positions must not be empty");
    }

    if (py::len(kpoint_frac) != 3) {
        throw std::invalid_argument("test_nonlocal_operator_vs_dense: kpoint_frac must contain 3 values");
    }
    const materialdft::Vec3d kfrac{
        py::cast<double>(kpoint_frac[0]),
        py::cast<double>(kpoint_frac[1]),
        py::cast<double>(kpoint_frac[2]),
    };

    const double ecut_ha = ecut_ev * materialdft::EV_TO_HA;
    const auto pw = materialdft::PlaneWaveBasis::build(lattice, ecut_ha);
    const int n_pw = static_cast<int>(pw.gvecs.size());
    if (n_pw <= 0) {
        throw std::runtime_error("test_nonlocal_operator_vs_dense: empty PW basis");
    }
    const double q_max = max_q_for_pw_and_kpoints(pw, std::vector<materialdft::Vec3d>{kfrac});
    const auto cache = materialdft::build_nonlocal_form_factor_cache(pseudo, 1.05 * q_max, 8192);

    const auto h_dense = materialdft::build_nonlocal_hamiltonian_dense_single_species(
        pw,
        pseudo,
        atoms_frac,
        kfrac,
        cache
    );
    if (static_cast<int>(h_dense.size()) != n_pw * n_pw) {
        throw std::runtime_error("test_nonlocal_operator_vs_dense: dense matrix size mismatch");
    }

    const std::vector<materialdft::UpfPseudoData> pseudos{pseudo};
    const std::vector<int> atom_species(atoms_frac.size(), 0);
    const std::vector<materialdft::NonLocalFormFactorCache> caches{cache};
    const auto op_data = materialdft::build_nonlocal_hamiltonian_operator_data_multi_species(
        pw,
        pseudos,
        atom_species,
        atoms_frac,
        kfrac,
        caches
    );

    std::mt19937 gen(static_cast<std::mt19937::result_type>(seed));
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<materialdft::Complex> x(static_cast<std::size_t>(n_pw) * n_vec, materialdft::Complex{0.0, 0.0});
    for (auto& val : x) {
        val = materialdft::Complex{normal(gen), normal(gen)};
    }

    std::vector<materialdft::Complex> y_dense(static_cast<std::size_t>(n_pw) * n_vec, materialdft::Complex{0.0, 0.0});
    for (int v = 0; v < n_vec; ++v) {
        const materialdft::Complex* x_col = x.data() + static_cast<std::ptrdiff_t>(v) * n_pw;
        materialdft::Complex* y_col = y_dense.data() + static_cast<std::ptrdiff_t>(v) * n_pw;
        for (int i = 0; i < n_pw; ++i) {
            materialdft::Complex sum{0.0, 0.0};
            for (int j = 0; j < n_pw; ++j) {
                sum += h_dense[static_cast<std::size_t>(i + n_pw * j)] * x_col[static_cast<std::size_t>(j)];
            }
            y_col[static_cast<std::size_t>(i)] = sum;
        }
    }

    std::vector<materialdft::Complex> y_op(static_cast<std::size_t>(n_pw) * n_vec, materialdft::Complex{0.0, 0.0});
    materialdft::apply_nonlocal_hamiltonian_operator(op_data, x.data(), y_op.data(), n_pw, n_vec);

    double max_abs_err = 0.0;
    double l2_err2 = 0.0;
    double l2_ref2 = 0.0;
    for (std::size_t i = 0; i < y_op.size(); ++i) {
        const double abs_err = std::abs(y_dense[i] - y_op[i]);
        max_abs_err = std::max(max_abs_err, abs_err);
        l2_err2 += abs_err * abs_err;
        l2_ref2 += std::norm(y_dense[i]);
    }
    const double rel_l2_err = (l2_ref2 > 0.0) ? std::sqrt(l2_err2 / l2_ref2) : 0.0;

    py::dict out;
    out["n_pw"] = n_pw;
    out["n_vec"] = n_vec;
    out["seed"] = seed;
    out["q_max_bohr_inv"] = q_max;
    out["max_abs_err"] = max_abs_err;
    out["rel_l2_err"] = rel_l2_err;
    out["passed"] = (max_abs_err < 1e-10) && (rel_l2_err < 1e-12);
    return out;
}

// ---------------------------------------------------------------------------
// test_ionic_hamiltonian_eigs_single_species:
// Build dense Gamma-point ionic Hamiltonian (T + V_loc + optional V_NL) and
// return the lowest eigenvalues for direct comparison against DFTK model_atomic.
// ---------------------------------------------------------------------------
py::dict test_ionic_hamiltonian_eigs_single_species(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev,
    bool include_kinetic,
    bool include_local,
    bool include_nonlocal,
    int n_compare
) {
    if (!materialdft::lapack_available()) {
        throw std::runtime_error("test_ionic_hamiltonian_eigs_single_species: LAPACK is unavailable");
    }

    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }
    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);
    const auto pseudo = materialdft::parse_upf_minimal(upf_path);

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
        throw std::invalid_argument("test_ionic_hamiltonian_eigs_single_species: atom_frac_positions must not be empty");
    }

    const double ecut_ha = ecut_ev * materialdft::EV_TO_HA;
    const auto pw = materialdft::PlaneWaveBasis::build(lattice, ecut_ha);
    std::vector<double> v_ext_r;
    if (include_local) {
        v_ext_r = materialdft::local_potential_r_single_species(pseudo, pw, atoms_frac);
    } else {
        const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
        v_ext_r.assign(static_cast<std::size_t>(n_grid), 0.0);
    }

    const int n_pw = static_cast<int>(pw.gvecs.size());
    std::vector<double> kinetic(static_cast<std::size_t>(n_pw), 0.0);
    if (include_kinetic) {
        kinetic = materialdft::kinetic_diagonal_gamma(pw);
    }

    std::vector<materialdft::Complex> h_dense(static_cast<std::size_t>(n_pw * n_pw), materialdft::Complex{0.0, 0.0});
    for (int col = 0; col < n_pw; ++col) {
        std::vector<materialdft::Complex> e_col(static_cast<std::size_t>(n_pw), materialdft::Complex{0.0, 0.0});
        e_col[static_cast<std::size_t>(col)] = materialdft::Complex{1.0, 0.0};
        const auto h_col = materialdft::apply_hamiltonian_t_local_gamma(pw, kinetic, v_ext_r, e_col);
        for (int row = 0; row < n_pw; ++row) {
            h_dense[static_cast<std::size_t>(row + n_pw * col)] = h_col[static_cast<std::size_t>(row)];
        }
    }

    double q_max = 0.0;
    if (include_nonlocal && materialdft::has_nonlocal_projectors(pseudo)) {
        q_max = max_q_for_pw_and_kpoints(pw, std::vector<materialdft::Vec3d>{materialdft::Vec3d{0.0, 0.0, 0.0}});
        const auto cache = materialdft::build_nonlocal_form_factor_cache(pseudo, 1.05 * q_max, 8192);
        const auto h_nl = materialdft::build_nonlocal_hamiltonian_dense_single_species(
            pw, pseudo, atoms_frac, materialdft::Vec3d{0.0, 0.0, 0.0}, cache
        );
        for (int i = 0; i < n_pw * n_pw; ++i) {
            h_dense[static_cast<std::size_t>(i)] += h_nl[static_cast<std::size_t>(i)];
        }
    }

    const auto eig = materialdft::diagonalize_hermitian_dense(h_dense, n_pw);
    int m = n_compare;
    if (m <= 0 || m > n_pw) {
        m = std::min(12, n_pw);
    }
    py::list eigvals;
    for (int i = 0; i < m; ++i) {
        eigvals.append(eig.eigenvalues_ha[static_cast<std::size_t>(i)]);
    }

    py::dict result;
    result["n_pw"] = n_pw;
    result["n_compared"] = m;
    result["include_kinetic"] = include_kinetic;
    result["include_local"] = include_local;
    result["include_nonlocal"] = include_nonlocal && materialdft::has_nonlocal_projectors(pseudo);
    result["q_max_bohr_inv"] = q_max;
    result["eigenvalues_ha"] = eigvals;
    return result;
}

// ---------------------------------------------------------------------------
// test_local_hamiltonian_stats: build dense local potential matrix from
// real-space V_ext(r) and report summary statistics.
// ---------------------------------------------------------------------------
py::dict test_local_hamiltonian_stats(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev
) {
    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }
    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);
    const auto pseudo = materialdft::parse_upf_minimal(upf_path);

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
        throw std::invalid_argument("test_local_hamiltonian_stats: atom_frac_positions must not be empty");
    }

    const double ecut_ha = ecut_ev * materialdft::EV_TO_HA;
    const auto pw = materialdft::PlaneWaveBasis::build(lattice, ecut_ha);
    const auto v_ext_r = materialdft::local_potential_r_single_species(pseudo, pw, atoms_frac);
    const int n_pw = static_cast<int>(pw.gvecs.size());
    std::vector<double> kinetic_zero(static_cast<std::size_t>(n_pw), 0.0);
    std::vector<materialdft::Complex> h_loc(static_cast<std::size_t>(n_pw * n_pw), materialdft::Complex{0.0, 0.0});

    for (int col = 0; col < n_pw; ++col) {
        std::vector<materialdft::Complex> e_col(static_cast<std::size_t>(n_pw), materialdft::Complex{0.0, 0.0});
        e_col[static_cast<std::size_t>(col)] = materialdft::Complex{1.0, 0.0};
        const auto h_col = materialdft::apply_hamiltonian_t_local_gamma(pw, kinetic_zero, v_ext_r, e_col);
        for (int row = 0; row < n_pw; ++row) {
            h_loc[static_cast<std::size_t>(row + n_pw * col)] = h_col[static_cast<std::size_t>(row)];
        }
    }

    double fro2 = 0.0;
    double max_abs = 0.0;
    materialdft::Complex trace{0.0, 0.0};
    double hermitian_max_abs = 0.0;
    for (int col = 0; col < n_pw; ++col) {
        for (int row = 0; row < n_pw; ++row) {
            const materialdft::Complex hij = h_loc[static_cast<std::size_t>(row + n_pw * col)];
            const double ahij = std::abs(hij);
            fro2 += ahij * ahij;
            max_abs = std::max(max_abs, ahij);
            if (row == col) {
                trace += hij;
            }
            const materialdft::Complex hji = h_loc[static_cast<std::size_t>(col + n_pw * row)];
            hermitian_max_abs = std::max(hermitian_max_abs, std::abs(hij - std::conj(hji)));
        }
    }

    py::dict result;
    result["n_pw"] = n_pw;
    result["fro_norm"] = std::sqrt(fro2);
    result["max_abs"] = max_abs;
    result["trace_real"] = std::real(trace);
    result["trace_imag"] = std::imag(trace);
    result["hermitian_max_abs"] = hermitian_max_abs;
    return result;
}

// ---------------------------------------------------------------------------
// test_hamiltonian_t_local_constant_diag:
// Validate H|psi> = (T + V0)|psi> for basis vectors under constant local pot.
// ---------------------------------------------------------------------------
py::dict test_hamiltonian_t_local_constant_diag(
    const py::list& lattice_ang,
    double ecut_ev,
    double v0_ha,
    const py::list& gvec_probe_list
) {
    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }

    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);
    const double ecut_ha = ecut_ev * materialdft::EV_TO_HA;
    const auto pw = materialdft::PlaneWaveBasis::build(lattice, ecut_ha);
    const auto kinetic = materialdft::kinetic_diagonal_gamma(pw);

    const int nx = pw.fft_size[0];
    const int ny = pw.fft_size[1];
    const int nz = pw.fft_size[2];
    const int n_grid = nx * ny * nz;
    std::vector<double> v_local_r(static_cast<std::size_t>(n_grid), v0_ha);

    std::vector<materialdft::Vec3i> probes;
    probes.reserve(static_cast<std::size_t>(py::len(gvec_probe_list)));
    for (const auto& item : gvec_probe_list) {
        py::list g = py::cast<py::list>(item);
        probes.push_back(
            materialdft::Vec3i{
                py::cast<int>(g[0]),
                py::cast<int>(g[1]),
                py::cast<int>(g[2]),
            }
        );
    }
    if (probes.empty()) {
        const int n = std::min(5, static_cast<int>(pw.gvecs.size()));
        probes.insert(probes.end(), pw.gvecs.begin(), pw.gvecs.begin() + n);
    }

    auto find_g_index = [&](const materialdft::Vec3i& g) -> int {
        for (std::size_t i = 0; i < pw.gvecs.size(); ++i) {
            if (pw.gvecs[i] == g) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };

    double max_error = 0.0;
    py::list per_probe;
    for (const auto& g : probes) {
        const int idx = find_g_index(g);
        if (idx < 0) {
            throw std::invalid_argument(
                "test_hamiltonian_t_local_constant_diag: requested probe G is not in PW basis"
            );
        }

        std::vector<materialdft::Complex> psi_g(pw.gvecs.size(), materialdft::Complex{0.0, 0.0});
        psi_g[static_cast<std::size_t>(idx)] = materialdft::Complex{1.0, 0.0};

        const auto hpsi = materialdft::apply_hamiltonian_t_local_gamma(pw, kinetic, v_local_r, psi_g);

        const materialdft::Complex expected_diag = materialdft::Complex{kinetic[static_cast<std::size_t>(idx)] + v0_ha, 0.0};
        const double diag_err = std::abs(hpsi[static_cast<std::size_t>(idx)] - expected_diag);
        double offdiag_max = 0.0;
        for (std::size_t j = 0; j < hpsi.size(); ++j) {
            if (static_cast<int>(j) == idx) {
                continue;
            }
            offdiag_max = std::max(offdiag_max, std::abs(hpsi[j]));
        }
        max_error = std::max(max_error, std::max(diag_err, offdiag_max));

        py::dict item;
        item["g"] = py::make_tuple(g[0], g[1], g[2]);
        item["diag_expected"] = expected_diag;
        item["diag_actual"] = hpsi[static_cast<std::size_t>(idx)];
        item["diag_err"] = diag_err;
        item["offdiag_max"] = offdiag_max;
        per_probe.append(item);
    }

    py::dict result;
    result["n_pw"] = pw.n_pw;
    result["n_grid"] = n_grid;
    result["n_probes"] = static_cast<int>(probes.size());
    result["max_error"] = max_error;
    result["passed"] = max_error < 1e-10;
    result["per_probe"] = per_probe;
    return result;
}

// ---------------------------------------------------------------------------
// test_eigensolver_free_electron:
// Build diagonal free-electron H and verify eigenspectrum against 1/2|G|^2.
// ---------------------------------------------------------------------------
