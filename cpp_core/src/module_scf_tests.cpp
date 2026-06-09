#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "types.h"
#include "lattice.h"
#include "pw_basis.h"
#include "kpoints.h"
#include "pseudo_upf.h"
#include "potential.h"
#include "occupations.h"
#include "eigensolver.h"
#include "scf.h"
#include "module_py_utils.h"

namespace py = pybind11;
using namespace pybind11::literals;

py::dict test_scf_gamma_hartree(
    const py::list& lattice_ang,
    double ecut_ev,
    int n_electrons,
    int max_iter,
    double rho_tol_inf,
    double mix_beta,
    double v_ext_const_ha,
    bool use_lda_xc,
    bool use_anderson,
    int anderson_memory,
    double anderson_regularization
) {
    py::dict result;
    const bool available = materialdft::lapack_available();
    result["available"] = available;
    result["libxc_available"] = materialdft::libxc_available();
    result["xc_requested"] = use_lda_xc;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LAPACK=OFF at build time";
        return result;
    }
    if (use_lda_xc && !materialdft::libxc_available()) {
        throw std::runtime_error("test_scf_gamma_hartree: use_lda_xc=True but Libxc is unavailable");
    }
    if (n_electrons % 2 != 0) {
        throw std::invalid_argument("test_scf_gamma_hartree: closed-shell Gamma mode requires even n_electrons");
    }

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

    const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
    std::vector<double> v_ext_r(
        static_cast<std::size_t>(n_grid),
        v_ext_const_ha * materialdft::HA_TO_EV);

    materialdft::ScfSettings settings;
    settings.n_electrons = n_electrons;
    settings.n_ions = 0;
    settings.max_iter = max_iter;
    settings.rho_tol_inf = rho_tol_inf;
    settings.mix_beta = mix_beta;
    settings.use_anderson = use_anderson;
    settings.anderson_memory = anderson_memory;
    settings.anderson_regularization = anderson_regularization;
    settings.xc_functional = use_lda_xc ? "LDA" : "NONE";

    const auto scf = materialdft::run_scf_gamma_hartree(pw, v_ext_r, settings);

    double electron_count = 0.0;
    const double dv = lattice.volume / static_cast<double>(n_grid);
    for (double rho : scf.rho_r) {
        electron_count += rho * dv;
    }

    py::list evals;
    const int n_show = std::min(10, static_cast<int>(scf.eigenvalues_ha.size()));
    for (int i = 0; i < n_show; ++i) {
        evals.append(scf.eigenvalues_ha[static_cast<std::size_t>(i)]);
    }

    py::list occs;
    for (double occ : scf.occupations) {
        occs.append(occ);
    }

    result["n_pw"] = pw.n_pw;
    result["n_grid"] = n_grid;
    result["converged"] = scf.converged;
    result["stop_reason"] = scf.stop_reason;
    result["iterations"] = scf.iterations;
    result["residual_inf"] = scf.residual_inf;
    result["delta_e_ha"] = scf.delta_e_ha;
    result["energy_converged"] = scf.energy_converged;
    result["density_converged"] = scf.density_converged;
    result["electron_count"] = electron_count;
    result["n_electrons"] = n_electrons;
    result["eigenvalues_ha_head"] = evals;
    result["occupations"] = occs;
    result["raw_occupations_by_k"] = double_matrix_to_pylist(scf.raw_occupations_by_k);
    result["end_of_step_raw_spectrum_rows"] = build_end_of_step_raw_spectrum_rows(scf, 1);
    result["e_kin_ha"] = scf.e_kin_ha;
    result["e_ext_ev"] = scf.e_ext_ha * materialdft::HA_TO_EV;
    result["e_hartree_ev"] = scf.e_hartree_ha * materialdft::HA_TO_EV;
    result["e_xc_ha"] = scf.e_xc_ha;
    result["e_total_ha"] = scf.e_total_ha;
    result["mixing_scheme"] = scf.mixing_scheme;
    result["anderson_steps"] = scf.anderson_steps;
    result["xc_used"] = scf.xc_used;
    result["xc_functional"] = scf.xc_functional;
    result["eigensolver"] = scf.eigensolver;
    result["n_bands"] = scf.n_bands;
    return result;
}

// ---------------------------------------------------------------------------
// test_scf_kpoints_hartree:
// Minimal multi-k SCF with constant V_ext and weighted Monkhorst-Pack points.
// ---------------------------------------------------------------------------
py::dict test_scf_kpoints_hartree(
    const py::list& lattice_ang,
    double ecut_ev,
    int n_electrons,
    const py::sequence& k_grid,
    const py::sequence& k_shift,
    int max_iter,
    double rho_tol_inf,
    double mix_beta,
    double v_ext_const_ha,
    bool use_lda_xc,
    bool use_anderson,
    int anderson_memory,
    double anderson_regularization
) {
    py::dict result;
    const bool available = materialdft::lapack_available();
    result["available"] = available;
    result["libxc_available"] = materialdft::libxc_available();
    result["xc_requested"] = use_lda_xc;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LAPACK=OFF at build time";
        return result;
    }
    if (use_lda_xc && !materialdft::libxc_available()) {
        throw std::runtime_error("test_scf_kpoints_hartree: use_lda_xc=True but Libxc is unavailable");
    }
    if (py::len(k_grid) != 3) {
        throw std::invalid_argument("test_scf_kpoints_hartree: k_grid must contain 3 integers");
    }
    if (py::len(k_shift) != 3) {
        throw std::invalid_argument("test_scf_kpoints_hartree: k_shift must contain 3 numbers");
    }

    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }

    const std::array<int, 3> grid{
        py::cast<int>(k_grid[0]),
        py::cast<int>(k_grid[1]),
        py::cast<int>(k_grid[2]),
    };
    const materialdft::Vec3d shift{
        py::cast<double>(k_shift[0]),
        py::cast<double>(k_shift[1]),
        py::cast<double>(k_shift[2]),
    };
    const auto kpoints = materialdft::monkhorst_pack_grid(grid, shift);
    std::vector<materialdft::Vec3d> kpoints_frac;
    std::vector<double> kpoint_weights;
    kpoints_frac.reserve(kpoints.size());
    kpoint_weights.reserve(kpoints.size());
    bool has_gamma = false;
    double weight_sum = 0.0;
    for (const auto& kp : kpoints) {
        kpoints_frac.push_back(kp.frac);
        kpoint_weights.push_back(kp.weight);
        weight_sum += kp.weight;
        if (std::abs(kp.frac[0]) < 1e-12 && std::abs(kp.frac[1]) < 1e-12 && std::abs(kp.frac[2]) < 1e-12) {
            has_gamma = true;
        }
    }

    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);
    const double ecut_ha = ecut_ev * materialdft::EV_TO_HA;
    const auto pw = materialdft::build_pw_basis_superset(lattice, ecut_ha, kpoints_frac);
    const auto kpoint_pw_mappings = materialdft::build_kpoint_pw_mappings(
        pw, kpoints_frac, pw.fft_size);

    const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
    std::vector<double> v_ext_r(
        static_cast<std::size_t>(n_grid),
        v_ext_const_ha * materialdft::HA_TO_EV);

    materialdft::ScfSettings settings;
    settings.n_electrons = n_electrons;
    settings.n_ions = 0;
    settings.max_iter = max_iter;
    settings.rho_tol_inf = rho_tol_inf;
    settings.mix_beta = mix_beta;
    settings.use_anderson = use_anderson;
    settings.anderson_memory = anderson_memory;
    settings.anderson_regularization = anderson_regularization;
    settings.xc_functional = use_lda_xc ? "LDA" : "NONE";

    const auto scf = materialdft::run_scf_kpoints_hartree(
        pw,
        v_ext_r,
        kpoints_frac,
        kpoint_weights,
        settings,
        {},
        {},
        {},
        kpoint_pw_mappings
    );

    double electron_count = 0.0;
    const double dv = lattice.volume / static_cast<double>(n_grid);
    for (double rho : scf.rho_r) {
        electron_count += rho * dv;
    }

    py::list evals;
    const int n_show = std::min(10, static_cast<int>(scf.eigenvalues_ha.size()));
    for (int i = 0; i < n_show; ++i) {
        evals.append(scf.eigenvalues_ha[static_cast<std::size_t>(i)]);
    }

    py::list occs;
    for (double occ : scf.occupations) {
        occs.append(occ);
    }

    result["n_pw"] = pw.n_pw;
    py::list npwk_list;
    for (const auto& m : kpoint_pw_mappings) npwk_list.append(m.n_pw_k);
    result["n_pw_per_k"] = npwk_list;
    result["n_grid"] = n_grid;
    result["n_kpoints"] = static_cast<int>(kpoints.size());
    result["kpoint_weight_sum"] = weight_sum;
    result["kpoint_has_gamma"] = has_gamma;
    result["converged"] = scf.converged;
    result["stop_reason"] = scf.stop_reason;
    result["iterations"] = scf.iterations;
    result["residual_inf"] = scf.residual_inf;
    result["delta_e_ha"] = scf.delta_e_ha;
    result["energy_converged"] = scf.energy_converged;
    result["density_converged"] = scf.density_converged;
    result["electron_count"] = electron_count;
    result["n_electrons"] = n_electrons;
    result["eigenvalues_ha_head"] = evals;
    result["occupations_k0"] = occs;
    result["raw_occupations_by_k"] = double_matrix_to_pylist(scf.raw_occupations_by_k);
    result["end_of_step_raw_spectrum_rows"] = build_end_of_step_raw_spectrum_rows(scf, 1);
    result["e_kin_ha"] = scf.e_kin_ha;
    result["e_ext_ev"] = scf.e_ext_ha * materialdft::HA_TO_EV;
    result["e_hartree_ev"] = scf.e_hartree_ha * materialdft::HA_TO_EV;
    result["e_xc_ha"] = scf.e_xc_ha;
    result["e_total_ha"] = scf.e_total_ha;
    result["mixing_scheme"] = scf.mixing_scheme;
    result["anderson_steps"] = scf.anderson_steps;
    result["xc_used"] = scf.xc_used;
    result["xc_functional"] = scf.xc_functional;
    result["eigensolver"] = scf.eigensolver;
    result["n_bands"] = scf.n_bands;
    return result;
}

py::dict test_compute_raw_spectrum_surface(
    const std::vector<std::vector<double>>& eigenvalues_by_k_ev,
    const std::vector<double>& kpoint_weights,
    double electron_count,
    double sigma_ev,
    int ismear,
    double max_occupation_per_state,
    const std::array<int, 3>& kpoint_grid
) {
    if (eigenvalues_by_k_ev.empty()) {
        throw std::invalid_argument("test_compute_raw_spectrum_surface: eigenvalues_by_k_ev must not be empty");
    }
    std::vector<std::vector<double>> eigenvalues_by_k_ha = eigenvalues_by_k_ev;
    for (auto& evals_by_band : eigenvalues_by_k_ha) {
        if (evals_by_band.empty()) {
            throw std::invalid_argument(
                "test_compute_raw_spectrum_surface: each k-point must contain at least one band");
        }
        for (double& eval_ha : evals_by_band) {
            eval_ha *= materialdft::EV_TO_HA;
        }
    }

    materialdft::OccupationInput occ_input;
    occ_input.eigenvalues_by_k = eigenvalues_by_k_ha;
    occ_input.kpoint_weights = kpoint_weights;
    occ_input.electron_count = electron_count;
    occ_input.sigma_ha = sigma_ev * materialdft::EV_TO_HA;
    occ_input.ismear = ismear;
    occ_input.max_occupation_per_state = max_occupation_per_state;
    occ_input.kpoint_grid = kpoint_grid;

    const auto occ = materialdft::compute_occupations_kpoints(occ_input);
    py::list rows;
    append_raw_spectrum_channel_rows(&rows, eigenvalues_by_k_ha, occ.raw_occupations_by_k, 1);

    py::dict result;
    result["occupations_by_k"] = double_matrix_to_pylist(occ.occupations_by_k);
    result["raw_occupations_by_k"] = double_matrix_to_pylist(occ.raw_occupations_by_k);
    result["fermi_level_ha"] = occ.fermi_level_ha;
    result["fermi_level_ev"] = occ.fermi_level_ha * materialdft::HA_TO_EV;
    result["electron_count"] = occ.electron_count;
    result["electronic_entropy_ha"] = occ.entropy_ha;
    result["end_of_step_raw_spectrum_rows"] = rows;
    result["end_of_step_raw_spectrum_row_count"] = py::len(rows);
    return result;
}

// ---------------------------------------------------------------------------
// test_scf_gamma_local_pseudo_single_species:
// Build V_ext(r) from a single-species UPF and run minimal Gamma-only SCF.
// ---------------------------------------------------------------------------
py::dict test_scf_gamma_local_pseudo_single_species(
    const std::string& upf_path,
    const py::list& lattice_ang,
    const py::list& atom_frac_positions,
    double ecut_ev,
    int n_electrons,
    int max_iter,
    double rho_tol_inf,
    double mix_beta,
    bool use_lda_xc,
    bool use_anderson,
    int anderson_memory,
    double anderson_regularization
) {
    py::dict result;
    const bool available = materialdft::lapack_available();
    result["available"] = available;
    result["libxc_available"] = materialdft::libxc_available();
    result["xc_requested"] = use_lda_xc;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LAPACK=OFF at build time";
        return result;
    }
    if (use_lda_xc && !materialdft::libxc_available()) {
        throw std::runtime_error("test_scf_gamma_local_pseudo_single_species: use_lda_xc=True but Libxc is unavailable");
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
        throw std::invalid_argument("test_scf_gamma_local_pseudo_single_species: atom_frac_positions must not be empty");
    }

    const auto pseudo = materialdft::parse_upf_minimal(upf_path);
    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);
    const double ecut_ha = ecut_ev * materialdft::EV_TO_HA;
    const auto pw = materialdft::PlaneWaveBasis::build(lattice, ecut_ha);
    const auto v_ext_r = materialdft::local_potential_r_single_species(pseudo, pw, atoms_frac);
    const auto v_ext_r_ev = potential_ha_to_ev(v_ext_r);

    materialdft::ScfSettings settings;
    settings.n_electrons = n_electrons;
    settings.n_ions = 0;
    settings.max_iter = max_iter;
    settings.rho_tol_inf = rho_tol_inf;
    settings.mix_beta = mix_beta;
    settings.use_anderson = use_anderson;
    settings.anderson_memory = anderson_memory;
    settings.anderson_regularization = anderson_regularization;
    settings.xc_functional = use_lda_xc ? "LDA" : "NONE";

    const auto scf = materialdft::run_scf_gamma_hartree(pw, v_ext_r_ev, settings);

    const int n_grid = pw.fft_size[0] * pw.fft_size[1] * pw.fft_size[2];
    double electron_count = 0.0;
    const double dv = lattice.volume / static_cast<double>(n_grid);
    for (double rho : scf.rho_r) {
        electron_count += rho * dv;
    }

    py::list evals;
    const int n_show = std::min(10, static_cast<int>(scf.eigenvalues_ha.size()));
    for (int i = 0; i < n_show; ++i) {
        evals.append(scf.eigenvalues_ha[static_cast<std::size_t>(i)]);
    }

    auto [vmin_it, vmax_it] = std::minmax_element(v_ext_r.begin(), v_ext_r.end());

    result["element"] = pseudo.element;
    result["n_atoms"] = static_cast<int>(atoms_frac.size());
    result["n_pw"] = pw.n_pw;
    result["n_grid"] = n_grid;
    result["converged"] = scf.converged;
    result["stop_reason"] = scf.stop_reason;
    result["iterations"] = scf.iterations;
    result["residual_inf"] = scf.residual_inf;
    result["delta_e_ha"] = scf.delta_e_ha;
    result["energy_converged"] = scf.energy_converged;
    result["density_converged"] = scf.density_converged;
    result["electron_count"] = electron_count;
    result["n_electrons"] = n_electrons;
    result["v_ext_min_ha"] = *vmin_it;
    result["v_ext_max_ha"] = *vmax_it;
    result["eigenvalues_ha_head"] = evals;
    result["e_kin_ha"] = scf.e_kin_ha;
    result["e_ext_ev"] = scf.e_ext_ha * materialdft::HA_TO_EV;
    result["e_hartree_ev"] = scf.e_hartree_ha * materialdft::HA_TO_EV;
    result["e_xc_ha"] = scf.e_xc_ha;
    result["e_total_ha"] = scf.e_total_ha;
    result["mixing_scheme"] = scf.mixing_scheme;
    result["anderson_steps"] = scf.anderson_steps;
    result["xc_used"] = scf.xc_used;
    result["xc_functional"] = scf.xc_functional;
    result["eigensolver"] = scf.eigensolver;
    result["n_bands"] = scf.n_bands;
    return result;
}

// ---------------------------------------------------------------------------

int test_select_effective_nbands(
    int n_pw,
    int n_electrons,
    int n_ions,
    int user_nbands,
    int total_ranks,
    int ncore,
    int kpar,
    int npar
) {
    return materialdft::compute_nbands_selection(
        n_pw,
        n_electrons,
        n_ions,
        user_nbands,
        materialdft::ParallelBandSettings{
            std::max(total_ranks, 1),
            ncore > 0,
            kpar > 0,
            npar > 0,
            std::max(ncore, 1),
            std::max(kpar, 1),
            std::max(npar, 1),
        }
    ).effective;
}
