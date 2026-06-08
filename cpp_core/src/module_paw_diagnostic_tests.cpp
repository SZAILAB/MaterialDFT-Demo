#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "types.h"
#include "potcar_parser.h"
#include "paw_projector.h"
#include "paw_hamiltonian.h"
#include "paw_forces_stress.h"
#include "paw_initial_density.h"
#include "paw_energy_terms.h"
#include "paw_runtime.h"
#include "paw_one_center.h"

namespace py = pybind11;
using namespace pybind11::literals;
using namespace materialdft;

namespace {
constexpr double FORCE_HA_PER_BOHR_TO_EV_PER_ANG = materialdft::HA_TO_EV / materialdft::BOHR_TO_ANG;
constexpr double STRESS_HA_PER_BOHR3_TO_KBAR = 29421.02648438959;

double matrix_max_abs_delta(
    const std::vector<std::vector<double>>& lhs,
    const std::vector<std::vector<double>>& rhs
) {
    double err = 0.0;
    const std::size_t n = std::min(lhs.size(), rhs.size());
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t m = std::min(lhs[i].size(), rhs[i].size());
        for (std::size_t j = 0; j < m; ++j) {
            err = std::max(err, std::abs(lhs[i][j] - rhs[i][j]));
        }
    }
    return err;
}

double diagnostic_matrix_symmetry_max_abs(const std::vector<std::vector<double>>& matrix) {
    double err = 0.0;
    for (std::size_t i = 0; i < matrix.size(); ++i) {
        for (std::size_t j = 0; j < matrix[i].size() && j < matrix.size(); ++j) {
            if (i < matrix[j].size()) {
                err = std::max(err, std::abs(matrix[i][j] - matrix[j][i]));
            }
        }
    }
    return err;
}

std::vector<double> flatten_matrix(const std::vector<std::vector<double>>& matrix) {
    std::vector<double> out;
    for (const auto& row : matrix) {
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}
}

// ---------------------------------------------------------------------------
// test_paw_projector_infrastructure:
// Step 31 diagnostic using parsed POTCAR dataset.
// ---------------------------------------------------------------------------
py::dict test_paw_projector_infrastructure(
    const std::string& potcar_path,
    int dataset_index,
    int n_atoms_reference
) {
    const auto datasets = materialdft::parse_potcar(potcar_path);
    if (datasets.empty()) {
        throw std::invalid_argument("test_paw_projector_infrastructure: no datasets parsed from POTCAR");
    }
    if (dataset_index < 0 || dataset_index >= static_cast<int>(datasets.size())) {
        throw std::invalid_argument("test_paw_projector_infrastructure: dataset_index out of range");
    }
    const auto diag = materialdft::run_paw_projector_infrastructure_diagnostic(
        datasets[static_cast<std::size_t>(dataset_index)],
        n_atoms_reference
    );

    py::dict out;
    out["n_projectors"] = diag.n_projectors;
    out["n_bands"] = diag.n_bands;
    out["n_pw"] = diag.n_pw;
    out["q_grid_size"] = diag.q_grid_size;
    out["n_atoms_reference"] = diag.n_atoms_reference;
    out["overlap_finite"] = diag.overlap_finite;
    out["overlap_abs_min"] = diag.overlap_abs_min;
    out["overlap_abs_max"] = diag.overlap_abs_max;
    out["delta_rho_integral"] = diag.delta_rho_integral;
    out["delta_rho_integral_abs"] = diag.delta_rho_integral_abs;
    out["augmentation_charge_qij_single_atom"] = diag.augmentation_charge_qij_single_atom;
    out["augmentation_charge_qij_total"] = diag.augmentation_charge_qij_total;
    out["augmentation_charge_rhohat_single_atom"] = diag.augmentation_charge_rhohat_single_atom;
    out["augmentation_charge_rhohat_total"] = diag.augmentation_charge_rhohat_total;
    out["compensation_abs_error"] = diag.compensation_abs_error;
    out["compensation_rel_error"] = diag.compensation_rel_error;
    out["qij_g_monotonic"] = diag.qij_g_monotonic;
    out["qij_g0"] = diag.qij_g0;
    out["qij_gmax"] = diag.qij_gmax;

    py::list overlaps_real;
    py::list overlaps_imag;
    for (const auto& row : diag.overlaps_by_band) {
        py::list rrow;
        py::list irow;
        for (const auto& value : row) {
            rrow.append(value.real());
            irow.append(value.imag());
        }
        overlaps_real.append(rrow);
        overlaps_imag.append(irow);
    }
    out["overlaps_real"] = overlaps_real;
    out["overlaps_imag"] = overlaps_imag;
    out["n_overlap_bands"] = static_cast<int>(diag.overlaps_by_band.size());
    int n_overlap_projectors = 0;
    if (!diag.overlaps_by_band.empty()) {
        n_overlap_projectors = static_cast<int>(diag.overlaps_by_band.front().size());
    }
    out["n_overlap_projectors"] = n_overlap_projectors;
    return out;
}

// ---------------------------------------------------------------------------
// test_paw_hamiltonian_energy:
// Step 32 diagnostic using parsed POTCAR dataset.
// ---------------------------------------------------------------------------
py::dict test_paw_hamiltonian_energy(
    const std::string& potcar_path,
    int dataset_index,
    int n_atoms_reference,
    py::object rho_ij_override_obj
) {
    const auto datasets = materialdft::parse_potcar(potcar_path);
    if (datasets.empty()) {
        throw std::invalid_argument("test_paw_hamiltonian_energy: no datasets parsed from POTCAR");
    }
    if (dataset_index < 0 || dataset_index >= static_cast<int>(datasets.size())) {
        throw std::invalid_argument("test_paw_hamiltonian_energy: dataset_index out of range");
    }
    std::vector<std::vector<double>> rho_ij_override;
    const std::vector<std::vector<double>>* rho_ij_override_ptr = nullptr;
    if (!rho_ij_override_obj.is_none()) {
        if (!py::isinstance<py::list>(rho_ij_override_obj)) {
            throw std::invalid_argument("test_paw_hamiltonian_energy: rho_ij_override must be a list of lists");
        }
        const py::list rows = py::cast<py::list>(rho_ij_override_obj);
        const std::size_t n = static_cast<std::size_t>(py::len(rows));
        if (n == 0) {
            throw std::invalid_argument("test_paw_hamiltonian_energy: rho_ij_override cannot be empty");
        }
        rho_ij_override.assign(n, std::vector<double>(n, 0.0));
        for (std::size_t i = 0; i < n; ++i) {
            if (!py::isinstance<py::list>(rows[py::int_(i)])) {
                throw std::invalid_argument("test_paw_hamiltonian_energy: rho_ij_override rows must be lists");
            }
            const py::list row = py::cast<py::list>(rows[py::int_(i)]);
            if (static_cast<std::size_t>(py::len(row)) != n) {
                throw std::invalid_argument("test_paw_hamiltonian_energy: rho_ij_override must be square");
            }
            for (std::size_t j = 0; j < n; ++j) {
                rho_ij_override[i][j] = py::cast<double>(row[py::int_(j)]);
            }
        }
        rho_ij_override_ptr = &rho_ij_override;
    }

    const auto diag = materialdft::run_paw_hamiltonian_energy_diagnostic(
        datasets[static_cast<std::size_t>(dataset_index)],
        n_atoms_reference,
        rho_ij_override_ptr
    );

    py::dict out;
    out["n_projectors"] = diag.n_projectors;
    out["n_active_waves"] = diag.n_active_waves;
    out["n_pw"] = diag.n_pw;
    out["n_bands"] = diag.n_bands;
    out["n_atoms_reference"] = diag.n_atoms_reference;

    out["etilde_ha"] = diag.etilde_ha;
    out["delta_e_kin_ha"] = diag.delta_e_kin_ha;
    out["delta_e_xc_ha"] = diag.delta_e_xc_ha;
    out["delta_e_hartree_ha"] = diag.delta_e_hartree_ha;
    out["e1_ae_kin_ha"] = diag.e1_ae_kin_ha;
    out["e1_ps_kin_ha"] = diag.e1_ps_kin_ha;
    out["e1_ae_xc_ha"] = diag.e1_ae_xc_ha;
    out["e1_ps_xc_ha"] = diag.e1_ps_xc_ha;
    out["e1_ae_hartree_ha"] = diag.e1_ae_hartree_ha;
    out["e1_ps_hartree_ha"] = diag.e1_ps_hartree_ha;
    out["e1_ae_total_ha"] = diag.e1_ae_total_ha;
    out["e1_ps_total_ha"] = diag.e1_ps_total_ha;
    out["e1_delta_from_split_ha"] = diag.e1_delta_from_split_ha;
    out["e1_ae_single_ha"] = diag.e1_ae_single_ha;
    out["e1_ps_single_ha"] = diag.e1_ps_single_ha;
    out["one_center_single_ha"] = diag.one_center_single_ha;
    out["t_ae_diag0_ha"] = diag.t_ae_diag0_ha;
    out["t_ps_diag0_ha"] = diag.t_ps_diag0_ha;
    out["v_h_ae_diag0_ha"] = diag.v_h_ae_diag0_ha;
    out["v_h_ps_diag0_ha"] = diag.v_h_ps_diag0_ha;
    out["v_xc_ae_diag0_ha"] = diag.v_xc_ae_diag0_ha;
    out["v_xc_ps_diag0_ha"] = diag.v_xc_ps_diag0_ha;
    out["rho_ij_synthetic"] = diag.rho_ij_synthetic;
    out["rho_ij_override_used"] = diag.rho_ij_override_used;
    out["rho_q_single"] = diag.rho_q_single;
    out["rho_ij_trace"] = diag.rho_ij_trace;
    out["rho_ij_diag0"] = diag.rho_ij_diag0;
    out["rho_ij_diag1"] = diag.rho_ij_diag1;
    out["one_center_correction_ha"] = diag.one_center_correction_ha;
    out["e_ewald_ha"] = diag.e_ewald_ha;
    out["e_core_ha"] = diag.e_core_ha;
    out["e_total_ha"] = diag.e_total_ha;
    out["e_total_ev"] = diag.e_total_ha * materialdft::HA_TO_EV;
    out["e_total_recomposed_ha"] = diag.e_total_recomposed_ha;
    out["energy_balance_abs_error"] = diag.energy_balance_abs_error;

    out["nlcc_applied"] = diag.nlcc_applied;
    out["rho_xc_integral_valence"] = diag.rho_xc_integral_valence;
    out["rho_xc_integral_with_core"] = diag.rho_xc_integral_with_core;
    out["nlcc_delta_exc_ha"] = diag.nlcc_delta_exc_ha;

    out["dij_update_abs_max"] = diag.dij_update_abs_max;
    out["dij_symmetry_max_abs"] = diag.dij_symmetry_max_abs;

    out["hamiltonian_apply_finite"] = diag.hamiltonian_apply_finite;
    out["hamiltonian_apply_max_abs_err"] = diag.hamiltonian_apply_max_abs_err;
    out["hamiltonian_apply_rel_err"] = diag.hamiltonian_apply_rel_err;

    out["forces_finite"] = diag.forces_finite;
    out["force_max_abs_ha_per_bohr"] = diag.force_max_abs_ha_per_bohr;
    out["force_rms_ha_per_bohr"] = diag.force_rms_ha_per_bohr;
    out["force_balance_abs_ha_per_bohr"] = diag.force_balance_abs_ha_per_bohr;
    out["force_max_abs_ev_per_a"] = diag.force_max_abs_ha_per_bohr * FORCE_HA_PER_BOHR_TO_EV_PER_ANG;
    out["force_rms_ev_per_a"] = diag.force_rms_ha_per_bohr * FORCE_HA_PER_BOHR_TO_EV_PER_ANG;
    out["force_balance_abs_ev_per_a"] = diag.force_balance_abs_ha_per_bohr * FORCE_HA_PER_BOHR_TO_EV_PER_ANG;

    py::list forces_ha;
    py::list forces_ev;
    for (const auto& f : diag.model_forces_ha_per_bohr) {
        forces_ha.append(py::make_tuple(f[0], f[1], f[2]));
        forces_ev.append(py::make_tuple(
            f[0] * FORCE_HA_PER_BOHR_TO_EV_PER_ANG,
            f[1] * FORCE_HA_PER_BOHR_TO_EV_PER_ANG,
            f[2] * FORCE_HA_PER_BOHR_TO_EV_PER_ANG
        ));
    }
    out["forces_ha_per_bohr"] = forces_ha;
    out["forces_ev_per_a"] = forces_ev;
    return out;
}

// ---------------------------------------------------------------------------
// test_paw_forces_stress:
// Step 33 diagnostic using parsed POTCAR dataset.
// ---------------------------------------------------------------------------
py::dict test_paw_forces_stress(
    const std::string& potcar_path,
    int dataset_index,
    double displacement_bohr,
    double strain_delta
) {
    const auto datasets = materialdft::parse_potcar(potcar_path);
    if (datasets.empty()) {
        throw std::invalid_argument("test_paw_forces_stress: no datasets parsed from POTCAR");
    }
    if (dataset_index < 0 || dataset_index >= static_cast<int>(datasets.size())) {
        throw std::invalid_argument("test_paw_forces_stress: dataset_index out of range");
    }
    const auto diag = materialdft::run_paw_force_stress_diagnostic(
        datasets[static_cast<std::size_t>(dataset_index)],
        displacement_bohr,
        strain_delta
    );

    auto mat3_to_py = [](const materialdft::Mat3d& m) -> py::list {
        py::list rows;
        for (int row = 0; row < 3; ++row) {
            py::list r;
            for (int col = 0; col < 3; ++col) {
                r.append(m[col][row]);
            }
            rows.append(r);
        }
        return rows;
    };

    auto forces_to_py = [](const std::vector<materialdft::Vec3d>& f, double scale) -> py::list {
        py::list out;
        for (const auto& v : f) {
            out.append(py::make_tuple(
                scale * v[0],
                scale * v[1],
                scale * v[2]
            ));
        }
        return out;
    };

    py::dict out;
    out["n_atoms"] = diag.n_atoms;
    out["n_projectors"] = diag.n_projectors;
    out["n_active_waves"] = diag.n_active_waves;
    out["displacement_bohr"] = diag.displacement_bohr;
    out["strain_delta"] = diag.strain_delta;

    out["e_ewald_ha"] = diag.e_ewald_ha;
    out["e_onsite_ha"] = diag.e_onsite_ha;
    out["e_total_ha"] = diag.e_total_ha;
    out["e_total_ev"] = diag.e_total_ha * materialdft::HA_TO_EV;

    out["forces_finite"] = diag.forces_finite;
    out["force_max_abs_ha_per_bohr"] = diag.force_max_abs_ha_per_bohr;
    out["force_balance_abs_ha_per_bohr"] = diag.force_balance_abs_ha_per_bohr;
    out["force_fd_max_abs_err_ha_per_bohr"] = diag.force_fd_max_abs_err_ha_per_bohr;
    out["force_fd_rms_err_ha_per_bohr"] = diag.force_fd_rms_err_ha_per_bohr;
    out["force_max_abs_ev_per_a"] = diag.force_max_abs_ha_per_bohr * FORCE_HA_PER_BOHR_TO_EV_PER_ANG;
    out["force_balance_abs_ev_per_a"] = diag.force_balance_abs_ha_per_bohr * FORCE_HA_PER_BOHR_TO_EV_PER_ANG;
    out["force_fd_max_abs_err_ev_per_a"] = diag.force_fd_max_abs_err_ha_per_bohr * FORCE_HA_PER_BOHR_TO_EV_PER_ANG;
    out["force_fd_rms_err_ev_per_a"] = diag.force_fd_rms_err_ha_per_bohr * FORCE_HA_PER_BOHR_TO_EV_PER_ANG;

    out["stress_finite"] = diag.stress_finite;
    out["pressure_ha_per_bohr3"] = diag.pressure_ha_per_bohr3;
    out["pressure_kbar"] = diag.pressure_ha_per_bohr3 * STRESS_HA_PER_BOHR3_TO_KBAR;
    out["stress_fd_components"] = diag.stress_fd_components;
    out["stress_fd_max_abs_err_ha_per_bohr3"] = diag.stress_fd_max_abs_err_ha_per_bohr3;
    out["stress_fd_rms_err_ha_per_bohr3"] = diag.stress_fd_rms_err_ha_per_bohr3;
    out["stress_fd_max_abs_err_kbar"] = diag.stress_fd_max_abs_err_ha_per_bohr3 * STRESS_HA_PER_BOHR3_TO_KBAR;
    out["stress_fd_rms_err_kbar"] = diag.stress_fd_rms_err_ha_per_bohr3 * STRESS_HA_PER_BOHR3_TO_KBAR;

    out["forces_total_ha_per_bohr"] = forces_to_py(diag.forces_total_ha_per_bohr, 1.0);
    out["forces_ewald_ha_per_bohr"] = forces_to_py(diag.forces_ewald_ha_per_bohr, 1.0);
    out["forces_onsite_ha_per_bohr"] = forces_to_py(diag.forces_onsite_ha_per_bohr, 1.0);
    out["forces_total_ev_per_a"] = forces_to_py(diag.forces_total_ha_per_bohr, FORCE_HA_PER_BOHR_TO_EV_PER_ANG);
    out["forces_ewald_ev_per_a"] = forces_to_py(diag.forces_ewald_ha_per_bohr, FORCE_HA_PER_BOHR_TO_EV_PER_ANG);
    out["forces_onsite_ev_per_a"] = forces_to_py(diag.forces_onsite_ha_per_bohr, FORCE_HA_PER_BOHR_TO_EV_PER_ANG);

    out["stress_total_ha_per_bohr3"] = mat3_to_py(diag.stress_total_ha_per_bohr3);
    out["stress_ewald_ha_per_bohr3"] = mat3_to_py(diag.stress_ewald_ha_per_bohr3);
    out["stress_onsite_ha_per_bohr3"] = mat3_to_py(diag.stress_onsite_ha_per_bohr3);

    materialdft::Mat3d s_total_kbar{};
    materialdft::Mat3d s_ewald_kbar{};
    materialdft::Mat3d s_onsite_kbar{};
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) {
            s_total_kbar[c][r] = diag.stress_total_ha_per_bohr3[c][r] * STRESS_HA_PER_BOHR3_TO_KBAR;
            s_ewald_kbar[c][r] = diag.stress_ewald_ha_per_bohr3[c][r] * STRESS_HA_PER_BOHR3_TO_KBAR;
            s_onsite_kbar[c][r] = diag.stress_onsite_ha_per_bohr3[c][r] * STRESS_HA_PER_BOHR3_TO_KBAR;
        }
    }
    out["stress_total_kbar"] = mat3_to_py(s_total_kbar);
    out["stress_ewald_kbar"] = mat3_to_py(s_ewald_kbar);
    out["stress_onsite_kbar"] = mat3_to_py(s_onsite_kbar);
    return out;
}

py::dict test_paw_force_stress_formula_surface() {
    const auto diag = materialdft::run_paw_force_stress_formula_diagnostic();
    py::dict out;
    out["displacement_bohr"] = diag.displacement_bohr;
    out["strain_delta"] = diag.strain_delta;
    out["volume_bohr3"] = diag.volume_bohr3;
    out["pstress_kbar"] = diag.pstress_kbar;
    out["force_component_ha_per_bohr"] = diag.force_component_ha_per_bohr;
    out["force_formula_residual"] = diag.force_formula_residual;
    out["stress_component_ha_per_bohr3"] = diag.stress_component_ha_per_bohr3;
    out["stress_formula_residual"] = diag.stress_formula_residual;
    out["pstress_offset_ha_per_bohr3"] = diag.pstress_offset_ha_per_bohr3;
    out["pstress_formula_residual"] = diag.pstress_formula_residual;
    out["stress_independent_components"] = diag.stress_independent_components;
    out["fd_force_uses_central_difference"] = diag.fd_force_uses_central_difference;
    out["stress_tensor_symmetric"] = diag.stress_tensor_symmetric;
    return out;
}

py::dict test_paw_initial_atomic_density_formula_surface() {
    const auto diag = materialdft::run_paw_initial_atomic_density_formula_diagnostic();
    py::dict out;
    out["n_atoms"] = diag.n_atoms;
    out["n_projectors"] = diag.n_projectors;
    out["atomic_superposition_integral"] = diag.atomic_superposition_integral;
    out["atomic_superposition_expected_integral"] =
        diag.atomic_superposition_expected_integral;
    out["atomic_superposition_integral_abs"] =
        diag.atomic_superposition_integral_abs;
    out["atomic_superposition_linearity_abs"] =
        diag.atomic_superposition_linearity_abs;
    out["reference_density_symmetry_abs"] =
        diag.reference_density_symmetry_abs;
    out["reference_matrix_charge"] = diag.reference_matrix_charge;
    out["reference_matrix_charge_formula_abs"] =
        diag.reference_matrix_charge_formula_abs;
    out["augmentation_charge_closure_abs"] =
        diag.augmentation_charge_closure_abs;
    out["onsite_energy_split_abs"] = diag.onsite_energy_split_abs;
    return out;
}

py::dict test_paw_energy_double_counting_formula_surface() {
    const auto diag = materialdft::run_paw_energy_double_counting_formula_diagnostic();
    py::dict out;
    out["smooth_energy_ha"] = diag.smooth_energy_ha;
    out["ae_one_center_ha"] = diag.ae_one_center_ha;
    out["ps_one_center_ha"] = diag.ps_one_center_ha;
    out["smooth_plus_ae_minus_ps_ha"] = diag.smooth_plus_ae_minus_ps_ha;
    out["smooth_decomposition_residual_abs"] =
        diag.smooth_decomposition_residual_abs;
    out["band_sum_ha"] = diag.band_sum_ha;
    out["double_counting_ha"] = diag.double_counting_ha;
    out["band_sum_minus_dc_ha"] = diag.band_sum_minus_dc_ha;
    out["band_sum_dc_residual_abs"] = diag.band_sum_dc_residual_abs;
    out["assembled_ae_dc_ha"] = diag.assembled_ae_dc_ha;
    out["assembled_ps_dc_ha"] = diag.assembled_ps_dc_ha;
    out["assembled_total_dc_ha"] = diag.assembled_total_dc_ha;
    out["assembled_total_residual_abs"] = diag.assembled_total_residual_abs;
    out["core_shift_ha"] = diag.core_shift_ha;
    out["core_shift_residual_abs"] = diag.core_shift_residual_abs;
    return out;
}

// ---------------------------------------------------------------------------
// Additional PAW runtime diagnostics split from module_impl.cpp.
// ---------------------------------------------------------------------------
py::dict test_paw_projector_partial_wave_overlap(
    const std::string& potcar_path,
    int dataset_index
) {
    const auto datasets = materialdft::parse_potcar(potcar_path);
    if (datasets.empty()) {
        throw std::invalid_argument("test_paw_projector_partial_wave_overlap: no datasets parsed from POTCAR");
    }
    if (dataset_index < 0 || dataset_index >= static_cast<int>(datasets.size())) {
        throw std::invalid_argument("test_paw_projector_partial_wave_overlap: dataset_index out of range");
    }

    const auto& dataset = datasets[static_cast<std::size_t>(dataset_index)];
    const auto pseudo = materialdft::potcar_dataset_to_upf_like_pseudo(
        dataset,
        dataset.element,
        nullptr,
        1.0,
        false,
        false);
    const int nproj = pseudo.n_projectors;
    const int nwaves = std::min({
        nproj,
        static_cast<int>(dataset.pseudo_partial_waves.size()),
        static_cast<int>(dataset.ae_partial_waves.size())});
    if (nwaves <= 0) {
        throw std::invalid_argument("test_paw_projector_partial_wave_overlap: missing partial waves");
    }

    py::list projector_l;
    py::list pseudo_rows;
    py::list ae_rows;
    double diag_dev_abs_max_same_l = 0.0;
    double offdiag_abs_max_same_l = 0.0;
    for (int ip = 0; ip < nwaves; ++ip) {
        projector_l.append(pseudo.projector_l[static_cast<std::size_t>(ip)]);
        py::list row_ps;
        py::list row_ae;
        for (int iw = 0; iw < nwaves; ++iw) {
            const double ps_overlap = materialdft::radial_overlap_common_grid(
                dataset.radial_grid,
                pseudo.projector_beta_r[static_cast<std::size_t>(ip)],
                dataset.pseudo_partial_waves[static_cast<std::size_t>(iw)],
                "test_paw_projector_partial_wave_overlap:pseudo");
            const double ae_overlap = materialdft::radial_overlap_common_grid(
                dataset.radial_grid,
                pseudo.projector_beta_r[static_cast<std::size_t>(ip)],
                dataset.ae_partial_waves[static_cast<std::size_t>(iw)],
                "test_paw_projector_partial_wave_overlap:ae");
            row_ps.append(ps_overlap);
            row_ae.append(ae_overlap);
            if (pseudo.projector_l[static_cast<std::size_t>(ip)]
                == pseudo.projector_l[static_cast<std::size_t>(iw)]) {
                if (ip == iw) {
                    diag_dev_abs_max_same_l =
                        std::max(diag_dev_abs_max_same_l, std::abs(ps_overlap - 1.0));
                } else {
                    offdiag_abs_max_same_l =
                        std::max(offdiag_abs_max_same_l, std::abs(ps_overlap));
                }
            }
        }
        pseudo_rows.append(row_ps);
        ae_rows.append(row_ae);
    }

    py::dict out;
    out["element"] = dataset.element;
    out["n_projectors"] = nproj;
    out["n_waves_used"] = nwaves;
    out["projector_l"] = projector_l;
    out["projector_radial_transform_scale"] = pseudo.projector_radial_transform_scale;
    out["pseudo_partial_wave_overlap_matrix"] = pseudo_rows;
    out["ae_partial_wave_overlap_matrix"] = ae_rows;
    out["pseudo_diag_dev_abs_max_same_l"] = diag_dev_abs_max_same_l;
    out["pseudo_offdiag_abs_max_same_l"] = offdiag_abs_max_same_l;
    return out;
}

py::dict test_paw_runtime_onsite_matrices(
    const std::string& potcar_path,
    int dataset_index,
    const std::string& xc_functional,
    bool core_density_is_4pir2rho,
    bool local_subtract_z_over_r,
    bool hartree_ps_use_ae_core
) {
    const auto datasets = materialdft::parse_potcar(potcar_path);
    if (datasets.empty()) {
        throw std::invalid_argument("test_paw_runtime_onsite_matrices: no datasets parsed from POTCAR");
    }
    if (dataset_index < 0 || dataset_index >= static_cast<int>(datasets.size())) {
        throw std::invalid_argument("test_paw_runtime_onsite_matrices: dataset_index out of range");
    }

    const auto& dataset = datasets[static_cast<std::size_t>(dataset_index)];
    const auto pseudo = materialdft::potcar_dataset_to_upf_like_pseudo(
        dataset,
        dataset.element,
        nullptr,
        1.0,
        false,
        false);
    const auto qij = parse_paw_qij_matrix_for_projectors(dataset, pseudo.n_projectors);
    const int nproj = pseudo.n_projectors;
    const int nr = static_cast<int>(dataset.radial_grid.size());
    const int multipole_lmax = pseudo.projector_l.empty()
        ? 0
        : 2 * (*std::max_element(pseudo.projector_l.begin(), pseudo.projector_l.end()));
    std::vector<std::vector<std::vector<double>>> raw_qij_multipole_moments(
        static_cast<std::size_t>(nproj),
        std::vector<std::vector<double>>(
            static_cast<std::size_t>(nproj),
            std::vector<double>(static_cast<std::size_t>(multipole_lmax + 1), 0.0)));
    const int n_waves = std::min({
        nproj,
        static_cast<int>(dataset.pseudo_partial_waves.size()),
        static_cast<int>(dataset.ae_partial_waves.size())});
    for (int i = 0; i < n_waves; ++i) {
        for (int j = i; j < n_waves; ++j) {
            std::vector<double> delta_wave(static_cast<std::size_t>(nr), 0.0);
            const auto& ae_i = dataset.ae_partial_waves[static_cast<std::size_t>(i)];
            const auto& ae_j = dataset.ae_partial_waves[static_cast<std::size_t>(j)];
            const auto& ps_i = dataset.pseudo_partial_waves[static_cast<std::size_t>(i)];
            const auto& ps_j = dataset.pseudo_partial_waves[static_cast<std::size_t>(j)];
            for (int ir = 0; ir < nr; ++ir) {
                delta_wave[static_cast<std::size_t>(ir)] =
                    ae_i[static_cast<std::size_t>(ir)] * ae_j[static_cast<std::size_t>(ir)]
                    - ps_i[static_cast<std::size_t>(ir)] * ps_j[static_cast<std::size_t>(ir)];
            }
            for (int L : allowed_multipole_l_values(
                     pseudo.projector_l[static_cast<std::size_t>(i)],
                     pseudo.projector_l[static_cast<std::size_t>(j)])) {
                const double q_l = radial_moment_from_delta_wave_profile(
                    dataset.radial_grid,
                    delta_wave,
                    L,
                    "test_paw_runtime_onsite_matrices:raw_qij_multipole_moment");
                raw_qij_multipole_moments[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)][static_cast<std::size_t>(L)] = q_l;
                raw_qij_multipole_moments[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)][static_cast<std::size_t>(L)] = q_l;
            }
        }
    }
    const auto species_data = build_paw_species_radial_runtime_data(
        dataset,
        pseudo,
        qij,
        core_density_is_4pir2rho,
        false,
        false,
        xc_functional,
        local_subtract_z_over_r,
        hartree_ps_use_ae_core);
    const auto qij_l0_diag = compute_paw_qij_partial_wave_l0_diagnostic(
        dataset,
        pseudo,
        qij);

    auto vec_to_pylist = [](const std::vector<double>& values) {
        py::list out;
        for (double value : values) {
            out.append(value);
        }
        return out;
    };
    auto int_vec_to_pylist = [](const std::vector<int>& values) {
        py::list out;
        for (int value : values) {
            out.append(value);
        }
        return out;
    };
    auto matrix_to_pylist = [](const std::vector<std::vector<double>>& rows) {
        py::list out;
        for (const auto& row : rows) {
            py::list row_py;
            for (double value : row) {
                row_py.append(value);
            }
            out.append(row_py);
        }
        return out;
    };
    auto tensor3_to_pylist = [](const std::vector<std::vector<std::vector<double>>>& values) {
        py::list out;
        for (const auto& plane : values) {
            py::list plane_py;
            for (const auto& row : plane) {
                py::list row_py;
                for (double value : row) {
                    row_py.append(value);
                }
                plane_py.append(row_py);
            }
            out.append(plane_py);
        }
        return out;
    };

    py::dict out;
    out["element"] = dataset.element;
    out["n_projectors"] = pseudo.n_projectors;
    out["onsite_n_active"] = species_data.onsite_n_active;
    out["projector_l"] = int_vec_to_pylist(species_data.projector_l);
    out["channel_to_projector"] = int_vec_to_pylist(species_data.channel_to_projector);
    out["channel_to_m"] = int_vec_to_pylist(species_data.channel_to_m);
    out["compensation_radius_bohr"] = species_data.compensation_radius_bohr;
    out["d0"] = matrix_to_pylist(pseudo.dij);
    out["d0_ha"] = matrix_to_pylist(pseudo.dij);
    out["onsite_delta_t_ha"] = matrix_to_pylist(species_data.onsite_delta_t_ha);
    out["onsite_t_ae_ha"] = matrix_to_pylist(species_data.onsite_t_ae_ha);
    out["onsite_t_ps_ha"] = matrix_to_pylist(species_data.onsite_t_ps_ha);
    out["onsite_qij"] = matrix_to_pylist(species_data.onsite_qij);
    out["onsite_qij_ha"] = matrix_to_pylist(species_data.onsite_qij);
    out["qij_partial_wave_l0_diagnostic"] =
        paw_qij_partial_wave_l0_diagnostic_to_pydict(qij_l0_diag);
    out["raw_qij_multipole_moments"] = tensor3_to_pylist(raw_qij_multipole_moments);
    out["qij_multipole_moments"] = tensor3_to_pylist(species_data.qij_multipole_moments);
    out["onsite_ref_rho_ij"] = matrix_to_pylist(species_data.onsite_ref_rho_ij);
    const auto eq48_dc_terms = build_paw_one_center_double_counting_terms_from_rho_matrix(
        species_data,
        build_reference_rho_ij(species_data.onsite_ref_rho_ij, species_data.onsite_n_active),
        xc_functional);
    out["eq48_pawpsdc_per_atom_ha"] = -eq48_dc_terms.ps_dc_ha;
    out["eq48_pawaedc_per_atom_ha"] = eq48_dc_terms.ae_dc_ha;
    out["eq48_pawdc_sum_per_atom_ha"] = eq48_dc_terms.ae_dc_ha - eq48_dc_terms.ps_dc_ha;
    out["onsite_correction_ha"] = matrix_to_pylist(species_data.onsite_correction_ha);
    out["onsite_ref_charge_ae"] = species_data.onsite_ref_charge_ae;
    out["onsite_ref_charge_ps"] = species_data.onsite_ref_charge_ps;
    out["onsite_ref_charge_delta"] = species_data.onsite_ref_charge_delta;
    out["onsite_ref_q_contract"] = species_data.onsite_ref_q_contract;
    out["onsite_ref_charge_delta_minus_q"] = species_data.onsite_ref_charge_delta_minus_q;
    out["onsite_ref_kinetic_ae"] = species_data.onsite_ref_kinetic_ae;
    out["onsite_ref_kinetic_ps"] = species_data.onsite_ref_kinetic_ps;
    out["onsite_ref_hartree_ae"] = species_data.onsite_ref_hartree_ae;
    out["onsite_ref_hartree_ps"] = species_data.onsite_ref_hartree_ps;
    out["onsite_ref_xc_ae"] = species_data.onsite_ref_xc_ae;
    out["onsite_ref_xc_ps"] = species_data.onsite_ref_xc_ps;
    out["onsite_ref_nuclear_ae_no_core_ha"] = species_data.onsite_ref_nuclear_ae_no_core_ha;
    out["onsite_ref_nuclear_ae_with_core_ha"] = species_data.onsite_ref_nuclear_ae_with_core_ha;
    out["onsite_ref_local_ps_no_core_ha"] = species_data.onsite_ref_local_ps_no_core_ha;
    out["onsite_ref_local_ps_with_core_ha"] = species_data.onsite_ref_local_ps_with_core_ha;
    out["onsite_nuclear_ae_matrix_no_core_ha"] =
        matrix_to_pylist(species_data.onsite_nuclear_ae_matrix_no_core_ha);
    out["onsite_local_ps_base_matrix_no_core_ha"] =
        matrix_to_pylist(species_data.onsite_local_ps_base_matrix_no_core_ha);
    out["onsite_local_ps_comp_matrix_no_core_ha"] =
        matrix_to_pylist(species_data.onsite_local_ps_comp_matrix_no_core_ha);
    out["onsite_local_ps_total_matrix_no_core_ha"] =
        matrix_to_pylist(species_data.onsite_local_ps_total_matrix_no_core_ha);
    out["onsite_ref_nuclear_ae_no_core_matrix_contraction_ha"] =
        species_data.onsite_ref_nuclear_ae_no_core_matrix_contraction_ha;
    out["onsite_ref_local_ps_base_no_core_matrix_contraction_ha"] =
        species_data.onsite_ref_local_ps_base_no_core_matrix_contraction_ha;
    out["onsite_ref_local_ps_comp_no_core_matrix_contraction_ha"] =
        species_data.onsite_ref_local_ps_comp_no_core_matrix_contraction_ha;
    out["onsite_ref_local_ps_total_no_core_matrix_contraction_ha"] =
        species_data.onsite_ref_local_ps_total_no_core_matrix_contraction_ha;
    out["onsite_lambda_h"] = species_data.onsite_lambda_h;
    out["onsite_lambda_h_ae"] = species_data.onsite_lambda_h_ae;
    out["onsite_lambda_h_ps"] = species_data.onsite_lambda_h_ps;
    out["onsite_lambda_xc"] = species_data.onsite_lambda_xc;
    out["onsite_lambda_xc_ae"] = species_data.onsite_lambda_xc_ae;
    out["onsite_lambda_xc_ps"] = species_data.onsite_lambda_xc_ps;
    out["radial_grid_bohr"] = vec_to_pylist(species_data.radial_grid_bohr);
    return out;
}

py::dict test_onsite_paw_correction_functional_synthetic(
    const std::string& profile,
    double anisotropy
) {
    PawSpeciesRadialRuntimeData species_data;
    species_data.multipole_lmax = 2;
    species_data.projector_l = {0};
    species_data.channel_to_projector = {0};
    species_data.channel_to_m = {0};
    species_data.onsite_n_active = 1;
    const int nr = 201;
    const double rmin = 1.0e-3;
    const double rmax = 6.0;
    const double h = std::log(rmax / rmin) / static_cast<double>(nr - 1);
    species_data.radial_grid_bohr.resize(static_cast<std::size_t>(nr));
    species_data.onsite_phi_ae.assign(1, std::vector<double>(static_cast<std::size_t>(nr), 0.0));
    species_data.onsite_phi_ps.assign(1, std::vector<double>(static_cast<std::size_t>(nr), 0.0));
    species_data.onsite_core_ae.assign(static_cast<std::size_t>(nr), 0.0);
    species_data.onsite_core_ps.assign(static_cast<std::size_t>(nr), 0.0);
    for (int ir = 0; ir < nr; ++ir) {
        const double r = rmin * std::exp(h * static_cast<double>(ir));
        species_data.radial_grid_bohr[static_cast<std::size_t>(ir)] = r;
        const double ae_decay = profile == "gaussian" ? std::exp(-0.7 * r * r) : std::exp(-0.9 * r);
        const double ps_decay = profile == "gaussian" ? std::exp(-0.45 * r * r) : std::exp(-0.7 * r);
        species_data.onsite_phi_ae[0][static_cast<std::size_t>(ir)] = r * ae_decay;
        species_data.onsite_phi_ps[0][static_cast<std::size_t>(ir)] = r * ps_decay;
        species_data.onsite_core_ae[static_cast<std::size_t>(ir)] = 0.02 * std::exp(-1.4 * r * r);
        species_data.onsite_core_ps[static_cast<std::size_t>(ir)] = 0.015 * std::exp(-1.1 * r * r);
    }
    species_data.qij_multipole_moments.assign(
        1,
        std::vector<std::vector<double>>(1, std::vector<double>(3, 0.0)));
    species_data.one_center_compensation_profiles_by_l.assign(
        3,
        std::vector<double>(static_cast<std::size_t>(nr), 0.0));
    species_data.channel_multipole_terms.assign(
        1,
        std::vector<std::vector<PawSpeciesRadialRuntimeData::MultipoleAngularTerm>>(1));
    species_data.channel_multipole_terms[0][0].push_back(
        PawSpeciesRadialRuntimeData::MultipoleAngularTerm{0, 0, 1.0});

    std::vector<double> projection_density_moments(
        static_cast<std::size_t>(onsite_density_moment_carrier_size(species_data)),
        0.0);
    projection_density_moments[static_cast<std::size_t>(0)] = 0.8;
    projection_density_moments[static_cast<std::size_t>(2 * 2 + 2)] = 0.05 * anisotropy;

    const auto correction = build_onsite_paw_correction_functional(
        species_data,
        projection_density_moments,
        "LDA",
        "test_onsite_paw_correction_functional_synthetic");
    std::vector<double> zero_projection_density_moments = projection_density_moments;
    for (double& value : zero_projection_density_moments) {
        value = 0.0;
    }
    const auto zero_correction = build_onsite_paw_correction_functional(
        species_data,
        zero_projection_density_moments,
        "LDA",
        "test_onsite_paw_correction_functional_synthetic:zero");
    double hamiltonian_symmetry_abs = 0.0;
    const auto& hamiltonian = correction.nonlocal_hamiltonian_correction;
    for (std::size_t i = 0; i < hamiltonian.size(); ++i) {
        for (std::size_t j = 0; j < hamiltonian[i].size(); ++j) {
            if (j < hamiltonian.size() && i < hamiltonian[j].size()) {
                hamiltonian_symmetry_abs =
                    std::max(
                        hamiltonian_symmetry_abs,
                        std::abs(hamiltonian[i][j] - hamiltonian[j][i]));
            }
        }
    }
    double zero_hamiltonian_abs = 0.0;
    for (const auto& row : zero_correction.nonlocal_hamiltonian_correction) {
        for (double value : row) {
            zero_hamiltonian_abs = std::max(zero_hamiltonian_abs, std::abs(value));
        }
    }
    py::dict out;
    const auto& energy = correction.onsite_energy_correction;
    out["onsite_correction_status"] = "implemented";
    out["moment_carrier_size"] = static_cast<int>(projection_density_moments.size());
    out["ae_energy_correction_ha"] = energy.ae_correction_ha;
    out["ps_energy_correction_ha"] = energy.ps_correction_ha;
    out["total_energy_correction_ha"] = energy.total_correction_ha;
    out["ps_hartree_energy_ha"] = energy.ps_hartree_energy_ha;
    out["ps_xc_energy_ha"] = energy.ps_xc_energy_ha;
    out["ps_xc_potential_expectation_ha"] = energy.ps_xc_potential_expectation_ha;
    out["ps_energy_ha"] = energy.ps_energy_ha;
    out["ps_potential_expectation_ha"] = energy.ps_potential_expectation_ha;
    const double ps_dc_formula_ha =
        -energy.ps_hartree_energy_ha
        + energy.ps_xc_energy_ha
        - energy.ps_xc_potential_expectation_ha;
    out["ps_energy_correction_formula_ha"] = ps_dc_formula_ha;
    out["ps_energy_correction_formula_residual_ha"] =
        std::abs(energy.ps_correction_ha - ps_dc_formula_ha);
    out["ae_minus_ps_energy_correction_delta_ha"] =
        energy.ae_correction_ha - energy.ps_correction_ha;
    out["nonlocal_hamiltonian_symmetry_abs"] = hamiltonian_symmetry_abs;
    out["zero_nonlocal_hamiltonian_abs"] = zero_hamiltonian_abs;
    out["zero_total_energy_correction_ha"] =
        zero_correction.onsite_energy_correction.total_correction_ha;
    return out;
}

py::dict test_projection_density_moment_surface() {
    PawSpeciesRadialRuntimeData species_data;
    species_data.multipole_lmax = 2;
    species_data.projector_l = {1, 1};
    species_data.channel_to_projector = {0, 0, 0, 1, 1, 1};
    species_data.channel_to_m = {-1, 0, 1, -1, 0, 1};
    const int nproj = static_cast<int>(species_data.projector_l.size());
    const int n_channels = static_cast<int>(species_data.channel_to_projector.size());
    species_data.qij_radial_profiles.assign(
        static_cast<std::size_t>(nproj),
        std::vector<std::vector<double>>(
            static_cast<std::size_t>(nproj),
            std::vector<double>{0.0, 0.0, 0.0}));
    species_data.qij_multipole_moments.assign(
        static_cast<std::size_t>(nproj),
        std::vector<std::vector<double>>(
            static_cast<std::size_t>(nproj),
            std::vector<double>{0.0, 0.0, 0.0}));
    species_data.qij_multipole_moments[0][0][0] = 0.75;
    species_data.compensation_profiles_by_l = {
        std::vector<double>{0.0, 3.0, 0.0},
        std::vector<double>{0.0, 0.0, 0.0},
        std::vector<double>{0.0, 0.0, 0.0},
    };
    species_data.radial_grid_bohr = {0.0, 1.0, 2.0};
    species_data.channel_multipole_terms.assign(
        static_cast<std::size_t>(n_channels),
        std::vector<std::vector<PawSpeciesRadialRuntimeData::MultipoleAngularTerm>>(
            static_cast<std::size_t>(n_channels)));
    for (int c = 0; c < n_channels; ++c) {
        for (int cp = 0; cp < n_channels; ++cp) {
            species_data.channel_multipole_terms[static_cast<std::size_t>(c)]
                                                [static_cast<std::size_t>(cp)]
                .push_back(PawSpeciesRadialRuntimeData::MultipoleAngularTerm{0, 0, 1.0});
        }
    }

    const std::vector<std::vector<double>> projector_occupancy = {
        {1.20, 0.35},
        {0.35, 0.85},
    };
    const auto channel_occupancy = expand_projector_matrix_to_channels(
        projector_occupancy,
        species_data,
        "test_projection_density_moment_surface:expand_occupancy");
    const auto projector_roundtrip = projector_matrix_from_channel_coupling(
        channel_occupancy,
        species_data,
        nproj,
        "test_projection_density_moment_surface:roundtrip_occupancy");
    const double occupancy_roundtrip_abs =
        matrix_max_abs_delta(projector_roundtrip, projector_occupancy);
    const double channel_symmetry_abs = diagnostic_matrix_symmetry_max_abs(channel_occupancy);

    const auto channel_flat = flatten_matrix(channel_occupancy);
    const auto projection_density_moments = build_projection_density_moments_from_matrix(
        species_data,
        channel_flat,
        "test_projection_density_moment_surface:projection_density_moments");
    std::vector<double> doubled_channel_flat = channel_flat;
    for (double& value : doubled_channel_flat) {
        value *= 2.0;
    }
    const auto doubled_projection_density_moments = build_projection_density_moments_from_matrix(
        species_data,
        doubled_channel_flat,
        "test_projection_density_moment_surface:doubled_projection_density_moments");
    double moment_linearity_abs = 0.0;
    for (std::size_t i = 0; i < projection_density_moments.size(); ++i) {
        moment_linearity_abs = std::max(
            moment_linearity_abs,
            std::abs(doubled_projection_density_moments[i] - 2.0 * projection_density_moments[i]));
    }
    double moment_pair_symmetry_abs = 0.0;
    const int moment_carrier_size = onsite_density_moment_carrier_size(species_data);
    const int nlm = (nproj > 0) ? moment_carrier_size / (nproj * nproj) : 0;
    for (int ip = 0; ip < nproj; ++ip) {
        for (int jp = 0; jp < nproj; ++jp) {
            for (int lm = 0; lm < nlm; ++lm) {
                const std::size_t ij =
                    (static_cast<std::size_t>(ip) * static_cast<std::size_t>(nproj)
                     + static_cast<std::size_t>(jp))
                    * static_cast<std::size_t>(nlm)
                    + static_cast<std::size_t>(lm);
                const std::size_t ji =
                    (static_cast<std::size_t>(jp) * static_cast<std::size_t>(nproj)
                     + static_cast<std::size_t>(ip))
                    * static_cast<std::size_t>(nlm)
                    + static_cast<std::size_t>(lm);
                moment_pair_symmetry_abs = std::max(
                    moment_pair_symmetry_abs,
                    std::abs(projection_density_moments[ij] - projection_density_moments[ji]));
            }
        }
    }

    const std::vector<std::vector<double>> baseline_projector_hamiltonian = {
        {0.40, -0.05},
        {-0.05, 0.30},
    };
    const auto baseline_nonlocal_hamiltonian = expand_projector_matrix_to_channels(
        baseline_projector_hamiltonian,
        species_data,
        "test_projection_density_moment_surface:baseline_nonlocal_hamiltonian");
    std::vector<std::vector<double>> integral_channels = channel_occupancy;
    std::vector<std::vector<double>> onsite_potential_correction = channel_occupancy;
    std::vector<std::vector<double>> nonlocal_hamiltonian = baseline_nonlocal_hamiltonian;
    for (int c = 0; c < n_channels; ++c) {
        for (int cp = 0; cp < n_channels; ++cp) {
            integral_channels[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)] *= 0.10;
            onsite_potential_correction[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)] *= -0.025;
            nonlocal_hamiltonian[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)] +=
                integral_channels[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)]
                + onsite_potential_correction[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)];
        }
    }
    double nonlocal_hamiltonian_composition_abs = 0.0;
    for (int c = 0; c < n_channels; ++c) {
        for (int cp = 0; cp < n_channels; ++cp) {
            const double expected =
                baseline_nonlocal_hamiltonian[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)]
                + integral_channels[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)]
                + onsite_potential_correction[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)];
            nonlocal_hamiltonian_composition_abs = std::max(
                nonlocal_hamiltonian_composition_abs,
                std::abs(
                    nonlocal_hamiltonian[static_cast<std::size_t>(c)][static_cast<std::size_t>(cp)]
                    - expected));
        }
    }
    const auto projector_nonlocal_hamiltonian = projector_matrix_from_channel_coupling(
        nonlocal_hamiltonian,
        species_data,
        nproj,
        "test_projection_density_moment_surface:projector_nonlocal_hamiltonian");
    const double nonlocal_hamiltonian_symmetry_abs =
        diagnostic_matrix_symmetry_max_abs(nonlocal_hamiltonian);
    const double projector_nonlocal_hamiltonian_symmetry_abs =
        diagnostic_matrix_symmetry_max_abs(projector_nonlocal_hamiltonian);

    PawAtomRadialInterpolation atom_table;
    atom_table.species = 0;
    atom_table.n_grid_total = 1;
    atom_table.grid_indices = {0};
    atom_table.radial_lo = {1};
    atom_table.radial_t = {0.0};
    atom_table.radial_r_bohr = {1.0};
    atom_table.unit_vectors = {Vec3d{0.0, 0.0, 1.0}};
    std::vector<double> rho_comp(1, 0.0);
    std::vector<double> compensation_channel_flat(
        static_cast<std::size_t>(n_channels * n_channels),
        0.0);
    compensation_channel_flat[0] = 1.25;
    const double dv = 0.5;
    const double compensation_charge = deposit_compensation_channel_density_to_grid(
        compensation_channel_flat,
        species_data,
        atom_table,
        dv,
        &rho_comp);
    const double y00 = real_spherical_harmonic_runtime(0, 0, Vec3d{0.0, 0.0, 1.0});
    const double expected_comp_rho =
        compensation_channel_flat[0]
        * species_data.channel_multipole_terms[0][0][0].coeff
        * species_data.qij_multipole_moments[0][0][0]
        * species_data.compensation_profiles_by_l[0][1]
        * y00;
    const double compensation_density_abs =
        std::abs(rho_comp.front() - expected_comp_rho);
    const double compensation_charge_abs =
        std::abs(compensation_charge - expected_comp_rho * dv);

    py::dict out;
    out["occupancy_roundtrip_abs"] = occupancy_roundtrip_abs;
    out["channel_symmetry_abs"] = channel_symmetry_abs;
    out["projection_density_moment_linearity_abs"] = moment_linearity_abs;
    out["projection_density_moment_pair_symmetry_abs"] = moment_pair_symmetry_abs;
    out["projection_density_moments_status"] = "implemented";
    out["moment_carrier_size"] = moment_carrier_size;
    out["nonlocal_hamiltonian_composition_abs"] = nonlocal_hamiltonian_composition_abs;
    out["nonlocal_hamiltonian_symmetry_abs"] = nonlocal_hamiltonian_symmetry_abs;
    out["projector_nonlocal_hamiltonian_symmetry_abs"] =
        projector_nonlocal_hamiltonian_symmetry_abs;
    out["compensation_density_abs"] = compensation_density_abs;
    out["compensation_charge_abs"] = compensation_charge_abs;
    out["compensation_density_value"] = rho_comp.front();
    out["compensation_charge_value"] = compensation_charge;
    return out;
}

py::dict test_paw_onsite_hamiltonian_multipole_grid_unit_conversion() {
    PawSpeciesRadialRuntimeData species_data;
    species_data.radial_grid_bohr = {0.0, 1.0, 2.0};
    species_data.multipole_lmax = 2;
    species_data.compensation_profiles_by_l = {{0.0, 0.0, 0.0}, {}, {1.0, 1.0, 1.0}};
    species_data.compensation_profile_second_derivatives_by_l = {};
    species_data.qij_radial_profiles = {{{0.0, 0.0, 0.0}}};
    species_data.onsite_qij = {{0.0}};
    species_data.projector_l = {1};
    species_data.channel_to_projector = {0, 0, 0};
    species_data.channel_to_m = {-1, 0, 1};
    species_data.qij_multipole_moments = {{{0.0, 0.0, 2.0}}};
    species_data.channel_multipole_terms.assign(
        3,
        std::vector<std::vector<PawSpeciesRadialRuntimeData::MultipoleAngularTerm>>(3));
    species_data.channel_multipole_terms[0][0].push_back(
        PawSpeciesRadialRuntimeData::MultipoleAngularTerm{2, 0, 3.0});

    PawAtomRadialInterpolation atom_table;
    atom_table.species = 0;
    atom_table.n_grid_total = 1;
    atom_table.grid_indices = {0};
    atom_table.radial_lo = {1};
    atom_table.radial_t = {0.0};
    atom_table.radial_r_bohr = {1.0};
    atom_table.unit_vectors = {Vec3d{0.0, 0.0, 1.0}};

    const std::vector<double> v_eff_r_ev = {5.0};
    constexpr double dv = 0.25;
    const auto onsite_hamiltonian = integrate_paw_onsite_hamiltonian_channels_on_fft_grid(
        v_eff_r_ev,
        atom_table,
        species_data,
        dv);

    const double y20 = real_spherical_harmonic_runtime(2, 0, Vec3d{0.0, 0.0, 1.0});
    const double q_l_raw = 2.0;
    const double q_l_grid = q_l_raw * std::pow(1.0 / BOHR_TO_ANG, 2.0);
    const double expected = 3.0 * q_l_grid * y20 * v_eff_r_ev.front() * dv;
    const double unconverted = 3.0 * q_l_raw * y20 * v_eff_r_ev.front() * dv;

    py::dict out;
    out["onsite_hamiltonian_00_ev"] = onsite_hamiltonian[0][0];
    out["expected_grid_units_ev"] = expected;
    out["unconverted_ev"] = unconverted;
    out["bohr_scale_l2"] = std::pow(1.0 / BOHR_TO_ANG, 2.0);
    out["abs_error"] = std::abs(onsite_hamiltonian[0][0] - expected);
    out["unconverted_abs_delta"] = std::abs(onsite_hamiltonian[0][0] - unconverted);
    return out;
}
