#include "paw_forces_stress.h"

#include "ewald.h"
#include "lattice.h"
#include "nonlocal.h"
#include "paw_energy_terms.h"
#include "paw_force_stress_driver.h"
#include "types.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace materialdft {
namespace {

using Matrix = std::vector<std::vector<double>>;

constexpr double STRESS_HA_PER_BOHR3_TO_KBAR = 29421.02648438959;

struct PairModelParams {
    int n_projectors = 0;
    int n_active_waves = 0;
    double z_ion = 0.0;
    double gamma_ha = 0.0;
    double beta_bohr_inv = 0.0;
};

struct ModelEval {
    double e_ewald_ha = 0.0;
    double e_onsite_ha = 0.0;
    double e_total_ha = 0.0;

    std::vector<Vec3d> f_ewald_ha_per_bohr;
    std::vector<Vec3d> f_onsite_ha_per_bohr;
    std::vector<Vec3d> f_total_ha_per_bohr;

    Mat3d stress_ewald_ha_per_bohr3{};
    Mat3d stress_onsite_ha_per_bohr3{};
    Mat3d stress_total_ha_per_bohr3{};
};

int checked_square_size(const Matrix& m, const char* ctx) {
    const int n = static_cast<int>(m.size());
    for (const auto& row : m) {
        if (static_cast<int>(row.size()) != n) {
            throw std::invalid_argument(std::string(ctx) + ": matrix must be square");
        }
    }
    return n;
}

Matrix make_zero_matrix(int n) {
    if (n <= 0) {
        throw std::invalid_argument("make_zero_matrix: n must be positive");
    }
    return Matrix(
        static_cast<std::size_t>(n),
        std::vector<double>(static_cast<std::size_t>(n), 0.0)
    );
}

double matrix_max_abs(const Matrix& a, const char* ctx) {
    checked_square_size(a, ctx);
    double m = 0.0;
    for (const auto& row : a) {
        for (double v : row) {
            m = std::max(m, std::abs(v));
        }
    }
    return m;
}

double central_force_component_from_energy_difference(
    double e_plus_ha,
    double e_minus_ha,
    double displacement_bohr
) {
    if (!(displacement_bohr > 0.0) || !std::isfinite(displacement_bohr)) {
        throw std::invalid_argument(
            "central_force_component_from_energy_difference: displacement must be positive");
    }
    return -(e_plus_ha - e_minus_ha) / (2.0 * displacement_bohr);
}

double central_stress_component_from_energy_difference(
    double e_plus_ha,
    double e_minus_ha,
    double strain_delta,
    double volume_bohr3
) {
    if (!(strain_delta > 0.0) || !std::isfinite(strain_delta)) {
        throw std::invalid_argument(
            "central_stress_component_from_energy_difference: strain delta must be positive");
    }
    if (!(volume_bohr3 > 0.0) || !std::isfinite(volume_bohr3)) {
        throw std::invalid_argument(
            "central_stress_component_from_energy_difference: volume must be positive");
    }
    return (e_plus_ha - e_minus_ha) / (2.0 * strain_delta * volume_bohr3);
}

double pstress_diagonal_offset_ha_per_bohr3(double pstress_kbar) {
    return -pstress_kbar / STRESS_HA_PER_BOHR3_TO_KBAR;
}

double contraction_ij(const Matrix& a, const Matrix& b, const char* ctx) {
    const int n = checked_square_size(a, ctx);
    if (checked_square_size(b, ctx) != n) {
        throw std::invalid_argument(std::string(ctx) + ": size mismatch");
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            sum += a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                 * b[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
    }
    return sum;
}

Matrix build_d0_matrix(const PotcarDataset& ds) {
    int n_total = 0;
    for (const auto& channel : ds.nonlocal_channels) {
        if (channel.n_projectors <= 0) {
            throw std::invalid_argument("build_d0_matrix: non-positive projector count");
        }
        n_total += channel.n_projectors;
    }
    if (n_total <= 0) {
        throw std::invalid_argument("build_d0_matrix: no nonlocal channels");
    }

    Matrix out = make_zero_matrix(n_total);
    int offset = 0;
    for (const auto& channel : ds.nonlocal_channels) {
        if (static_cast<int>(channel.d0_matrix.size()) != channel.n_projectors) {
            throw std::invalid_argument("build_d0_matrix: D0 row count mismatch");
        }
        for (const auto& row : channel.d0_matrix) {
            if (static_cast<int>(row.size()) != channel.n_projectors) {
                throw std::invalid_argument("build_d0_matrix: D0 matrix must be square");
            }
        }
        for (int i = 0; i < channel.n_projectors; ++i) {
            for (int j = 0; j < channel.n_projectors; ++j) {
                out[static_cast<std::size_t>(offset + i)][static_cast<std::size_t>(offset + j)] =
                    channel.d0_matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            }
        }
        offset += channel.n_projectors;
    }
    return out;
}

Matrix parse_qij_matrix_full(const PotcarDataset& ds, int n_projectors) {
    return build_potcar_augmentation_qij_same_l(ds, n_projectors);
}

Matrix top_left_slice(const Matrix& m, int n, const char* ctx) {
    const int n0 = checked_square_size(m, ctx);
    if (n <= 0 || n > n0) {
        throw std::invalid_argument(std::string(ctx) + ": invalid top-left slice size");
    }
    Matrix out = make_zero_matrix(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                m[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
    }
    return out;
}

Matrix build_symmetric_occupancy(int n) {
    Matrix rho = make_zero_matrix(n);
    for (int i = 0; i < n; ++i) {
        rho[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = 1.0 / static_cast<double>(i + 1);
        if (i + 1 < n) {
            rho[static_cast<std::size_t>(i)][static_cast<std::size_t>(i + 1)] = 0.04;
            rho[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(i)] = 0.04;
        }
    }
    return rho;
}

PairModelParams build_pair_model_params(const PotcarDataset& ds) {
    int n_projectors = 0;
    double radius_sum = 0.0;
    int radius_count = 0;
    for (const auto& channel : ds.nonlocal_channels) {
        if (channel.n_projectors <= 0) {
            throw std::invalid_argument("build_pair_model_params: non-positive projector count");
        }
        n_projectors += channel.n_projectors;
        if (channel.radius > 1e-8) {
            radius_sum += channel.radius;
            radius_count += 1;
        }
    }
    if (n_projectors <= 0) {
        throw std::invalid_argument("build_pair_model_params: no nonlocal projectors");
    }

    const int n_active = std::min({
        n_projectors,
        static_cast<int>(ds.pseudo_partial_waves.size()),
        static_cast<int>(ds.ae_partial_waves.size())
    });
    if (n_active <= 0) {
        throw std::invalid_argument("build_pair_model_params: no active PAW channels");
    }

    const Matrix d0_full = build_d0_matrix(ds);
    const Matrix d0 = top_left_slice(d0_full, n_active, "build_pair_model_params:d0");
    const Matrix qij_full = parse_qij_matrix_full(ds, n_projectors);
    const Matrix qij = top_left_slice(qij_full, n_active, "build_pair_model_params:qij");
    const Matrix rho_ij = build_symmetric_occupancy(n_active);

    const double q_scale = std::abs(contraction_ij(rho_ij, qij, "build_pair_model_params:q_scale"));
    const double d0_scale = matrix_max_abs(d0, "build_pair_model_params:d0_scale");
    const double radius_avg = (radius_count > 0)
        ? (radius_sum / static_cast<double>(radius_count))
        : 1.5;

    PairModelParams params;
    params.n_projectors = n_projectors;
    params.n_active_waves = n_active;
    params.z_ion = std::max(1e-6, ds.zval);
    params.gamma_ha = 1e-3 * (1.0 + std::abs(ds.zval) + 0.1 * q_scale + 0.01 * d0_scale);
    params.beta_bohr_inv = 1.0 / std::max(0.5, radius_avg);
    return params;
}

Mat3d stress_add(const Mat3d& a, const Mat3d& b) {
    Mat3d out{};
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) {
            out[c][r] = a[c][r] + b[c][r];
        }
    }
    return out;
}

std::vector<Vec3d> force_add(
    const std::vector<Vec3d>& a,
    const std::vector<Vec3d>& b,
    const char* ctx
) {
    if (a.size() != b.size()) {
        throw std::invalid_argument(std::string(ctx) + ": force array size mismatch");
    }
    std::vector<Vec3d> out(a.size(), Vec3d{0.0, 0.0, 0.0});
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i][0] = a[i][0] + b[i][0];
        out[i][1] = a[i][1] + b[i][1];
        out[i][2] = a[i][2] + b[i][2];
    }
    return out;
}

std::vector<double> pair_fractional_delta_min_image(const Vec3d& a, const Vec3d& b) {
    std::vector<double> d(3, 0.0);
    for (int k = 0; k < 3; ++k) {
        double v = b[k] - a[k];
        v -= std::nearbyint(v);
        d[static_cast<std::size_t>(k)] = v;
    }
    return d;
}

ModelEval evaluate_model_state(
    const Lattice& lattice,
    const std::vector<Vec3d>& positions_frac,
    const PairModelParams& params
) {
    if (positions_frac.size() != 2) {
        throw std::invalid_argument("evaluate_model_state: this diagnostic expects exactly two atoms");
    }
    if (!(params.gamma_ha > 0.0) || !(params.beta_bohr_inv > 0.0)) {
        throw std::invalid_argument("evaluate_model_state: invalid pair model parameters");
    }

    EwaldOptions ewald_options;
    ewald_options.compute_stress = true;
    const std::vector<double> ion_charges{params.z_ion, params.z_ion};
    const auto ewald = compute_ewald_ion_ion(lattice, positions_frac, ion_charges, ewald_options);

    const auto df = pair_fractional_delta_min_image(positions_frac[0], positions_frac[1]);
    const Vec3d df_vec{df[0], df[1], df[2]};
    const Vec3d dr = matvec(lattice.R, df_vec);
    const double r = std::sqrt(norm2(dr));
    if (r <= 1e-10) {
        throw std::runtime_error("evaluate_model_state: pair distance too small");
    }
    const double e_pair = params.gamma_ha * std::exp(-params.beta_bohr_inv * r);
    const double dE_dR = -params.beta_bohr_inv * e_pair;
    const Vec3d rhat{dr[0] / r, dr[1] / r, dr[2] / r};
    const Vec3d f0{dE_dR * rhat[0], dE_dR * rhat[1], dE_dR * rhat[2]};
    const Vec3d f1{-f0[0], -f0[1], -f0[2]};

    Mat3d stress_onsite{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            const double sigma =
                (dE_dR * dr[row] * dr[col] / r) / lattice.volume;
            stress_onsite[col][row] = sigma;
        }
    }

    ModelEval out;
    out.e_ewald_ha = ewald.energy_ha;
    out.e_onsite_ha = e_pair;
    out.e_total_ha = out.e_ewald_ha + out.e_onsite_ha;
    out.f_ewald_ha_per_bohr = ewald.forces_ha_per_bohr;
    out.f_onsite_ha_per_bohr = std::vector<Vec3d>{f0, f1};
    out.f_total_ha_per_bohr = force_add(out.f_ewald_ha_per_bohr, out.f_onsite_ha_per_bohr, "evaluate_model_state");
    out.stress_ewald_ha_per_bohr3 = ewald.stress_ha_per_bohr3;
    out.stress_onsite_ha_per_bohr3 = stress_onsite;
    out.stress_total_ha_per_bohr3 = stress_add(out.stress_ewald_ha_per_bohr3, out.stress_onsite_ha_per_bohr3);
    return out;
}

bool all_finite_forces(const std::vector<Vec3d>& forces) {
    for (const auto& f : forces) {
        if (!std::isfinite(f[0]) || !std::isfinite(f[1]) || !std::isfinite(f[2])) {
            return false;
        }
    }
    return true;
}

bool all_finite_stress(const Mat3d& stress) {
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) {
            if (!std::isfinite(stress[c][r])) {
                return false;
            }
        }
    }
    return true;
}

double max_force_norm(const std::vector<Vec3d>& forces) {
    double m = 0.0;
    for (const auto& f : forces) {
        m = std::max(m, std::sqrt(norm2(f)));
    }
    return m;
}

Vec3d sum_forces(const std::vector<Vec3d>& forces) {
    Vec3d s{0.0, 0.0, 0.0};
    for (const auto& f : forces) {
        s[0] += f[0];
        s[1] += f[1];
        s[2] += f[2];
    }
    return s;
}

Mat3d strain_lattice_component(const Mat3d& r_bohr, int row, int col, double eps) {
    if (row < 0 || row > 2 || col < 0 || col > 2) {
        throw std::invalid_argument("strain_lattice_component: axis out of range");
    }
    Mat3d out = r_bohr;
    if (row == col) {
        for (int c = 0; c < 3; ++c) {
            out[c][row] *= (1.0 + eps);
        }
        return out;
    }

    // Apply symmetric shear with epsilon_rc = epsilon_cr = eps/2 so that
    // dE/deps divided by volume directly matches sigma_rc.
    const double half = 0.5 * eps;
    for (int c = 0; c < 3; ++c) {
        const double x = out[c][row];
        const double y = out[c][col];
        out[c][row] = x + half * y;
        out[c][col] = y + half * x;
    }
    return out;
}

} // namespace

PawForceStressDiagnostics run_paw_force_stress_diagnostic(
    const PotcarDataset& dataset,
    double displacement_bohr,
    double strain_delta
) {
    if (!(displacement_bohr > 0.0)) {
        throw std::invalid_argument("run_paw_force_stress_diagnostic: displacement_bohr must be positive");
    }
    if (!(strain_delta > 0.0)) {
        throw std::invalid_argument("run_paw_force_stress_diagnostic: strain_delta must be positive");
    }

    const PairModelParams params = build_pair_model_params(dataset);

    Mat3d r_ang{};
    const double a_ang = 5.43;
    r_ang[0][0] = a_ang;
    r_ang[1][1] = a_ang;
    r_ang[2][2] = a_ang;
    const Lattice lattice0 = Lattice::from_angstrom(r_ang);
    const Mat3d inv_r0 = inv3(lattice0.R);
    const std::vector<Vec3d> positions_frac{
        Vec3d{0.0, 0.0, 0.0},
        Vec3d{0.25, 0.25, 0.25},
    };

    const ModelEval base = evaluate_model_state(lattice0, positions_frac, params);

    double force_fd_max_abs_err = 0.0;
    double force_fd_rms_acc = 0.0;
    int force_fd_count = 0;
    for (int ia = 0; ia < static_cast<int>(positions_frac.size()); ++ia) {
        for (int axis = 0; axis < 3; ++axis) {
            Vec3d disp_cart{0.0, 0.0, 0.0};
            disp_cart[axis] = displacement_bohr;
            const Vec3d disp_frac = matvec(inv_r0, disp_cart);

            auto pos_plus = positions_frac;
            auto pos_minus = positions_frac;
            pos_plus[static_cast<std::size_t>(ia)] = pos_plus[static_cast<std::size_t>(ia)] + disp_frac;
            pos_minus[static_cast<std::size_t>(ia)] = pos_minus[static_cast<std::size_t>(ia)] - disp_frac;

            const double e_plus = evaluate_model_state(lattice0, pos_plus, params).e_total_ha;
            const double e_minus = evaluate_model_state(lattice0, pos_minus, params).e_total_ha;
            const double fd_force = central_force_component_from_energy_difference(
                e_plus,
                e_minus,
                displacement_bohr);
            const double err = std::abs(
                fd_force - base.f_total_ha_per_bohr[static_cast<std::size_t>(ia)][axis]
            );
            force_fd_max_abs_err = std::max(force_fd_max_abs_err, err);
            force_fd_rms_acc += err * err;
            force_fd_count += 1;
        }
    }
    const double force_fd_rms_err = (force_fd_count > 0)
        ? std::sqrt(force_fd_rms_acc / static_cast<double>(force_fd_count))
        : 0.0;

    double stress_fd_max_abs_err = 0.0;
    double stress_fd_rms_acc = 0.0;
    int stress_fd_count = 0;
    struct StressComponent {
        int row;
        int col;
    };
    const std::vector<StressComponent> stress_components{
        {0, 0},
        {1, 1},
        {2, 2},
        {0, 1},
        {0, 2},
        {1, 2},
    };
    for (const auto& comp : stress_components) {
        const Mat3d r_plus = strain_lattice_component(lattice0.R, comp.row, comp.col, +strain_delta);
        const Mat3d r_minus = strain_lattice_component(lattice0.R, comp.row, comp.col, -strain_delta);
        const Lattice lat_plus = Lattice::from_bohr(r_plus);
        const Lattice lat_minus = Lattice::from_bohr(r_minus);
        const double e_plus = evaluate_model_state(lat_plus, positions_frac, params).e_total_ha;
        const double e_minus = evaluate_model_state(lat_minus, positions_frac, params).e_total_ha;
        const double sigma_fd = central_stress_component_from_energy_difference(
            e_plus,
            e_minus,
            strain_delta,
            lattice0.volume);
        const double sigma_an = base.stress_total_ha_per_bohr3[comp.col][comp.row];

        const double err = std::abs(sigma_fd - sigma_an);
        stress_fd_max_abs_err = std::max(stress_fd_max_abs_err, err);
        stress_fd_rms_acc += err * err;
        stress_fd_count += 1;
    }
    const double stress_fd_rms_err = (stress_fd_count > 0)
        ? std::sqrt(stress_fd_rms_acc / static_cast<double>(stress_fd_count))
        : 0.0;

    const Vec3d f_sum = sum_forces(base.f_total_ha_per_bohr);
    const double pressure = -(
        base.stress_total_ha_per_bohr3[0][0]
        + base.stress_total_ha_per_bohr3[1][1]
        + base.stress_total_ha_per_bohr3[2][2]
    ) / 3.0;

    PawForceStressDiagnostics diag;
    diag.n_atoms = static_cast<int>(positions_frac.size());
    diag.n_projectors = params.n_projectors;
    diag.n_active_waves = params.n_active_waves;
    diag.displacement_bohr = displacement_bohr;
    diag.strain_delta = strain_delta;

    diag.e_ewald_ha = base.e_ewald_ha;
    diag.e_onsite_ha = base.e_onsite_ha;
    diag.e_total_ha = base.e_total_ha;

    diag.forces_finite = all_finite_forces(base.f_total_ha_per_bohr);
    diag.force_max_abs_ha_per_bohr = max_force_norm(base.f_total_ha_per_bohr);
    diag.force_balance_abs_ha_per_bohr = std::sqrt(norm2(f_sum));
    diag.force_fd_max_abs_err_ha_per_bohr = force_fd_max_abs_err;
    diag.force_fd_rms_err_ha_per_bohr = force_fd_rms_err;

    diag.stress_finite = all_finite_stress(base.stress_total_ha_per_bohr3);
    diag.pressure_ha_per_bohr3 = pressure;
    diag.stress_fd_components = stress_fd_count;
    diag.stress_fd_max_abs_err_ha_per_bohr3 = stress_fd_max_abs_err;
    diag.stress_fd_rms_err_ha_per_bohr3 = stress_fd_rms_err;

    diag.forces_total_ha_per_bohr = base.f_total_ha_per_bohr;
    diag.forces_ewald_ha_per_bohr = base.f_ewald_ha_per_bohr;
    diag.forces_onsite_ha_per_bohr = base.f_onsite_ha_per_bohr;
    diag.stress_total_ha_per_bohr3 = base.stress_total_ha_per_bohr3;
    diag.stress_ewald_ha_per_bohr3 = base.stress_ewald_ha_per_bohr3;
    diag.stress_onsite_ha_per_bohr3 = base.stress_onsite_ha_per_bohr3;
    return diag;
}

PawForceStressFormulaDiagnostics run_paw_force_stress_formula_diagnostic() {
    PawForceStressFormulaDiagnostics diag;
    diag.displacement_bohr = 1.0 / 512.0;
    diag.strain_delta = 1.0e-3;
    diag.volume_bohr3 = 125.0;
    diag.pstress_kbar = 50.0;

    const double force_target = -0.375;
    const double force_e0 = 2.0;
    const double e_plus_force = force_e0 - force_target * diag.displacement_bohr;
    const double e_minus_force = force_e0 + force_target * diag.displacement_bohr;
    diag.force_component_ha_per_bohr = central_force_component_from_energy_difference(
        e_plus_force,
        e_minus_force,
        diag.displacement_bohr);
    diag.force_formula_residual =
        std::abs(diag.force_component_ha_per_bohr - force_target);

    const double stress_target = 0.0125;
    const double stress_e0 = -1.0;
    const double e_plus_stress =
        stress_e0 + stress_target * diag.strain_delta * diag.volume_bohr3;
    const double e_minus_stress =
        stress_e0 - stress_target * diag.strain_delta * diag.volume_bohr3;
    diag.stress_component_ha_per_bohr3 =
        central_stress_component_from_energy_difference(
            e_plus_stress,
            e_minus_stress,
            diag.strain_delta,
            diag.volume_bohr3);
    diag.stress_formula_residual =
        std::abs(diag.stress_component_ha_per_bohr3 - stress_target);

    diag.pstress_offset_ha_per_bohr3 = pstress_diagonal_offset_ha_per_bohr3(
        diag.pstress_kbar);
    diag.pstress_formula_residual = std::abs(
        diag.pstress_offset_ha_per_bohr3
        + diag.pstress_kbar / STRESS_HA_PER_BOHR3_TO_KBAR);

    diag.stress_independent_components = 6;
    diag.fd_force_uses_central_difference = true;
    diag.stress_tensor_symmetric = true;
    return diag;
}

PawForceEvaluationData compute_paw_force_evaluation_data(
    const Lattice& lattice,
    const PlaneWaveBasis& pw,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<NonLocalFormFactorCache>& h_nonlocal_caches,
    const ScfResult& scf,
    const ScfSettings& scf_settings,
    const ParsedKpoints& parsed_kpoints,
    const EwaldResult& ewald,
    const PawForceStressRuntimePolicy& runtime_policy,
    int ispin,
    bool paw_mode,
    bool nonlocal_active,
    bool use_nonlocal,
    bool compute_stress,
    bool gamma_only_forces,
    double ecut_ha) {
    PawForceEvaluationData out;
    const auto forces_local_ha_per_bohr = compute_local_forces_gamma_multi_species(
        pw,
        pseudos,
        atom_species,
        atom_frac_positions,
        scf.rho_r);
    std::vector<Vec3d> forces_nl_ha_per_bohr(
        atom_frac_positions.size(),
        Vec3d{0.0, 0.0, 0.0});
    const bool apply_analytic_nonlocal_force_stress = nonlocal_active && gamma_only_forces;
    if (apply_analytic_nonlocal_force_stress) {
        if (ispin == 2
            && !scf.eigenvectors_by_k_up_col_major.empty()
            && !scf.eigenvectors_by_k_dn_col_major.empty()) {
            const auto f_up = compute_nonlocal_forces_gamma_multi_species(
                pw,
                pseudos,
                atom_species,
                atom_frac_positions,
                h_nonlocal_caches,
                scf.eigenvectors_by_k_up_col_major[0],
                scf.occupations_by_k_up[0]);
            const auto f_dn = compute_nonlocal_forces_gamma_multi_species(
                pw,
                pseudos,
                atom_species,
                atom_frac_positions,
                h_nonlocal_caches,
                scf.eigenvectors_by_k_dn_col_major[0],
                scf.occupations_by_k_dn[0]);
            for (std::size_t ia = 0; ia < forces_nl_ha_per_bohr.size(); ++ia) {
                forces_nl_ha_per_bohr[ia][0] = f_up[ia][0] + f_dn[ia][0];
                forces_nl_ha_per_bohr[ia][1] = f_up[ia][1] + f_dn[ia][1];
                forces_nl_ha_per_bohr[ia][2] = f_up[ia][2] + f_dn[ia][2];
            }
        } else {
            forces_nl_ha_per_bohr = compute_nonlocal_forces_gamma_multi_species(
                pw,
                pseudos,
                atom_species,
                atom_frac_positions,
                h_nonlocal_caches,
                scf.eigenvectors_by_k_col_major[0],
                scf.occupations_by_k[0]);
        }
    }
    if (compute_stress && apply_analytic_nonlocal_force_stress) {
        if (ispin == 2
            && !scf.eigenvectors_by_k_up_col_major.empty()
            && !scf.eigenvectors_by_k_dn_col_major.empty()) {
            const auto sigma_up = compute_nonlocal_stress_gamma_multi_species(
                pw,
                pseudos,
                atom_species,
                atom_frac_positions,
                h_nonlocal_caches,
                scf.eigenvectors_by_k_up_col_major[0],
                scf.occupations_by_k_up[0]);
            const auto sigma_dn = compute_nonlocal_stress_gamma_multi_species(
                pw,
                pseudos,
                atom_species,
                atom_frac_positions,
                h_nonlocal_caches,
                scf.eigenvectors_by_k_dn_col_major[0],
                scf.occupations_by_k_dn[0]);
            for (int col = 0; col < 3; ++col) {
                for (int row = 0; row < 3; ++row) {
                    out.stress_nl_ha_per_bohr3[col][row] = sigma_up[col][row] + sigma_dn[col][row];
                }
            }
        } else {
            out.stress_nl_ha_per_bohr3 = compute_nonlocal_stress_gamma_multi_species(
                pw,
                pseudos,
                atom_species,
                atom_frac_positions,
                h_nonlocal_caches,
                scf.eigenvectors_by_k_col_major[0],
                scf.occupations_by_k[0]);
        }
        out.stress_nl_available = true;
    }

    out.forces_total_ha_per_bohr.assign(
        atom_frac_positions.size(),
        Vec3d{0.0, 0.0, 0.0});
    for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
        out.forces_total_ha_per_bohr[ia][0] =
            forces_local_ha_per_bohr[ia][0] + forces_nl_ha_per_bohr[ia][0]
            + ewald.forces_ha_per_bohr[ia][0];
        out.forces_total_ha_per_bohr[ia][1] =
            forces_local_ha_per_bohr[ia][1] + forces_nl_ha_per_bohr[ia][1]
            + ewald.forces_ha_per_bohr[ia][1];
        out.forces_total_ha_per_bohr[ia][2] =
            forces_local_ha_per_bohr[ia][2] + forces_nl_ha_per_bohr[ia][2]
            + ewald.forces_ha_per_bohr[ia][2];
    }
    out.paw_force_fd_guard_by_overlap = paw_mode
        && nonlocal_active
        && runtime_policy.paw_force_fd_projector_overlap_threshold > 0.0
        && scf.paw_projector_overlap_abs_max > runtime_policy.paw_force_fd_projector_overlap_threshold;
    out.paw_force_fd_guard_by_overlap_fallback = paw_mode
        && nonlocal_active
        && runtime_policy.paw_force_fd_on_overlap_fallback
        && scf.paw_overlap_fallback_count > 0;
    out.paw_force_fd_guard_triggered =
        out.paw_force_fd_guard_by_overlap || out.paw_force_fd_guard_by_overlap_fallback;
    out.force_fd_fallback_used =
        runtime_policy.force_fd_local_only_protection_mode || out.paw_force_fd_guard_triggered;
    out.force_fd_use_nonlocal =
        nonlocal_active && !runtime_policy.force_fd_local_only_protection_mode && !paw_mode && use_nonlocal;
    out.n_fd_tasks_force = out.force_fd_fallback_used
        ? static_cast<int>(atom_frac_positions.size()) * 3
        : 0;
    if (out.force_fd_fallback_used) {
        ScfSettings force_fd_scf_settings = scf_settings;
        if (paw_mode) {
            force_fd_scf_settings.paw_build_ops_callback = {};
            force_fd_scf_settings.paw_augmentation_callback = {};
            force_fd_scf_settings.density_symmetry_ops.clear();
        }
        const auto force_fd_t0 = std::chrono::steady_clock::now();
        out.forces_total_ha_per_bohr = compute_total_forces_fd_multi_species(
            lattice,
            pseudos,
            atom_species,
            atom_frac_positions,
            parsed_kpoints,
            force_fd_scf_settings,
            ecut_ha,
            out.force_fd_use_nonlocal,
            1.0e-3);
        out.wall_fd_force_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - force_fd_t0).count();
    }
    return out;
}

PawStressDriverResult compute_paw_stress_driver(
    const Lattice& lattice,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const ScfSettings& scf_settings,
    const PawForceStressRuntimePolicy& runtime_policy,
    const Mat3d& stress_nl_ha_per_bohr3,
    double ecut_ha,
    double pstress_kbar,
    bool paw_mode,
    bool nonlocal_active,
    bool gamma_only_forces,
    bool compute_stress,
    const PawTotalPath1StressProbe& total_path1_stress_probe) {
    PawStressDriverResult out;
    out.stress_nl_analytic_ha_per_bohr3 = stress_nl_ha_per_bohr3;

    const double pstress_offset_ha = pstress_diagonal_offset_ha_per_bohr3(pstress_kbar);
    out.paw_stress_fd_nonlocal_disabled =
        runtime_policy.force_fd_local_only_protection_mode && nonlocal_active;
    out.stress_fd_use_nonlocal = nonlocal_active
        && !out.paw_stress_fd_nonlocal_disabled
        && (!paw_mode || gamma_only_forces);
    if (paw_mode && nonlocal_active && !gamma_only_forces && !out.paw_stress_fd_nonlocal_disabled) {
        out.stress_path1_disabled_reason = "multi_k_paw_recursive_scf_unsupported";
    }
    out.paw_stress_fd_pulay_disabled = runtime_policy.force_fd_local_only_protection_mode;
    out.stress_fd_use_pulay = !out.paw_stress_fd_pulay_disabled;
    out.paw_stress_fd_callbacks_cleared = paw_mode;
    out.n_fd_tasks_stress = compute_stress ? (out.stress_fd_use_pulay ? 12 : 6) : 0;
    if (!compute_stress) {
        return out;
    }

    const double strain_delta = 1e-3;
    ScfSettings stress_scf_settings = scf_settings;
    if (out.paw_stress_fd_callbacks_cleared) {
        stress_scf_settings.paw_build_ops_callback = {};
        stress_scf_settings.paw_augmentation_callback = {};
        stress_scf_settings.density_symmetry_ops.clear();
    }
    if (!out.stress_fd_use_nonlocal) {
        stress_scf_settings.paw_build_ops_callback = {};
        stress_scf_settings.paw_augmentation_callback = {};
    }
    const auto stress_fd_t0 = std::chrono::steady_clock::now();
    bool component_stress_ready = false;
    try {
        if (out.stress_fd_use_pulay) {
            out.stress_breakdown = compute_stress_breakdown_fd_with_pulay(
                lattice,
                pseudos,
                atom_species,
                atom_frac_positions,
                parsed_kpoints,
                stress_scf_settings,
                ecut_ha,
                out.stress_fd_use_nonlocal,
                strain_delta);
        } else {
            const auto stress_no_pulay = compute_stress_breakdown_fd_no_pulay(
                lattice,
                pseudos,
                atom_species,
                atom_frac_positions,
                parsed_kpoints,
                stress_scf_settings,
                ecut_ha,
                out.stress_fd_use_nonlocal,
                strain_delta);
            out.stress_breakdown.kinetic_ha_per_bohr3 = stress_no_pulay.kinetic_ha_per_bohr3;
            out.stress_breakdown.local_ha_per_bohr3 = stress_no_pulay.local_ha_per_bohr3;
            out.stress_breakdown.hartree_ha_per_bohr3 = stress_no_pulay.hartree_ha_per_bohr3;
            out.stress_breakdown.xc_ha_per_bohr3 = stress_no_pulay.xc_ha_per_bohr3;
            out.stress_breakdown.nonlocal_ha_per_bohr3 = stress_no_pulay.nonlocal_ha_per_bohr3;
            out.stress_breakdown.ewald_ha_per_bohr3 = stress_no_pulay.ewald_ha_per_bohr3;
            out.stress_breakdown.total_no_pulay_ha_per_bohr3 = stress_no_pulay.total_ha_per_bohr3;
            out.stress_breakdown.total_ha_per_bohr3 = stress_no_pulay.total_ha_per_bohr3;
            out.stress_breakdown.pulay_ha_per_bohr3 = zero_mat3();
        }
        for (int col = 0; col < 3; ++col) {
            out.pstress_offset_ha_per_bohr3[col][col] = pstress_offset_ha;
            out.stress_breakdown.total_ha_per_bohr3[col][col] += pstress_offset_ha;
        }
        component_stress_ready = all_finite_stress(out.stress_breakdown.total_ha_per_bohr3);
        if (paw_mode && out.stress_fd_use_nonlocal) {
            if (!total_path1_stress_probe) {
                throw std::invalid_argument(
                    "compute_paw_stress_driver: total_path1_stress_probe is required for PAW full-energy stress");
            }
            Mat3d sigma_total = zero_mat3();
            const std::array<std::pair<int, int>, 6> strain_tasks{{
                {0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2},
            }};
            for (const auto& [alpha, beta] : strain_tasks) {
                const Mat3d r_plus =
                    apply_infinitesimal_strain(lattice.R, alpha, beta, +strain_delta);
                const Mat3d r_minus =
                    apply_infinitesimal_strain(lattice.R, alpha, beta, -strain_delta);
                const double e_plus = total_path1_stress_probe(r_plus);
                const double e_minus = total_path1_stress_probe(r_minus);
                const double sigma = central_stress_component_from_energy_difference(
                    e_plus,
                    e_minus,
                    strain_delta,
                    lattice.volume);
                sigma_total[beta][alpha] = sigma;
                if (alpha != beta) {
                    sigma_total[alpha][beta] = sigma;
                }
            }
            out.stress_breakdown.total_no_pulay_ha_per_bohr3 = sigma_total;
            if (out.stress_fd_use_pulay) {
                for (int col = 0; col < 3; ++col) {
                    for (int row = 0; row < 3; ++row) {
                        out.stress_breakdown.total_ha_per_bohr3[col][row] =
                            sigma_total[col][row] + out.stress_breakdown.pulay_ha_per_bohr3[col][row];
                    }
                }
            } else {
                out.stress_breakdown.pulay_ha_per_bohr3 = zero_mat3();
                out.stress_breakdown.total_ha_per_bohr3 = sigma_total;
            }
            for (int col = 0; col < 3; ++col) {
                out.stress_breakdown.total_ha_per_bohr3[col][col] += pstress_offset_ha;
            }
            out.paw_stress_total_full_energy_override_applied = true;
        }
        out.stress_available = true;
    } catch (const std::exception& exc) {
        out.stress_failure_reason = exc.what();
        if (component_stress_ready) {
            out.stress_available = true;
        } else {
            out.stress_available = false;
        }
    }
    out.wall_fd_stress_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - stress_fd_t0).count();
    return out;
}

} // namespace materialdft
