#include "ewald.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace materialdft {
namespace {

double vector_norm(const Vec3d& v) {
    return std::sqrt(dot(v, v));
}

Vec3d frac_to_cart(const Lattice& lattice, const Vec3d& frac) {
    return matvec(lattice.R, frac);
}

double automatic_alpha(const Lattice& lattice) {
    // Characteristic inverse length from cell volume.
    const double l_char = std::cbrt(std::max(lattice.volume, 1e-12));
    return 5.0 / l_char;
}

double compute_real_cutoff(double alpha_bohr_inv, double tol) {
    const double clamped_tol = std::max(1e-18, std::min(1e-4, tol));
    return 2.0 * std::sqrt(-std::log(clamped_tol)) / alpha_bohr_inv;
}

double compute_reciprocal_cutoff(double alpha_bohr_inv, double tol) {
    const double clamped_tol = std::max(1e-18, std::min(1e-4, tol));
    return 2.0 * alpha_bohr_inv * std::sqrt(-std::log(clamped_tol));
}

Mat3d apply_infinitesimal_strain(const Mat3d& r_bohr, int alpha_row, int beta_col, double strain_delta) {
    Mat3d strained = r_bohr;
    for (int col = 0; col < 3; ++col) {
        strained[col][alpha_row] += strain_delta * r_bohr[col][beta_col];
    }
    return strained;
}

struct EwaldEnergyForces {
    double energy_ha = 0.0;
    std::vector<Vec3d> forces_ha_per_bohr;
    int n_real_vectors = 0;
    int n_recip_vectors = 0;
};

EwaldEnergyForces compute_ewald_energy_forces_no_stress(
    const Lattice& lattice,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<double>& ion_charges,
    double alpha_bohr_inv,
    double real_tolerance,
    double reciprocal_tolerance
) {
    const int n_atoms = static_cast<int>(atom_frac_positions.size());
    if (n_atoms <= 0) {
        throw std::invalid_argument("compute_ewald_ion_ion: atom list must not be empty");
    }
    if (static_cast<int>(ion_charges.size()) != n_atoms) {
        throw std::invalid_argument("compute_ewald_ion_ion: ion_charges size mismatch");
    }
    if (!(alpha_bohr_inv > 0.0)) {
        throw std::invalid_argument("compute_ewald_ion_ion: alpha must be positive");
    }

    std::vector<Vec3d> tau_cart(static_cast<std::size_t>(n_atoms), Vec3d{0.0, 0.0, 0.0});
    for (int i = 0; i < n_atoms; ++i) {
        tau_cart[static_cast<std::size_t>(i)] = frac_to_cart(lattice, atom_frac_positions[static_cast<std::size_t>(i)]);
    }

    const Vec3d a1{lattice.R[0][0], lattice.R[0][1], lattice.R[0][2]};
    const Vec3d a2{lattice.R[1][0], lattice.R[1][1], lattice.R[1][2]};
    const Vec3d a3{lattice.R[2][0], lattice.R[2][1], lattice.R[2][2]};
    const Vec3d b1{lattice.G[0][0], lattice.G[0][1], lattice.G[0][2]};
    const Vec3d b2{lattice.G[1][0], lattice.G[1][1], lattice.G[1][2]};
    const Vec3d b3{lattice.G[2][0], lattice.G[2][1], lattice.G[2][2]};

    const double a1_norm = std::max(1e-12, vector_norm(a1));
    const double a2_norm = std::max(1e-12, vector_norm(a2));
    const double a3_norm = std::max(1e-12, vector_norm(a3));
    const double b1_norm = std::max(1e-12, vector_norm(b1));
    const double b2_norm = std::max(1e-12, vector_norm(b2));
    const double b3_norm = std::max(1e-12, vector_norm(b3));

    double max_tau_sep = 0.0;
    for (int i = 0; i < n_atoms; ++i) {
        for (int j = 0; j < n_atoms; ++j) {
            const Vec3d d = tau_cart[static_cast<std::size_t>(i)] - tau_cart[static_cast<std::size_t>(j)];
            max_tau_sep = std::max(max_tau_sep, vector_norm(d));
        }
    }

    const double real_cutoff = compute_real_cutoff(alpha_bohr_inv, real_tolerance);
    const double recip_cutoff = compute_reciprocal_cutoff(alpha_bohr_inv, reciprocal_tolerance);

    const int nmax_r1 = static_cast<int>(std::ceil((real_cutoff + max_tau_sep) / a1_norm)) + 1;
    const int nmax_r2 = static_cast<int>(std::ceil((real_cutoff + max_tau_sep) / a2_norm)) + 1;
    const int nmax_r3 = static_cast<int>(std::ceil((real_cutoff + max_tau_sep) / a3_norm)) + 1;

    EwaldEnergyForces out;
    out.forces_ha_per_bohr.assign(static_cast<std::size_t>(n_atoms), Vec3d{0.0, 0.0, 0.0});

    // Real-space contribution.
    const double two_alpha_over_sqrt_pi = 2.0 * alpha_bohr_inv / std::sqrt(PI);
    for (int i = 0; i < n_atoms; ++i) {
        for (int j = 0; j < n_atoms; ++j) {
            const double zij = ion_charges[static_cast<std::size_t>(i)] * ion_charges[static_cast<std::size_t>(j)];
            if (std::abs(zij) < 1e-30) {
                continue;
            }
            for (int n1 = -nmax_r1; n1 <= nmax_r1; ++n1) {
                for (int n2 = -nmax_r2; n2 <= nmax_r2; ++n2) {
                    for (int n3 = -nmax_r3; n3 <= nmax_r3; ++n3) {
                        if (i == j && n1 == 0 && n2 == 0 && n3 == 0) {
                            continue;
                        }
                        const Vec3d lvec = static_cast<double>(n1) * a1
                                         + static_cast<double>(n2) * a2
                                         + static_cast<double>(n3) * a3;
                        const Vec3d rvec =
                            tau_cart[static_cast<std::size_t>(i)]
                            - tau_cart[static_cast<std::size_t>(j)]
                            - lvec;
                        const double r2 = norm2(rvec);
                        const double r = std::sqrt(r2);
                        if (r <= 1e-12 || r > real_cutoff) {
                            continue;
                        }
                        const double ar = alpha_bohr_inv * r;
                        const double erfc_term = std::erfc(ar) / r;
                        out.energy_ha += 0.5 * zij * erfc_term;
                        const double force_pref =
                            zij * (std::erfc(ar) / (r2 * r) + two_alpha_over_sqrt_pi * std::exp(-(ar * ar)) / r2);
                        out.forces_ha_per_bohr[static_cast<std::size_t>(i)] =
                            out.forces_ha_per_bohr[static_cast<std::size_t>(i)] + force_pref * rvec;
                        out.n_real_vectors += 1;
                    }
                }
            }
        }
    }

    // Reciprocal-space contribution.
    const int nmax_g1 = static_cast<int>(std::ceil(recip_cutoff / b1_norm)) + 1;
    const int nmax_g2 = static_cast<int>(std::ceil(recip_cutoff / b2_norm)) + 1;
    const int nmax_g3 = static_cast<int>(std::ceil(recip_cutoff / b3_norm)) + 1;

    const double recip_pref_energy = 2.0 * PI / lattice.volume;
    for (int h = -nmax_g1; h <= nmax_g1; ++h) {
        for (int k = -nmax_g2; k <= nmax_g2; ++k) {
            for (int l = -nmax_g3; l <= nmax_g3; ++l) {
                if (h == 0 && k == 0 && l == 0) {
                    continue;
                }
                const Vec3i g_int{h, k, l};
                const Vec3d g_cart = matvec(lattice.G, g_int);
                const double g2 = norm2(g_cart);
                const double g = std::sqrt(g2);
                if (g <= 1e-12 || g > recip_cutoff) {
                    continue;
                }
                const double damping = std::exp(-g2 / (4.0 * alpha_bohr_inv * alpha_bohr_inv)) / g2;
                Complex s_g{0.0, 0.0};
                for (int i = 0; i < n_atoms; ++i) {
                    const double phase = dot(g_cart, tau_cart[static_cast<std::size_t>(i)]);
                    s_g += ion_charges[static_cast<std::size_t>(i)] * Complex{std::cos(phase), -std::sin(phase)};
                }
                out.energy_ha += recip_pref_energy * damping * std::norm(s_g);

                for (int i = 0; i < n_atoms; ++i) {
                    const double phase = dot(g_cart, tau_cart[static_cast<std::size_t>(i)]);
                    const Complex e_pos_i{std::cos(phase), std::sin(phase)};
                    const double imag_term = std::imag(s_g * e_pos_i);
                    const double pref = (4.0 * PI / lattice.volume)
                                      * ion_charges[static_cast<std::size_t>(i)]
                                      * damping
                                      * imag_term;
                    out.forces_ha_per_bohr[static_cast<std::size_t>(i)] =
                        out.forces_ha_per_bohr[static_cast<std::size_t>(i)] + pref * g_cart;
                }
                out.n_recip_vectors += 1;
            }
        }
    }

    // Self term.
    double self_sum = 0.0;
    double total_charge = 0.0;
    for (double z : ion_charges) {
        self_sum += z * z;
        total_charge += z;
    }
    out.energy_ha -= alpha_bohr_inv * self_sum / std::sqrt(PI);

    // Neutralizing-background correction for non-zero net ionic charge.
    // This is required for DFT supercells where electrons provide the countercharge.
    if (std::abs(total_charge) > 1e-14) {
        out.energy_ha -=
            PI * total_charge * total_charge
            / (2.0 * alpha_bohr_inv * alpha_bohr_inv * lattice.volume);
    }

    return out;
}

Mat3d compute_ewald_stress_fd(
    const Lattice& lattice,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<double>& ion_charges,
    double alpha_bohr_inv,
    double real_tolerance,
    double reciprocal_tolerance,
    double strain_delta
) {
    Mat3d stress{};
    for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
            stress[col][row] = 0.0;
        }
    }

    if (!(strain_delta > 0.0)) {
        throw std::invalid_argument("compute_ewald_ion_ion: stress_strain_delta must be positive");
    }

    for (int alpha = 0; alpha < 3; ++alpha) {
        for (int beta = alpha; beta < 3; ++beta) {
            const Mat3d r_plus = apply_infinitesimal_strain(lattice.R, alpha, beta, +strain_delta);
            const Mat3d r_minus = apply_infinitesimal_strain(lattice.R, alpha, beta, -strain_delta);
            const Lattice lat_plus = Lattice::from_bohr(r_plus);
            const Lattice lat_minus = Lattice::from_bohr(r_minus);

            const double e_plus = compute_ewald_energy_forces_no_stress(
                lat_plus,
                atom_frac_positions,
                ion_charges,
                alpha_bohr_inv,
                real_tolerance,
                reciprocal_tolerance
            ).energy_ha;
            const double e_minus = compute_ewald_energy_forces_no_stress(
                lat_minus,
                atom_frac_positions,
                ion_charges,
                alpha_bohr_inv,
                real_tolerance,
                reciprocal_tolerance
            ).energy_ha;

            const double deriv = (e_plus - e_minus) / (2.0 * strain_delta);
            const double sigma = deriv / lattice.volume;
            stress[beta][alpha] = sigma;
            stress[alpha][beta] = sigma;
        }
    }

    return stress;
}

} // namespace

EwaldResult compute_ewald_ion_ion(
    const Lattice& lattice,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<double>& ion_charges,
    const EwaldOptions& options
) {
    EwaldResult result;
    result.alpha_bohr_inv = options.alpha_bohr_inv > 0.0
        ? options.alpha_bohr_inv
        : automatic_alpha(lattice);

    const auto energy_forces = compute_ewald_energy_forces_no_stress(
        lattice,
        atom_frac_positions,
        ion_charges,
        result.alpha_bohr_inv,
        options.real_tolerance,
        options.reciprocal_tolerance
    );
    result.energy_ha = energy_forces.energy_ha;
    result.forces_ha_per_bohr = energy_forces.forces_ha_per_bohr;
    result.n_real_vectors = energy_forces.n_real_vectors;
    result.n_recip_vectors = energy_forces.n_recip_vectors;

    if (options.compute_stress) {
        result.stress_ha_per_bohr3 = compute_ewald_stress_fd(
            lattice,
            atom_frac_positions,
            ion_charges,
            result.alpha_bohr_inv,
            options.real_tolerance,
            options.reciprocal_tolerance,
            options.stress_strain_delta
        );
    } else {
        for (int col = 0; col < 3; ++col) {
            for (int row = 0; row < 3; ++row) {
                result.stress_ha_per_bohr3[col][row] = 0.0;
            }
        }
    }

    return result;
}

} // namespace materialdft
