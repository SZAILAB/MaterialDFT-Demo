#include "nonlocal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace materialdft {
namespace {

constexpr double NONLOCAL_SCALE = 1.0;

double spherical_bessel_j0(double x) {
    if (std::abs(x) < 1e-8) {
        const double x2 = x * x;
        return 1.0 - x2 / 6.0 + (x2 * x2) / 120.0;
    }
    return std::sin(x) / x;
}

double spherical_bessel_j1(double x) {
    if (std::abs(x) < 1e-8) {
        const double x2 = x * x;
        return x / 3.0 - x * x2 / 30.0 + x * x2 * x2 / 840.0;
    }
    return std::sin(x) / (x * x) - std::cos(x) / x;
}

double small_x_spherical_bessel(int l, double x) {
    // Upward recurrence is numerically unstable for l >= 2 when x is small.
    // Use the convergent series
    // j_l(x)=x^l/(2l+1)!! * sum_k (-x^2)^k /
    //        [2^k k! (2l+3)(2l+5)...(2l+2k+1)].
    if (l == 0) {
        return spherical_bessel_j0(x);
    }
    if (l == 1) {
        return spherical_bessel_j1(x);
    }
    double denom = 1.0;
    for (int k = 1; k <= l; ++k) {
        denom *= static_cast<double>(2 * k + 1);
    }
    const double x2 = x * x;
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; k < 64; ++k) {
        term *= -x2
            / (2.0 * static_cast<double>(k) * static_cast<double>(2 * l + 2 * k + 1));
        sum += term;
        if (std::abs(term) <= 1e-16 * std::max(1.0, std::abs(sum))) {
            break;
        }
    }
    return std::pow(x, l) * sum / denom;
}

double radial_projector_transform(
    const std::vector<double>& r_bohr,
    const std::vector<double>& beta_r,
    int l,
    double q_bohr_inv,
    double radial_transform_scale
) {
    if (r_bohr.size() != beta_r.size()) {
        throw std::invalid_argument("radial_projector_transform: size mismatch");
    }
    if (r_bohr.size() < 2) {
        throw std::invalid_argument("radial_projector_transform: need at least two grid points");
    }
    if (l < 0) {
        throw std::invalid_argument("radial_projector_transform: l must be non-negative");
    }

    double integral = 0.0;
    for (std::size_t i = 0; i + 1 < r_bohr.size(); ++i) {
        const double r0 = r_bohr[i];
        const double r1 = r_bohr[i + 1];
        if (r1 < r0) {
            throw std::invalid_argument("radial_projector_transform: radial grid must be non-decreasing");
        }
        const double dr = r1 - r0;
        const double x0 = q_bohr_inv * r0;
        const double x1 = q_bohr_inv * r1;
        const double j0 = spherical_bessel_j(l, x0);
        const double j1 = spherical_bessel_j(l, x1);
        // UPF PP_BETA stores r*beta in Ry-based units; bridged POTCAR radial
        // projectors can override this scale while reusing the same transform.
        const double r_beta0_ha = radial_transform_scale * beta_r[i];
        const double r_beta1_ha = radial_transform_scale * beta_r[i + 1];
        const double f0 = r0 * r_beta0_ha * j0;
        const double f1 = r1 * r_beta1_ha * j1;
        integral += 0.5 * (f0 + f1) * dr;
    }
    return 4.0 * PI * integral;
}

int checked_n_projectors(const UpfPseudoData& pseudo) {
    if (pseudo.n_projectors < 0) {
        throw std::invalid_argument("has_nonlocal_projectors: n_projectors must be non-negative");
    }
    if (static_cast<int>(pseudo.projector_l.size()) != pseudo.n_projectors) {
        throw std::invalid_argument("has_nonlocal_projectors: projector_l size mismatch");
    }
    if (static_cast<int>(pseudo.projector_beta_r.size()) != pseudo.n_projectors) {
        throw std::invalid_argument("has_nonlocal_projectors: projector_beta_r size mismatch");
    }
    if (static_cast<int>(pseudo.dij.size()) != pseudo.n_projectors) {
        throw std::invalid_argument("has_nonlocal_projectors: dij row size mismatch");
    }
    for (const auto& row : pseudo.dij) {
        if (static_cast<int>(row.size()) != pseudo.n_projectors) {
            throw std::invalid_argument("has_nonlocal_projectors: dij must be square");
        }
    }
    if (!pseudo.projector_beta_q.empty()) {
        if (static_cast<int>(pseudo.projector_beta_q.size()) != pseudo.n_projectors) {
            throw std::invalid_argument("has_nonlocal_projectors: projector_beta_q size mismatch");
        }
        if (pseudo.projector_q_grid_bohr_inv.size() < 2) {
            throw std::invalid_argument("has_nonlocal_projectors: projector_q_grid_bohr_inv too short");
        }
        for (const auto& beta_q : pseudo.projector_beta_q) {
            if (beta_q.size() != pseudo.projector_q_grid_bohr_inv.size()) {
                throw std::invalid_argument(
                    "has_nonlocal_projectors: projector_beta_q/q_grid size mismatch");
            }
        }
    } else if (!pseudo.projector_q_grid_bohr_inv.empty()) {
        throw std::invalid_argument(
            "has_nonlocal_projectors: projector_q_grid_bohr_inv requires projector_beta_q");
    }
    return pseudo.n_projectors;
}

struct SpeciesAtomSubset {
    std::vector<Vec3d> positions;
    std::vector<std::size_t> atom_indices;
};

std::vector<SpeciesAtomSubset> build_species_atom_subsets(
    std::size_t n_species,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const char* context
) {
    if (n_species == 0) {
        throw std::invalid_argument(std::string(context) + ": pseudos must not be empty");
    }
    if (atom_species.size() != atom_frac_positions.size()) {
        throw std::invalid_argument(std::string(context) + ": atom_species size mismatch");
    }

    std::vector<SpeciesAtomSubset> subsets(n_species);
    for (std::size_t ia = 0; ia < atom_species.size(); ++ia) {
        const int is = atom_species[ia];
        if (is < 0 || is >= static_cast<int>(n_species)) {
            throw std::invalid_argument(std::string(context) + ": atom species index out of range");
        }
        subsets[static_cast<std::size_t>(is)].positions.push_back(atom_frac_positions[ia]);
        subsets[static_cast<std::size_t>(is)].atom_indices.push_back(ia);
    }
    return subsets;
}

struct InterpolatedProjector {
    double value = 0.0;
    double d_by_dq = 0.0;
};

struct CubicPolynomialSample {
    double value = 0.0;
    double d_by_dt = 0.0;
};

bool cache_uses_uniform_q_step(const std::vector<double>& q_grid, double* dq_out) {
    if (q_grid.size() < 4) {
        return false;
    }
    if (std::abs(q_grid.front()) > 1e-14) {
        return false;
    }
    const double dq = q_grid[1] - q_grid[0];
    if (!(dq > 0.0)) {
        return false;
    }
    const double tol = std::max(1e-14, std::abs(dq) * 1e-10);
    double expected = dq;
    for (auto it = std::next(q_grid.begin()); it != q_grid.end(); ++it) {
        if (std::abs(*it - expected) > tol) {
            return false;
        }
        expected += dq;
    }
    if (dq_out != nullptr) {
        *dq_out = dq;
    }
    return true;
}

CubicPolynomialSample interpolate_four_point_lagrange_unit_stencil(
    const std::array<double, 4>& values,
    double t
) {
    constexpr std::array<double, 4> nodes = {-1.0, 0.0, 1.0, 2.0};
    double value = 0.0;
    double derivative = 0.0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        double basis = 1.0;
        for (std::size_t j = 0; j < nodes.size(); ++j) {
            if (j == i) {
                continue;
            }
            basis *= (t - nodes[j]) / (nodes[i] - nodes[j]);
        }

        double basis_derivative = 0.0;
        for (std::size_t j = 0; j < nodes.size(); ++j) {
            if (j == i) {
                continue;
            }
            double term = 1.0 / (nodes[i] - nodes[j]);
            for (std::size_t k = 0; k < nodes.size(); ++k) {
                if (k == i || k == j) {
                    continue;
                }
                term *= (t - nodes[k]) / (nodes[i] - nodes[k]);
            }
            basis_derivative += term;
        }

        value += values[i] * basis;
        derivative += values[i] * basis_derivative;
    }
    return CubicPolynomialSample{value, derivative};
}

InterpolatedProjector interpolate_projector_form_factor_with_derivative_impl(
    const NonLocalFormFactorCache& cache,
    int projector_index,
    double q_bohr_inv
);

double associated_legendre_polynomial(int l, int m, double x) {
    if (l < 0 || m < 0 || m > l) {
        throw std::invalid_argument("associated_legendre_polynomial: invalid (l,m)");
    }
    const double x_clamped = std::max(-1.0, std::min(1.0, x));
    double p_mm = 1.0;
    if (m > 0) {
        const double sin_theta = std::sqrt(std::max(0.0, 1.0 - x_clamped * x_clamped));
        double odd = 1.0;
        for (int k = 1; k <= m; ++k) {
            p_mm *= odd * sin_theta;
            odd += 2.0;
        }
    }
    if (l == m) {
        return p_mm;
    }

    double p_mmp1 = x_clamped * static_cast<double>(2 * m + 1) * p_mm;
    if (l == m + 1) {
        return p_mmp1;
    }

    for (int ell = m + 2; ell <= l; ++ell) {
        const double p_ll = (
            static_cast<double>(2 * ell - 1) * x_clamped * p_mmp1
            - static_cast<double>(ell + m - 1) * p_mm
        ) / static_cast<double>(ell - m);
        p_mm = p_mmp1;
        p_mmp1 = p_ll;
    }
    return p_mmp1;
}

double real_spherical_harmonic(int l, int m, double x, double y, double z) {
    if (l < 0 || std::abs(m) > l) {
        throw std::invalid_argument("real_spherical_harmonic: invalid (l,m)");
    }
    const double r = std::sqrt(x * x + y * y + z * z);
    if (r <= 1e-14) {
        if (l == 0 && m == 0) {
            return std::sqrt(1.0 / (4.0 * PI));
        }
        return 0.0;
    }

    const double cos_theta = z / r;
    const double phi = std::atan2(y, x);
    const int abs_m = std::abs(m);
    const double p_lm = associated_legendre_polynomial(l, abs_m, cos_theta);
    const double log_norm = 0.5 * (
        std::log((2.0 * static_cast<double>(l) + 1.0) / (4.0 * PI))
        + std::lgamma(static_cast<double>(l - abs_m + 1))
        - std::lgamma(static_cast<double>(l + abs_m + 1))
    );
    const double norm = std::exp(log_norm);
    if (m == 0) {
        return norm * p_lm;
    }

    const double prefactor = std::sqrt(2.0) * norm * p_lm;
    if (m > 0) {
        return prefactor * std::cos(static_cast<double>(abs_m) * phi);
    }
    return prefactor * std::sin(static_cast<double>(abs_m) * phi);
}

struct AngularProjectorChannel {
    int projector_index = 0;
    int l = 0;
    int m = 0;
};

std::vector<AngularProjectorChannel> build_angular_projector_channels(const UpfPseudoData& pseudo) {
    const int n_proj = checked_n_projectors(pseudo);
    std::vector<AngularProjectorChannel> channels;
    for (int ip = 0; ip < n_proj; ++ip) {
        const int l = pseudo.projector_l[static_cast<std::size_t>(ip)];
        if (l < 0) {
            throw std::invalid_argument("build_angular_projector_channels: l must be non-negative");
        }
        for (int m = -l; m <= l; ++m) {
            channels.push_back(AngularProjectorChannel{ip, l, m});
        }
    }
    return channels;
}

std::vector<std::vector<double>> build_channel_coupling_matrix(
    const UpfPseudoData& pseudo,
    const std::vector<AngularProjectorChannel>& channels
) {
    const int n_channels = static_cast<int>(channels.size());
    std::vector<std::vector<double>> coupling(
        static_cast<std::size_t>(n_channels),
        std::vector<double>(static_cast<std::size_t>(n_channels), 0.0)
    );
    for (int ia = 0; ia < n_channels; ++ia) {
        const auto& a = channels[static_cast<std::size_t>(ia)];
        for (int ib = 0; ib < n_channels; ++ib) {
            const auto& b = channels[static_cast<std::size_t>(ib)];
            if (a.l != b.l || a.m != b.m) {
                continue;
            }
            coupling[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)] =
                pseudo.dij[static_cast<std::size_t>(a.projector_index)][static_cast<std::size_t>(b.projector_index)];
        }
    }
    return coupling;
}

struct ChannelProjectorSample {
    std::vector<std::vector<double>> value;
    std::vector<std::vector<double>> d_by_dq;
};

ChannelProjectorSample sample_channel_projectors(
    const UpfPseudoData& pseudo,
    const NonLocalFormFactorCache& cache,
    const std::vector<AngularProjectorChannel>& channels,
    const std::vector<Vec3d>& g_like_cart,
    bool with_derivative
) {
    const int n_proj = checked_n_projectors(pseudo);
    const int n_pw = static_cast<int>(g_like_cart.size());
    const int n_channels = static_cast<int>(channels.size());

    ChannelProjectorSample sample;
    sample.value.assign(
        static_cast<std::size_t>(n_channels),
        std::vector<double>(static_cast<std::size_t>(n_pw), 0.0)
    );
    if (with_derivative) {
        sample.d_by_dq.assign(
            static_cast<std::size_t>(n_channels),
            std::vector<double>(static_cast<std::size_t>(n_pw), 0.0)
        );
    }

    std::vector<std::vector<double>> beta_proj(
        static_cast<std::size_t>(n_proj),
        std::vector<double>(static_cast<std::size_t>(n_pw), 0.0)
    );
    std::vector<std::vector<double>> dbeta_proj;
    if (with_derivative) {
        dbeta_proj.assign(
            static_cast<std::size_t>(n_proj),
            std::vector<double>(static_cast<std::size_t>(n_pw), 0.0)
        );
    }

    for (int ig = 0; ig < n_pw; ++ig) {
        const Vec3d& g = g_like_cart[static_cast<std::size_t>(ig)];
        const double q = std::sqrt(norm2(g));
        for (int ip = 0; ip < n_proj; ++ip) {
            const auto interp = interpolate_projector_form_factor_with_derivative_impl(
                cache,
                ip,
                q
            );
            beta_proj[static_cast<std::size_t>(ip)][static_cast<std::size_t>(ig)] = interp.value;
            if (with_derivative) {
                dbeta_proj[static_cast<std::size_t>(ip)][static_cast<std::size_t>(ig)] = interp.d_by_dq;
            }
        }
    }

    for (int ic = 0; ic < n_channels; ++ic) {
        const auto& ch = channels[static_cast<std::size_t>(ic)];
        for (int ig = 0; ig < n_pw; ++ig) {
            const Vec3d& g = g_like_cart[static_cast<std::size_t>(ig)];
            const double ylm = real_spherical_harmonic(ch.l, ch.m, g[0], g[1], g[2]);
            sample.value[static_cast<std::size_t>(ic)][static_cast<std::size_t>(ig)] =
                beta_proj[static_cast<std::size_t>(ch.projector_index)][static_cast<std::size_t>(ig)] * ylm;
            if (with_derivative) {
                sample.d_by_dq[static_cast<std::size_t>(ic)][static_cast<std::size_t>(ig)] =
                    dbeta_proj[static_cast<std::size_t>(ch.projector_index)][static_cast<std::size_t>(ig)] * ylm;
            }
        }
    }
    return sample;
}

InterpolatedProjector interpolate_projector_form_factor_with_derivative_impl(
    const NonLocalFormFactorCache& cache,
    int projector_index,
    double q_bohr_inv
) {
    if (projector_index < 0 || projector_index >= static_cast<int>(cache.beta_q.size())) {
        throw std::invalid_argument("interpolate_projector_form_factor: projector index out of range");
    }
    if (cache.q_grid_bohr_inv.size() < 2) {
        throw std::invalid_argument("interpolate_projector_form_factor: cache grid must contain at least two points");
    }
    const auto& q_grid = cache.q_grid_bohr_inv;
    const auto& values = cache.beta_q[static_cast<std::size_t>(projector_index)];
    if (values.size() != q_grid.size()) {
        throw std::invalid_argument("interpolate_projector_form_factor: cache size mismatch");
    }

    const std::size_t n_q = q_grid.size();
    const double q = std::max(0.0, q_bohr_inv);
    if (n_q >= 4) {
        std::array<std::size_t, 4> idx{};
        if (q <= q_grid[1]) {
            idx = {0, 1, 2, 3};
        } else if (q >= q_grid[n_q - 2]) {
            idx = {n_q - 4, n_q - 3, n_q - 2, n_q - 1};
        } else {
            const auto it = std::lower_bound(q_grid.begin(), q_grid.end(), q);
            const std::size_t hi_mid = static_cast<std::size_t>(std::distance(q_grid.begin(), it));
            idx = {hi_mid - 2, hi_mid - 1, hi_mid, hi_mid + 1};
        }

        double value = 0.0;
        double derivative = 0.0;
        for (std::size_t ia = 0; ia < idx.size(); ++ia) {
            const std::size_t i = idx[ia];
            const double x_i = q_grid[i];
            double basis = 1.0;
            for (std::size_t jb = 0; jb < idx.size(); ++jb) {
                if (jb == ia) {
                    continue;
                }
                const std::size_t j = idx[jb];
                const double denom = x_i - q_grid[j];
                if (denom == 0.0) {
                    throw std::invalid_argument(
                        "interpolate_projector_form_factor: duplicate q-grid point");
                }
                basis *= (q - q_grid[j]) / denom;
            }
            value += values[i] * basis;

            double basis_derivative = 0.0;
            for (std::size_t mb = 0; mb < idx.size(); ++mb) {
                if (mb == ia) {
                    continue;
                }
                const std::size_t m = idx[mb];
                const double denom_m = x_i - q_grid[m];
                if (denom_m == 0.0) {
                    throw std::invalid_argument(
                        "interpolate_projector_form_factor: duplicate q-grid point");
                }
                double term = 1.0 / denom_m;
                for (std::size_t jb = 0; jb < idx.size(); ++jb) {
                    if (jb == ia || jb == mb) {
                        continue;
                    }
                    const std::size_t j = idx[jb];
                    const double denom = x_i - q_grid[j];
                    if (denom == 0.0) {
                        throw std::invalid_argument(
                            "interpolate_projector_form_factor: duplicate q-grid point");
                    }
                    term *= (q - q_grid[j]) / denom;
                }
                basis_derivative += term;
            }
            derivative += values[i] * basis_derivative;
        }
        return InterpolatedProjector{value, derivative};
    }

    std::size_t lo = 0;
    std::size_t hi = 1;
    if (q <= q_grid.front()) {
        lo = 0;
        hi = 1;
    } else if (q >= q_grid.back()) {
        lo = n_q - 2;
        hi = n_q - 1;
    } else {
        const auto it = std::lower_bound(q_grid.begin(), q_grid.end(), q);
        hi = static_cast<std::size_t>(std::distance(q_grid.begin(), it));
        lo = hi - 1;
    }

    const double q_lo = q_grid[lo];
    const double q_hi = q_grid[hi];
    const double dq = q_hi - q_lo;
    if (dq <= 0.0) {
        throw std::invalid_argument("interpolate_projector_form_factor: non-increasing q-grid");
    }
    const double slope = (values[hi] - values[lo]) / dq;
    const double t = (q - q_lo) / dq;
    return InterpolatedProjector{
        (1.0 - t) * values[lo] + t * values[hi],
        slope,
    };
}

} // namespace

bool has_nonlocal_projectors(const UpfPseudoData& pseudo) {
    const int n_proj = checked_n_projectors(pseudo);
    return n_proj > 0;
}

double spherical_bessel_j(int l, double x) {
    if (l < 0) {
        throw std::invalid_argument("spherical_bessel_j: l must be non-negative");
    }
    if (l == 0) {
        return spherical_bessel_j0(x);
    }
    if (l == 1) {
        return spherical_bessel_j1(x);
    }

    if (std::abs(x) < 1.0) {
        return small_x_spherical_bessel(l, x);
    }

    double jm1 = spherical_bessel_j0(x);
    double j0 = spherical_bessel_j1(x);
    for (int ell = 1; ell < l; ++ell) {
        const double jp1 = ((2.0 * static_cast<double>(ell) + 1.0) / x) * j0 - jm1;
        jm1 = j0;
        j0 = jp1;
    }
    return j0;
}

NonLocalFormFactorCache build_nonlocal_form_factor_cache(
    const UpfPseudoData& pseudo,
    double q_max_bohr_inv,
    int q_grid_size
) {
    const int n_proj = checked_n_projectors(pseudo);
    if (n_proj == 0) {
        return NonLocalFormFactorCache{};
    }
    if (!pseudo.projector_beta_q.empty()) {
        NonLocalFormFactorCache cache;
        cache.q_grid_bohr_inv = pseudo.projector_q_grid_bohr_inv;
        cache.beta_q = pseudo.projector_beta_q;
        cache.projector_l = pseudo.projector_l;
        return cache;
    }
    if (q_grid_size < 2) {
        throw std::invalid_argument("build_nonlocal_form_factor_cache: q_grid_size must be >= 2");
    }
    const double q_max = std::max(1e-8, q_max_bohr_inv);

    NonLocalFormFactorCache cache;
    cache.q_grid_bohr_inv.resize(static_cast<std::size_t>(q_grid_size), 0.0);
    cache.beta_q.assign(
        static_cast<std::size_t>(n_proj),
        std::vector<double>(static_cast<std::size_t>(q_grid_size), 0.0)
    );
    cache.projector_l = pseudo.projector_l;

    for (int iq = 0; iq < q_grid_size; ++iq) {
        const double t = static_cast<double>(iq) / static_cast<double>(q_grid_size - 1);
        const double q = t * q_max;
        cache.q_grid_bohr_inv[static_cast<std::size_t>(iq)] = q;
        for (int ip = 0; ip < n_proj; ++ip) {
            cache.beta_q[static_cast<std::size_t>(ip)][static_cast<std::size_t>(iq)] =
                radial_projector_transform(
                    pseudo.radial_grid_bohr,
                    pseudo.projector_beta_r[static_cast<std::size_t>(ip)],
                    pseudo.projector_l[static_cast<std::size_t>(ip)],
                    q,
                    pseudo.projector_radial_transform_scale
                );
        }
    }

    return cache;
}

double interpolate_projector_form_factor(
    const NonLocalFormFactorCache& cache,
    int projector_index,
    double q_bohr_inv
) {
    return interpolate_projector_form_factor_with_derivative_impl(
        cache,
        projector_index,
        q_bohr_inv
    ).value;
}

std::vector<double> test_potcar_projector_cubic_lagrange_surface_values() {
    const auto poly = [](double t) {
        return 1.25 - 0.5 * t + 0.75 * t * t - 0.125 * t * t * t;
    };
    const auto dpoly = [](double t) {
        return -0.5 + 1.5 * t - 0.375 * t * t;
    };

    const std::array<double, 4> stencil = {
        poly(-1.0),
        poly(0.0),
        poly(1.0),
        poly(2.0),
    };
    double helper_value_err = 0.0;
    double helper_derivative_err = 0.0;
    for (const double t : {0.0, 0.125, 0.5, 0.875, 1.0}) {
        const auto sample = interpolate_four_point_lagrange_unit_stencil(stencil, t);
        helper_value_err = std::max(helper_value_err, std::abs(sample.value - poly(t)));
        helper_derivative_err = std::max(helper_derivative_err, std::abs(sample.d_by_dt - dpoly(t)));
    }

    const double dq = 0.4;
    const std::vector<double> table_values = {
        poly(0.0),
        poly(1.0),
        poly(2.0),
        poly(3.0),
        poly(4.0),
        poly(5.0),
    };
    NonLocalFormFactorCache cache;
    cache.q_grid_bohr_inv.resize(table_values.size(), 0.0);
    cache.beta_q.push_back(table_values);
    cache.projector_l.push_back(0);
    for (std::size_t i = 0; i < table_values.size(); ++i) {
        cache.q_grid_bohr_inv[i] = dq * static_cast<double>(i);
    }
    double dispatch_value_err = 0.0;
    double dispatch_derivative_err = 0.0;
    for (const double t : {0.125, 0.5, 0.875}) {
        const double q = t * dq;
        const auto sample = interpolate_projector_form_factor_with_derivative_impl(cache, 0, q);
        dispatch_value_err = std::max(dispatch_value_err, std::abs(sample.value - poly(t)));
        dispatch_derivative_err =
            std::max(dispatch_derivative_err, std::abs(sample.d_by_dq - dpoly(t) / dq));
    }

    double uniform_dq = 0.0;
    const bool uniform_ok = cache_uses_uniform_q_step({0.0, dq, 2.0 * dq, 3.0 * dq}, &uniform_dq);
    const bool perturbed_rejected =
        !cache_uses_uniform_q_step({0.0, dq, 2.0 * dq + 1e-5, 3.0 * dq}, nullptr);
    return {
        helper_value_err,
        helper_derivative_err,
        dispatch_value_err,
        dispatch_derivative_err,
        uniform_ok ? 1.0 : 0.0,
        uniform_dq,
        perturbed_rejected ? 1.0 : 0.0,
    };
}

std::vector<Complex> build_nonlocal_hamiltonian_dense_single_species(
    const PlaneWaveBasis& pw,
    const UpfPseudoData& pseudo,
    const std::vector<Vec3d>& atom_frac_positions,
    const Vec3d& kpoint_frac,
    const NonLocalFormFactorCache& cache
) {
    const int n_pw = static_cast<int>(pw.gvecs.size());
    std::vector<Complex> h_nl(static_cast<std::size_t>(n_pw * n_pw), Complex{0.0, 0.0});
    const int n_proj = checked_n_projectors(pseudo);
    if (n_proj == 0 || atom_frac_positions.empty()) {
        return h_nl;
    }

    const Vec3d k_cart = matvec(pw.lattice.G, kpoint_frac);
    const double volume_ang3 = pw.lattice.volume * BOHR_TO_ANG * BOHR_TO_ANG * BOHR_TO_ANG;
    if (!(volume_ang3 > 0.0)) {
        throw std::invalid_argument("build_nonlocal_hamiltonian_dense_single_species: invalid lattice volume");
    }
    const double qproj_norm = 1.0 / std::sqrt(volume_ang3);
    const auto channels = build_angular_projector_channels(pseudo);
    const auto channel_coupling = build_channel_coupling_matrix(pseudo, channels);
    const int n_channels = static_cast<int>(channels.size());
    std::vector<Vec3d> gk_cart(static_cast<std::size_t>(n_pw), Vec3d{0.0, 0.0, 0.0});
    for (int ig = 0; ig < n_pw; ++ig) {
        const Vec3d g_cart = matvec(pw.lattice.G, pw.gvecs[static_cast<std::size_t>(ig)]);
        const Vec3d gk{g_cart[0] + k_cart[0], g_cart[1] + k_cart[1], g_cart[2] + k_cart[2]};
        gk_cart[static_cast<std::size_t>(ig)] = gk;
    }
    const auto sampled = sample_channel_projectors(
        pseudo,
        cache,
        channels,
        gk_cart,
        /*with_derivative=*/false
    );

    for (int i = 0; i < n_pw; ++i) {
        for (int j = i; j < n_pw; ++j) {
            double kernel = 0.0;
            for (int ia = 0; ia < n_channels; ++ia) {
                const double bi =
                    qproj_norm * sampled.value[static_cast<std::size_t>(ia)][static_cast<std::size_t>(i)];
                if (std::abs(bi) < 1e-16) {
                    continue;
                }
                double coupled = 0.0;
                for (int ib = 0; ib < n_channels; ++ib) {
                    const double d_ab =
                        channel_coupling[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)];
                    if (std::abs(d_ab) < 1e-16) {
                        continue;
                    }
                    const double bj =
                        qproj_norm * sampled.value[static_cast<std::size_t>(ib)][static_cast<std::size_t>(j)];
                    if (std::abs(bj) < 1e-16) {
                        continue;
                    }
                    coupled += d_ab * bj;
                }
                kernel += bi * coupled;
            }
            if (std::abs(kernel) < 1e-18) {
                continue;
            }

            Complex structure_factor{0.0, 0.0};
            const Vec3i gdiff{
                pw.gvecs[static_cast<std::size_t>(i)][0] - pw.gvecs[static_cast<std::size_t>(j)][0],
                pw.gvecs[static_cast<std::size_t>(i)][1] - pw.gvecs[static_cast<std::size_t>(j)][1],
                pw.gvecs[static_cast<std::size_t>(i)][2] - pw.gvecs[static_cast<std::size_t>(j)][2],
            };
            for (const auto& tau : atom_frac_positions) {
                const double phase = TWO_PI * (
                    static_cast<double>(gdiff[0]) * tau[0]
                    + static_cast<double>(gdiff[1]) * tau[1]
                    + static_cast<double>(gdiff[2]) * tau[2]
                );
                // Consistent with projector convention P(G) ~ exp(-i G·tau):
                // H_NL(G,G') carries exp(-i (G-G')·tau).
                structure_factor += Complex{std::cos(phase), -std::sin(phase)};
            }
            const Complex hij = NONLOCAL_SCALE * EV_TO_HA * kernel * structure_factor;
            h_nl[static_cast<std::size_t>(i + n_pw * j)] = hij;
            if (i != j) {
                h_nl[static_cast<std::size_t>(j + n_pw * i)] = std::conj(hij);
            }
        }
    }

    return h_nl;
}

std::vector<Complex> build_nonlocal_hamiltonian_dense_multi_species(
    const PlaneWaveBasis& pw,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const Vec3d& kpoint_frac,
    const std::vector<NonLocalFormFactorCache>& caches
) {
    if (caches.size() != pseudos.size()) {
        throw std::invalid_argument("build_nonlocal_hamiltonian_dense_multi_species: cache size mismatch");
    }
    const auto subsets = build_species_atom_subsets(
        pseudos.size(),
        atom_species,
        atom_frac_positions,
        "build_nonlocal_hamiltonian_dense_multi_species"
    );

    const int n_pw = static_cast<int>(pw.gvecs.size());
    std::vector<Complex> h_total(static_cast<std::size_t>(n_pw * n_pw), Complex{0.0, 0.0});

    for (std::size_t is = 0; is < pseudos.size(); ++is) {
        if (subsets[is].positions.empty() || !has_nonlocal_projectors(pseudos[is])) {
            continue;
        }
        const auto h_species = build_nonlocal_hamiltonian_dense_single_species(
            pw,
            pseudos[is],
            subsets[is].positions,
            kpoint_frac,
            caches[is]
        );
        for (std::size_t i = 0; i < h_total.size(); ++i) {
            h_total[i] += h_species[i];
        }
    }
    return h_total;
}

NonLocalHamiltonianOperatorData build_nonlocal_hamiltonian_operator_data_multi_species(
    const PlaneWaveBasis& pw,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const Vec3d& kpoint_frac,
    const std::vector<NonLocalFormFactorCache>& caches,
    const std::vector<std::vector<std::vector<std::vector<double>>>>* channel_coupling_by_atom_by_species
) {
    if (caches.size() != pseudos.size()) {
        throw std::invalid_argument("build_nonlocal_hamiltonian_operator_data_multi_species: cache size mismatch");
    }
    if (channel_coupling_by_atom_by_species != nullptr
        && channel_coupling_by_atom_by_species->size() != pseudos.size()) {
        throw std::invalid_argument(
            "build_nonlocal_hamiltonian_operator_data_multi_species: atom coupling species size mismatch");
    }

    const auto subsets = build_species_atom_subsets(
        pseudos.size(),
        atom_species,
        atom_frac_positions,
        "build_nonlocal_hamiltonian_operator_data_multi_species"
    );

    const int n_pw = static_cast<int>(pw.gvecs.size());
    const Vec3d k_cart = matvec(pw.lattice.G, kpoint_frac);

    NonLocalHamiltonianOperatorData out;
    out.n_pw = n_pw;
    out.prefactor = NONLOCAL_SCALE * EV_TO_HA;

    for (std::size_t is = 0; is < pseudos.size(); ++is) {
        if (subsets[is].positions.empty() || !has_nonlocal_projectors(pseudos[is])) {
            continue;
        }

        const auto channels = build_angular_projector_channels(pseudos[is]);
        if (channels.empty()) {
            continue;
        }
        const auto channel_coupling = build_channel_coupling_matrix(pseudos[is], channels);
        const int n_channels = static_cast<int>(channels.size());

        std::vector<Vec3d> gk_cart(static_cast<std::size_t>(n_pw), Vec3d{0.0, 0.0, 0.0});
        for (int ig = 0; ig < n_pw; ++ig) {
            const Vec3d g_cart = matvec(pw.lattice.G, pw.gvecs[static_cast<std::size_t>(ig)]);
            gk_cart[static_cast<std::size_t>(ig)] =
                Vec3d{g_cart[0] + k_cart[0], g_cart[1] + k_cart[1], g_cart[2] + k_cart[2]};
        }

        auto sampled = sample_channel_projectors(
            pseudos[is],
            caches[is],
            channels,
            gk_cart,
            /*with_derivative=*/false
        );
        const double volume_ang3 = pw.lattice.volume * BOHR_TO_ANG * BOHR_TO_ANG * BOHR_TO_ANG;
        if (!(volume_ang3 > 0.0)) {
            throw std::invalid_argument(
                "build_nonlocal_hamiltonian_operator_data_multi_species: invalid lattice volume");
        }
        const double qproj_norm = 1.0 / std::sqrt(volume_ang3);
        for (auto& channel_values : sampled.value) {
            for (double& value : channel_values) {
                value *= qproj_norm;
            }
        }

        NonLocalSpeciesOperatorData term;
        term.beta_channels = sampled.value;
        term.channel_coupling = channel_coupling;
        if (channel_coupling_by_atom_by_species != nullptr) {
            term.channel_coupling_by_atom =
                (*channel_coupling_by_atom_by_species)[is];
            if (!term.channel_coupling_by_atom.empty()
                && term.channel_coupling_by_atom.size() != subsets[is].positions.size()) {
                throw std::runtime_error(
                    "build_nonlocal_hamiltonian_operator_data_multi_species: atom coupling/position size mismatch");
            }
        } else {
            term.channel_coupling_by_atom.clear();
        }
        term.phase_minus_by_atom.assign(
            subsets[is].positions.size(),
            std::vector<Complex>(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0})
        );
        for (std::size_t ia = 0; ia < subsets[is].positions.size(); ++ia) {
            const auto& tau = subsets[is].positions[ia];
            for (int ig = 0; ig < n_pw; ++ig) {
                const auto& g = pw.gvecs[static_cast<std::size_t>(ig)];
                const double phase = TWO_PI * (
                    static_cast<double>(g[0]) * tau[0]
                    + static_cast<double>(g[1]) * tau[1]
                    + static_cast<double>(g[2]) * tau[2]
                );
                term.phase_minus_by_atom[ia][static_cast<std::size_t>(ig)] =
                    Complex{std::cos(phase), -std::sin(phase)};
            }
        }

        if (static_cast<int>(term.beta_channels.size()) != n_channels) {
            throw std::runtime_error(
                "build_nonlocal_hamiltonian_operator_data_multi_species: channel sampling size mismatch"
            );
        }
        out.species_terms.push_back(std::move(term));
    }

    return out;
}

void apply_nonlocal_hamiltonian_operator(
    const NonLocalHamiltonianOperatorData& op_data,
    const Complex* x_col_major,
    Complex* hx_col_major,
    int n_pw,
    int n_vec
) {
    if (n_pw <= 0) {
        throw std::invalid_argument("apply_nonlocal_hamiltonian_operator: n_pw must be positive");
    }
    if (n_vec < 0) {
        throw std::invalid_argument("apply_nonlocal_hamiltonian_operator: n_vec must be non-negative");
    }
    if (op_data.n_pw != n_pw) {
        throw std::invalid_argument("apply_nonlocal_hamiltonian_operator: n_pw mismatch with operator data");
    }

    const std::size_t total_size = static_cast<std::size_t>(n_pw) * n_vec;
    std::fill(hx_col_major, hx_col_major + total_size, Complex{0.0, 0.0});
    if (n_vec == 0 || op_data.species_terms.empty()) {
        return;
    }

    for (int v = 0; v < n_vec; ++v) {
        const Complex* psi = x_col_major + static_cast<std::ptrdiff_t>(v) * n_pw;
        Complex* hpsi = hx_col_major + static_cast<std::ptrdiff_t>(v) * n_pw;

        for (const auto& term : op_data.species_terms) {
            const int n_channels = static_cast<int>(term.beta_channels.size());
            if (n_channels == 0 || term.phase_minus_by_atom.empty()) {
                continue;
            }
            if (static_cast<int>(term.channel_coupling.size()) != n_channels) {
                throw std::runtime_error(
                    "apply_nonlocal_hamiltonian_operator: coupling matrix row size mismatch"
                );
            }
            const bool use_atom_resolved_coupling = !term.channel_coupling_by_atom.empty();
            if (use_atom_resolved_coupling
                && term.channel_coupling_by_atom.size() != term.phase_minus_by_atom.size()) {
                throw std::runtime_error(
                    "apply_nonlocal_hamiltonian_operator: atom-resolved coupling/phase size mismatch"
                );
            }
            for (int ic = 0; ic < n_channels; ++ic) {
                if (static_cast<int>(term.channel_coupling[static_cast<std::size_t>(ic)].size()) != n_channels) {
                    throw std::runtime_error(
                        "apply_nonlocal_hamiltonian_operator: coupling matrix must be square"
                    );
                }
                if (static_cast<int>(term.beta_channels[static_cast<std::size_t>(ic)].size()) != n_pw) {
                    throw std::runtime_error(
                        "apply_nonlocal_hamiltonian_operator: beta channel size mismatch with n_pw"
                    );
                }
            }

            std::vector<Complex> p_proj(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});
            std::vector<Complex> d_proj(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});
            for (std::size_t ia_atom = 0; ia_atom < term.phase_minus_by_atom.size(); ++ia_atom) {
                const auto& phase_minus = term.phase_minus_by_atom[ia_atom];
                if (static_cast<int>(phase_minus.size()) != n_pw) {
                    throw std::runtime_error(
                        "apply_nonlocal_hamiltonian_operator: atom phase table size mismatch"
                    );
                }
                const auto& coupling =
                    use_atom_resolved_coupling
                        ? term.channel_coupling_by_atom[ia_atom]
                        : term.channel_coupling;
                if (static_cast<int>(coupling.size()) != n_channels) {
                    throw std::runtime_error(
                        "apply_nonlocal_hamiltonian_operator: atom coupling row size mismatch"
                    );
                }

                std::fill(p_proj.begin(), p_proj.end(), Complex{0.0, 0.0});
                for (int ig = 0; ig < n_pw; ++ig) {
                    const Complex phase_plus = std::conj(phase_minus[static_cast<std::size_t>(ig)]);
                    const Complex psi_phase = phase_plus * psi[static_cast<std::size_t>(ig)];
                    for (int ic = 0; ic < n_channels; ++ic) {
                        p_proj[static_cast<std::size_t>(ic)] +=
                            term.beta_channels[static_cast<std::size_t>(ic)][static_cast<std::size_t>(ig)]
                            * psi_phase;
                    }
                }

                for (int ia = 0; ia < n_channels; ++ia) {
                    if (static_cast<int>(coupling[static_cast<std::size_t>(ia)].size()) != n_channels) {
                        throw std::runtime_error(
                            "apply_nonlocal_hamiltonian_operator: atom coupling must be square"
                        );
                    }
                    Complex sum{0.0, 0.0};
                    for (int ib = 0; ib < n_channels; ++ib) {
                        const double d_ab =
                            coupling[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)];
                        if (std::abs(d_ab) < 1e-16) {
                            continue;
                        }
                        sum += d_ab * p_proj[static_cast<std::size_t>(ib)];
                    }
                    d_proj[static_cast<std::size_t>(ia)] = sum;
                }

                for (int ig = 0; ig < n_pw; ++ig) {
                    Complex accum{0.0, 0.0};
                    for (int ia = 0; ia < n_channels; ++ia) {
                        accum +=
                            term.beta_channels[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ig)]
                            * d_proj[static_cast<std::size_t>(ia)];
                    }
                    hpsi[static_cast<std::size_t>(ig)] +=
                        op_data.prefactor * phase_minus[static_cast<std::size_t>(ig)] * accum;
                }
            }
        }
    }
}

NonLocalProjectorTrace trace_nonlocal_projectors(
    const NonLocalHamiltonianOperatorData& op_data,
    const Complex* x_col_major,
    int n_pw,
    int n_vec
) {
    if (n_pw <= 0) {
        throw std::invalid_argument("trace_nonlocal_projectors: n_pw must be positive");
    }
    if (n_vec < 0) {
        throw std::invalid_argument("trace_nonlocal_projectors: n_vec must be non-negative");
    }
    if (op_data.n_pw != n_pw) {
        throw std::invalid_argument("trace_nonlocal_projectors: n_pw mismatch with operator data");
    }

    NonLocalProjectorTrace trace;
    if (n_vec == 0 || op_data.species_terms.empty()) {
        return trace;
    }

    int n_projector_rows = 0;
    for (const auto& term : op_data.species_terms) {
        n_projector_rows += static_cast<int>(term.beta_channels.size())
            * static_cast<int>(term.phase_minus_by_atom.size());
    }
    trace.n_projector_rows = n_projector_rows;
    trace.cproj_col_major.assign(
        static_cast<std::size_t>(n_projector_rows) * static_cast<std::size_t>(n_vec),
        Complex{0.0, 0.0}
    );
    trace.dproj_col_major.assign(
        static_cast<std::size_t>(n_projector_rows) * static_cast<std::size_t>(n_vec),
        Complex{0.0, 0.0}
    );

    for (int v = 0; v < n_vec; ++v) {
        const Complex* psi = x_col_major + static_cast<std::ptrdiff_t>(v) * n_pw;
        int row_offset = 0;

        for (const auto& term : op_data.species_terms) {
            const int n_channels = static_cast<int>(term.beta_channels.size());
            if (n_channels == 0 || term.phase_minus_by_atom.empty()) {
                continue;
            }
            if (static_cast<int>(term.channel_coupling.size()) != n_channels) {
                throw std::runtime_error(
                    "trace_nonlocal_projectors: coupling matrix row size mismatch"
                );
            }
            const bool use_atom_resolved_coupling = !term.channel_coupling_by_atom.empty();
            if (use_atom_resolved_coupling
                && term.channel_coupling_by_atom.size() != term.phase_minus_by_atom.size()) {
                throw std::runtime_error(
                    "trace_nonlocal_projectors: atom-resolved coupling/phase size mismatch"
                );
            }
            for (int ic = 0; ic < n_channels; ++ic) {
                if (static_cast<int>(term.channel_coupling[static_cast<std::size_t>(ic)].size()) != n_channels) {
                    throw std::runtime_error(
                        "trace_nonlocal_projectors: coupling matrix must be square"
                    );
                }
                if (static_cast<int>(term.beta_channels[static_cast<std::size_t>(ic)].size()) != n_pw) {
                    throw std::runtime_error(
                        "trace_nonlocal_projectors: beta channel size mismatch with n_pw"
                    );
                }
            }

            std::vector<Complex> p_proj(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});
            std::vector<Complex> d_proj(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});
            for (std::size_t ia_atom = 0; ia_atom < term.phase_minus_by_atom.size(); ++ia_atom) {
                const auto& phase_minus = term.phase_minus_by_atom[ia_atom];
                if (static_cast<int>(phase_minus.size()) != n_pw) {
                    throw std::runtime_error(
                        "trace_nonlocal_projectors: atom phase table size mismatch"
                    );
                }
                const auto& coupling =
                    use_atom_resolved_coupling
                        ? term.channel_coupling_by_atom[ia_atom]
                        : term.channel_coupling;
                if (static_cast<int>(coupling.size()) != n_channels) {
                    throw std::runtime_error(
                        "trace_nonlocal_projectors: atom coupling row size mismatch"
                    );
                }

                std::fill(p_proj.begin(), p_proj.end(), Complex{0.0, 0.0});
                for (int ig = 0; ig < n_pw; ++ig) {
                    const Complex phase_plus = std::conj(phase_minus[static_cast<std::size_t>(ig)]);
                    const Complex psi_phase = phase_plus * psi[static_cast<std::size_t>(ig)];
                    for (int ic = 0; ic < n_channels; ++ic) {
                        p_proj[static_cast<std::size_t>(ic)] +=
                            term.beta_channels[static_cast<std::size_t>(ic)][static_cast<std::size_t>(ig)]
                            * psi_phase;
                    }
                }

                for (int ia = 0; ia < n_channels; ++ia) {
                    if (static_cast<int>(coupling[static_cast<std::size_t>(ia)].size()) != n_channels) {
                        throw std::runtime_error(
                            "trace_nonlocal_projectors: atom coupling must be square"
                        );
                    }
                    Complex sum{0.0, 0.0};
                    for (int ib = 0; ib < n_channels; ++ib) {
                        const double d_ab =
                            coupling[static_cast<std::size_t>(ia)][static_cast<std::size_t>(ib)];
                        if (std::abs(d_ab) < 1e-16) {
                            continue;
                        }
                        sum += d_ab * p_proj[static_cast<std::size_t>(ib)];
                    }
                    d_proj[static_cast<std::size_t>(ia)] = sum;
                }

                for (int ic = 0; ic < n_channels; ++ic) {
                    const std::size_t row =
                        static_cast<std::size_t>(row_offset + static_cast<int>(ia_atom) * n_channels + ic);
                    const std::size_t idx = row
                        + static_cast<std::size_t>(n_projector_rows) * static_cast<std::size_t>(v);
                    trace.cproj_col_major[idx] = p_proj[static_cast<std::size_t>(ic)];
                    trace.dproj_col_major[idx] = d_proj[static_cast<std::size_t>(ic)];
                }
            }
            row_offset += n_channels * static_cast<int>(term.phase_minus_by_atom.size());
        }
    }

    return trace;
}

double nonlocal_energy_from_eigensystem(
    const std::vector<Complex>& h_nonlocal_col_major,
    int n_pw,
    const std::vector<Complex>& eigenvectors_col_major,
    const std::vector<double>& occupations
) {
    if (n_pw <= 0) {
        throw std::invalid_argument("nonlocal_energy_from_eigensystem: n_pw must be positive");
    }
    if (h_nonlocal_col_major.size() != static_cast<std::size_t>(n_pw * n_pw)) {
        throw std::invalid_argument("nonlocal_energy_from_eigensystem: H_NL size mismatch");
    }
    const int n_bands = static_cast<int>(occupations.size());
    if (n_bands <= 0) {
        throw std::invalid_argument("nonlocal_energy_from_eigensystem: at least one band is required");
    }
    if (eigenvectors_col_major.size() != static_cast<std::size_t>(n_pw * n_bands)) {
        throw std::invalid_argument("nonlocal_energy_from_eigensystem: eigenvector matrix size mismatch");
    }

    std::vector<Complex> hpsi(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0});
    double e_nl = 0.0;
    for (int band = 0; band < n_bands; ++band) {
        const double occ = occupations[static_cast<std::size_t>(band)];
        if (occ == 0.0) {
            continue;
        }

        std::fill(hpsi.begin(), hpsi.end(), Complex{0.0, 0.0});
        for (int row = 0; row < n_pw; ++row) {
            Complex sum{0.0, 0.0};
            for (int col = 0; col < n_pw; ++col) {
                sum += h_nonlocal_col_major[static_cast<std::size_t>(row + n_pw * col)]
                    * eigenvectors_col_major[static_cast<std::size_t>(col + n_pw * band)];
            }
            hpsi[static_cast<std::size_t>(row)] = sum;
        }

        Complex expect{0.0, 0.0};
        for (int row = 0; row < n_pw; ++row) {
            expect += std::conj(eigenvectors_col_major[static_cast<std::size_t>(row + n_pw * band)])
                    * hpsi[static_cast<std::size_t>(row)];
        }
        e_nl += occ * std::real(expect);
    }
    return e_nl;
}

std::vector<Vec3d> compute_nonlocal_forces_gamma_single_species(
    const PlaneWaveBasis& pw,
    const UpfPseudoData& pseudo,
    const std::vector<Vec3d>& atom_frac_positions,
    const NonLocalFormFactorCache& cache,
    const std::vector<Complex>& eigenvectors_col_major,
    const std::vector<double>& occupations
) {
    const int n_pw = static_cast<int>(pw.gvecs.size());
    const int n_proj = checked_n_projectors(pseudo);
    const int n_bands = static_cast<int>(occupations.size());
    if (n_pw <= 0) {
        throw std::invalid_argument("compute_nonlocal_forces_gamma_single_species: empty PW basis");
    }
    if (n_bands <= 0) {
        throw std::invalid_argument("compute_nonlocal_forces_gamma_single_species: at least one band is required");
    }
    if (eigenvectors_col_major.size() != static_cast<std::size_t>(n_pw * n_bands)) {
        throw std::invalid_argument("compute_nonlocal_forces_gamma_single_species: eigenvector matrix size mismatch");
    }

    std::vector<Vec3d> forces(atom_frac_positions.size(), Vec3d{0.0, 0.0, 0.0});
    if (n_proj == 0 || atom_frac_positions.empty()) {
        return forces;
    }

    const auto channels = build_angular_projector_channels(pseudo);
    const auto channel_coupling = build_channel_coupling_matrix(pseudo, channels);
    const int n_channels = static_cast<int>(channels.size());
    std::vector<Vec3d> g_cart(static_cast<std::size_t>(n_pw), Vec3d{0.0, 0.0, 0.0});
    for (int ig = 0; ig < n_pw; ++ig) {
        const Vec3d gvec = matvec(pw.lattice.G, pw.gvecs[static_cast<std::size_t>(ig)]);
        g_cart[static_cast<std::size_t>(ig)] = gvec;
    }
    const auto sampled = sample_channel_projectors(
        pseudo,
        cache,
        channels,
        g_cart,
        /*with_derivative=*/false
    );

    std::vector<Complex> p_proj(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});
    std::vector<Complex> qx_proj(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});
    std::vector<Complex> qy_proj(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});
    std::vector<Complex> qz_proj(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});
    std::vector<Complex> d_proj(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});

    for (std::size_t ia = 0; ia < atom_frac_positions.size(); ++ia) {
        const auto& tau = atom_frac_positions[ia];

        for (int band = 0; band < n_bands; ++band) {
            const double occ = occupations[static_cast<std::size_t>(band)];
            if (occ == 0.0) {
                continue;
            }

            std::fill(p_proj.begin(), p_proj.end(), Complex{0.0, 0.0});
            std::fill(qx_proj.begin(), qx_proj.end(), Complex{0.0, 0.0});
            std::fill(qy_proj.begin(), qy_proj.end(), Complex{0.0, 0.0});
            std::fill(qz_proj.begin(), qz_proj.end(), Complex{0.0, 0.0});
            std::fill(d_proj.begin(), d_proj.end(), Complex{0.0, 0.0});

            for (int ig = 0; ig < n_pw; ++ig) {
                const Complex c = eigenvectors_col_major[static_cast<std::size_t>(ig + n_pw * band)];
                if (std::abs(c) < 1e-16) {
                    continue;
                }
                const double phase = TWO_PI * (
                    static_cast<double>(pw.gvecs[static_cast<std::size_t>(ig)][0]) * tau[0]
                    + static_cast<double>(pw.gvecs[static_cast<std::size_t>(ig)][1]) * tau[1]
                    + static_cast<double>(pw.gvecs[static_cast<std::size_t>(ig)][2]) * tau[2]
                );
                const Complex e_minus_i_phase{std::cos(phase), -std::sin(phase)};
                const Complex c_phase = c * e_minus_i_phase;
                const Vec3d g = g_cart[static_cast<std::size_t>(ig)];

                for (int ic = 0; ic < n_channels; ++ic) {
                    const double proj = sampled.value[static_cast<std::size_t>(ic)][static_cast<std::size_t>(ig)];
                    if (std::abs(proj) < 1e-16) {
                        continue;
                    }
                    const Complex pb = proj * c_phase;
                    p_proj[static_cast<std::size_t>(ic)] += pb;
                    qx_proj[static_cast<std::size_t>(ic)] += g[0] * pb;
                    qy_proj[static_cast<std::size_t>(ic)] += g[1] * pb;
                    qz_proj[static_cast<std::size_t>(ic)] += g[2] * pb;
                }
            }

            for (int ia_ch = 0; ia_ch < n_channels; ++ia_ch) {
                Complex sum{0.0, 0.0};
                for (int ib_ch = 0; ib_ch < n_channels; ++ib_ch) {
                    const double d_ab =
                        channel_coupling[static_cast<std::size_t>(ia_ch)][static_cast<std::size_t>(ib_ch)];
                    if (std::abs(d_ab) < 1e-16) {
                        continue;
                    }
                    sum += d_ab * p_proj[static_cast<std::size_t>(ib_ch)];
                }
                d_proj[static_cast<std::size_t>(ia_ch)] = sum;
            }

            Complex zx{0.0, 0.0};
            Complex zy{0.0, 0.0};
            Complex zz{0.0, 0.0};
            for (int ic = 0; ic < n_channels; ++ic) {
                zx += std::conj(qx_proj[static_cast<std::size_t>(ic)]) * d_proj[static_cast<std::size_t>(ic)];
                zy += std::conj(qy_proj[static_cast<std::size_t>(ic)]) * d_proj[static_cast<std::size_t>(ic)];
                zz += std::conj(qz_proj[static_cast<std::size_t>(ic)]) * d_proj[static_cast<std::size_t>(ic)];
            }

            forces[ia][0] += 2.0 * occ * std::imag(zx);
            forces[ia][1] += 2.0 * occ * std::imag(zy);
            forces[ia][2] += 2.0 * occ * std::imag(zz);
        }
    }

    return forces;
}

std::vector<Vec3d> compute_nonlocal_forces_gamma_multi_species(
    const PlaneWaveBasis& pw,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<NonLocalFormFactorCache>& caches,
    const std::vector<Complex>& eigenvectors_col_major,
    const std::vector<double>& occupations
) {
    if (caches.size() != pseudos.size()) {
        throw std::invalid_argument("compute_nonlocal_forces_gamma_multi_species: cache size mismatch");
    }
    const auto subsets = build_species_atom_subsets(
        pseudos.size(),
        atom_species,
        atom_frac_positions,
        "compute_nonlocal_forces_gamma_multi_species"
    );

    std::vector<Vec3d> forces(atom_frac_positions.size(), Vec3d{0.0, 0.0, 0.0});
    for (std::size_t is = 0; is < pseudos.size(); ++is) {
        if (subsets[is].positions.empty() || !has_nonlocal_projectors(pseudos[is])) {
            continue;
        }
        const auto f_species = compute_nonlocal_forces_gamma_single_species(
            pw,
            pseudos[is],
            subsets[is].positions,
            caches[is],
            eigenvectors_col_major,
            occupations
        );
        for (std::size_t iloc = 0; iloc < subsets[is].atom_indices.size(); ++iloc) {
            const std::size_t ia = subsets[is].atom_indices[iloc];
            forces[ia][0] += f_species[iloc][0];
            forces[ia][1] += f_species[iloc][1];
            forces[ia][2] += f_species[iloc][2];
        }
    }
    return forces;
}

Mat3d compute_nonlocal_stress_gamma_single_species(
    const PlaneWaveBasis& pw,
    const UpfPseudoData& pseudo,
    const std::vector<Vec3d>& atom_frac_positions,
    const NonLocalFormFactorCache& cache,
    const std::vector<Complex>& eigenvectors_col_major,
    const std::vector<double>& occupations
) {
    const int n_pw = static_cast<int>(pw.gvecs.size());
    const int n_proj = checked_n_projectors(pseudo);
    const int n_bands = static_cast<int>(occupations.size());
    if (n_pw <= 0) {
        throw std::invalid_argument("compute_nonlocal_stress_gamma_single_species: empty PW basis");
    }
    if (n_bands <= 0) {
        throw std::invalid_argument("compute_nonlocal_stress_gamma_single_species: at least one band is required");
    }
    if (eigenvectors_col_major.size() != static_cast<std::size_t>(n_pw * n_bands)) {
        throw std::invalid_argument("compute_nonlocal_stress_gamma_single_species: eigenvector matrix size mismatch");
    }

    Mat3d stress{};
    for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
            stress[col][row] = 0.0;
        }
    }
    if (n_proj == 0 || atom_frac_positions.empty()) {
        return stress;
    }

    const double inv_volume = 1.0 / pw.lattice.volume;
    const double h_prefactor = NONLOCAL_SCALE * inv_volume;
    const auto channels = build_angular_projector_channels(pseudo);
    const auto channel_coupling = build_channel_coupling_matrix(pseudo, channels);
    const int n_channels = static_cast<int>(channels.size());

    std::vector<Vec3d> g_cart(static_cast<std::size_t>(n_pw), Vec3d{0.0, 0.0, 0.0});
    std::vector<double> q_abs(static_cast<std::size_t>(n_pw), 0.0);
    for (int ig = 0; ig < n_pw; ++ig) {
        const Vec3d gvec = matvec(pw.lattice.G, pw.gvecs[static_cast<std::size_t>(ig)]);
        g_cart[static_cast<std::size_t>(ig)] = gvec;
        q_abs[static_cast<std::size_t>(ig)] = std::sqrt(norm2(gvec));
    }
    const auto sampled = sample_channel_projectors(
        pseudo,
        cache,
        channels,
        g_cart,
        /*with_derivative=*/true
    );

    std::vector<Complex> p_proj(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});
    std::vector<Complex> d_proj(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});
    std::array<std::array<std::vector<Complex>, 3>, 3> dp_proj{};
    for (int alpha = 0; alpha < 3; ++alpha) {
        for (int beta = 0; beta < 3; ++beta) {
            dp_proj[alpha][beta] = std::vector<Complex>(static_cast<std::size_t>(n_channels), Complex{0.0, 0.0});
        }
    }

    for (const auto& tau : atom_frac_positions) {
        for (int band = 0; band < n_bands; ++band) {
            const double occ = occupations[static_cast<std::size_t>(band)];
            if (occ == 0.0) {
                continue;
            }

            std::fill(p_proj.begin(), p_proj.end(), Complex{0.0, 0.0});
            std::fill(d_proj.begin(), d_proj.end(), Complex{0.0, 0.0});
            for (int alpha = 0; alpha < 3; ++alpha) {
                for (int beta = 0; beta < 3; ++beta) {
                    std::fill(dp_proj[alpha][beta].begin(), dp_proj[alpha][beta].end(), Complex{0.0, 0.0});
                }
            }

            for (int ig = 0; ig < n_pw; ++ig) {
                const Complex c = eigenvectors_col_major[static_cast<std::size_t>(ig + n_pw * band)];
                if (std::abs(c) < 1e-16) {
                    continue;
                }
                const double phase = TWO_PI * (
                    static_cast<double>(pw.gvecs[static_cast<std::size_t>(ig)][0]) * tau[0]
                    + static_cast<double>(pw.gvecs[static_cast<std::size_t>(ig)][1]) * tau[1]
                    + static_cast<double>(pw.gvecs[static_cast<std::size_t>(ig)][2]) * tau[2]
                );
                const Complex e_minus_i_phase{std::cos(phase), -std::sin(phase)};
                const Complex c_phase = c * e_minus_i_phase;
                const Vec3d g = g_cart[static_cast<std::size_t>(ig)];
                const double q = q_abs[static_cast<std::size_t>(ig)];

                for (int ic = 0; ic < n_channels; ++ic) {
                    const double proj = sampled.value[static_cast<std::size_t>(ic)][static_cast<std::size_t>(ig)];
                    if (std::abs(proj) < 1e-16) {
                        continue;
                    }
                    p_proj[static_cast<std::size_t>(ic)] += proj * c_phase;

                    if (q <= 1e-14) {
                        continue;
                    }
                    const double dproj_dq =
                        sampled.d_by_dq[static_cast<std::size_t>(ic)][static_cast<std::size_t>(ig)];
                    if (std::abs(dproj_dq) < 1e-18) {
                        continue;
                    }
                    // Reciprocal-space strain derivative for R' = (I + eps) R:
                    // d|G|/d eps_ab = -G_a G_b / |G|.
                    const Complex common = (dproj_dq / q) * c_phase;
                    for (int alpha = 0; alpha < 3; ++alpha) {
                        for (int beta_idx = 0; beta_idx < 3; ++beta_idx) {
                            dp_proj[alpha][beta_idx][static_cast<std::size_t>(ic)] +=
                                (-g[alpha] * g[beta_idx]) * common;
                        }
                    }
                }
            }

            for (int ia_ch = 0; ia_ch < n_channels; ++ia_ch) {
                Complex sum{0.0, 0.0};
                for (int ib_ch = 0; ib_ch < n_channels; ++ib_ch) {
                    const double d_ab =
                        channel_coupling[static_cast<std::size_t>(ia_ch)][static_cast<std::size_t>(ib_ch)];
                    if (std::abs(d_ab) < 1e-16) {
                        continue;
                    }
                    sum += d_ab * p_proj[static_cast<std::size_t>(ib_ch)];
                }
                d_proj[static_cast<std::size_t>(ia_ch)] = sum;
            }

            Complex kernel_complex{0.0, 0.0};
            for (int ic = 0; ic < n_channels; ++ic) {
                kernel_complex +=
                    std::conj(p_proj[static_cast<std::size_t>(ic)]) * d_proj[static_cast<std::size_t>(ic)];
            }
            const double kernel = std::real(kernel_complex);

            for (int alpha = 0; alpha < 3; ++alpha) {
                for (int beta = alpha; beta < 3; ++beta) {
                    Complex deriv_complex{0.0, 0.0};
                    for (int ic = 0; ic < n_channels; ++ic) {
                        deriv_complex +=
                            std::conj(dp_proj[alpha][beta][static_cast<std::size_t>(ic)])
                            * d_proj[static_cast<std::size_t>(ic)];
                    }
                    const double d_kernel = 2.0 * std::real(deriv_complex);
                    const double d_energy_deps = h_prefactor * occ * (
                        d_kernel - ((alpha == beta) ? kernel : 0.0)
                    );
                    const double sigma = d_energy_deps * inv_volume;
                    stress[beta][alpha] += sigma;
                    if (alpha != beta) {
                        stress[alpha][beta] += sigma;
                    }
                }
            }
        }
    }

    return stress;
}

Mat3d compute_nonlocal_stress_gamma_multi_species(
    const PlaneWaveBasis& pw,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<NonLocalFormFactorCache>& caches,
    const std::vector<Complex>& eigenvectors_col_major,
    const std::vector<double>& occupations
) {
    if (caches.size() != pseudos.size()) {
        throw std::invalid_argument("compute_nonlocal_stress_gamma_multi_species: cache size mismatch");
    }
    const auto subsets = build_species_atom_subsets(
        pseudos.size(),
        atom_species,
        atom_frac_positions,
        "compute_nonlocal_stress_gamma_multi_species"
    );

    Mat3d stress{};
    for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
            stress[col][row] = 0.0;
        }
    }
    for (std::size_t is = 0; is < pseudos.size(); ++is) {
        if (subsets[is].positions.empty() || !has_nonlocal_projectors(pseudos[is])) {
            continue;
        }
        const auto sigma_species = compute_nonlocal_stress_gamma_single_species(
            pw,
            pseudos[is],
            subsets[is].positions,
            caches[is],
            eigenvectors_col_major,
            occupations
        );
        for (int col = 0; col < 3; ++col) {
            for (int row = 0; row < 3; ++row) {
                stress[col][row] += sigma_species[col][row];
            }
        }
    }
    return stress;
}

} // namespace materialdft
