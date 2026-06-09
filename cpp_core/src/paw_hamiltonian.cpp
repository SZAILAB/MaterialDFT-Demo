#include "paw_hamiltonian.h"

#include "ewald.h"
#include "lattice.h"
#include "nonlocal.h"
#include "potential.h"
#include "pw_basis.h"
#include "types.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

namespace materialdft {
namespace {

using Matrix = std::vector<std::vector<double>>;

struct FlattenedProjectors {
    std::vector<int> l_values;
    std::vector<double> radii_bohr;
    std::vector<std::vector<double>> projector_real_r;
};

struct FormFactorCache {
    std::vector<double> q_grid_bohr_inv;
    std::vector<std::vector<double>> p_q;
};

double interpolate_on_grid(
    const std::vector<double>& x_grid,
    const std::vector<double>& y_grid,
    double x
);

double safe_div(double num, double den) {
    if (std::abs(den) <= 1e-14) {
        return 0.0;
    }
    return num / den;
}

double trapezoid_integral(const std::vector<double>& x, const std::vector<double>& y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("trapezoid_integral: x/y size mismatch");
    }
    if (x.size() < 2) {
        throw std::invalid_argument("trapezoid_integral: need at least two points");
    }
    double sum = 0.0;
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
        const double dx = x[i + 1] - x[i];
        if (dx < 0.0) {
            throw std::invalid_argument("trapezoid_integral: x must be non-decreasing");
        }
        sum += 0.5 * (y[i] + y[i + 1]) * dx;
    }
    return sum;
}

double radial_integral_4pi(const std::vector<double>& r, const std::vector<double>& f) {
    if (r.size() != f.size()) {
        throw std::invalid_argument("radial_integral_4pi: r/f size mismatch");
    }
    std::vector<double> integrand(r.size(), 0.0);
    for (std::size_t i = 0; i < r.size(); ++i) {
        integrand[i] = 4.0 * PI * r[i] * r[i] * f[i];
    }
    return trapezoid_integral(r, integrand);
}

std::vector<double> make_uniform_grid(double start, double stop, int n) {
    if (n < 2) {
        throw std::invalid_argument("make_uniform_grid: n must be >= 2");
    }
    if (!(stop > start)) {
        throw std::invalid_argument("make_uniform_grid: stop must be larger than start");
    }
    std::vector<double> grid(static_cast<std::size_t>(n), 0.0);
    const double step = (stop - start) / static_cast<double>(n - 1);
    for (int i = 0; i < n; ++i) {
        grid[static_cast<std::size_t>(i)] = start + step * static_cast<double>(i);
    }
    return grid;
}

std::vector<double> resample_uniform_source_to_target(
    const std::vector<double>& source_values,
    const std::vector<double>& target_r,
    double r_max_bohr
) {
    if (source_values.size() < 2) {
        throw std::invalid_argument("resample_uniform_source_to_target: source grid too short");
    }
    if (target_r.size() < 2) {
        throw std::invalid_argument("resample_uniform_source_to_target: target grid too short");
    }
    if (!(r_max_bohr > 0.0)) {
        throw std::invalid_argument("resample_uniform_source_to_target: invalid r_max");
    }

    const auto src_r = make_uniform_grid(0.0, r_max_bohr, static_cast<int>(source_values.size()));
    std::vector<double> out(target_r.size(), 0.0);
    for (std::size_t i = 0; i < target_r.size(); ++i) {
        out[i] = interpolate_on_grid(src_r, source_values, target_r[i]);
    }
    return out;
}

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

Matrix matrix_add(const Matrix& a, const Matrix& b, const char* ctx) {
    const int n = checked_square_size(a, ctx);
    if (checked_square_size(b, ctx) != n) {
        throw std::invalid_argument(std::string(ctx) + ": matrix size mismatch");
    }
    Matrix out = make_zero_matrix(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                + b[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
    }
    return out;
}

Matrix matrix_scale(const Matrix& a, double s, const char* ctx) {
    const int n = checked_square_size(a, ctx);
    Matrix out = make_zero_matrix(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                s * a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
    }
    return out;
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

double matrix_max_abs_diff(const Matrix& a, const Matrix& b, const char* ctx) {
    const int n = checked_square_size(a, ctx);
    if (checked_square_size(b, ctx) != n) {
        throw std::invalid_argument(std::string(ctx) + ": matrix size mismatch");
    }
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            m = std::max(
                m,
                std::abs(
                    a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                    - b[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                )
            );
        }
    }
    return m;
}

double matrix_symmetry_max_abs(const Matrix& a, const char* ctx) {
    const int n = checked_square_size(a, ctx);
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            m = std::max(
                m,
                std::abs(
                    a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                    - a[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]
                )
            );
        }
    }
    return m;
}

double contraction_ij(const Matrix& a, const Matrix& b, const char* ctx) {
    const int n = checked_square_size(a, ctx);
    if (checked_square_size(b, ctx) != n) {
        throw std::invalid_argument(std::string(ctx) + ": contraction size mismatch");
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

FlattenedProjectors flatten_projectors(const PotcarDataset& ds) {
    FlattenedProjectors out;
    for (const auto& channel : ds.nonlocal_channels) {
        if (channel.n_projectors <= 0) {
            throw std::invalid_argument("flatten_projectors: non-positive projector count");
        }
        if (static_cast<int>(channel.projector_real.size()) != channel.n_projectors) {
            throw std::invalid_argument("flatten_projectors: projector_real count mismatch");
        }
        for (int ip = 0; ip < channel.n_projectors; ++ip) {
            const auto& radial = channel.projector_real[static_cast<std::size_t>(ip)];
            if (radial.size() < 2) {
                throw std::invalid_argument("flatten_projectors: projector radial array too short");
            }
            out.l_values.push_back(channel.l);
            out.radii_bohr.push_back(std::max(1e-6, channel.radius));
            out.projector_real_r.push_back(radial);
        }
    }
    if (out.projector_real_r.empty()) {
        throw std::invalid_argument("flatten_projectors: no projectors found");
    }
    return out;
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
        throw std::invalid_argument("build_d0_matrix: no nonlocal projectors");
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

double radial_spherical_bessel_transform(
    const std::vector<double>& projector_r,
    int l,
    double r_max_bohr,
    double q_bohr_inv
) {
    const int n = static_cast<int>(projector_r.size());
    if (n < 2) {
        throw std::invalid_argument("radial_spherical_bessel_transform: projector array too short");
    }
    const auto r_grid = make_uniform_grid(0.0, r_max_bohr, n);
    std::vector<double> integrand(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const double r = r_grid[static_cast<std::size_t>(i)];
        const double x = q_bohr_inv * r;
        integrand[static_cast<std::size_t>(i)] =
            r * r * projector_r[static_cast<std::size_t>(i)] * spherical_bessel_j(l, x);
    }
    return 4.0 * PI * trapezoid_integral(r_grid, integrand);
}

FormFactorCache build_form_factor_cache(
    const FlattenedProjectors& projectors,
    double q_max_bohr_inv,
    int q_grid_size
) {
    if (q_grid_size < 8) {
        throw std::invalid_argument("build_form_factor_cache: q_grid_size must be >= 8");
    }
    FormFactorCache cache;
    cache.q_grid_bohr_inv = make_uniform_grid(0.0, std::max(1e-6, q_max_bohr_inv), q_grid_size);
    cache.p_q.assign(
        projectors.projector_real_r.size(),
        std::vector<double>(static_cast<std::size_t>(q_grid_size), 0.0)
    );
    for (std::size_t ip = 0; ip < projectors.projector_real_r.size(); ++ip) {
        for (int iq = 0; iq < q_grid_size; ++iq) {
            cache.p_q[ip][static_cast<std::size_t>(iq)] =
                radial_spherical_bessel_transform(
                    projectors.projector_real_r[ip],
                    projectors.l_values[ip],
                    projectors.radii_bohr[ip],
                    cache.q_grid_bohr_inv[static_cast<std::size_t>(iq)]
                );
        }
    }
    return cache;
}

double interpolate_on_grid(
    const std::vector<double>& x_grid,
    const std::vector<double>& y_grid,
    double x
) {
    if (x_grid.size() < 2 || y_grid.size() != x_grid.size()) {
        throw std::invalid_argument("interpolate_on_grid: invalid grid sizes");
    }
    const double xc = std::max(x_grid.front(), std::min(x, x_grid.back()));
    const auto it = std::lower_bound(x_grid.begin(), x_grid.end(), xc);
    std::size_t hi = static_cast<std::size_t>(std::distance(x_grid.begin(), it));
    if (hi == 0) {
        hi = 1;
    } else if (hi >= x_grid.size()) {
        hi = x_grid.size() - 1;
    }
    const std::size_t lo = hi - 1;
    const double x0 = x_grid[lo];
    const double x1 = x_grid[hi];
    const double y0 = y_grid[lo];
    const double y1 = y_grid[hi];
    const double t = safe_div(xc - x0, x1 - x0);
    return (1.0 - t) * y0 + t * y1;
}

std::vector<double> extract_q_norms_from_pw(const PlaneWaveBasis& pw) {
    std::vector<double> q_norms;
    q_norms.reserve(pw.gvecs.size());
    for (const auto& g : pw.gvecs) {
        const Vec3d g_cart = matvec(pw.lattice.G, g);
        q_norms.push_back(std::sqrt(norm2(g_cart)));
    }
    return q_norms;
}

std::vector<std::vector<double>> evaluate_projectors_on_pw_grid(
    const FormFactorCache& cache,
    const std::vector<double>& q_norms,
    int n_active
) {
    if (n_active <= 0 || n_active > static_cast<int>(cache.p_q.size())) {
        throw std::invalid_argument("evaluate_projectors_on_pw_grid: invalid n_active");
    }
    std::vector<std::vector<double>> p_on_g(
        static_cast<std::size_t>(n_active),
        std::vector<double>(q_norms.size(), 0.0)
    );
    for (int ip = 0; ip < n_active; ++ip) {
        for (std::size_t ig = 0; ig < q_norms.size(); ++ig) {
            p_on_g[static_cast<std::size_t>(ip)][ig] =
                interpolate_on_grid(cache.q_grid_bohr_inv, cache.p_q[static_cast<std::size_t>(ip)], q_norms[ig]);
        }
    }
    return p_on_g;
}

std::vector<std::vector<Complex>> build_synthetic_bands(int n_pw, int n_bands) {
    if (n_pw <= 0 || n_bands <= 0) {
        throw std::invalid_argument("build_synthetic_bands: invalid dimensions");
    }
    std::vector<std::vector<Complex>> bands(
        static_cast<std::size_t>(n_bands),
        std::vector<Complex>(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0})
    );
    for (int ib = 0; ib < n_bands; ++ib) {
        double norm2_sum = 0.0;
        for (int ig = 0; ig < n_pw; ++ig) {
            const double amp = 0.35 + 0.65 * std::abs(std::cos(0.17 * static_cast<double>(ig + 2 * ib + 1)));
            const double phase = 0.29 * static_cast<double>((ib + 1) * (ig + 1));
            const Complex c = std::polar(amp, phase);
            bands[static_cast<std::size_t>(ib)][static_cast<std::size_t>(ig)] = c;
            norm2_sum += std::norm(c);
        }
        const double inv_norm = 1.0 / std::sqrt(std::max(1e-16, norm2_sum));
        for (int ig = 0; ig < n_pw; ++ig) {
            bands[static_cast<std::size_t>(ib)][static_cast<std::size_t>(ig)] *= inv_norm;
        }
    }
    return bands;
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

std::vector<double> radial_derivative(
    const std::vector<double>& x,
    const std::vector<double>& y
) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("radial_derivative: x/y size mismatch");
    }
    if (x.size() < 2) {
        throw std::invalid_argument("radial_derivative: need at least two points");
    }
    const int n = static_cast<int>(x.size());
    std::vector<double> d(static_cast<std::size_t>(n), 0.0);

    const double dx0 = x[1] - x[0];
    if (dx0 <= 0.0) {
        throw std::invalid_argument("radial_derivative: x must be strictly increasing");
    }
    d[0] = (y[1] - y[0]) / dx0;

    for (int i = 1; i + 1 < n; ++i) {
        const double dx = x[static_cast<std::size_t>(i + 1)] - x[static_cast<std::size_t>(i - 1)];
        if (dx <= 0.0) {
            throw std::invalid_argument("radial_derivative: x must be strictly increasing");
        }
        d[static_cast<std::size_t>(i)] =
            (y[static_cast<std::size_t>(i + 1)] - y[static_cast<std::size_t>(i - 1)]) / dx;
    }

    const double dxn = x[static_cast<std::size_t>(n - 1)] - x[static_cast<std::size_t>(n - 2)];
    if (dxn <= 0.0) {
        throw std::invalid_argument("radial_derivative: x must be strictly increasing");
    }
    d[static_cast<std::size_t>(n - 1)] =
        (y[static_cast<std::size_t>(n - 1)] - y[static_cast<std::size_t>(n - 2)]) / dxn;
    return d;
}

std::vector<double> build_density_from_partial_waves(
    const Matrix& rho_ij,
    const std::vector<std::vector<double>>& waves,
    int n_active
) {
    if (n_active <= 0 || n_active > static_cast<int>(waves.size())) {
        throw std::invalid_argument("build_density_from_partial_waves: invalid n_active");
    }
    if (checked_square_size(rho_ij, "build_density_from_partial_waves") != n_active) {
        throw std::invalid_argument("build_density_from_partial_waves: rho_ij size mismatch");
    }

    const int nr = static_cast<int>(waves.front().size());
    if (nr < 2) {
        throw std::invalid_argument("build_density_from_partial_waves: radial wave size too small");
    }
    for (int i = 0; i < n_active; ++i) {
        if (static_cast<int>(waves[static_cast<std::size_t>(i)].size()) != nr) {
            throw std::invalid_argument("build_density_from_partial_waves: partial-wave size mismatch");
        }
    }

    std::vector<double> rho_r(static_cast<std::size_t>(nr), 0.0);
    for (int ir = 0; ir < nr; ++ir) {
        double v = 0.0;
        for (int i = 0; i < n_active; ++i) {
            const double phi_i = waves[static_cast<std::size_t>(i)][static_cast<std::size_t>(ir)];
            for (int j = 0; j < n_active; ++j) {
                const double phi_j = waves[static_cast<std::size_t>(j)][static_cast<std::size_t>(ir)];
                v += rho_ij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] * phi_i * phi_j;
            }
        }
        rho_r[static_cast<std::size_t>(ir)] = v;
    }
    return rho_r;
}

Matrix build_kinetic_matrix(
    const std::vector<double>& r,
    const std::vector<std::vector<double>>& waves,
    const std::vector<int>& l_values,
    int n_active
) {
    if (n_active <= 0 || n_active > static_cast<int>(waves.size())) {
        throw std::invalid_argument("build_kinetic_matrix: invalid n_active");
    }
    if (n_active > static_cast<int>(l_values.size())) {
        throw std::invalid_argument("build_kinetic_matrix: l_values size mismatch");
    }
    Matrix out = make_zero_matrix(n_active);

    std::vector<std::vector<double>> dphi;
    dphi.reserve(static_cast<std::size_t>(n_active));
    for (int i = 0; i < n_active; ++i) {
        if (waves[static_cast<std::size_t>(i)].size() != r.size()) {
            throw std::invalid_argument("build_kinetic_matrix: radial wave size mismatch");
        }
        dphi.push_back(radial_derivative(r, waves[static_cast<std::size_t>(i)]));
    }

    std::vector<double> integrand(r.size(), 0.0);
    for (int i = 0; i < n_active; ++i) {
        const int l_i = l_values[static_cast<std::size_t>(i)];
        if (l_i < 0) {
            throw std::invalid_argument("build_kinetic_matrix: l must be non-negative");
        }
        for (int j = i; j < n_active; ++j) {
            const int l_j = l_values[static_cast<std::size_t>(j)];
            if (l_j < 0) {
                throw std::invalid_argument("build_kinetic_matrix: l must be non-negative");
            }
            if (l_i != l_j) {
                continue;
            }
            const double ll = static_cast<double>(l_i * (l_i + 1));
            for (std::size_t ir = 0; ir < r.size(); ++ir) {
                const double phi_i = waves[static_cast<std::size_t>(i)][ir];
                const double phi_j = waves[static_cast<std::size_t>(j)][ir];
                integrand[ir] =
                    0.5 * 4.0 * PI * (
                        r[ir] * r[ir]
                        * dphi[static_cast<std::size_t>(i)][ir]
                        * dphi[static_cast<std::size_t>(j)][ir]
                        + ll * phi_i * phi_j
                    );
            }
            const double tij = trapezoid_integral(r, integrand);
            out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = tij;
            out[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = tij;
        }
    }
    return out;
}

double hartree_energy_spherical(
    const std::vector<double>& r,
    const std::vector<double>& rho
) {
    if (r.size() != rho.size()) {
        throw std::invalid_argument("hartree_energy_spherical: size mismatch");
    }
    if (r.size() < 2) {
        throw std::invalid_argument("hartree_energy_spherical: need at least two points");
    }
    const int n = static_cast<int>(r.size());

    std::vector<double> f_q(static_cast<std::size_t>(n), 0.0);
    std::vector<double> f_s(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const double ri = r[static_cast<std::size_t>(i)];
        f_q[static_cast<std::size_t>(i)] = 4.0 * PI * ri * ri * rho[static_cast<std::size_t>(i)];
        f_s[static_cast<std::size_t>(i)] = 4.0 * PI * ri * rho[static_cast<std::size_t>(i)];
    }

    std::vector<double> q_prefix(static_cast<std::size_t>(n), 0.0);
    for (int i = 1; i < n; ++i) {
        const double dr = r[static_cast<std::size_t>(i)] - r[static_cast<std::size_t>(i - 1)];
        if (dr < 0.0) {
            throw std::invalid_argument("hartree_energy_spherical: radial grid must be non-decreasing");
        }
        q_prefix[static_cast<std::size_t>(i)] =
            q_prefix[static_cast<std::size_t>(i - 1)]
            + 0.5 * (f_q[static_cast<std::size_t>(i)] + f_q[static_cast<std::size_t>(i - 1)]) * dr;
    }

    std::vector<double> s_suffix(static_cast<std::size_t>(n), 0.0);
    for (int i = n - 2; i >= 0; --i) {
        const double dr = r[static_cast<std::size_t>(i + 1)] - r[static_cast<std::size_t>(i)];
        s_suffix[static_cast<std::size_t>(i)] =
            s_suffix[static_cast<std::size_t>(i + 1)]
            + 0.5 * (f_s[static_cast<std::size_t>(i)] + f_s[static_cast<std::size_t>(i + 1)]) * dr;
    }

    std::vector<double> v_h(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const double ri = r[static_cast<std::size_t>(i)];
        if (ri > 1e-8) {
            v_h[static_cast<std::size_t>(i)] = q_prefix[static_cast<std::size_t>(i)] / ri + s_suffix[static_cast<std::size_t>(i)];
        } else if (n > 1) {
            const double r1 = std::max(1e-8, r[1]);
            v_h[static_cast<std::size_t>(i)] = q_prefix[1] / r1 + s_suffix[static_cast<std::size_t>(i)];
        } else {
            v_h[static_cast<std::size_t>(i)] = s_suffix[static_cast<std::size_t>(i)];
        }
    }

    std::vector<double> integrand(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const double ri = r[static_cast<std::size_t>(i)];
        integrand[static_cast<std::size_t>(i)] =
            0.5 * 4.0 * PI * ri * ri * rho[static_cast<std::size_t>(i)] * v_h[static_cast<std::size_t>(i)];
    }
    return trapezoid_integral(r, integrand);
}

std::vector<double> clip_nonnegative_density(const std::vector<double>& rho) {
    std::vector<double> out(rho.size(), 0.0);
    for (std::size_t i = 0; i < rho.size(); ++i) {
        out[i] = std::max(0.0, rho[i]);
    }
    return out;
}

double xc_energy_spherical_lda(
    const std::vector<double>& r,
    const std::vector<double>& rho
) {
    const auto rho_pos = clip_nonnegative_density(rho);
    const auto xc = evaluate_lda_xc_unpolarized(rho_pos);
    if (xc.eps_xc_ha.size() != rho_pos.size()) {
        throw std::runtime_error("xc_energy_spherical_lda: unexpected XC output size");
    }
    std::vector<double> integrand(r.size(), 0.0);
    for (std::size_t i = 0; i < r.size(); ++i) {
        integrand[i] = rho_pos[i] * xc.eps_xc_ha[i];
    }
    return radial_integral_4pi(r, integrand);
}

double density_integral_4pi_nonnegative(
    const std::vector<double>& r,
    const std::vector<double>& rho
) {
    return radial_integral_4pi(r, clip_nonnegative_density(rho));
}

std::vector<double> build_normalized_gaussian_shape(
    const std::vector<double>& r_grid,
    double alpha
) {
    std::vector<double> shape(r_grid.size(), 0.0);
    for (std::size_t i = 0; i < r_grid.size(); ++i) {
        const double r = r_grid[i];
        shape[i] = std::exp(-(alpha * alpha) * r * r);
    }
    const double norm = radial_integral_4pi(r_grid, shape);
    if (!(std::abs(norm) > 1e-16)) {
        throw std::runtime_error("build_normalized_gaussian_shape: normalization failed");
    }
    for (double& v : shape) {
        v /= norm;
    }
    return shape;
}

double weighted_average_radial(
    const std::vector<double>& r,
    const std::vector<double>& value,
    const std::vector<double>& normalized_shape
) {
    if (r.size() != value.size() || r.size() != normalized_shape.size()) {
        throw std::invalid_argument("weighted_average_radial: size mismatch");
    }
    std::vector<double> wv(r.size(), 0.0);
    for (std::size_t i = 0; i < r.size(); ++i) {
        wv[i] = value[i] * normalized_shape[i];
    }
    return radial_integral_4pi(r, wv);
}

std::vector<Complex> apply_paw_operator_model(
    const std::vector<double>& local_diag_ha,
    const std::vector<std::vector<double>>& p_on_g,
    const Matrix& dij,
    const std::vector<Complex>& psi_g,
    double prefactor
) {
    const int n_pw = static_cast<int>(psi_g.size());
    if (n_pw <= 0) {
        throw std::invalid_argument("apply_paw_operator_model: empty psi_g");
    }
    if (static_cast<int>(local_diag_ha.size()) != n_pw) {
        throw std::invalid_argument("apply_paw_operator_model: local diagonal size mismatch");
    }
    const int n_proj = checked_square_size(dij, "apply_paw_operator_model");
    if (static_cast<int>(p_on_g.size()) != n_proj) {
        throw std::invalid_argument("apply_paw_operator_model: projector table size mismatch");
    }
    for (const auto& p : p_on_g) {
        if (static_cast<int>(p.size()) != n_pw) {
            throw std::invalid_argument("apply_paw_operator_model: projector grid size mismatch");
        }
    }

    std::vector<Complex> out(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0});
    for (int ig = 0; ig < n_pw; ++ig) {
        out[static_cast<std::size_t>(ig)] =
            local_diag_ha[static_cast<std::size_t>(ig)] * psi_g[static_cast<std::size_t>(ig)];
    }

    std::vector<Complex> overlaps(static_cast<std::size_t>(n_proj), Complex{0.0, 0.0});
    for (int j = 0; j < n_proj; ++j) {
        Complex s{0.0, 0.0};
        for (int ig = 0; ig < n_pw; ++ig) {
            s += std::conj(Complex{p_on_g[static_cast<std::size_t>(j)][static_cast<std::size_t>(ig)], 0.0})
               * psi_g[static_cast<std::size_t>(ig)];
        }
        overlaps[static_cast<std::size_t>(j)] = s;
    }

    std::vector<Complex> coeff(static_cast<std::size_t>(n_proj), Complex{0.0, 0.0});
    for (int i = 0; i < n_proj; ++i) {
        Complex c{0.0, 0.0};
        for (int j = 0; j < n_proj; ++j) {
            c += dij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] * overlaps[static_cast<std::size_t>(j)];
        }
        coeff[static_cast<std::size_t>(i)] = c;
    }

    for (int ig = 0; ig < n_pw; ++ig) {
        Complex nl{0.0, 0.0};
        for (int i = 0; i < n_proj; ++i) {
            nl += p_on_g[static_cast<std::size_t>(i)][static_cast<std::size_t>(ig)] * coeff[static_cast<std::size_t>(i)];
        }
        out[static_cast<std::size_t>(ig)] += prefactor * nl;
    }
    return out;
}

std::vector<Complex> apply_paw_dense_reference(
    const std::vector<double>& local_diag_ha,
    const std::vector<std::vector<double>>& p_on_g,
    const Matrix& dij,
    const std::vector<Complex>& psi_g,
    double prefactor
) {
    const int n_pw = static_cast<int>(psi_g.size());
    if (n_pw <= 0) {
        throw std::invalid_argument("apply_paw_dense_reference: empty psi_g");
    }
    if (static_cast<int>(local_diag_ha.size()) != n_pw) {
        throw std::invalid_argument("apply_paw_dense_reference: local diagonal size mismatch");
    }
    const int n_proj = checked_square_size(dij, "apply_paw_dense_reference");
    if (static_cast<int>(p_on_g.size()) != n_proj) {
        throw std::invalid_argument("apply_paw_dense_reference: projector table size mismatch");
    }
    for (const auto& p : p_on_g) {
        if (static_cast<int>(p.size()) != n_pw) {
            throw std::invalid_argument("apply_paw_dense_reference: projector grid size mismatch");
        }
    }

    std::vector<Complex> h_dense(static_cast<std::size_t>(n_pw * n_pw), Complex{0.0, 0.0});
    for (int col = 0; col < n_pw; ++col) {
        for (int row = 0; row < n_pw; ++row) {
            double kernel = 0.0;
            for (int i = 0; i < n_proj; ++i) {
                const double pi = p_on_g[static_cast<std::size_t>(i)][static_cast<std::size_t>(row)];
                if (std::abs(pi) < 1e-18) {
                    continue;
                }
                double coupled = 0.0;
                for (int j = 0; j < n_proj; ++j) {
                    coupled += dij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                             * p_on_g[static_cast<std::size_t>(j)][static_cast<std::size_t>(col)];
                }
                kernel += pi * coupled;
            }
            h_dense[static_cast<std::size_t>(row + n_pw * col)] = prefactor * kernel;
        }
    }

    for (int i = 0; i < n_pw; ++i) {
        h_dense[static_cast<std::size_t>(i + n_pw * i)] += local_diag_ha[static_cast<std::size_t>(i)];
    }

    std::vector<Complex> out(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0});
    for (int row = 0; row < n_pw; ++row) {
        Complex v{0.0, 0.0};
        for (int col = 0; col < n_pw; ++col) {
            v += h_dense[static_cast<std::size_t>(row + n_pw * col)] * psi_g[static_cast<std::size_t>(col)];
        }
        out[static_cast<std::size_t>(row)] = v;
    }
    return out;
}

double max_abs_complex(const std::vector<Complex>& v) {
    double m = 0.0;
    for (const auto& z : v) {
        m = std::max(m, std::abs(z));
    }
    return m;
}

bool complex_vector_finite(const std::vector<Complex>& v) {
    for (const auto& z : v) {
        if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) {
            return false;
        }
    }
    return true;
}

double max_abs_diff_complex(
    const std::vector<Complex>& a,
    const std::vector<Complex>& b
) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("max_abs_diff_complex: size mismatch");
    }
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

double max_q(const std::vector<double>& q_values) {
    double q_max = 0.0;
    for (double q : q_values) {
        q_max = std::max(q_max, q);
    }
    return q_max;
}

bool core_charge_available(const PotcarDataset& ds) {
    if (ds.core_charge.size() != ds.radial_grid.size()) {
        return false;
    }
    double max_abs = 0.0;
    for (double v : ds.core_charge) {
        max_abs = std::max(max_abs, std::abs(v));
    }
    return max_abs > 1e-14;
}

} // namespace

PawHamiltonianDiagnostics run_paw_hamiltonian_energy_diagnostic(
    const PotcarDataset& dataset,
    int n_atoms_reference,
    const std::vector<std::vector<double>>* rho_ij_override
) {
    if (n_atoms_reference <= 0) {
        throw std::invalid_argument("run_paw_hamiltonian_energy_diagnostic: n_atoms_reference must be positive");
    }
    if (n_atoms_reference != 2) {
        throw std::invalid_argument(
            "run_paw_hamiltonian_energy_diagnostic: currently only n_atoms_reference=2 is supported "
            "because this diagnostic uses a fixed 2-atom Si-diamond-like geometry"
        );
    }
    if (dataset.radial_grid.size() < 2) {
        throw std::invalid_argument("run_paw_hamiltonian_energy_diagnostic: radial grid is missing");
    }
    if (dataset.pseudo_partial_waves.empty() || dataset.ae_partial_waves.empty()) {
        throw std::invalid_argument("run_paw_hamiltonian_energy_diagnostic: missing partial-wave data");
    }
    if (dataset.local_potential.size() < 2) {
        throw std::invalid_argument("run_paw_hamiltonian_energy_diagnostic: local potential is missing");
    }

    // POTCAR local potential is often sampled on a different (uniform) radial
    // grid than the parsed PAW radial grid; resample onto the PAW grid here.
    const std::vector<double> local_potential_on_grid =
        (dataset.local_potential.size() == dataset.radial_grid.size())
            ? dataset.local_potential
            : resample_uniform_source_to_target(
                dataset.local_potential,
                dataset.radial_grid,
                dataset.radial_grid.back()
            );

    const auto projectors = flatten_projectors(dataset);
    const int n_projectors = static_cast<int>(projectors.projector_real_r.size());
    if (n_projectors <= 0) {
        throw std::invalid_argument("run_paw_hamiltonian_energy_diagnostic: no projectors available");
    }

    const Matrix d0_full = build_d0_matrix(dataset);
    const Matrix qij_full = parse_qij_matrix_full(dataset, n_projectors);

    const int n_active = std::min({
        n_projectors,
        static_cast<int>(dataset.pseudo_partial_waves.size()),
        static_cast<int>(dataset.ae_partial_waves.size())
    });
    if (n_active <= 0) {
        throw std::invalid_argument("run_paw_hamiltonian_energy_diagnostic: no active PAW channels");
    }

    if (static_cast<int>(projectors.l_values.size()) < n_active) {
        throw std::invalid_argument("run_paw_hamiltonian_energy_diagnostic: projector l table size mismatch");
    }
    std::vector<int> l_active(
        projectors.l_values.begin(),
        projectors.l_values.begin() + n_active
    );

    const Matrix d0 = top_left_slice(d0_full, n_active, "run_paw_hamiltonian_energy_diagnostic:d0");
    const Matrix qij = top_left_slice(qij_full, n_active, "run_paw_hamiltonian_energy_diagnostic:qij");
    const bool rho_ij_override_used = (rho_ij_override != nullptr);
    Matrix rho_ij;
    if (rho_ij_override_used) {
        if (rho_ij_override->empty()) {
            throw std::invalid_argument(
                "run_paw_hamiltonian_energy_diagnostic: rho_ij_override is empty"
            );
        }
        const int n_rho = checked_square_size(
            *rho_ij_override,
            "run_paw_hamiltonian_energy_diagnostic:rho_ij_override"
        );
        if (n_rho < n_active) {
            throw std::invalid_argument(
                "run_paw_hamiltonian_energy_diagnostic: rho_ij_override is smaller than n_active"
            );
        }
        rho_ij = top_left_slice(
            *rho_ij_override,
            n_active,
            "run_paw_hamiltonian_energy_diagnostic:rho_ij_override_slice"
        );
    } else {
        rho_ij = build_symmetric_occupancy(n_active);
    }
    double rho_ij_trace = 0.0;
    for (int i = 0; i < n_active; ++i) {
        rho_ij_trace += rho_ij[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
    }
    const double rho_ij_diag0 = rho_ij[0][0];
    const double rho_ij_diag1 = (n_active > 1) ? rho_ij[1][1] : 0.0;

    std::vector<std::vector<double>> phi_ps;
    std::vector<std::vector<double>> phi_ae;
    phi_ps.reserve(static_cast<std::size_t>(n_active));
    phi_ae.reserve(static_cast<std::size_t>(n_active));
    for (int i = 0; i < n_active; ++i) {
        if (dataset.pseudo_partial_waves[static_cast<std::size_t>(i)].size() != dataset.radial_grid.size()
            || dataset.ae_partial_waves[static_cast<std::size_t>(i)].size() != dataset.radial_grid.size()) {
            throw std::invalid_argument(
                "run_paw_hamiltonian_energy_diagnostic: partial-wave radial size mismatch"
            );
        }
        phi_ps.push_back(dataset.pseudo_partial_waves[static_cast<std::size_t>(i)]);
        phi_ae.push_back(dataset.ae_partial_waves[static_cast<std::size_t>(i)]);
    }

    const auto rho_ps = build_density_from_partial_waves(rho_ij, phi_ps, n_active);
    const auto rho_ae = build_density_from_partial_waves(rho_ij, phi_ae, n_active);

    const auto t_ps = build_kinetic_matrix(dataset.radial_grid, phi_ps, l_active, n_active);
    const auto t_ae = build_kinetic_matrix(dataset.radial_grid, phi_ae, l_active, n_active);
    const double e_kin_ps_single = contraction_ij(
        rho_ij,
        t_ps,
        "run_paw_hamiltonian_energy_diagnostic:e_kin_ps_single"
    );
    const double e_kin_ae_single = contraction_ij(
        rho_ij,
        t_ae,
        "run_paw_hamiltonian_energy_diagnostic:e_kin_ae_single"
    );
    const Matrix delta_t = matrix_add(
        t_ae,
        matrix_scale(t_ps, -1.0, "run_paw_hamiltonian_energy_diagnostic:t_ps"),
        "run_paw_hamiltonian_energy_diagnostic:delta_t"
    );
    const double delta_e_kin_single = e_kin_ae_single - e_kin_ps_single;

    const double e_h_ps = hartree_energy_spherical(dataset.radial_grid, rho_ps);
    const double e_h_ae = hartree_energy_spherical(dataset.radial_grid, rho_ae);
    const double delta_e_h_single = e_h_ae - e_h_ps;

    const double e_xc_ps_val = xc_energy_spherical_lda(dataset.radial_grid, rho_ps);
    const double e_xc_ae = xc_energy_spherical_lda(dataset.radial_grid, rho_ae);
    const double delta_e_xc_single = e_xc_ae - e_xc_ps_val;

    std::vector<double> rho_xc_val = clip_nonnegative_density(rho_ps);
    std::vector<double> rho_xc_with_core = rho_xc_val;
    bool nlcc_applied = false;
    if (core_charge_available(dataset)) {
        nlcc_applied = true;
        for (std::size_t i = 0; i < rho_xc_with_core.size(); ++i) {
            rho_xc_with_core[i] = std::max(0.0, rho_xc_val[i] + dataset.core_charge[i]);
        }
    }
    const double rho_int_val = density_integral_4pi_nonnegative(dataset.radial_grid, rho_xc_val);
    const double rho_int_core = density_integral_4pi_nonnegative(dataset.radial_grid, rho_xc_with_core);
    const double e_xc_ps_nlcc = xc_energy_spherical_lda(dataset.radial_grid, rho_xc_with_core);
    const double nlcc_delta_exc = e_xc_ps_nlcc - e_xc_ps_val;

    const double r_max = dataset.radial_grid.back();
    const double alpha = (r_max > 1e-8) ? (2.0 / r_max) : 1.0;
    const auto shape = build_normalized_gaussian_shape(dataset.radial_grid, alpha);
    const double v_eff_scalar = weighted_average_radial(dataset.radial_grid, local_potential_on_grid, shape);

    const double rho_q = contraction_ij(
        rho_ij,
        qij,
        "run_paw_hamiltonian_energy_diagnostic:rho_q"
    );
    double lambda_h_ae = 0.0;
    double lambda_h_ps = 0.0;
    double lambda_xc_ae = 0.0;
    double lambda_xc_ps = 0.0;
    double lambda_h = 0.0;
    double lambda_xc = 0.0;
    if (std::abs(rho_q) <= 1e-12) {
        if (std::abs(delta_e_h_single) > 1e-8 || std::abs(delta_e_xc_single) > 1e-8) {
            throw std::runtime_error(
                "run_paw_hamiltonian_energy_diagnostic: near-zero rho:Q contraction "
                "with non-zero Hartree/XC on-site correction"
            );
        }
    } else {
        lambda_h_ae = e_h_ae / rho_q;
        lambda_h_ps = e_h_ps / rho_q;
        lambda_xc_ae = e_xc_ae / rho_q;
        lambda_xc_ps = e_xc_ps_val / rho_q;
        lambda_h = lambda_h_ae - lambda_h_ps;
        lambda_xc = lambda_xc_ae - lambda_xc_ps;
    }
    const Matrix d1_center = matrix_add(
        delta_t,
        matrix_scale(qij, lambda_h + lambda_xc, "run_paw_hamiltonian_energy_diagnostic:qij"),
        "run_paw_hamiltonian_energy_diagnostic:d1_center"
    );
    const Matrix dij_updated = matrix_add(
        matrix_add(
            d0,
            matrix_scale(qij, v_eff_scalar, "run_paw_hamiltonian_energy_diagnostic:qij_veff"),
            "run_paw_hamiltonian_energy_diagnostic:d0_plus_veff"
        ),
        d1_center,
        "run_paw_hamiltonian_energy_diagnostic:dij_updated"
    );
    const double dij_update_abs_max = matrix_max_abs_diff(
        dij_updated,
        d0,
        "run_paw_hamiltonian_energy_diagnostic:dij_update_abs"
    );
    const double dij_symmetry_max_abs = matrix_symmetry_max_abs(
        dij_updated,
        "run_paw_hamiltonian_energy_diagnostic:dij_symmetry"
    );

    Mat3d r_ang{};
    const double a_ang = 5.43;
    r_ang[0][0] = a_ang;
    r_ang[1][1] = a_ang;
    r_ang[2][2] = a_ang;
    const Lattice lat = Lattice::from_angstrom(r_ang);
    const PlaneWaveBasis pw = PlaneWaveBasis::build(lat, 8.0);
    const auto q_norms = extract_q_norms_from_pw(pw);
    const auto ff_cache = build_form_factor_cache(projectors, std::max(1e-6, max_q(q_norms)), 256);
    const auto p_on_g = evaluate_projectors_on_pw_grid(ff_cache, q_norms, n_active);

    const int n_bands = 3;
    const auto psi_bands = build_synthetic_bands(pw.n_pw, n_bands);
    const std::vector<double> occupations{2.0, 2.0, 1.0};
    if (static_cast<int>(occupations.size()) != n_bands) {
        throw std::runtime_error("run_paw_hamiltonian_energy_diagnostic: internal occupancy size mismatch");
    }

    std::vector<double> local_diag(static_cast<std::size_t>(pw.n_pw), 0.0);
    for (int ig = 0; ig < pw.n_pw; ++ig) {
        local_diag[static_cast<std::size_t>(ig)] =
            0.5 * q_norms[static_cast<std::size_t>(ig)] * q_norms[static_cast<std::size_t>(ig)] + v_eff_scalar;
    }

    const double prefactor = 1.0 / pw.lattice.volume;
    const auto hpsi_model = apply_paw_operator_model(local_diag, p_on_g, dij_updated, psi_bands.front(), prefactor);
    const auto hpsi_dense = apply_paw_dense_reference(local_diag, p_on_g, dij_updated, psi_bands.front(), prefactor);
    const double h_apply_abs_err = max_abs_diff_complex(hpsi_model, hpsi_dense);
    const double h_apply_rel_err = safe_div(h_apply_abs_err, std::max(1e-14, max_abs_complex(hpsi_dense)));
    const bool h_apply_finite = complex_vector_finite(hpsi_model) && complex_vector_finite(hpsi_dense);

    double e_kin_local = 0.0;
    double e_loc_local = 0.0;
    for (int ib = 0; ib < n_bands; ++ib) {
        const double occ = occupations[static_cast<std::size_t>(ib)];
        const auto& psi = psi_bands[static_cast<std::size_t>(ib)];
        for (int ig = 0; ig < pw.n_pw; ++ig) {
            const double w = std::norm(psi[static_cast<std::size_t>(ig)]);
            e_kin_local += occ * (0.5 * q_norms[static_cast<std::size_t>(ig)] * q_norms[static_cast<std::size_t>(ig)]) * w;
            e_loc_local += occ * v_eff_scalar * w;
        }
    }
    const double etilde = e_kin_local + e_loc_local + e_h_ps + e_xc_ps_nlcc;

    const double e1_ae_single = e_kin_ae_single + e_h_ae + e_xc_ae;
    const double e1_ps_single = e_kin_ps_single + e_h_ps + e_xc_ps_val;
    const double one_center_single = e1_ae_single - e1_ps_single;
    const double one_center_total = static_cast<double>(n_atoms_reference) * one_center_single;

    const std::vector<Vec3d> positions_frac{
        Vec3d{0.0, 0.0, 0.0},
        Vec3d{0.25, 0.25, 0.25},
    };
    std::vector<double> ion_charges{
        dataset.zval,
        dataset.zval,
    };
    const auto ewald = compute_ewald_ion_ion(lat, positions_frac, ion_charges, EwaldOptions{});

    double e_core_total = 0.0;
    if (core_charge_available(dataset)) {
        std::vector<double> core_weighted(dataset.radial_grid.size(), 0.0);
        for (std::size_t i = 0; i < dataset.radial_grid.size(); ++i) {
            core_weighted[i] = dataset.core_charge[i] * local_potential_on_grid[i];
        }
        e_core_total = static_cast<double>(n_atoms_reference)
                     * radial_integral_4pi(dataset.radial_grid, core_weighted);
    }

    const double e_total =
        etilde + one_center_total + ewald.energy_ha + e_core_total;
    const double one_center_from_dij_single = contraction_ij(
        rho_ij,
        d1_center,
        "run_paw_hamiltonian_energy_diagnostic:one_center_from_dij"
    );
    const double e_total_recomposed =
        etilde
        + static_cast<double>(n_atoms_reference) * one_center_from_dij_single
        + ewald.energy_ha
        + e_core_total;

    bool forces_finite = true;
    double force_max = 0.0;
    double force_rms2 = 0.0;
    Vec3d f_sum{0.0, 0.0, 0.0};
    for (const auto& f : ewald.forces_ha_per_bohr) {
        const double fn = std::sqrt(norm2(f));
        force_max = std::max(force_max, fn);
        force_rms2 += fn * fn;
        f_sum[0] += f[0];
        f_sum[1] += f[1];
        f_sum[2] += f[2];
        if (!std::isfinite(f[0]) || !std::isfinite(f[1]) || !std::isfinite(f[2])) {
            forces_finite = false;
        }
    }
    if (!ewald.forces_ha_per_bohr.empty()) {
        force_rms2 /= static_cast<double>(ewald.forces_ha_per_bohr.size());
    }

    PawHamiltonianDiagnostics diag;
    diag.n_projectors = n_projectors;
    diag.n_active_waves = n_active;
    diag.n_pw = pw.n_pw;
    diag.n_bands = n_bands;
    diag.n_atoms_reference = n_atoms_reference;

    diag.etilde_ha = etilde;
    diag.delta_e_kin_ha = static_cast<double>(n_atoms_reference) * delta_e_kin_single;
    diag.delta_e_xc_ha = static_cast<double>(n_atoms_reference) * delta_e_xc_single;
    diag.delta_e_hartree_ha = static_cast<double>(n_atoms_reference) * delta_e_h_single;
    diag.e1_ae_kin_ha = static_cast<double>(n_atoms_reference) * e_kin_ae_single;
    diag.e1_ps_kin_ha = static_cast<double>(n_atoms_reference) * e_kin_ps_single;
    diag.e1_ae_hartree_ha = static_cast<double>(n_atoms_reference) * e_h_ae;
    diag.e1_ps_hartree_ha = static_cast<double>(n_atoms_reference) * e_h_ps;
    diag.e1_ae_xc_ha = static_cast<double>(n_atoms_reference) * e_xc_ae;
    diag.e1_ps_xc_ha = static_cast<double>(n_atoms_reference) * e_xc_ps_val;
    diag.e1_ae_total_ha = static_cast<double>(n_atoms_reference) * e1_ae_single;
    diag.e1_ps_total_ha = static_cast<double>(n_atoms_reference) * e1_ps_single;
    diag.e1_delta_from_split_ha = diag.e1_ae_total_ha - diag.e1_ps_total_ha;
    diag.t_ae_diag0_ha = t_ae[0][0];
    diag.t_ps_diag0_ha = t_ps[0][0];
    diag.v_h_ae_diag0_ha = lambda_h_ae * qij[0][0];
    diag.v_h_ps_diag0_ha = lambda_h_ps * qij[0][0];
    diag.v_xc_ae_diag0_ha = lambda_xc_ae * qij[0][0];
    diag.v_xc_ps_diag0_ha = lambda_xc_ps * qij[0][0];
    diag.e1_ae_single_ha = e1_ae_single;
    diag.e1_ps_single_ha = e1_ps_single;
    diag.one_center_single_ha = one_center_single;
    diag.rho_ij_synthetic = !rho_ij_override_used;
    diag.rho_ij_override_used = rho_ij_override_used;
    diag.rho_q_single = rho_q;
    diag.rho_ij_trace = rho_ij_trace;
    diag.rho_ij_diag0 = rho_ij_diag0;
    diag.rho_ij_diag1 = rho_ij_diag1;
    diag.one_center_correction_ha = one_center_total;
    diag.e_ewald_ha = ewald.energy_ha;
    diag.e_core_ha = e_core_total;
    diag.e_total_ha = e_total;
    diag.e_total_recomposed_ha = e_total_recomposed;
    diag.energy_balance_abs_error = std::abs(e_total - e_total_recomposed);

    diag.nlcc_applied = nlcc_applied;
    diag.rho_xc_integral_valence = rho_int_val;
    diag.rho_xc_integral_with_core = rho_int_core;
    diag.nlcc_delta_exc_ha = nlcc_delta_exc;

    diag.dij_update_abs_max = dij_update_abs_max;
    diag.dij_symmetry_max_abs = dij_symmetry_max_abs;

    diag.hamiltonian_apply_finite = h_apply_finite;
    diag.hamiltonian_apply_max_abs_err = h_apply_abs_err;
    diag.hamiltonian_apply_rel_err = h_apply_rel_err;

    diag.forces_finite = forces_finite;
    diag.force_max_abs_ha_per_bohr = force_max;
    diag.force_rms_ha_per_bohr = std::sqrt(std::max(0.0, force_rms2));
    diag.force_balance_abs_ha_per_bohr = std::sqrt(norm2(f_sum));
    diag.model_forces_ha_per_bohr = ewald.forces_ha_per_bohr;
    return diag;
}

} // namespace materialdft
