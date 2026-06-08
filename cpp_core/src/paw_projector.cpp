#include "paw_projector.h"

#include "lattice.h"
#include "nonlocal.h"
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

struct FlattenedProjectors {
    std::vector<int> l_values;
    std::vector<double> radii;
    std::vector<std::vector<double>> projector_real_r;
};

struct FormFactorCache {
    std::vector<double> q_grid;
    std::vector<std::vector<double>> p_q; // [projector][iq]
};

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
            throw std::invalid_argument("trapezoid_integral: x grid must be non-decreasing");
        }
        sum += 0.5 * (y[i] + y[i + 1]) * dx;
    }
    return sum;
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
            out.radii.push_back(std::max(1e-6, channel.radius));
            out.projector_real_r.push_back(radial);
        }
    }
    if (out.projector_real_r.empty()) {
        throw std::invalid_argument("flatten_projectors: dataset has no projectors");
    }
    return out;
}

double radial_spherical_bessel_transform(
    const std::vector<double>& radial_values,
    int l,
    double r_max_bohr,
    double q_bohr_inv
) {
    const int n = static_cast<int>(radial_values.size());
    const auto r_grid = make_uniform_grid(0.0, r_max_bohr, n);
    std::vector<double> integrand(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const double r = r_grid[static_cast<std::size_t>(i)];
        const double x = q_bohr_inv * r;
        integrand[static_cast<std::size_t>(i)] =
            r * r * radial_values[static_cast<std::size_t>(i)] * spherical_bessel_j(l, x);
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
    const double q_max = std::max(1e-6, q_max_bohr_inv);
    FormFactorCache cache;
    cache.q_grid = make_uniform_grid(0.0, q_max, q_grid_size);
    cache.p_q.assign(
        projectors.projector_real_r.size(),
        std::vector<double>(static_cast<std::size_t>(q_grid_size), 0.0)
    );
    for (std::size_t ip = 0; ip < projectors.projector_real_r.size(); ++ip) {
        const int l = projectors.l_values[ip];
        for (int iq = 0; iq < q_grid_size; ++iq) {
            const double q = cache.q_grid[static_cast<std::size_t>(iq)];
            cache.p_q[ip][static_cast<std::size_t>(iq)] =
                radial_spherical_bessel_transform(
                    projectors.projector_real_r[ip],
                    l,
                    projectors.radii[ip],
                    q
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
    const double t = (xc - x0) / std::max(1e-14, x1 - x0);
    return (1.0 - t) * y0 + t * y1;
}

std::vector<double> extract_q_norms_from_pw(const PlaneWaveBasis& pw) {
    std::vector<double> q_norms;
    q_norms.reserve(pw.gvecs.size());
    for (const auto& g_int : pw.gvecs) {
        const Vec3d g_cart = matvec(pw.lattice.G, g_int);
        q_norms.push_back(std::sqrt(norm2(g_cart)));
    }
    return q_norms;
}

std::vector<std::vector<std::complex<double>>> build_synthetic_bands(int n_pw, int n_bands) {
    if (n_pw <= 0 || n_bands <= 0) {
        throw std::invalid_argument("build_synthetic_bands: invalid dimensions");
    }
    std::vector<std::vector<std::complex<double>>> bands(
        static_cast<std::size_t>(n_bands),
        std::vector<std::complex<double>>(static_cast<std::size_t>(n_pw), {0.0, 0.0})
    );
    for (int ib = 0; ib < n_bands; ++ib) {
        double norm2_sum = 0.0;
        for (int ig = 0; ig < n_pw; ++ig) {
            const double phase = 0.37 * static_cast<double>(ib + 1) * static_cast<double>(ig + 1);
            const double amp = 0.5 + 0.5 * std::cos(0.21 * static_cast<double>(ig + 3 * ib + 1));
            const std::complex<double> c = std::polar(amp, phase);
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

std::vector<std::vector<std::complex<double>>> compute_projector_overlaps(
    const FormFactorCache& cache,
    const std::vector<double>& q_norms,
    const std::vector<std::vector<std::complex<double>>>& psi_bands
) {
    if (cache.p_q.empty()) {
        throw std::invalid_argument("compute_projector_overlaps: empty form-factor cache");
    }
    const int n_pw = static_cast<int>(q_norms.size());
    const int n_proj = static_cast<int>(cache.p_q.size());
    const int n_bands = static_cast<int>(psi_bands.size());
    std::vector<std::vector<std::complex<double>>> overlaps(
        static_cast<std::size_t>(n_bands),
        std::vector<std::complex<double>>(static_cast<std::size_t>(n_proj), {0.0, 0.0})
    );
    for (int ib = 0; ib < n_bands; ++ib) {
        if (static_cast<int>(psi_bands[static_cast<std::size_t>(ib)].size()) != n_pw) {
            throw std::invalid_argument("compute_projector_overlaps: psi band size mismatch");
        }
        for (int ip = 0; ip < n_proj; ++ip) {
            std::complex<double> sum{0.0, 0.0};
            for (int ig = 0; ig < n_pw; ++ig) {
                const double p_iq = interpolate_on_grid(
                    cache.q_grid,
                    cache.p_q[static_cast<std::size_t>(ip)],
                    q_norms[static_cast<std::size_t>(ig)]
                );
                sum += std::conj(std::complex<double>{p_iq, 0.0})
                     * psi_bands[static_cast<std::size_t>(ib)][static_cast<std::size_t>(ig)];
            }
            overlaps[static_cast<std::size_t>(ib)][static_cast<std::size_t>(ip)] = sum;
        }
    }
    return overlaps;
}

std::vector<std::vector<double>> build_symmetric_occupancy(int n) {
    std::vector<std::vector<double>> rho(
        static_cast<std::size_t>(n),
        std::vector<double>(static_cast<std::size_t>(n), 0.0)
    );
    for (int i = 0; i < n; ++i) {
        rho[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = 1.0 / static_cast<double>(i + 1);
        if (i + 1 < n) {
            rho[static_cast<std::size_t>(i)][static_cast<std::size_t>(i + 1)] = 0.05;
            rho[static_cast<std::size_t>(i + 1)][static_cast<std::size_t>(i)] = 0.05;
        }
    }
    return rho;
}

std::vector<double> reconstruct_delta_rho_radial(
    const std::vector<std::vector<double>>& rho_ij,
    const std::vector<std::vector<double>>& phi_ae,
    const std::vector<std::vector<double>>& phi_ps
) {
    const int n = static_cast<int>(rho_ij.size());
    if (n <= 0) {
        throw std::invalid_argument("reconstruct_delta_rho_radial: empty occupancy matrix");
    }
    const int nr = static_cast<int>(phi_ae.front().size());
    std::vector<double> delta_rho(static_cast<std::size_t>(nr), 0.0);
    for (int i = 0; i < n; ++i) {
        if (static_cast<int>(rho_ij[static_cast<std::size_t>(i)].size()) != n) {
            throw std::invalid_argument("reconstruct_delta_rho_radial: rho_ij must be square");
        }
        if (static_cast<int>(phi_ae[static_cast<std::size_t>(i)].size()) != nr
            || static_cast<int>(phi_ps[static_cast<std::size_t>(i)].size()) != nr) {
            throw std::invalid_argument("reconstruct_delta_rho_radial: partial-wave size mismatch");
        }
    }
    for (int ir = 0; ir < nr; ++ir) {
        double value = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const double ae = phi_ae[static_cast<std::size_t>(i)][static_cast<std::size_t>(ir)]
                                * phi_ae[static_cast<std::size_t>(j)][static_cast<std::size_t>(ir)];
                const double ps = phi_ps[static_cast<std::size_t>(i)][static_cast<std::size_t>(ir)]
                                * phi_ps[static_cast<std::size_t>(j)][static_cast<std::size_t>(ir)];
                value += rho_ij[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] * (ae - ps);
            }
        }
        delta_rho[static_cast<std::size_t>(ir)] = value;
    }
    return delta_rho;
}

double radial_charge_integral_4pi(const std::vector<double>& r, const std::vector<double>& rho_r) {
    if (r.size() != rho_r.size()) {
        throw std::invalid_argument("radial_charge_integral_4pi: size mismatch");
    }
    std::vector<double> weighted(r.size(), 0.0);
    for (std::size_t i = 0; i < r.size(); ++i) {
        weighted[i] = 4.0 * PI * r[i] * r[i] * rho_r[i];
    }
    return trapezoid_integral(r, weighted);
}

std::vector<std::vector<double>> parse_qij_matrix(const PotcarDataset& ds, int n_projectors) {
    return build_potcar_augmentation_qij_same_l(ds, n_projectors);
}

double contraction_ij(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
    const int n = static_cast<int>(a.size());
    if (n <= 0 || static_cast<int>(b.size()) != n) {
        throw std::invalid_argument("contraction_ij: matrix size mismatch");
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (static_cast<int>(a[static_cast<std::size_t>(i)].size()) != n
            || static_cast<int>(b[static_cast<std::size_t>(i)].size()) != n) {
            throw std::invalid_argument("contraction_ij: matrix size mismatch");
        }
        for (int j = 0; j < n; ++j) {
            sum += a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                 * b[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
    }
    return sum;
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
    const double q = radial_charge_integral_4pi(r_grid, shape);
    if (!(std::abs(q) > 1e-16)) {
        throw std::runtime_error("build_normalized_gaussian_shape: normalization failed");
    }
    for (double& v : shape) {
        v /= q;
    }
    return shape;
}

double max_q(const std::vector<double>& q_values) {
    double q_max = 0.0;
    for (double q : q_values) {
        q_max = std::max(q_max, q);
    }
    return q_max;
}

} // namespace

PawProjectorDiagnostics run_paw_projector_infrastructure_diagnostic(
    const PotcarDataset& dataset,
    int n_atoms_reference
) {
    if (n_atoms_reference <= 0) {
        throw std::invalid_argument("run_paw_projector_infrastructure_diagnostic: n_atoms_reference must be positive");
    }
    if (dataset.radial_grid.size() < 2) {
        throw std::invalid_argument("run_paw_projector_infrastructure_diagnostic: radial grid is missing");
    }
    if (dataset.pseudo_partial_waves.empty() || dataset.ae_partial_waves.empty()) {
        throw std::invalid_argument("run_paw_projector_infrastructure_diagnostic: missing partial waves");
    }

    const auto projectors = flatten_projectors(dataset);
    const int n_projectors = static_cast<int>(projectors.projector_real_r.size());
    const int n_waves = std::min({
        n_projectors,
        static_cast<int>(dataset.pseudo_partial_waves.size()),
        static_cast<int>(dataset.ae_partial_waves.size())
    });
    if (n_waves <= 0) {
        throw std::invalid_argument("run_paw_projector_infrastructure_diagnostic: no usable partial waves");
    }

    Mat3d r_ang{};
    const double a_ang = 10.0 * BOHR_TO_ANG;
    r_ang[0][0] = a_ang;
    r_ang[1][1] = a_ang;
    r_ang[2][2] = a_ang;
    const Lattice lat = Lattice::from_angstrom(r_ang);
    const PlaneWaveBasis pw = PlaneWaveBasis::build(lat, 8.0);
    const auto q_norms = extract_q_norms_from_pw(pw);
    const double q_max_bohr_inv = std::max(1e-6, max_q(q_norms));

    const int q_grid_size = 256;
    const auto ff_cache = build_form_factor_cache(projectors, q_max_bohr_inv, q_grid_size);

    const int n_bands = 3;
    const auto psi_bands = build_synthetic_bands(pw.n_pw, n_bands);
    const auto overlaps = compute_projector_overlaps(ff_cache, q_norms, psi_bands);

    double overlap_abs_min = std::numeric_limits<double>::infinity();
    double overlap_abs_max = 0.0;
    bool overlap_finite = true;
    for (const auto& row : overlaps) {
        for (const auto& z : row) {
            const double a = std::abs(z);
            if (!std::isfinite(a)) {
                overlap_finite = false;
            } else {
                overlap_abs_min = std::min(overlap_abs_min, a);
                overlap_abs_max = std::max(overlap_abs_max, a);
            }
        }
    }
    if (!std::isfinite(overlap_abs_min)) {
        overlap_abs_min = 0.0;
    }

    std::vector<std::vector<double>> phi_ae;
    std::vector<std::vector<double>> phi_ps;
    phi_ae.reserve(static_cast<std::size_t>(n_waves));
    phi_ps.reserve(static_cast<std::size_t>(n_waves));
    for (int i = 0; i < n_waves; ++i) {
        phi_ae.push_back(dataset.ae_partial_waves[static_cast<std::size_t>(i)]);
        phi_ps.push_back(dataset.pseudo_partial_waves[static_cast<std::size_t>(i)]);
    }

    const auto rho_ij = build_symmetric_occupancy(n_waves);
    const auto delta_rho = reconstruct_delta_rho_radial(rho_ij, phi_ae, phi_ps);
    const double delta_q = radial_charge_integral_4pi(dataset.radial_grid, delta_rho);

    const auto qij = parse_qij_matrix(dataset, n_waves);
    const double qij_single_atom = contraction_ij(rho_ij, qij);
    const double qij_total = static_cast<double>(n_atoms_reference) * qij_single_atom;

    const double r_max = dataset.radial_grid.back();
    const double alpha = (r_max > 1e-8) ? (2.0 / r_max) : 1.0;
    const auto shape = build_normalized_gaussian_shape(dataset.radial_grid, alpha);
    std::vector<double> rho_hat_single(shape.size(), 0.0);
    for (std::size_t i = 0; i < shape.size(); ++i) {
        rho_hat_single[i] = qij_single_atom * shape[i];
    }
    const double rhohat_single = radial_charge_integral_4pi(dataset.radial_grid, rho_hat_single);
    const double rhohat_total = static_cast<double>(n_atoms_reference) * rhohat_single;

    const double comp_abs = std::abs(qij_total - rhohat_total);
    const double comp_rel = comp_abs / std::max(1e-12, std::abs(qij_total));

    const double q00 = qij[0][0];
    const double qij_g0 = q00;
    const double qij_gmax = q00 * std::exp(-(q_max_bohr_inv * q_max_bohr_inv) / (4.0 * alpha * alpha));

    PawProjectorDiagnostics diag;
    diag.n_projectors = n_projectors;
    diag.n_bands = n_bands;
    diag.n_pw = pw.n_pw;
    diag.q_grid_size = q_grid_size;
    diag.n_atoms_reference = n_atoms_reference;
    diag.overlap_finite = overlap_finite;
    diag.overlap_abs_min = overlap_abs_min;
    diag.overlap_abs_max = overlap_abs_max;
    diag.delta_rho_integral = delta_q;
    diag.delta_rho_integral_abs = std::abs(delta_q);
    diag.augmentation_charge_qij_single_atom = qij_single_atom;
    diag.augmentation_charge_qij_total = qij_total;
    diag.augmentation_charge_rhohat_single_atom = rhohat_single;
    diag.augmentation_charge_rhohat_total = rhohat_total;
    diag.compensation_abs_error = comp_abs;
    diag.compensation_rel_error = comp_rel;
    diag.qij_g_monotonic = std::abs(qij_gmax) <= std::abs(qij_g0) + 1e-12;
    diag.qij_g0 = qij_g0;
    diag.qij_gmax = qij_gmax;
    diag.overlaps_by_band = overlaps;
    return diag;
}

} // namespace materialdft
