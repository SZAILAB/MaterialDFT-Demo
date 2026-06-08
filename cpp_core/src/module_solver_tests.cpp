#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "types.h"
#include "lattice.h"
#include "pw_basis.h"
#include "hamiltonian.h"
#include "eigensolver.h"
#include "davidson.h"
#include "rmmdiis.h"

namespace py = pybind11;
using namespace pybind11::literals;

namespace materialdft {
std::vector<double> test_paw_side_brpre_metric_surface_values(
    const Lattice& lattice,
    double ecut_ha,
    const std::array<int, 3>& mix_grid,
    int n_paw,
    double bmix_ang_inv,
    double metric_cap);
std::string test_broyden_wc_policy_surface_note();
}

py::dict test_eigensolver_free_electron(
    const py::list& lattice_ang,
    double ecut_ev,
    int n_compare
) {
    py::dict result;
    const bool available = materialdft::lapack_available();
    result["available"] = available;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LAPACK=OFF at build time";
        return result;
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
    const auto kinetic = materialdft::kinetic_diagonal_gamma(pw);

    const int n = static_cast<int>(kinetic.size());
    std::vector<materialdft::Complex> h(static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int i = 0; i < n; ++i) {
        h[static_cast<std::size_t>(i + n * i)] = materialdft::Complex{kinetic[static_cast<std::size_t>(i)], 0.0};
    }

    const auto eig = materialdft::diagonalize_hermitian_dense(h, n);
    std::vector<double> expected = kinetic;
    std::sort(expected.begin(), expected.end());

    int m = n_compare;
    if (m <= 0 || m > n) {
        m = std::min(10, n);
    }

    double max_abs_err = 0.0;
    py::list compared;
    for (int i = 0; i < m; ++i) {
        const double eval = eig.eigenvalues_ha[static_cast<std::size_t>(i)];
        const double ex = expected[static_cast<std::size_t>(i)];
        const double err = std::abs(eval - ex);
        max_abs_err = std::max(max_abs_err, err);

        py::dict item;
        item["i"] = i;
        item["eval"] = eval;
        item["expected"] = ex;
        item["abs_err"] = err;
        compared.append(item);
    }

    result["n_pw"] = n;
    result["n_compared"] = m;
    result["max_abs_err"] = max_abs_err;
    result["passed"] = max_abs_err < 1e-10;
    result["compared"] = compared;
    return result;
}

py::dict test_paw_side_brpre_metric_surface(
    const py::object& lattice_ang_obj,
    double ecut_ev,
    const py::object& mix_grid_obj,
    int n_paw,
    double bmix_ang_inv,
    double metric_cap
) {
    py::list lattice_ang;
    if (lattice_ang_obj.is_none()) {
        lattice_ang.append(py::make_tuple(4.2, 0.0, 0.0));
        lattice_ang.append(py::make_tuple(0.0, 4.7, 0.0));
        lattice_ang.append(py::make_tuple(0.0, 0.0, 5.1));
    } else {
        lattice_ang = py::cast<py::list>(lattice_ang_obj);
    }
    if (lattice_ang.size() != 3) {
        throw std::invalid_argument(
            "test_paw_side_brpre_metric_surface: lattice_ang must have 3 rows");
    }
    materialdft::Mat3d R_ang;
    for (int r = 0; r < 3; ++r) {
        py::list row = py::cast<py::list>(lattice_ang[r]);
        if (row.size() != 3) {
            throw std::invalid_argument(
                "test_paw_side_brpre_metric_surface: lattice rows must have 3 entries");
        }
        for (int c = 0; c < 3; ++c) {
            R_ang[r][c] = py::cast<double>(row[c]);
        }
    }
    const auto lattice = materialdft::Lattice::from_angstrom(R_ang);

    py::object mix_grid_source =
        mix_grid_obj.is_none() ? py::make_tuple(5, 4, 6) : mix_grid_obj;
    py::sequence mix_grid_seq = py::cast<py::sequence>(mix_grid_source);
    if (mix_grid_seq.size() != 3) {
        throw std::invalid_argument(
            "test_paw_side_brpre_metric_surface: mix_grid must have 3 entries");
    }
    std::array<int, 3> mix_grid{};
    for (int i = 0; i < 3; ++i) {
        mix_grid[static_cast<std::size_t>(i)] = py::cast<int>(mix_grid_seq[i]);
    }

    const auto flat = materialdft::test_paw_side_brpre_metric_surface_values(
        lattice,
        ecut_ev * materialdft::EV_TO_HA,
        mix_grid,
        n_paw,
        bmix_ang_inv,
        metric_cap);
    if (flat.size() < 5) {
        throw std::runtime_error(
            "test_paw_side_brpre_metric_surface: unexpected diagnostic size");
    }
    const int ncharge = static_cast<int>(flat[0]);
    const int returned_n_paw = static_cast<int>(flat[1]);
    if (returned_n_paw != n_paw
        || static_cast<int>(flat.size()) != 5 + 3 * ncharge + n_paw) {
        throw std::runtime_error(
            "test_paw_side_brpre_metric_surface: unexpected diagnostic size");
    }

    py::dict result;
    result["status"] = "implemented";
    result["scope"] = "A.2 Kerker / PAW-side BRPRE metric";
    result["layout"] =
        "charge reciprocal coefficients in FFT half-grid order followed by "
        "compact PAW one-center variables";
    result["q0_bohr_inv"] = flat[2];
    result["metric_cap"] = flat[3];
    result["positive_g2_floor"] = flat[4];
    result["note"] =
        "Clean-room Kerker metric: nonzero reciprocal charge components use "
        "the inverse of the Thomas-Fermi screening preconditioner in the "
        "history inner product; the zero-frequency charge component and "
        "compact PAW-side variables use finite positive weights in the same "
        "mixing vector contract.";
    py::list charge_points;
    std::size_t offset = 5;
    for (int point = 0; point < ncharge; ++point) {
        py::dict item;
        item["point"] = point;
        item["g2_bohr_inv_sq"] = flat[offset++];
        item["preconditioner"] = flat[offset++];
        item["metric"] = flat[offset++];
        charge_points.append(item);
    }
    result["charge_points"] = charge_points;
    py::list paw_tail_metric;
    for (int i = 0; i < n_paw; ++i) {
        paw_tail_metric.append(flat[offset++]);
    }
    result["paw_tail_metric"] = paw_tail_metric;
    return result;
}

py::dict test_broyden_wc_policy_surface() {
    py::dict result;
    result["status"] = "implemented";
    result["scope"] = "A.1 Broyden runtime update";
    result["note"] = materialdft::test_broyden_wc_policy_surface_note();
    return result;
}

// ---------------------------------------------------------------------------
// test_eigensolver_davidson_vs_dense:
// Build a deterministic Hermitian matrix and compare Davidson vs dense LAPACK.
// ---------------------------------------------------------------------------
py::dict test_eigensolver_davidson_vs_dense(
    int n,
    int n_roots,
    int seed
) {
    py::dict result;
    const bool available = materialdft::lapack_available();
    result["available"] = available;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LAPACK=OFF at build time";
        return result;
    }
    if (n <= 1) {
        throw std::invalid_argument("test_eigensolver_davidson_vs_dense: n must be > 1");
    }
    if (n_roots <= 0 || n_roots > n) {
        n_roots = std::min(n, std::max(1, n / 4));
    }

    std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::vector<materialdft::Complex> h(static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int j = 0; j < n; ++j) {
        h[static_cast<std::size_t>(j + n * j)] = materialdft::Complex{gauss(rng), 0.0};
        for (int i = 0; i < j; ++i) {
            const materialdft::Complex hij{gauss(rng), gauss(rng)};
            h[static_cast<std::size_t>(i + n * j)] = hij;
            h[static_cast<std::size_t>(j + n * i)] = std::conj(hij);
        }
    }

    const auto dense = materialdft::diagonalize_hermitian_dense(h, n);

    materialdft::DavidsonOptions dopt;
    dopt.n_roots = n_roots;
    dopt.block_size = n_roots;
    dopt.max_outer_iter = 200;
    dopt.max_subspace = n;
    dopt.residual_tol = 1e-10;
    materialdft::DavidsonStats dstats;
    const auto davidson = materialdft::diagonalize_hermitian_davidson(h, n, dopt, &dstats);

    double max_abs_err = 0.0;
    py::list compared;
    for (int i = 0; i < n_roots; ++i) {
        const double eval_dense = dense.eigenvalues_ha[static_cast<std::size_t>(i)];
        const double eval_davidson = davidson.eigenvalues_ha[static_cast<std::size_t>(i)];
        const double abs_err = std::abs(eval_dense - eval_davidson);
        max_abs_err = std::max(max_abs_err, abs_err);
        py::dict item;
        item["i"] = i;
        item["dense"] = eval_dense;
        item["davidson"] = eval_davidson;
        item["abs_err"] = abs_err;
        compared.append(item);
    }

    result["n"] = n;
    result["n_roots"] = n_roots;
    result["seed"] = seed;
    result["converged"] = dstats.converged;
    result["outer_iterations"] = dstats.outer_iterations;
    result["converged_roots"] = dstats.converged_roots;
    result["final_subspace_dim"] = dstats.final_subspace_dim;
    result["max_residual_norm"] = dstats.max_residual_norm;
    result["max_abs_err"] = max_abs_err;
    result["passed"] = dstats.converged && (max_abs_err < 1e-9);
    result["compared"] = compared;
    return result;
}

// ---------------------------------------------------------------------------
// test_eigensolver_generalized_davidson_vs_dense:
// Build deterministic Hermitian H and positive-definite S, then compare
// generalized Davidson against the dense generalized reference.
// ---------------------------------------------------------------------------
py::dict test_eigensolver_generalized_davidson_vs_dense(
    int n,
    int n_roots,
    int seed
) {
    py::dict result;
    const bool available = materialdft::lapack_available();
    result["available"] = available;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LAPACK=OFF at build time";
        return result;
    }
    if (n <= 1) {
        throw std::invalid_argument(
            "test_eigensolver_generalized_davidson_vs_dense: n must be > 1");
    }
    if (n_roots <= 0 || n_roots > n) {
        n_roots = std::min(n, std::max(1, n / 4));
    }

    std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
    std::normal_distribution<double> gauss(0.0, 1.0);

    std::vector<materialdft::Complex> h(
        static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int j = 0; j < n; ++j) {
        h[static_cast<std::size_t>(j + n * j)] =
            materialdft::Complex{-2.0 + 0.15 * static_cast<double>(j) + 0.01 * gauss(rng), 0.0};
        for (int i = 0; i < j; ++i) {
            const materialdft::Complex hij{0.02 * gauss(rng), 0.02 * gauss(rng)};
            h[static_cast<std::size_t>(i + n * j)] = hij;
            h[static_cast<std::size_t>(j + n * i)] = std::conj(hij);
        }
    }

    std::vector<materialdft::Complex> b(
        static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            b[static_cast<std::size_t>(i + n * j)] =
                materialdft::Complex{0.03 * gauss(rng), 0.03 * gauss(rng)};
        }
    }

    std::vector<materialdft::Complex> s(
        static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            materialdft::Complex value = (i == j)
                ? materialdft::Complex{1.0, 0.0}
                : materialdft::Complex{0.0, 0.0};
            for (int k = 0; k < n; ++k) {
                value += b[static_cast<std::size_t>(i + n * k)]
                    * std::conj(b[static_cast<std::size_t>(j + n * k)]);
            }
            s[static_cast<std::size_t>(i + n * j)] = value;
        }
    }

    const auto dense = materialdft::diagonalize_hermitian_generalized_dense(h, s, n);

    materialdft::DavidsonOptions dopt;
    dopt.n_roots = n_roots;
    dopt.block_size = n_roots;
    dopt.max_outer_iter = 200;
    dopt.max_subspace = n;
    dopt.residual_tol = 1e-10;
    materialdft::DavidsonStats dstats;
    const auto davidson = materialdft::diagonalize_hermitian_generalized_davidson(
        h, s, n, dopt, &dstats);

    double max_abs_err = 0.0;
    py::list compared;
    for (int i = 0; i < n_roots; ++i) {
        const double eval_dense = dense.eigenvalues_ha[static_cast<std::size_t>(i)];
        const double eval_davidson = davidson.eigenvalues_ha[static_cast<std::size_t>(i)];
        const double abs_err = std::abs(eval_dense - eval_davidson);
        max_abs_err = std::max(max_abs_err, abs_err);
        py::dict item;
        item["i"] = i;
        item["dense"] = eval_dense;
        item["davidson"] = eval_davidson;
        item["abs_err"] = abs_err;
        compared.append(item);
    }

    double max_generalized_residual_norm = 0.0;
    double max_s_orthonormality_err = 0.0;
    for (int band = 0; band < n_roots; ++band) {
        const double lambda = davidson.eigenvalues_ha[static_cast<std::size_t>(band)];
        double rnorm_sq = 0.0;
        for (int i = 0; i < n; ++i) {
            materialdft::Complex hx{0.0, 0.0};
            materialdft::Complex sx{0.0, 0.0};
            for (int j = 0; j < n; ++j) {
                const auto xj =
                    davidson.eigenvectors_col_major[static_cast<std::size_t>(j + n * band)];
                hx += h[static_cast<std::size_t>(i + n * j)] * xj;
                sx += s[static_cast<std::size_t>(i + n * j)] * xj;
            }
            rnorm_sq += std::norm(hx - lambda * sx);
        }
        max_generalized_residual_norm =
            std::max(max_generalized_residual_norm, std::sqrt(rnorm_sq));

        for (int other = 0; other < n_roots; ++other) {
            materialdft::Complex overlap{0.0, 0.0};
            for (int i = 0; i < n; ++i) {
                materialdft::Complex sx_other{0.0, 0.0};
                for (int j = 0; j < n; ++j) {
                    const auto xj =
                        davidson.eigenvectors_col_major[static_cast<std::size_t>(j + n * other)];
                    sx_other += s[static_cast<std::size_t>(i + n * j)] * xj;
                }
                const auto xi =
                    davidson.eigenvectors_col_major[static_cast<std::size_t>(i + n * band)];
                overlap += std::conj(xi) * sx_other;
            }
            const materialdft::Complex expected = (band == other)
                ? materialdft::Complex{1.0, 0.0}
                : materialdft::Complex{0.0, 0.0};
            max_s_orthonormality_err =
                std::max(max_s_orthonormality_err, std::abs(overlap - expected));
        }
    }

    result["n"] = n;
    result["n_roots"] = n_roots;
    result["seed"] = seed;
    result["converged"] = dstats.converged;
    result["outer_iterations"] = dstats.outer_iterations;
    result["converged_roots"] = dstats.converged_roots;
    result["final_subspace_dim"] = dstats.final_subspace_dim;
    result["max_residual_norm"] = dstats.max_residual_norm;
    result["max_abs_err"] = max_abs_err;
    result["max_generalized_residual_norm"] = max_generalized_residual_norm;
    result["max_s_orthonormality_err"] = max_s_orthonormality_err;
    result["passed"] = dstats.converged
        && (max_abs_err < 1e-9)
        && (max_generalized_residual_norm < 1e-8)
        && (max_s_orthonormality_err < 1e-8);
    result["compared"] = compared;
    return result;
}

// ---------------------------------------------------------------------------
// test_matfree_generalized_davidson_vs_dense:
// Build deterministic matrix-free H and S operators for Hx=eSx and compare
// against the dense generalized reference.
// ---------------------------------------------------------------------------
py::dict test_matfree_generalized_davidson_vs_dense(
    int n,
    int n_roots,
    int seed
) {
    py::dict result;
    const bool available = materialdft::lapack_available();
    result["available"] = available;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LAPACK=OFF at build time";
        return result;
    }
    if (n <= 1) {
        throw std::invalid_argument(
            "test_matfree_generalized_davidson_vs_dense: n must be > 1");
    }
    if (n_roots <= 0 || n_roots > n) {
        n_roots = std::min(n, std::max(1, n / 4));
    }

    std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
    std::normal_distribution<double> gauss(0.0, 1.0);

    std::vector<materialdft::Complex> h(
        static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int j = 0; j < n; ++j) {
        h[static_cast<std::size_t>(j + n * j)] =
            materialdft::Complex{1.0 + 0.25 * static_cast<double>(j) + 0.01 * gauss(rng), 0.0};
        for (int i = 0; i < j; ++i) {
            const materialdft::Complex hij{0.02 * gauss(rng), 0.02 * gauss(rng)};
            h[static_cast<std::size_t>(i + n * j)] = hij;
            h[static_cast<std::size_t>(j + n * i)] = std::conj(hij);
        }
    }

    std::vector<materialdft::Complex> b(
        static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            b[static_cast<std::size_t>(i + n * j)] =
                materialdft::Complex{0.015 * gauss(rng), 0.015 * gauss(rng)};
        }
    }

    std::vector<materialdft::Complex> s(
        static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            materialdft::Complex value = (i == j)
                ? materialdft::Complex{1.0, 0.0}
                : materialdft::Complex{0.0, 0.0};
            for (int k = 0; k < n; ++k) {
                value += b[static_cast<std::size_t>(i + n * k)]
                    * std::conj(b[static_cast<std::size_t>(j + n * k)]);
            }
            s[static_cast<std::size_t>(i + n * j)] = value;
        }
    }

    const auto dense = materialdft::diagonalize_hermitian_generalized_dense(h, s, n);

    auto dense_op = [n](const std::vector<materialdft::Complex>& a,
                       const materialdft::Complex* X,
                       materialdft::Complex* AX,
                       int npw,
                       int nvec) {
        if (npw != n) {
            throw std::invalid_argument("test_matfree_generalized_davidson_vs_dense: n mismatch");
        }
        for (int v = 0; v < nvec; ++v) {
            for (int i = 0; i < npw; ++i) {
                materialdft::Complex sum{0.0, 0.0};
                for (int j = 0; j < npw; ++j) {
                    sum += a[static_cast<std::size_t>(i + npw * j)]
                        * X[static_cast<std::size_t>(j + npw * v)];
                }
                AX[static_cast<std::size_t>(i + npw * v)] = sum;
            }
        }
    };

    materialdft::HamiltonianOp h_op =
        [&](const materialdft::Complex* X, materialdft::Complex* HX, int npw, int nvec) {
            dense_op(h, X, HX, npw, nvec);
        };
    materialdft::HamiltonianOp s_op =
        [&](const materialdft::Complex* X, materialdft::Complex* SX, int npw, int nvec) {
            dense_op(s, X, SX, npw, nvec);
        };

    std::vector<double> kin_diag(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        kin_diag[static_cast<std::size_t>(i)] = std::real(h[static_cast<std::size_t>(i + n * i)]);
    }

    materialdft::MatFreeDavidsonOptions dopts;
    dopts.n_bands = n_roots;
    dopts.max_iter = 220;
    dopts.tol = 1e-10;
    dopts.max_subspace_factor = 4;
    dopts.dense_fallback_threshold = 0;

    const auto dav = materialdft::generalized_davidson_eigensolver(
        h_op, s_op, kin_diag, n, 100.0, dopts);

    double max_abs_err = 0.0;
    py::list compared;
    const int n_cmp = std::min(n_roots, static_cast<int>(dav.eigenvalues_ha.size()));
    for (int i = 0; i < n_cmp; ++i) {
        const double eval_dense = dense.eigenvalues_ha[static_cast<std::size_t>(i)];
        const double eval_dav = dav.eigenvalues_ha[static_cast<std::size_t>(i)];
        const double abs_err = std::abs(eval_dense - eval_dav);
        max_abs_err = std::max(max_abs_err, abs_err);
        py::dict item;
        item["i"] = i;
        item["dense"] = eval_dense;
        item["davidson"] = eval_dav;
        item["abs_err"] = abs_err;
        compared.append(item);
    }

    double max_generalized_residual_norm = 0.0;
    double max_s_orthonormality_err = 0.0;
    for (int band = 0; band < n_cmp; ++band) {
        const double lambda = dav.eigenvalues_ha[static_cast<std::size_t>(band)];
        double rnorm_sq = 0.0;
        for (int i = 0; i < n; ++i) {
            materialdft::Complex hx{0.0, 0.0};
            materialdft::Complex sx{0.0, 0.0};
            for (int j = 0; j < n; ++j) {
                const auto xj =
                    dav.eigenvectors_col_major[static_cast<std::size_t>(j + n * band)];
                hx += h[static_cast<std::size_t>(i + n * j)] * xj;
                sx += s[static_cast<std::size_t>(i + n * j)] * xj;
            }
            rnorm_sq += std::norm(hx - lambda * sx);
        }
        max_generalized_residual_norm =
            std::max(max_generalized_residual_norm, std::sqrt(rnorm_sq));

        for (int other = 0; other < n_cmp; ++other) {
            materialdft::Complex overlap{0.0, 0.0};
            for (int i = 0; i < n; ++i) {
                materialdft::Complex sx_other{0.0, 0.0};
                for (int j = 0; j < n; ++j) {
                    const auto xj =
                        dav.eigenvectors_col_major[static_cast<std::size_t>(j + n * other)];
                    sx_other += s[static_cast<std::size_t>(i + n * j)] * xj;
                }
                const auto xi =
                    dav.eigenvectors_col_major[static_cast<std::size_t>(i + n * band)];
                overlap += std::conj(xi) * sx_other;
            }
            const materialdft::Complex expected = (band == other)
                ? materialdft::Complex{1.0, 0.0}
                : materialdft::Complex{0.0, 0.0};
            max_s_orthonormality_err =
                std::max(max_s_orthonormality_err, std::abs(overlap - expected));
        }
    }

    result["n"] = n;
    result["n_roots"] = n_roots;
    result["seed"] = seed;
    result["converged"] = dav.converged;
    result["iterations"] = dav.iterations;
    result["n_matvec"] = dav.n_matvec;
    result["max_residual_norm"] = dav.max_residual_norm;
    result["max_abs_err"] = max_abs_err;
    result["max_generalized_residual_norm"] = max_generalized_residual_norm;
    result["max_s_orthonormality_err"] = max_s_orthonormality_err;
    result["method"] = dav.method;
    result["passed"] = dav.converged
        && (n_cmp == n_roots)
        && (max_abs_err < 1e-8)
        && (max_generalized_residual_norm < 1e-8)
        && (max_s_orthonormality_err < 1e-8);
    result["compared"] = compared;
    return result;
}

py::dict test_vasp_blocked_generalized_initial_subspace(
    int n,
    int n_roots,
    int seed
) {
    py::dict result;
    const bool available = materialdft::lapack_available();
    result["available"] = available;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LAPACK=OFF at build time";
        return result;
    }
    if (n <= 1) {
        throw std::invalid_argument(
            "test_vasp_blocked_generalized_initial_subspace: n must be > 1");
    }
    if (n_roots <= 0 || n_roots > n) {
        n_roots = std::min(n, std::max(1, n / 4));
    }

    std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
    std::normal_distribution<double> gauss(0.0, 1.0);

    std::vector<materialdft::Complex> b(
        static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            b[static_cast<std::size_t>(row + n * col)] =
                materialdft::Complex{0.04 * gauss(rng), 0.04 * gauss(rng)};
        }
    }

    std::vector<materialdft::Complex> s(
        static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            materialdft::Complex value = (row == col)
                ? materialdft::Complex{1.0, 0.0}
                : materialdft::Complex{0.0, 0.0};
            for (int k = 0; k < n; ++k) {
                value += b[static_cast<std::size_t>(row + n * k)]
                    * std::conj(b[static_cast<std::size_t>(col + n * k)]);
            }
            s[static_cast<std::size_t>(row + n * col)] = value;
        }
    }

    auto dense_op = [n](const std::vector<materialdft::Complex>& a,
                       const materialdft::Complex* X,
                       materialdft::Complex* AX,
                       int npw,
                       int nvec) {
        if (npw != n) {
            throw std::invalid_argument("test_vasp_blocked_generalized_initial_subspace: n mismatch");
        }
        for (int v = 0; v < nvec; ++v) {
            for (int row = 0; row < npw; ++row) {
                materialdft::Complex sum{0.0, 0.0};
                for (int col = 0; col < npw; ++col) {
                    sum += a[static_cast<std::size_t>(row + npw * col)]
                        * X[static_cast<std::size_t>(col + npw * v)];
                }
                AX[static_cast<std::size_t>(row + npw * v)] = sum;
            }
        }
    };

    materialdft::HamiltonianOp s_op =
        [&](const materialdft::Complex* X, materialdft::Complex* SX, int npw, int nvec) {
            dense_op(s, X, SX, npw, nvec);
        };

    std::vector<double> kin_diag(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        kin_diag[static_cast<std::size_t>(i)] = 0.5 + 0.2 * static_cast<double>(i);
    }

    std::vector<materialdft::Complex> x0(
        static_cast<std::size_t>(n) * n_roots, materialdft::Complex{0.0, 0.0});
    for (int band = 0; band < n_roots; ++band) {
        x0[static_cast<std::size_t>(band + n * band)] = materialdft::Complex{1.0, 0.0};
        x0[static_cast<std::size_t>(((band + 1) % n) + n * band)] +=
            materialdft::Complex{0.35, -0.15};
    }

    auto max_s_overlap_error = [&](const std::vector<materialdft::Complex>& vectors,
                                   int n_vec) {
        double max_err = 0.0;
        for (int col = 0; col < n_vec; ++col) {
            for (int row = 0; row < n_vec; ++row) {
                materialdft::Complex overlap{0.0, 0.0};
                for (int i = 0; i < n; ++i) {
                    materialdft::Complex s_col_i{0.0, 0.0};
                    for (int j = 0; j < n; ++j) {
                        s_col_i += s[static_cast<std::size_t>(i + n * j)]
                            * vectors[static_cast<std::size_t>(j + n * col)];
                    }
                    overlap += std::conj(vectors[static_cast<std::size_t>(i + n * row)])
                        * s_col_i;
                }
                const materialdft::Complex expected = (row == col)
                    ? materialdft::Complex{1.0, 0.0}
                    : materialdft::Complex{0.0, 0.0};
                max_err = std::max(max_err, std::abs(overlap - expected));
            }
        }
        return max_err;
    };

    std::vector<materialdft::Complex> generated_seed(
        static_cast<std::size_t>(n) * n_roots, materialdft::Complex{0.0, 0.0});
    for (int band = 0; band < n_roots; ++band) {
        generated_seed[static_cast<std::size_t>(band + n * band)] =
            materialdft::Complex{1.0, 0.0};
    }

    const auto supplied = materialdft::diagnose_generalized_initial_subspace_preparation(
        s_op, kin_diag, n, n_roots, false, x0);
    const auto generated = materialdft::diagnose_generalized_initial_subspace_preparation(
        s_op, kin_diag, n, n_roots, false);

    const double supplied_raw_err = max_s_overlap_error(x0, n_roots);
    const double generated_raw_err = max_s_overlap_error(generated_seed, n_roots);
    const double supplied_prepared_err = supplied.prepared_s_orthonormality_err;
    const double generated_prepared_err = generated.prepared_s_orthonormality_err;

    result["n"] = n;
    result["n_roots"] = n_roots;
    result["seed"] = seed;
    result["supplied_raw_s_orthonormality_err"] = supplied_raw_err;
    result["generated_raw_s_orthonormality_err"] = generated_raw_err;
    result["supplied_prepared_s_orthonormality_err"] = supplied_prepared_err;
    result["generated_prepared_s_orthonormality_err"] = generated_prepared_err;
    result["supplied_prepared_vector_count"] = supplied.n_vectors;
    result["generated_prepared_vector_count"] = generated.n_vectors;
    result["supplied_used_supplied_subspace"] = supplied.used_supplied_subspace;
    result["generated_used_supplied_subspace"] = generated.used_supplied_subspace;
    result["passed"] =
        supplied_raw_err > 1e-4
        && generated_raw_err > 1e-4
        && supplied_prepared_err < 1e-8
        && generated_prepared_err < 1e-8
        && supplied.n_vectors == n_roots
        && generated.n_vectors == n_roots
        && supplied.used_supplied_subspace
        && !generated.used_supplied_subspace;
    return result;
}

py::dict test_vasp_blocked_davidson_correction_vector_surface(int n) {
    py::dict result;
    result["available"] = true;
    if (n <= 0) {
        throw std::invalid_argument("test_vasp_blocked_davidson_correction_vector_surface: n must be positive");
    }

    std::vector<materialdft::Complex> h_col(static_cast<std::size_t>(n), materialdft::Complex{0.0, 0.0});
    std::vector<materialdft::Complex> s_col(static_cast<std::size_t>(n), materialdft::Complex{0.0, 0.0});
    std::vector<double> preconditioner(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        const double x = static_cast<double>(i + 1);
        h_col[static_cast<std::size_t>(i)] = materialdft::Complex{0.25 * x, -0.03 * x};
        s_col[static_cast<std::size_t>(i)] = materialdft::Complex{0.11 * x, 0.02 * x};
        preconditioner[static_cast<std::size_t>(i)] = 0.5 / (1.0 + 0.1 * x);
    }

    const double ritz_value_ha = 0.73;
    const auto diag = materialdft::diagnose_blocked_davidson_preconditioned_residual(
        h_col,
        s_col,
        preconditioner,
        ritz_value_ha,
        n);

    double expected_residual_norm_sq = 0.0;
    double expected_correction_norm_sq = 0.0;
    double max_residual_err = 0.0;
    double max_correction_err = 0.0;
    for (int i = 0; i < n; ++i) {
        const auto residual =
            h_col[static_cast<std::size_t>(i)] - ritz_value_ha * s_col[static_cast<std::size_t>(i)];
        const auto correction = preconditioner[static_cast<std::size_t>(i)] * residual;
        expected_residual_norm_sq += std::norm(residual);
        expected_correction_norm_sq += std::norm(correction);
        max_residual_err = std::max(
            max_residual_err,
            std::abs(diag.residual_col[static_cast<std::size_t>(i)] - residual));
        max_correction_err = std::max(
            max_correction_err,
            std::abs(diag.correction_col[static_cast<std::size_t>(i)] - correction));
    }

    const double expected_residual_norm = std::sqrt(expected_residual_norm_sq);
    const double expected_correction_norm = std::sqrt(expected_correction_norm_sq);

    result["n"] = n;
    result["ritz_value_ha"] = ritz_value_ha;
    result["residual_norm"] = diag.residual_norm;
    result["expected_residual_norm"] = expected_residual_norm;
    result["correction_norm"] = diag.correction_norm;
    result["expected_correction_norm"] = expected_correction_norm;
    result["max_residual_err"] = max_residual_err;
    result["max_correction_err"] = max_correction_err;
    result["passed"] =
        max_residual_err < 1e-14
        && max_correction_err < 1e-14
        && std::abs(diag.residual_norm - expected_residual_norm) < 1e-14
        && std::abs(diag.correction_norm - expected_correction_norm) < 1e-14;
    return result;
}

py::dict test_generalized_vasp_blocked_davidson_contract(
    int n,
    int n_roots,
    int block_size,
    int seed
) {
    py::dict result;
    const bool available = materialdft::lapack_available();
    result["available"] = available;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LAPACK=OFF at build time";
        return result;
    }
    if (n <= 1) {
        throw std::invalid_argument("test_generalized_vasp_blocked_davidson_contract: n must be > 1");
    }
    if (n_roots <= 0 || n_roots > n) {
        n_roots = std::min(n, std::max(1, n / 4));
    }
    block_size = std::min(n_roots, std::max(1, block_size));
    auto idx = [n](int row, int col) {
        return static_cast<std::size_t>(row + n * col);
    };

    std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
    std::normal_distribution<double> gauss(0.0, 1.0);

    std::vector<materialdft::Complex> h(static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int col = 0; col < n; ++col) {
        h[idx(col, col)] =
            materialdft::Complex{0.8 + 0.22 * static_cast<double>(col) + 0.01 * gauss(rng), 0.0};
        for (int row = 0; row < col; ++row) {
            const materialdft::Complex value{0.015 * gauss(rng), 0.015 * gauss(rng)};
            h[idx(row, col)] = value;
            h[idx(col, row)] = std::conj(value);
        }
    }

    std::vector<materialdft::Complex> b(static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            b[idx(row, col)] = materialdft::Complex{0.012 * gauss(rng), 0.012 * gauss(rng)};
        }
    }
    std::vector<materialdft::Complex> s(static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            materialdft::Complex value = (row == col)
                ? materialdft::Complex{1.0, 0.0}
                : materialdft::Complex{0.0, 0.0};
            for (int k = 0; k < n; ++k) {
                value += b[idx(row, k)] * std::conj(b[idx(col, k)]);
            }
            s[idx(row, col)] = value;
        }
    }

    auto dense_op = [n, idx](const std::vector<materialdft::Complex>& a,
                             const materialdft::Complex* x,
                             materialdft::Complex* ax,
                             int npw,
                             int nvec) {
        if (npw != n) {
            throw std::invalid_argument("test_generalized_vasp_blocked_davidson_contract: n mismatch");
        }
        for (int vec = 0; vec < nvec; ++vec) {
            for (int row = 0; row < npw; ++row) {
                materialdft::Complex sum{0.0, 0.0};
                for (int col = 0; col < npw; ++col) {
                    sum += a[idx(row, col)] * x[static_cast<std::size_t>(col + npw * vec)];
                }
                ax[static_cast<std::size_t>(row + npw * vec)] = sum;
            }
        }
    };
    materialdft::HamiltonianOp h_op =
        [&](const materialdft::Complex* x, materialdft::Complex* hx, int npw, int nvec) {
            dense_op(h, x, hx, npw, nvec);
        };
    materialdft::HamiltonianOp s_op =
        [&](const materialdft::Complex* x, materialdft::Complex* sx, int npw, int nvec) {
            dense_op(s, x, sx, npw, nvec);
        };

    std::vector<double> kin_diag(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        kin_diag[static_cast<std::size_t>(i)] = 0.8 + 0.22 * static_cast<double>(i);
    }

    materialdft::MatFreeDavidsonOptions opts;
    opts.n_bands = n_roots;
    opts.block_size = block_size;
    opts.max_iter = 6;
    opts.tol = 1.0e-11;
    opts.dense_fallback_threshold = 0;
    opts.use_fixed_block_shift = true;
    opts.perform_global_subspace_rotation = true;
    opts.use_vasp_like_stop = true;
    opts.eigenvalue_abs_break_ha = 1.0e-12;
    opts.eigenvalue_rel_break = 0.25;

    const auto dense = materialdft::diagonalize_hermitian_generalized_dense(h, s, n);
    const auto dav = materialdft::generalized_vasp_blocked_davidson_eigensolver(
        h_op, s_op, kin_diag, n, 100.0, opts, block_size);

    const int n_cmp = std::min(n_roots, static_cast<int>(dav.eigenvalues_ha.size()));
    double max_abs_err = 0.0;
    double max_generalized_residual_norm = 0.0;
    double max_s_orthonormality_err = 0.0;
    for (int band = 0; band < n_cmp; ++band) {
        max_abs_err = std::max(
            max_abs_err,
            std::abs(dav.eigenvalues_ha[static_cast<std::size_t>(band)]
                - dense.eigenvalues_ha[static_cast<std::size_t>(band)]));
        const double lambda = dav.eigenvalues_ha[static_cast<std::size_t>(band)];
        double rnorm_sq = 0.0;
        for (int row = 0; row < n; ++row) {
            materialdft::Complex hx{0.0, 0.0};
            materialdft::Complex sx{0.0, 0.0};
            for (int col = 0; col < n; ++col) {
                const auto x_col = dav.eigenvectors_col_major[static_cast<std::size_t>(col + n * band)];
                hx += h[idx(row, col)] * x_col;
                sx += s[idx(row, col)] * x_col;
            }
            rnorm_sq += std::norm(hx - lambda * sx);
        }
        max_generalized_residual_norm =
            std::max(max_generalized_residual_norm, std::sqrt(rnorm_sq));

        for (int other = 0; other < n_cmp; ++other) {
            materialdft::Complex overlap{0.0, 0.0};
            for (int row = 0; row < n; ++row) {
                materialdft::Complex sx_other{0.0, 0.0};
                for (int col = 0; col < n; ++col) {
                    const auto x_col = dav.eigenvectors_col_major[static_cast<std::size_t>(col + n * other)];
                    sx_other += s[idx(row, col)] * x_col;
                }
                overlap += std::conj(dav.eigenvectors_col_major[static_cast<std::size_t>(row + n * band)])
                    * sx_other;
            }
            const materialdft::Complex expected = (band == other)
                ? materialdft::Complex{1.0, 0.0}
                : materialdft::Complex{0.0, 0.0};
            max_s_orthonormality_err =
                std::max(max_s_orthonormality_err, std::abs(overlap - expected));
        }
    }

    result["n"] = n;
    result["n_roots"] = n_roots;
    result["block_size"] = block_size;
    result["method"] = dav.method;
    result["stop_reason"] = dav.stop_reason;
    result["iterations"] = dav.iterations;
    result["n_matvec"] = dav.n_matvec;
    result["n_eigen_minimizations"] = dav.n_eigen_minimizations;
    result["max_abs_err"] = max_abs_err;
    result["max_generalized_residual_norm"] = max_generalized_residual_norm;
    result["max_s_orthonormality_err"] = max_s_orthonormality_err;
    result["passed"] = (n_cmp == n_roots)
        && (max_s_orthonormality_err < 1.0e-9)
        && (max_generalized_residual_norm < 1.0e-2)
        && (max_abs_err < 1.0e-4);
    return result;
}

// ---------------------------------------------------------------------------
// test_scf_gamma_hartree:
// Minimal Gamma-only SCF with external constant potential + Hartree response.
// ---------------------------------------------------------------------------
py::dict test_matfree_davidson_vs_dense(
    int n,
    int n_roots,
    int seed,
    bool use_vasp_like_stop,
    int max_iter,
    double eigenvalue_abs_break_ha,
    double eigenvalue_rel_break
) {
    py::dict result;
    const bool available = materialdft::lapack_available();
    result["available"] = available;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LAPACK=OFF at build time";
        return result;
    }
    if (n <= 1) {
        throw std::invalid_argument("test_matfree_davidson_vs_dense: n must be > 1");
    }
    if (n_roots <= 0 || n_roots > n) {
        n_roots = std::min(n, std::max(1, n / 4));
    }

    std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
    std::normal_distribution<double> gauss(0.0, 1.0);

    // Build random Hermitian matrix with diagonal dominance
    std::vector<materialdft::Complex> h(static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int j = 0; j < n; ++j) {
        // Diagonal: make it positive and increasing to simulate kinetic-like structure
        h[static_cast<std::size_t>(j + n * j)] = materialdft::Complex{
            static_cast<double>(j) + 1.0 + 0.1 * gauss(rng), 0.0};
        for (int i = 0; i < j; ++i) {
            const materialdft::Complex hij{0.1 * gauss(rng), 0.1 * gauss(rng)};
            h[static_cast<std::size_t>(i + n * j)] = hij;
            h[static_cast<std::size_t>(j + n * i)] = std::conj(hij);
        }
    }

    // Dense reference
    const auto dense = materialdft::diagonalize_hermitian_dense(h, n);

    // Build matrix-free operator
    materialdft::HamiltonianOp h_op = [&](const materialdft::Complex* X, materialdft::Complex* HX, int npw, int nvec) {
        for (int v = 0; v < nvec; ++v) {
            for (int i = 0; i < npw; ++i) {
                materialdft::Complex sum{0.0, 0.0};
                for (int j = 0; j < npw; ++j) {
                    sum += h[static_cast<std::size_t>(i + npw * j)] * X[j + npw * v];
                }
                HX[i + npw * v] = sum;
            }
        }
    };

    // Kinetic diagonal (use real part of diagonal)
    std::vector<double> kin_diag(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        kin_diag[static_cast<std::size_t>(i)] = std::real(h[static_cast<std::size_t>(i + n * i)]);
    }

    materialdft::MatFreeDavidsonOptions dopts;
    dopts.n_bands = n_roots;
    dopts.max_iter = max_iter;
    dopts.tol = 1e-10;
    dopts.max_subspace_factor = 3;
    dopts.dense_fallback_threshold = 0;  // Force iterative path
    dopts.use_vasp_like_stop = use_vasp_like_stop;
    dopts.eigenvalue_abs_break_ha = eigenvalue_abs_break_ha;
    dopts.eigenvalue_rel_break = eigenvalue_rel_break;

    const auto dav = materialdft::davidson_eigensolver(h_op, kin_diag, n, 100.0, dopts);

    double max_abs_err = 0.0;
    py::list compared;
    const int n_cmp = std::min(n_roots, static_cast<int>(dav.eigenvalues_ha.size()));
    for (int i = 0; i < n_cmp; ++i) {
        const double eval_dense = dense.eigenvalues_ha[static_cast<std::size_t>(i)];
        const double eval_dav = dav.eigenvalues_ha[static_cast<std::size_t>(i)];
        const double abs_err = std::abs(eval_dense - eval_dav);
        max_abs_err = std::max(max_abs_err, abs_err);
        py::dict item;
        item["i"] = i;
        item["dense"] = eval_dense;
        item["davidson"] = eval_dav;
        item["abs_err"] = abs_err;
        compared.append(item);
    }

    result["n"] = n;
    result["n_roots"] = n_roots;
    result["seed"] = seed;
    result["converged"] = dav.converged;
    result["iterations"] = dav.iterations;
    result["n_matvec"] = dav.n_matvec;
    result["max_residual_norm"] = dav.max_residual_norm;
    result["max_eigenvalue_change_ha"] = dav.max_eigenvalue_change_ha;
    result["max_abs_err"] = max_abs_err;
    result["method"] = dav.method;
    result["stop_reason"] = dav.stop_reason;
    result["passed"] = dav.converged && (max_abs_err < 1e-9);
    result["compared"] = compared;
    return result;
}

// ---------------------------------------------------------------------------
// test_matfree_rmm_diis_vs_dense:
// Build a random Hermitian matrix, compare matrix-free RMM-DIIS with dense LAPACK.
// ---------------------------------------------------------------------------
py::dict test_matfree_rmm_diis_vs_dense(
    int n,
    int n_roots,
    int seed
) {
    py::dict result;
    const bool available = materialdft::lapack_available();
    result["available"] = available;
    if (!available) {
        result["reason"] = "MaterialDFT_USE_LAPACK=OFF at build time";
        return result;
    }
    if (n <= 1) {
        throw std::invalid_argument("test_matfree_rmm_diis_vs_dense: n must be > 1");
    }
    if (n_roots <= 0 || n_roots > n) {
        n_roots = std::min(n, std::max(1, n / 4));
    }

    std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
    std::normal_distribution<double> gauss(0.0, 1.0);

    std::vector<materialdft::Complex> h(static_cast<std::size_t>(n * n), materialdft::Complex{0.0, 0.0});
    for (int j = 0; j < n; ++j) {
        h[static_cast<std::size_t>(j + n * j)] = materialdft::Complex{
            static_cast<double>(j) + 1.0 + 0.1 * gauss(rng), 0.0};
        for (int i = 0; i < j; ++i) {
            const materialdft::Complex hij{0.1 * gauss(rng), 0.1 * gauss(rng)};
            h[static_cast<std::size_t>(i + n * j)] = hij;
            h[static_cast<std::size_t>(j + n * i)] = std::conj(hij);
        }
    }

    const auto dense = materialdft::diagonalize_hermitian_dense(h, n);

    materialdft::HamiltonianOp h_op = [&](const materialdft::Complex* X, materialdft::Complex* HX, int npw, int nvec) {
        for (int v = 0; v < nvec; ++v) {
            for (int i = 0; i < npw; ++i) {
                materialdft::Complex sum{0.0, 0.0};
                for (int j = 0; j < npw; ++j) {
                    sum += h[static_cast<std::size_t>(i + npw * j)] * X[j + npw * v];
                }
                HX[i + npw * v] = sum;
            }
        }
    };

    std::vector<double> kin_diag(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        kin_diag[static_cast<std::size_t>(i)] = std::real(h[static_cast<std::size_t>(i + n * i)]);
    }

    materialdft::MatFreeRmmDiisOptions ropts;
    ropts.n_bands = n_roots;
    ropts.max_iter = 200;
    ropts.tol = 1e-10;
    ropts.diis_history = 5;
    ropts.dense_fallback_threshold = 0;  // Force iterative path

    const auto rmm = materialdft::rmm_diis_eigensolver(h_op, kin_diag, n, 100.0, ropts);

    double max_abs_err = 0.0;
    py::list compared;
    const int n_cmp = std::min(n_roots, static_cast<int>(rmm.eigenvalues_ha.size()));
    for (int i = 0; i < n_cmp; ++i) {
        const double eval_dense = dense.eigenvalues_ha[static_cast<std::size_t>(i)];
        const double eval_rmm = rmm.eigenvalues_ha[static_cast<std::size_t>(i)];
        const double abs_err = std::abs(eval_dense - eval_rmm);
        max_abs_err = std::max(max_abs_err, abs_err);
        py::dict item;
        item["i"] = i;
        item["dense"] = eval_dense;
        item["rmm_diis"] = eval_rmm;
        item["abs_err"] = abs_err;
        compared.append(item);
    }

    result["n"] = n;
    result["n_roots"] = n_roots;
    result["seed"] = seed;
    result["converged"] = rmm.converged;
    result["iterations"] = rmm.iterations;
    result["n_matvec"] = rmm.n_matvec;
    result["max_residual_norm"] = rmm.max_residual_norm;
    result["max_abs_err"] = max_abs_err;
    result["method"] = rmm.method;
    result["passed"] = rmm.converged && (max_abs_err < 1e-8);
    result["compared"] = compared;
    return result;
}
