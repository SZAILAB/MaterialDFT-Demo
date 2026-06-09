#include "rmmdiis.h"

#include "eigensolver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace materialdft {
namespace {

constexpr double kOrthoEps = 1e-14;

int orthonormalize_columns(Complex* buf, int n_pw, int n_col) {
    int n_good = 0;
    for (int j = 0; j < n_col; ++j) {
        Complex* col_j = buf + static_cast<std::ptrdiff_t>(j) * n_pw;

        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < n_good; ++k) {
                const Complex* col_k = buf + static_cast<std::ptrdiff_t>(k) * n_pw;
                Complex dot{0.0, 0.0};
                for (int i = 0; i < n_pw; ++i) {
                    dot += std::conj(col_k[i]) * col_j[i];
                }
                for (int i = 0; i < n_pw; ++i) {
                    col_j[i] -= dot * col_k[i];
                }
            }
        }

        double nrm = 0.0;
        for (int i = 0; i < n_pw; ++i) {
            nrm += std::norm(col_j[i]);
        }
        nrm = std::sqrt(nrm);
        if (nrm < kOrthoEps) {
            continue;
        }
        const double inv_nrm = 1.0 / nrm;
        for (int i = 0; i < n_pw; ++i) {
            col_j[i] *= inv_nrm;
        }

        if (j != n_good) {
            Complex* col_good = buf + static_cast<std::ptrdiff_t>(n_good) * n_pw;
            for (int i = 0; i < n_pw; ++i) {
                std::swap(col_good[i], col_j[i]);
            }
        }
        ++n_good;
    }
    return n_good;
}

Complex dot_conj_raw(const Complex* a, const Complex* b, int n) {
    Complex out{0.0, 0.0};
    for (int i = 0; i < n; ++i) {
        out += std::conj(a[i]) * b[i];
    }
    return out;
}

double norm_raw(const Complex* x, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += std::norm(x[i]);
    }
    return std::sqrt(sum);
}

void gemm_n_n(
    const Complex* A, int n_pw, int m,
    const Complex* B, int p,
    Complex* C
) {
    for (int j = 0; j < p; ++j) {
        Complex* c_j = C + static_cast<std::ptrdiff_t>(j) * n_pw;
        for (int i = 0; i < n_pw; ++i) {
            c_j[i] = Complex{0.0, 0.0};
        }
        for (int k = 0; k < m; ++k) {
            const Complex bkj = B[static_cast<std::size_t>(k + m * j)];
            const Complex* a_k = A + static_cast<std::ptrdiff_t>(k) * n_pw;
            for (int i = 0; i < n_pw; ++i) {
                c_j[i] += a_k[i] * bkj;
            }
        }
    }
}

std::vector<Complex> gemm_ct_n(
    const Complex* V, int m1,
    const Complex* W, int m2,
    int n_pw
) {
    std::vector<Complex> out(static_cast<std::size_t>(m1 * m2), Complex{0.0, 0.0});
    for (int j = 0; j < m2; ++j) {
        const Complex* w_j = W + static_cast<std::ptrdiff_t>(j) * n_pw;
        for (int i = 0; i < m1; ++i) {
            const Complex* v_i = V + static_cast<std::ptrdiff_t>(i) * n_pw;
            out[static_cast<std::size_t>(i + m1 * j)] = dot_conj_raw(v_i, w_j, n_pw);
        }
    }
    return out;
}

std::vector<double> diis_coefficients(
    const std::vector<std::vector<Complex>>& residual_history
) {
    const int m = static_cast<int>(residual_history.size());
    std::vector<double> fallback(static_cast<std::size_t>(m), 0.0);
    if (m <= 0) {
        return fallback;
    }
    fallback[static_cast<std::size_t>(m - 1)] = 1.0;
    if (m == 1) {
        return fallback;
    }

    const int n = m + 1;
    std::vector<std::vector<double>> A(static_cast<std::size_t>(n), std::vector<double>(static_cast<std::size_t>(n), 0.0));
    std::vector<double> b(static_cast<std::size_t>(n), 0.0);

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            if (residual_history[static_cast<std::size_t>(i)].size()
                != residual_history[static_cast<std::size_t>(j)].size()) {
                return fallback;
            }
            const Complex dot = dot_conj_raw(
                residual_history[static_cast<std::size_t>(i)].data(),
                residual_history[static_cast<std::size_t>(j)].data(),
                static_cast<int>(residual_history[static_cast<std::size_t>(i)].size())
            );
            A[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = std::real(dot);
        }
        A[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] += 1e-14;
        A[static_cast<std::size_t>(i)][static_cast<std::size_t>(m)] = 1.0;
        A[static_cast<std::size_t>(m)][static_cast<std::size_t>(i)] = 1.0;
    }
    b[static_cast<std::size_t>(m)] = 1.0;

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double pivot_abs = std::abs(A[static_cast<std::size_t>(pivot)][static_cast<std::size_t>(col)]);
        for (int row = col + 1; row < n; ++row) {
            const double cand = std::abs(A[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)]);
            if (cand > pivot_abs) {
                pivot_abs = cand;
                pivot = row;
            }
        }
        if (pivot_abs < 1e-16) {
            return fallback;
        }
        if (pivot != col) {
            std::swap(A[static_cast<std::size_t>(pivot)], A[static_cast<std::size_t>(col)]);
            std::swap(b[static_cast<std::size_t>(pivot)], b[static_cast<std::size_t>(col)]);
        }

        const double diag = A[static_cast<std::size_t>(col)][static_cast<std::size_t>(col)];
        for (int j = col; j < n; ++j) {
            A[static_cast<std::size_t>(col)][static_cast<std::size_t>(j)] /= diag;
        }
        b[static_cast<std::size_t>(col)] /= diag;

        for (int row = 0; row < n; ++row) {
            if (row == col) {
                continue;
            }
            const double f = A[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)];
            if (std::abs(f) < 1e-18) {
                continue;
            }
            for (int j = col; j < n; ++j) {
                A[static_cast<std::size_t>(row)][static_cast<std::size_t>(j)] -=
                    f * A[static_cast<std::size_t>(col)][static_cast<std::size_t>(j)];
            }
            b[static_cast<std::size_t>(row)] -= f * b[static_cast<std::size_t>(col)];
        }
    }

    std::vector<double> c(static_cast<std::size_t>(m), 0.0);
    double sum_c = 0.0;
    for (int i = 0; i < m; ++i) {
        c[static_cast<std::size_t>(i)] = b[static_cast<std::size_t>(i)];
        sum_c += c[static_cast<std::size_t>(i)];
    }
    if (!std::isfinite(sum_c) || std::abs(sum_c) < 1e-12) {
        return fallback;
    }
    for (double& ci : c) {
        ci /= sum_c;
    }
    return c;
}

MatFreeRmmDiisResult dense_fallback(
    const HamiltonianOp& h_op,
    int n_pw,
    int n_bands
) {
    std::vector<Complex> H(static_cast<std::size_t>(n_pw) * n_pw, Complex{0.0, 0.0});
    std::vector<Complex> e_j(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0});
    std::vector<Complex> h_col(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0});
    for (int j = 0; j < n_pw; ++j) {
        std::fill(e_j.begin(), e_j.end(), Complex{0.0, 0.0});
        e_j[static_cast<std::size_t>(j)] = Complex{1.0, 0.0};
        h_op(e_j.data(), h_col.data(), n_pw, 1);
        for (int i = 0; i < n_pw; ++i) {
            H[static_cast<std::size_t>(i + n_pw * j)] = h_col[static_cast<std::size_t>(i)];
        }
    }
    const auto eig = diagonalize_hermitian_dense(H, n_pw);

    MatFreeRmmDiisResult out;
    out.n_pw = n_pw;
    out.n_bands = n_bands;
    out.converged = true;
    out.iterations = 0;
    out.n_matvec = n_pw;
    out.max_residual_norm = 0.0;
    out.method = "dense_fallback";
    out.eigenvalues_ha.assign(eig.eigenvalues_ha.begin(), eig.eigenvalues_ha.begin() + n_bands);
    out.eigenvectors_col_major.resize(static_cast<std::size_t>(n_pw) * n_bands);
    for (int j = 0; j < n_bands; ++j) {
        for (int i = 0; i < n_pw; ++i) {
            out.eigenvectors_col_major[static_cast<std::size_t>(i + n_pw * j)] =
                eig.eigenvectors_col_major[static_cast<std::size_t>(i + n_pw * j)];
        }
    }
    return out;
}

} // namespace

MatFreeRmmDiisResult rmm_diis_eigensolver(
    const HamiltonianOp& h_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeRmmDiisOptions& opts,
    const std::vector<Complex>& X0
) {
    if (n_pw <= 0) {
        throw std::invalid_argument("rmm_diis_eigensolver: n_pw must be positive");
    }
    if (static_cast<int>(kinetic_diag.size()) != n_pw) {
        throw std::invalid_argument("rmm_diis_eigensolver: kinetic_diag size must match n_pw");
    }
    const int n_bands = (opts.n_bands > 0) ? std::min(opts.n_bands, n_pw) : n_pw;
    if (n_bands <= 0) {
        throw std::invalid_argument("rmm_diis_eigensolver: n_bands must be positive");
    }
    if (opts.diis_history <= 0) {
        throw std::invalid_argument("rmm_diis_eigensolver: diis_history must be positive");
    }

    if (n_pw <= opts.dense_fallback_threshold) {
        return dense_fallback(h_op, n_pw, n_bands);
    }

    std::vector<int> sorted_idx(static_cast<std::size_t>(n_pw), 0);
    std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
    std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int a, int b) {
        return kinetic_diag[static_cast<std::size_t>(a)] < kinetic_diag[static_cast<std::size_t>(b)];
    });

    std::vector<Complex> X(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
    if (!X0.empty() && static_cast<int>(X0.size()) == n_pw * n_bands) {
        X = X0;
    } else {
        for (int j = 0; j < n_bands; ++j) {
            X[static_cast<std::size_t>(sorted_idx[static_cast<std::size_t>(j)] + n_pw * j)] = Complex{1.0, 0.0};
        }
    }
    int rank = orthonormalize_columns(X.data(), n_pw, n_bands);
    if (rank < n_bands) {
        throw std::runtime_error("rmm_diis_eigensolver: could not form enough initial vectors");
    }

    std::vector<Complex> HX(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
    std::vector<Complex> R(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
    std::vector<double> theta(static_cast<std::size_t>(n_bands), 0.0);
    std::vector<double> last_theta = theta;

    std::vector<std::vector<std::vector<Complex>>> x_history(static_cast<std::size_t>(n_bands));
    std::vector<std::vector<std::vector<Complex>>> r_history(static_cast<std::size_t>(n_bands));

    int n_matvec = 0;
    MatFreeRmmDiisResult result;
    result.n_pw = n_pw;
    result.n_bands = n_bands;
    result.method = "rmm_diis";

    for (int iter = 1; iter <= opts.max_iter; ++iter) {
        h_op(X.data(), HX.data(), n_pw, n_bands);
        n_matvec += n_bands;

        auto H_sub = gemm_ct_n(X.data(), n_bands, HX.data(), n_bands, n_pw);
        auto rr_sub = diagonalize_hermitian_dense(H_sub, n_bands);

        std::vector<Complex> X_rot(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        std::vector<Complex> HX_rot(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        gemm_n_n(X.data(), n_pw, n_bands, rr_sub.eigenvectors_col_major.data(), n_bands, X_rot.data());
        gemm_n_n(HX.data(), n_pw, n_bands, rr_sub.eigenvectors_col_major.data(), n_bands, HX_rot.data());
        X.swap(X_rot);
        HX.swap(HX_rot);

        double max_rnorm = 0.0;
        int n_converged = 0;
        for (int j = 0; j < n_bands; ++j) {
            const double eval = rr_sub.eigenvalues_ha[static_cast<std::size_t>(j)];
            theta[static_cast<std::size_t>(j)] = eval;
            for (int i = 0; i < n_pw; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i + n_pw * j);
                R[idx] = HX[idx] - eval * X[idx];
            }
            const double rnorm = norm_raw(R.data() + static_cast<std::ptrdiff_t>(n_pw) * j, n_pw);
            max_rnorm = std::max(max_rnorm, rnorm);
            if (rnorm < opts.tol) {
                ++n_converged;
            }
        }

        result.iterations = iter;
        result.n_matvec = n_matvec;
        result.max_residual_norm = max_rnorm;
        last_theta = theta;

        if (n_converged == n_bands) {
            result.converged = true;
            result.eigenvalues_ha = theta;
            result.eigenvectors_col_major = X;
            return result;
        }

        std::vector<int> active_bands;
        std::vector<Complex> Z(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        int n_active = 0;
        for (int j = 0; j < n_bands; ++j) {
            const Complex* r_j = R.data() + static_cast<std::ptrdiff_t>(n_pw) * j;
            const double rnorm = norm_raw(r_j, n_pw);
            if (rnorm < opts.tol) {
                continue;
            }

            double mean_kin = 0.0;
            const Complex* x_j = X.data() + static_cast<std::ptrdiff_t>(n_pw) * j;
            for (int i = 0; i < n_pw; ++i) {
                mean_kin += std::norm(x_j[i]) * kinetic_diag[static_cast<std::size_t>(i)];
            }

            Complex* z_j = Z.data() + static_cast<std::ptrdiff_t>(n_pw) * n_active;
            if (mean_kin > 1e-10) {
                for (int i = 0; i < n_pw; ++i) {
                    const double t_i = kinetic_diag[static_cast<std::size_t>(i)];
                    const double p = mean_kin / (mean_kin + t_i);
                    z_j[i] = p * r_j[i];
                }
            } else {
                const double ecut_ref = std::max(1e-10, ecut_ha);
                for (int i = 0; i < n_pw; ++i) {
                    const double t_i = kinetic_diag[static_cast<std::size_t>(i)];
                    const double p = 1.0 / std::max(1.0, t_i / (1.5 * ecut_ref));
                    z_j[i] = p * r_j[i];
                }
            }

            for (int k = 0; k < n_bands; ++k) {
                const Complex* x_k = X.data() + static_cast<std::ptrdiff_t>(n_pw) * k;
                const Complex proj = dot_conj_raw(x_k, z_j, n_pw);
                for (int i = 0; i < n_pw; ++i) {
                    z_j[i] -= proj * x_k[i];
                }
            }
            for (int k = 0; k < n_active; ++k) {
                const Complex* z_k = Z.data() + static_cast<std::ptrdiff_t>(n_pw) * k;
                const Complex proj = dot_conj_raw(z_k, z_j, n_pw);
                for (int i = 0; i < n_pw; ++i) {
                    z_j[i] -= proj * z_k[i];
                }
            }
            const double znorm = norm_raw(z_j, n_pw);
            if (znorm < kOrthoEps) {
                continue;
            }
            const double inv = 1.0 / znorm;
            for (int i = 0; i < n_pw; ++i) {
                z_j[i] *= inv;
            }

            active_bands.push_back(j);
            ++n_active;
        }

        if (n_active == 0) {
            continue;
        }

        std::vector<Complex> HZ(static_cast<std::size_t>(n_pw) * n_active, Complex{0.0, 0.0});
        h_op(Z.data(), HZ.data(), n_pw, n_active);
        n_matvec += n_active;

        std::vector<Complex> X_trial = X;
        for (int a = 0; a < n_active; ++a) {
            const int j = active_bands[static_cast<std::size_t>(a)];
            const Complex* x_j = X.data() + static_cast<std::ptrdiff_t>(n_pw) * j;
            const Complex* hx_j = HX.data() + static_cast<std::ptrdiff_t>(n_pw) * j;
            const Complex* z_j = Z.data() + static_cast<std::ptrdiff_t>(n_pw) * a;
            const Complex* hz_j = HZ.data() + static_cast<std::ptrdiff_t>(n_pw) * a;

            const double h11 = std::real(dot_conj_raw(x_j, hx_j, n_pw));
            const Complex h12 = dot_conj_raw(x_j, hz_j, n_pw);
            const double h22 = std::real(dot_conj_raw(z_j, hz_j, n_pw));
            std::vector<Complex> h2{
                Complex{h11, 0.0},
                std::conj(h12),
                h12,
                Complex{h22, 0.0},
            };
            const auto rr2 = diagonalize_hermitian_dense(h2, 2);
            const Complex c0 = rr2.eigenvectors_col_major[0];
            const Complex c1 = rr2.eigenvectors_col_major[1];

            Complex* x_t = X_trial.data() + static_cast<std::ptrdiff_t>(n_pw) * j;
            for (int i = 0; i < n_pw; ++i) {
                x_t[i] = c0 * x_j[i] + c1 * z_j[i];
            }
        }

        rank = orthonormalize_columns(X_trial.data(), n_pw, n_bands);
        if (rank < n_bands) {
            X_trial = X;
            rank = orthonormalize_columns(X_trial.data(), n_pw, n_bands);
            if (rank < n_bands) {
                throw std::runtime_error("rmm_diis_eigensolver: rank collapse after trial update");
            }
        }

        std::vector<Complex> HX_trial(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        h_op(X_trial.data(), HX_trial.data(), n_pw, n_bands);
        n_matvec += n_bands;

        std::vector<Complex> X_next(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        for (int j = 0; j < n_bands; ++j) {
            const Complex* x_t = X_trial.data() + static_cast<std::ptrdiff_t>(n_pw) * j;
            const Complex* hx_t = HX_trial.data() + static_cast<std::ptrdiff_t>(n_pw) * j;
            const double eps_t = std::real(dot_conj_raw(x_t, hx_t, n_pw));

            std::vector<Complex> r_t(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0});
            for (int i = 0; i < n_pw; ++i) {
                r_t[static_cast<std::size_t>(i)] = hx_t[i] - eps_t * x_t[i];
            }

            auto& x_hist = x_history[static_cast<std::size_t>(j)];
            auto& r_hist = r_history[static_cast<std::size_t>(j)];
            x_hist.emplace_back(x_t, x_t + n_pw);
            r_hist.push_back(r_t);
            if (static_cast<int>(x_hist.size()) > opts.diis_history) {
                x_hist.erase(x_hist.begin());
                r_hist.erase(r_hist.begin());
            }

            std::vector<double> coeff(static_cast<std::size_t>(x_hist.size()), 0.0);
            if (x_hist.size() >= 2) {
                coeff = diis_coefficients(r_hist);
            } else {
                coeff.back() = 1.0;
            }

            Complex* x_n = X_next.data() + static_cast<std::ptrdiff_t>(n_pw) * j;
            for (std::size_t h = 0; h < x_hist.size(); ++h) {
                const double c = coeff[h];
                const auto& xh = x_hist[h];
                for (int i = 0; i < n_pw; ++i) {
                    x_n[i] += c * xh[static_cast<std::size_t>(i)];
                }
            }
        }

        rank = orthonormalize_columns(X_next.data(), n_pw, n_bands);
        if (rank < n_bands) {
            X = X_trial;
        } else {
            X = std::move(X_next);
        }
    }

    // Robustness polish: when pure RMM-DIIS stalls, continue from the latest
    // RMM basis with Davidson to guarantee stable SCF behavior.
    MatFreeDavidsonOptions dopts;
    dopts.n_bands = n_bands;
    dopts.max_iter = std::max(240, opts.max_iter * 2);
    dopts.tol = std::max(1e-8, opts.tol);
    dopts.max_subspace_factor = 8;
    dopts.dense_fallback_threshold = opts.dense_fallback_threshold;
    const auto dav = davidson_eigensolver(h_op, kinetic_diag, n_pw, ecut_ha, dopts, X);

    if (dav.converged || dav.method == "dense_fallback") {
        result.converged = dav.converged;
        result.eigenvalues_ha = dav.eigenvalues_ha;
        result.eigenvectors_col_major = dav.eigenvectors_col_major;
        result.iterations = opts.max_iter + dav.iterations;
        result.n_matvec = n_matvec + dav.n_matvec;
        result.max_residual_norm = dav.max_residual_norm;
        result.method = (dav.method == "dense_fallback")
            ? "dense_fallback"
            : "rmm_diis_davidson_fallback";
        return result;
    }

    h_op(X.data(), HX.data(), n_pw, n_bands);
    n_matvec += n_bands;
    last_theta.assign(static_cast<std::size_t>(n_bands), 0.0);
    double max_rnorm = 0.0;
    for (int j = 0; j < n_bands; ++j) {
        const Complex* x_j = X.data() + static_cast<std::ptrdiff_t>(n_pw) * j;
        const Complex* hx_j = HX.data() + static_cast<std::ptrdiff_t>(n_pw) * j;
        const double eps = std::real(dot_conj_raw(x_j, hx_j, n_pw));
        last_theta[static_cast<std::size_t>(j)] = eps;
        double rnorm_sq = 0.0;
        for (int i = 0; i < n_pw; ++i) {
            const Complex ri = hx_j[i] - eps * x_j[i];
            rnorm_sq += std::norm(ri);
        }
        max_rnorm = std::max(max_rnorm, std::sqrt(rnorm_sq));
    }

    result.converged = false;
    result.eigenvalues_ha = std::move(last_theta);
    result.eigenvectors_col_major = std::move(X);
    result.iterations = opts.max_iter;
    result.n_matvec = n_matvec;
    result.max_residual_norm = max_rnorm;
    return result;
}

} // namespace materialdft
