#include "eigensolver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#ifdef MaterialDFT_HAS_LAPACK
extern "C" {
void zheev_(
    const char* jobz,
    const char* uplo,
    const int* n,
    std::complex<double>* a,
    const int* lda,
    double* w,
    std::complex<double>* work,
    const int* lwork,
    double* rwork,
    int* info
);
}
#endif

namespace materialdft {
namespace {

constexpr double kOrthoEps = 1e-14;
constexpr double kDenomFloor = 1e-8;
constexpr double kSPosDefFloor = 1e-12;

std::vector<double> diagonal_real(const std::vector<Complex>& h_col_major, int n) {
    std::vector<double> diag(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        diag[static_cast<std::size_t>(i)] = std::real(h_col_major[static_cast<std::size_t>(i + n * i)]);
    }
    return diag;
}

Complex dot_conj(
    const std::vector<Complex>& a,
    const std::vector<Complex>& b
) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("dot_conj: vector size mismatch");
    }
    Complex out{0.0, 0.0};
    for (std::size_t i = 0; i < a.size(); ++i) {
        out += std::conj(a[i]) * b[i];
    }
    return out;
}

double l2_norm(const std::vector<Complex>& x) {
    double sum = 0.0;
    for (const Complex& xi : x) {
        sum += std::norm(xi);
    }
    return std::sqrt(sum);
}

void orthogonalize_against(
    std::vector<Complex>* v,
    const std::vector<std::vector<Complex>>& basis
) {
    if (!v) {
        throw std::invalid_argument("orthogonalize_against: null vector pointer");
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (const auto& b : basis) {
            if (b.size() != v->size()) {
                throw std::invalid_argument("orthogonalize_against: basis vector size mismatch");
            }
            const Complex proj = dot_conj(b, *v);
            for (std::size_t i = 0; i < v->size(); ++i) {
                (*v)[i] -= proj * b[i];
            }
        }
    }
}

bool normalize_vector(std::vector<Complex>* v) {
    if (!v) {
        throw std::invalid_argument("normalize_vector: null vector pointer");
    }
    const double nrm = l2_norm(*v);
    if (!(nrm > kOrthoEps)) {
        return false;
    }
    const double inv = 1.0 / nrm;
    for (Complex& vi : *v) {
        vi *= inv;
    }
    return true;
}

std::vector<Complex> dense_matvec(
    const std::vector<Complex>& h_col_major,
    int n,
    const std::vector<Complex>& x
) {
    if (x.size() != static_cast<std::size_t>(n)) {
        throw std::invalid_argument("dense_matvec: vector size mismatch");
    }
    std::vector<Complex> y(static_cast<std::size_t>(n), Complex{0.0, 0.0});
    for (int row = 0; row < n; ++row) {
        Complex sum{0.0, 0.0};
        for (int col = 0; col < n; ++col) {
            sum += h_col_major[static_cast<std::size_t>(row + n * col)] * x[static_cast<std::size_t>(col)];
        }
        y[static_cast<std::size_t>(row)] = sum;
    }
    return y;
}

std::vector<std::vector<Complex>> apply_h_to_basis(
    const std::vector<Complex>& h_col_major,
    int n,
    const std::vector<std::vector<Complex>>& basis
) {
    std::vector<std::vector<Complex>> out;
    out.reserve(basis.size());
    for (const auto& col : basis) {
        out.push_back(dense_matvec(h_col_major, n, col));
    }
    return out;
}

std::vector<Complex> projected_hamiltonian_col_major(
    const std::vector<std::vector<Complex>>& basis,
    const std::vector<std::vector<Complex>>& h_basis
) {
    const int m = static_cast<int>(basis.size());
    if (static_cast<int>(h_basis.size()) != m) {
        throw std::invalid_argument("projected_hamiltonian_col_major: basis size mismatch");
    }
    std::vector<Complex> h_proj(static_cast<std::size_t>(m * m), Complex{0.0, 0.0});
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < m; ++i) {
            h_proj[static_cast<std::size_t>(i + m * j)] = dot_conj(
                basis[static_cast<std::size_t>(i)],
                h_basis[static_cast<std::size_t>(j)]
            );
        }
    }
    return h_proj;
}

void build_ritz_vectors(
    const std::vector<std::vector<Complex>>& basis,
    const std::vector<std::vector<Complex>>& h_basis,
    const std::vector<Complex>& coeff_col_major,
    int m,
    int n_roots,
    std::vector<std::vector<Complex>>* ritz_vectors,
    std::vector<std::vector<Complex>>* h_ritz_vectors
) {
    if (!ritz_vectors || !h_ritz_vectors) {
        throw std::invalid_argument("build_ritz_vectors: null output pointer");
    }
    const std::size_t n = basis.empty() ? 0 : basis[0].size();
    ritz_vectors->assign(static_cast<std::size_t>(n_roots), std::vector<Complex>(n, Complex{0.0, 0.0}));
    h_ritz_vectors->assign(static_cast<std::size_t>(n_roots), std::vector<Complex>(n, Complex{0.0, 0.0}));
    for (int root = 0; root < n_roots; ++root) {
        auto& x = (*ritz_vectors)[static_cast<std::size_t>(root)];
        auto& hx = (*h_ritz_vectors)[static_cast<std::size_t>(root)];
        for (int p = 0; p < m; ++p) {
            const Complex c = coeff_col_major[static_cast<std::size_t>(p + m * root)];
            const auto& vp = basis[static_cast<std::size_t>(p)];
            const auto& hvp = h_basis[static_cast<std::size_t>(p)];
            for (std::size_t i = 0; i < n; ++i) {
                x[i] += c * vp[i];
                hx[i] += c * hvp[i];
            }
        }
    }
}

EigensystemResult pack_eigensystem_from_columns(
    int n,
    const std::vector<double>& eigenvalues,
    const std::vector<std::vector<Complex>>& eigenvectors
) {
    const int n_roots = static_cast<int>(eigenvalues.size());
    if (static_cast<int>(eigenvectors.size()) != n_roots) {
        throw std::invalid_argument("pack_eigensystem_from_columns: eigenvector count mismatch");
    }
    EigensystemResult out;
    out.n = n;
    out.eigenvalues_ha = eigenvalues;
    out.eigenvectors_col_major.assign(
        static_cast<std::size_t>(n * n_roots),
        Complex{0.0, 0.0}
    );
    for (int root = 0; root < n_roots; ++root) {
        const auto& col = eigenvectors[static_cast<std::size_t>(root)];
        if (static_cast<int>(col.size()) != n) {
            throw std::invalid_argument("pack_eigensystem_from_columns: eigenvector length mismatch");
        }
        for (int i = 0; i < n; ++i) {
            out.eigenvectors_col_major[static_cast<std::size_t>(i + n * root)] = col[static_cast<std::size_t>(i)];
        }
    }
    return out;
}

inline Complex& mat_ref(std::vector<Complex>& a, int n, int row, int col) {
    return a[static_cast<std::size_t>(row + n * col)];
}

inline const Complex& mat_ref(const std::vector<Complex>& a, int n, int row, int col) {
    return a[static_cast<std::size_t>(row + n * col)];
}

void enforce_hermitian(std::vector<Complex>* a, int n) {
    if (!a) {
        throw std::invalid_argument("enforce_hermitian: null matrix pointer");
    }
    if (static_cast<int>(a->size()) != n * n) {
        throw std::invalid_argument("enforce_hermitian: matrix size mismatch");
    }
    for (int i = 0; i < n; ++i) {
        mat_ref(*a, n, i, i) = Complex{std::real(mat_ref(*a, n, i, i)), 0.0};
        for (int j = i + 1; j < n; ++j) {
            const Complex sym = 0.5 * (mat_ref(*a, n, i, j) + std::conj(mat_ref(*a, n, j, i)));
            mat_ref(*a, n, i, j) = sym;
            mat_ref(*a, n, j, i) = std::conj(sym);
        }
    }
}

std::vector<Complex> cholesky_lower_hermitian(
    const std::vector<Complex>& s_col_major,
    int n
) {
    if (static_cast<int>(s_col_major.size()) != n * n) {
        throw std::invalid_argument("cholesky_lower_hermitian: matrix size mismatch");
    }
    std::vector<Complex> l(static_cast<std::size_t>(n * n), Complex{0.0, 0.0});
    for (int j = 0; j < n; ++j) {
        Complex diag = mat_ref(s_col_major, n, j, j);
        for (int k = 0; k < j; ++k) {
            diag -= mat_ref(l, n, j, k) * std::conj(mat_ref(l, n, j, k));
        }
        if (std::abs(std::imag(diag)) > 1e-10) {
            throw std::runtime_error(
                "diagonalize_hermitian_generalized_dense: overlap matrix is not Hermitian within tolerance");
        }
        const double diag_real = std::real(diag);
        if (!(diag_real > kSPosDefFloor)) {
            throw std::runtime_error(
                "diagonalize_hermitian_generalized_dense: overlap matrix is not positive definite");
        }
        mat_ref(l, n, j, j) = Complex{std::sqrt(diag_real), 0.0};
        for (int i = j + 1; i < n; ++i) {
            Complex value = mat_ref(s_col_major, n, i, j);
            for (int k = 0; k < j; ++k) {
                value -= mat_ref(l, n, i, k) * std::conj(mat_ref(l, n, j, k));
            }
            mat_ref(l, n, i, j) = value / mat_ref(l, n, j, j);
        }
    }
    return l;
}

std::vector<Complex> solve_left_lower(
    const std::vector<Complex>& l_col_major,
    int n,
    const std::vector<Complex>& b_col_major
) {
    if (static_cast<int>(l_col_major.size()) != n * n
        || static_cast<int>(b_col_major.size()) != n * n) {
        throw std::invalid_argument("solve_left_lower: matrix size mismatch");
    }
    std::vector<Complex> x = b_col_major;
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            Complex value = mat_ref(x, n, row, col);
            for (int k = 0; k < row; ++k) {
                value -= mat_ref(l_col_major, n, row, k) * mat_ref(x, n, k, col);
            }
            value /= mat_ref(l_col_major, n, row, row);
            mat_ref(x, n, row, col) = value;
        }
    }
    return x;
}

std::vector<Complex> solve_right_upper_conj(
    const std::vector<Complex>& l_col_major,
    int n,
    const std::vector<Complex>& b_col_major
) {
    if (static_cast<int>(l_col_major.size()) != n * n
        || static_cast<int>(b_col_major.size()) != n * n) {
        throw std::invalid_argument("solve_right_upper_conj: matrix size mismatch");
    }
    std::vector<Complex> x = b_col_major;
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            Complex value = mat_ref(x, n, row, col);
            for (int k = 0; k < col; ++k) {
                const Complex u_k_col = std::conj(mat_ref(l_col_major, n, col, k));
                value -= mat_ref(x, n, row, k) * u_k_col;
            }
            value /= std::conj(mat_ref(l_col_major, n, col, col));
            mat_ref(x, n, row, col) = value;
        }
    }
    return x;
}

std::vector<Complex> solve_left_upper_conj(
    const std::vector<Complex>& l_col_major,
    int n,
    const std::vector<Complex>& b_col_major
) {
    if (static_cast<int>(l_col_major.size()) != n * n
        || static_cast<int>(b_col_major.size()) != n * n) {
        throw std::invalid_argument("solve_left_upper_conj: matrix size mismatch");
    }
    std::vector<Complex> x = b_col_major;
    for (int col = 0; col < n; ++col) {
        for (int row = n - 1; row >= 0; --row) {
            Complex value = mat_ref(x, n, row, col);
            for (int k = row + 1; k < n; ++k) {
                value -= std::conj(mat_ref(l_col_major, n, k, row)) * mat_ref(x, n, k, col);
            }
            value /= std::conj(mat_ref(l_col_major, n, row, row));
            mat_ref(x, n, row, col) = value;
        }
    }
    return x;
}

std::vector<Complex> dense_matmul(
    const std::vector<Complex>& a_col_major,
    const std::vector<Complex>& b_col_major,
    int n
) {
    if (static_cast<int>(a_col_major.size()) != n * n
        || static_cast<int>(b_col_major.size()) != n * n) {
        throw std::invalid_argument("dense_matmul: matrix size mismatch");
    }
    std::vector<Complex> c(static_cast<std::size_t>(n * n), Complex{0.0, 0.0});
    for (int col = 0; col < n; ++col) {
        for (int k = 0; k < n; ++k) {
            const Complex b_k_col = mat_ref(b_col_major, n, k, col);
            for (int row = 0; row < n; ++row) {
                mat_ref(c, n, row, col) += mat_ref(a_col_major, n, row, k) * b_k_col;
            }
        }
    }
    return c;
}

double hermitian_norm_with_metric(
    const std::vector<Complex>& s_col_major,
    int n,
    std::vector<Complex>* x_col
) {
    if (!x_col) {
        throw std::invalid_argument("hermitian_norm_with_metric: null vector pointer");
    }
    if (static_cast<int>(s_col_major.size()) != n * n
        || static_cast<int>(x_col->size()) != n) {
        throw std::invalid_argument("hermitian_norm_with_metric: size mismatch");
    }
    auto sx = dense_matvec(s_col_major, n, *x_col);
    Complex norm_val{0.0, 0.0};
    for (int i = 0; i < n; ++i) {
        norm_val += std::conj((*x_col)[static_cast<std::size_t>(i)]) * sx[static_cast<std::size_t>(i)];
    }
    if (std::abs(std::imag(norm_val)) > 1e-8) {
        throw std::runtime_error(
            "diagonalize_hermitian_generalized_dense: non-real S-norm encountered");
    }
    const double nrm = std::real(norm_val);
    if (!(nrm > kSPosDefFloor)) {
        throw std::runtime_error(
            "diagonalize_hermitian_generalized_dense: non-positive S-norm encountered");
    }
    const double inv = 1.0 / std::sqrt(nrm);
    for (auto& z : *x_col) {
        z *= inv;
    }
    return nrm;
}

} // namespace

bool lapack_available() {
#ifdef MaterialDFT_HAS_LAPACK
    return true;
#else
    return false;
#endif
}

EigensystemResult diagonalize_hermitian_dense(
    const std::vector<Complex>& h_col_major,
    int n
) {
    if (n <= 0) {
        throw std::invalid_argument("diagonalize_hermitian_dense: n must be positive");
    }
    const std::size_t n_sz = static_cast<std::size_t>(n);
    if (n_sz > std::numeric_limits<std::size_t>::max() / n_sz) {
        throw std::invalid_argument("diagonalize_hermitian_dense: n*n overflows size_t");
    }
    const std::size_t nn = n_sz * n_sz;
    if (h_col_major.size() != nn) {
        throw std::invalid_argument("diagonalize_hermitian_dense: matrix size must be n*n");
    }

#ifdef MaterialDFT_HAS_LAPACK
    std::vector<Complex> a = h_col_major;
    std::vector<double> w(static_cast<std::size_t>(n), 0.0);

    const char jobz = 'V';
    const char uplo = 'U';
    const int n_lapack = n;
    const int lda = n_lapack;

    int info = 0;
    int lwork = -1;
    Complex work_query;
    std::vector<double> rwork(static_cast<std::size_t>(std::max(1, 3 * n - 2)), 0.0);

    zheev_(
        &jobz,
        &uplo,
        &n_lapack,
        a.data(),
        &lda,
        w.data(),
        &work_query,
        &lwork,
        rwork.data(),
        &info
    );
    if (info != 0) {
        throw std::runtime_error("diagonalize_hermitian_dense: zheev workspace query failed");
    }

    lwork = std::max(1, static_cast<int>(std::real(work_query)));
    std::vector<Complex> work(static_cast<std::size_t>(lwork));
    zheev_(
        &jobz,
        &uplo,
        &n_lapack,
        a.data(),
        &lda,
        w.data(),
        work.data(),
        &lwork,
        rwork.data(),
        &info
    );
    if (info > 0) {
        throw std::runtime_error("diagonalize_hermitian_dense: zheev did not converge");
    }
    if (info < 0) {
        throw std::runtime_error("diagonalize_hermitian_dense: invalid argument passed to zheev");
    }

    EigensystemResult out;
    out.n = n;
    out.eigenvalues_ha = std::move(w);
    out.eigenvectors_col_major = std::move(a);
    return out;
#else
    (void)h_col_major;
    throw std::runtime_error(
        "diagonalize_hermitian_dense: LAPACK is disabled (build with MaterialDFT_USE_LAPACK=ON)"
    );
#endif
}

EigensystemResult diagonalize_hermitian_generalized_dense(
    const std::vector<Complex>& h_col_major,
    const std::vector<Complex>& s_col_major,
    int n
) {
    if (n <= 0) {
        throw std::invalid_argument("diagonalize_hermitian_generalized_dense: n must be positive");
    }
    const std::size_t n_sz = static_cast<std::size_t>(n);
    if (n_sz > std::numeric_limits<std::size_t>::max() / n_sz) {
        throw std::invalid_argument("diagonalize_hermitian_generalized_dense: n*n overflows size_t");
    }
    const std::size_t nn = n_sz * n_sz;
    if (h_col_major.size() != nn || s_col_major.size() != nn) {
        throw std::invalid_argument("diagonalize_hermitian_generalized_dense: matrix size must be n*n");
    }
    if (!lapack_available()) {
        throw std::runtime_error(
            "diagonalize_hermitian_generalized_dense: LAPACK is required (build with MaterialDFT_USE_LAPACK=ON)"
        );
    }

    std::vector<Complex> h = h_col_major;
    std::vector<Complex> s = s_col_major;
    enforce_hermitian(&h, n);
    enforce_hermitian(&s, n);

    const auto l = cholesky_lower_hermitian(s, n);
    auto tmp = solve_left_lower(l, n, h);           // tmp = L^{-1} H
    auto a = solve_right_upper_conj(l, n, tmp);     // A = L^{-1} H L^{-H}
    enforce_hermitian(&a, n);

    const auto standard = diagonalize_hermitian_dense(a, n);
    auto x = solve_left_upper_conj(l, n, standard.eigenvectors_col_major); // X = L^{-H} Y

    // Normalize each eigenvector under S metric to make the generalized basis explicit.
    for (int band = 0; band < n; ++band) {
        std::vector<Complex> col(static_cast<std::size_t>(n), Complex{0.0, 0.0});
        for (int i = 0; i < n; ++i) {
            col[static_cast<std::size_t>(i)] = mat_ref(x, n, i, band);
        }
        hermitian_norm_with_metric(s, n, &col);
        for (int i = 0; i < n; ++i) {
            mat_ref(x, n, i, band) = col[static_cast<std::size_t>(i)];
        }
    }

    EigensystemResult out;
    out.n = n;
    out.eigenvalues_ha = standard.eigenvalues_ha;
    out.eigenvectors_col_major = std::move(x);
    return out;
}

EigensystemResult diagonalize_hermitian_generalized_davidson(
    const std::vector<Complex>& h_col_major,
    const std::vector<Complex>& s_col_major,
    int n,
    const DavidsonOptions& options,
    DavidsonStats* stats_out
) {
    if (n <= 0) {
        throw std::invalid_argument("diagonalize_hermitian_generalized_davidson: n must be positive");
    }
    const std::size_t n_sz = static_cast<std::size_t>(n);
    if (n_sz > std::numeric_limits<std::size_t>::max() / n_sz) {
        throw std::invalid_argument("diagonalize_hermitian_generalized_davidson: n*n overflows size_t");
    }
    const std::size_t nn = n_sz * n_sz;
    if (h_col_major.size() != nn || s_col_major.size() != nn) {
        throw std::invalid_argument("diagonalize_hermitian_generalized_davidson: matrix size must be n*n");
    }
    if (!lapack_available()) {
        throw std::runtime_error(
            "diagonalize_hermitian_generalized_davidson: LAPACK is required (build with MaterialDFT_USE_LAPACK=ON)"
        );
    }

    std::vector<Complex> h = h_col_major;
    std::vector<Complex> s = s_col_major;
    enforce_hermitian(&h, n);
    enforce_hermitian(&s, n);

    const auto l = cholesky_lower_hermitian(s, n);
    auto tmp = solve_left_lower(l, n, h);           // tmp = L^{-1} H
    auto a = solve_right_upper_conj(l, n, tmp);     // A = L^{-1} H L^{-H}
    enforce_hermitian(&a, n);

    const auto standard = diagonalize_hermitian_davidson(a, n, options, stats_out);
    const int n_roots = static_cast<int>(standard.eigenvalues_ha.size());
    if (n_roots <= 0) {
        throw std::runtime_error("diagonalize_hermitian_generalized_davidson: Davidson returned no roots");
    }
    if (static_cast<int>(standard.eigenvectors_col_major.size()) != n * n_roots) {
        throw std::runtime_error(
            "diagonalize_hermitian_generalized_davidson: Davidson eigenvector size mismatch");
    }

    std::vector<Complex> y_full(static_cast<std::size_t>(n * n), Complex{0.0, 0.0});
    for (int band = 0; band < n_roots; ++band) {
        for (int i = 0; i < n; ++i) {
            mat_ref(y_full, n, i, band) =
                standard.eigenvectors_col_major[static_cast<std::size_t>(i + n * band)];
        }
    }
    auto x_full = solve_left_upper_conj(l, n, y_full); // X = L^{-H} Y

    EigensystemResult out;
    out.n = n;
    out.eigenvalues_ha = standard.eigenvalues_ha;
    out.eigenvectors_col_major.assign(
        static_cast<std::size_t>(n * n_roots),
        Complex{0.0, 0.0}
    );
    for (int band = 0; band < n_roots; ++band) {
        std::vector<Complex> col(static_cast<std::size_t>(n), Complex{0.0, 0.0});
        for (int i = 0; i < n; ++i) {
            col[static_cast<std::size_t>(i)] = mat_ref(x_full, n, i, band);
        }
        hermitian_norm_with_metric(s, n, &col);
        for (int i = 0; i < n; ++i) {
            out.eigenvectors_col_major[static_cast<std::size_t>(i + n * band)] =
                col[static_cast<std::size_t>(i)];
        }
    }
    return out;
}

EigensystemResult diagonalize_hermitian_davidson(
    const std::vector<Complex>& h_col_major,
    int n,
    const DavidsonOptions& options,
    DavidsonStats* stats_out
) {
    if (n <= 0) {
        throw std::invalid_argument("diagonalize_hermitian_davidson: n must be positive");
    }
    const std::size_t n_sz = static_cast<std::size_t>(n);
    if (n_sz > std::numeric_limits<std::size_t>::max() / n_sz) {
        throw std::invalid_argument("diagonalize_hermitian_davidson: n*n overflows size_t");
    }
    const std::size_t nn = n_sz * n_sz;
    if (h_col_major.size() != nn) {
        throw std::invalid_argument("diagonalize_hermitian_davidson: matrix size must be n*n");
    }
    if (!lapack_available()) {
        throw std::runtime_error(
            "diagonalize_hermitian_davidson: LAPACK is required (build with MaterialDFT_USE_LAPACK=ON)"
        );
    }

    const int n_roots = (options.n_roots > 0) ? std::min(options.n_roots, n) : n;
    if (n_roots <= 0) {
        throw std::invalid_argument("diagonalize_hermitian_davidson: n_roots must be positive");
    }
    if (options.max_outer_iter <= 0) {
        throw std::invalid_argument("diagonalize_hermitian_davidson: max_outer_iter must be positive");
    }
    if (!(options.residual_tol > 0.0)) {
        throw std::invalid_argument("diagonalize_hermitian_davidson: residual_tol must be positive");
    }
    if (!options.preconditioner_denominator.empty()
        && static_cast<int>(options.preconditioner_denominator.size()) != n) {
        throw std::invalid_argument("diagonalize_hermitian_davidson: preconditioner size mismatch");
    }

    const int block_size = (options.block_size > 0) ? options.block_size : n_roots;
    const int max_subspace_default = std::min(n, std::max(n_roots + block_size, 2 * n_roots));
    const int max_subspace = (options.max_subspace > 0) ? options.max_subspace : max_subspace_default;
    if (max_subspace < n_roots) {
        throw std::invalid_argument("diagonalize_hermitian_davidson: max_subspace must be >= n_roots");
    }

    DavidsonStats stats;
    stats.converged = false;

    const auto diag_h = diagonal_real(h_col_major, n);
    std::vector<int> perm(static_cast<std::size_t>(n));
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int a, int b) {
        return diag_h[static_cast<std::size_t>(a)] < diag_h[static_cast<std::size_t>(b)];
    });

    std::vector<std::vector<Complex>> basis_cols;
    basis_cols.reserve(static_cast<std::size_t>(max_subspace));
    for (int j = 0; j < n_roots; ++j) {
        std::vector<Complex> col(static_cast<std::size_t>(n), Complex{0.0, 0.0});
        col[static_cast<std::size_t>(perm[static_cast<std::size_t>(j)])] = Complex{1.0, 0.0};
        basis_cols.push_back(std::move(col));
    }
    std::vector<std::vector<Complex>> h_basis_cols = apply_h_to_basis(h_col_major, n, basis_cols);

    std::vector<double> last_eigenvalues;
    std::vector<std::vector<Complex>> last_ritz_vectors;
    bool last_has_state = false;

    for (int iter = 1; iter <= options.max_outer_iter; ++iter) {
        const int m = static_cast<int>(basis_cols.size());
        const auto h_proj = projected_hamiltonian_col_major(basis_cols, h_basis_cols);
        const auto rr = diagonalize_hermitian_dense(h_proj, m);

        std::vector<std::vector<Complex>> ritz_vectors;
        std::vector<std::vector<Complex>> h_ritz_vectors;
        build_ritz_vectors(
            basis_cols,
            h_basis_cols,
            rr.eigenvectors_col_major,
            m,
            n_roots,
            &ritz_vectors,
            &h_ritz_vectors
        );

        std::vector<double> residual_norms(static_cast<std::size_t>(n_roots), 0.0);
        int converged_roots = 0;
        double max_residual_norm = 0.0;
        for (int root = 0; root < n_roots; ++root) {
            const double theta = rr.eigenvalues_ha[static_cast<std::size_t>(root)];
            std::vector<Complex> residual(static_cast<std::size_t>(n), Complex{0.0, 0.0});
            for (int i = 0; i < n; ++i) {
                residual[static_cast<std::size_t>(i)] =
                    h_ritz_vectors[static_cast<std::size_t>(root)][static_cast<std::size_t>(i)]
                    - theta * ritz_vectors[static_cast<std::size_t>(root)][static_cast<std::size_t>(i)];
            }
            const double rnorm = l2_norm(residual);
            residual_norms[static_cast<std::size_t>(root)] = rnorm;
            max_residual_norm = std::max(max_residual_norm, rnorm);
            if (rnorm < options.residual_tol) {
                converged_roots += 1;
            }
        }

        last_has_state = true;
        last_eigenvalues.assign(rr.eigenvalues_ha.begin(), rr.eigenvalues_ha.begin() + n_roots);
        last_ritz_vectors = ritz_vectors;

        stats.outer_iterations = iter;
        stats.converged_roots = converged_roots;
        stats.final_subspace_dim = m;
        stats.max_residual_norm = max_residual_norm;
        if (converged_roots == n_roots) {
            stats.converged = true;
            if (stats_out) {
                *stats_out = stats;
            }
            return pack_eigensystem_from_columns(n, last_eigenvalues, last_ritz_vectors);
        }

        std::vector<std::vector<Complex>> corrections;
        corrections.reserve(static_cast<std::size_t>(std::max(1, block_size)));
        for (int root = 0; root < n_roots; ++root) {
            if (residual_norms[static_cast<std::size_t>(root)] < options.residual_tol) {
                continue;
            }

            const double theta = rr.eigenvalues_ha[static_cast<std::size_t>(root)];
            std::vector<Complex> q(static_cast<std::size_t>(n), Complex{0.0, 0.0});
            for (int i = 0; i < n; ++i) {
                Complex residual =
                    h_ritz_vectors[static_cast<std::size_t>(root)][static_cast<std::size_t>(i)]
                    - theta * ritz_vectors[static_cast<std::size_t>(root)][static_cast<std::size_t>(i)];
                double denom = 1.0;
                if (!options.preconditioner_denominator.empty()) {
                    denom = options.preconditioner_denominator[static_cast<std::size_t>(i)];
                    if (!std::isfinite(denom) || std::abs(denom) < kDenomFloor) {
                        denom = (denom >= 0.0) ? kDenomFloor : -kDenomFloor;
                    }
                } else {
                    denom = diag_h[static_cast<std::size_t>(i)] - theta;
                    if (std::abs(denom) < kDenomFloor) {
                        denom = (denom >= 0.0) ? kDenomFloor : -kDenomFloor;
                    }
                }
                q[static_cast<std::size_t>(i)] = residual / denom;
            }

            orthogonalize_against(&q, basis_cols);
            orthogonalize_against(&q, corrections);
            if (!normalize_vector(&q)) {
                continue;
            }
            corrections.push_back(std::move(q));
            if (static_cast<int>(corrections.size()) >= block_size) {
                break;
            }
        }

        if (corrections.empty()) {
            break;
        }

        if (static_cast<int>(basis_cols.size() + corrections.size()) > max_subspace) {
            std::vector<std::vector<Complex>> restarted;
            restarted.reserve(static_cast<std::size_t>(n_roots));
            for (int root = 0; root < n_roots; ++root) {
                auto vec = ritz_vectors[static_cast<std::size_t>(root)];
                orthogonalize_against(&vec, restarted);
                if (!normalize_vector(&vec)) {
                    continue;
                }
                restarted.push_back(std::move(vec));
            }
            if (static_cast<int>(restarted.size()) < n_roots) {
                throw std::runtime_error(
                    "diagonalize_hermitian_davidson: restart failed due to rank-deficient Ritz basis"
                );
            }
            basis_cols = std::move(restarted);
            h_basis_cols = apply_h_to_basis(h_col_major, n, basis_cols);
        } else {
            for (const auto& q : corrections) {
                basis_cols.push_back(q);
                h_basis_cols.push_back(dense_matvec(h_col_major, n, q));
            }
        }
    }

    if (!last_has_state) {
        throw std::runtime_error("diagonalize_hermitian_davidson: failed to construct Ritz state");
    }
    if (stats_out) {
        *stats_out = stats;
    }
    return pack_eigensystem_from_columns(n, last_eigenvalues, last_ritz_vectors);
}

} // namespace materialdft
