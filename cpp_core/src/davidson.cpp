#include "davidson.h"

#include "eigensolver.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace materialdft {
namespace {

// Orthonormalize columns of buf (column-major, n_pw × n_col) in-place
// using 2-pass modified Gram-Schmidt. Returns number of independent columns.
int orthonormalize_columns(Complex* buf, int n_pw, int n_col) {
    int n_good = 0;
    for (int j = 0; j < n_col; ++j) {
        Complex* col_j = buf + static_cast<std::ptrdiff_t>(j) * n_pw;

        // Two-pass orthogonalization against previous columns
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

        // Normalize
        double nrm = 0.0;
        for (int i = 0; i < n_pw; ++i) {
            nrm += std::norm(col_j[i]);
        }
        nrm = std::sqrt(nrm);
        if (nrm < 1e-14) {
            // Linearly dependent — skip
            continue;
        }
        const double inv_nrm = 1.0 / nrm;
        for (int i = 0; i < n_pw; ++i) {
            col_j[i] *= inv_nrm;
        }

        // If j != n_good, swap columns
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

// Project out V (n_pw × n_sub) from T (n_pw × n_new), 2-pass CGS.
void orthogonalize_against(
    const Complex* V, int n_sub,
    Complex* T, int n_new,
    int n_pw
) {
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < n_new; ++j) {
            Complex* t_j = T + static_cast<std::ptrdiff_t>(j) * n_pw;
            for (int k = 0; k < n_sub; ++k) {
                const Complex* v_k = V + static_cast<std::ptrdiff_t>(k) * n_pw;
                Complex dot{0.0, 0.0};
                for (int i = 0; i < n_pw; ++i) {
                    dot += std::conj(v_k[i]) * t_j[i];
                }
                for (int i = 0; i < n_pw; ++i) {
                    t_j[i] -= dot * v_k[i];
                }
            }
        }
    }
}

// Compute V† · W where V is n_pw × m1, W is n_pw × m2, result is m1 × m2 col-major.
std::vector<Complex> gemm_ct_n(
    const Complex* V, int m1,
    const Complex* W, int m2,
    int n_pw
) {
    std::vector<Complex> result(static_cast<std::size_t>(m1 * m2), Complex{0.0, 0.0});
    for (int j = 0; j < m2; ++j) {
        const Complex* w_j = W + static_cast<std::ptrdiff_t>(j) * n_pw;
        for (int i = 0; i < m1; ++i) {
            const Complex* v_i = V + static_cast<std::ptrdiff_t>(i) * n_pw;
            Complex dot{0.0, 0.0};
            for (int k = 0; k < n_pw; ++k) {
                dot += std::conj(v_i[k]) * w_j[k];
            }
            result[static_cast<std::size_t>(i + m1 * j)] = dot;
        }
    }
    return result;
}

// Compute C = A · B where A is n_pw × m, B is m × p col-major, result is n_pw × p col-major.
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

// Dense fallback: build full H matrix via h_op on identity columns, then use LAPACK.
MatFreeDavidsonResult dense_fallback(
    const HamiltonianOp& h_op,
    int n_pw,
    int n_bands
) {
    // Build dense H by applying h_op to identity vectors
    std::vector<Complex> H(static_cast<std::size_t>(n_pw) * n_pw, Complex{0.0, 0.0});
    // Apply in blocks to avoid excessive memory for very small systems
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

    auto eig = diagonalize_hermitian_dense(H, n_pw);

    MatFreeDavidsonResult result;
    result.n_pw = n_pw;
    result.n_bands = n_bands;
    result.converged = true;
    result.iterations = 0;
    result.n_matvec = n_pw;
    result.max_residual_norm = 0.0;
    result.method = "dense_fallback";
    result.stop_reason = "dense_fallback";

    result.eigenvalues_ha.assign(
        eig.eigenvalues_ha.begin(),
        eig.eigenvalues_ha.begin() + n_bands
    );
    result.eigenvectors_col_major.resize(static_cast<std::size_t>(n_pw) * n_bands);
    for (int band = 0; band < n_bands; ++band) {
        for (int i = 0; i < n_pw; ++i) {
            result.eigenvectors_col_major[static_cast<std::size_t>(i + n_pw * band)] =
                eig.eigenvectors_col_major[static_cast<std::size_t>(i + n_pw * band)];
        }
    }
    return result;
}

// Dense generalized fallback: build full H and S via callbacks, then use LAPACK.
MatFreeDavidsonResult dense_generalized_fallback(
    const HamiltonianOp& h_op,
    const HamiltonianOp& s_op,
    int n_pw,
    int n_bands
) {
    std::vector<Complex> H(static_cast<std::size_t>(n_pw) * n_pw, Complex{0.0, 0.0});
    std::vector<Complex> S(static_cast<std::size_t>(n_pw) * n_pw, Complex{0.0, 0.0});
    std::vector<Complex> e_j(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0});
    std::vector<Complex> h_col(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0});
    std::vector<Complex> s_col(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0});
    for (int j = 0; j < n_pw; ++j) {
        std::fill(e_j.begin(), e_j.end(), Complex{0.0, 0.0});
        e_j[static_cast<std::size_t>(j)] = Complex{1.0, 0.0};
        h_op(e_j.data(), h_col.data(), n_pw, 1);
        s_op(e_j.data(), s_col.data(), n_pw, 1);
        for (int i = 0; i < n_pw; ++i) {
            H[static_cast<std::size_t>(i + n_pw * j)] = h_col[static_cast<std::size_t>(i)];
            S[static_cast<std::size_t>(i + n_pw * j)] = s_col[static_cast<std::size_t>(i)];
        }
    }

    auto eig = diagonalize_hermitian_generalized_dense(H, S, n_pw);

    MatFreeDavidsonResult result;
    result.n_pw = n_pw;
    result.n_bands = n_bands;
    result.converged = true;
    result.iterations = 0;
    result.n_matvec = n_pw;
    result.max_residual_norm = 0.0;
    result.method = "dense_generalized_fallback";
    result.stop_reason = "dense_generalized_fallback";
    result.eigenvalues_ha.assign(
        eig.eigenvalues_ha.begin(),
        eig.eigenvalues_ha.begin() + n_bands
    );
    result.eigenvectors_col_major.resize(static_cast<std::size_t>(n_pw) * n_bands);
    for (int band = 0; band < n_bands; ++band) {
        for (int i = 0; i < n_pw; ++i) {
            result.eigenvectors_col_major[static_cast<std::size_t>(i + n_pw * band)] =
                eig.eigenvectors_col_major[static_cast<std::size_t>(i + n_pw * band)];
        }
    }
    return result;
}

Complex s_inner_product(
    const Complex* x,
    const Complex* sy,
    int n_pw
) {
    Complex dot{0.0, 0.0};
    for (int i = 0; i < n_pw; ++i) {
        dot += std::conj(x[i]) * sy[i];
    }
    return dot;
}

// S-orthonormalize columns of V in-place. SV is kept in sync as S*V.
int s_orthonormalize_columns(
    Complex* V,
    Complex* SV,
    int n_pw,
    int n_col,
    const HamiltonianOp& s_op
) {
    int n_good = 0;
    for (int j = 0; j < n_col; ++j) {
        Complex* col_j = V + static_cast<std::ptrdiff_t>(j) * n_pw;
        Complex* scol_j = SV + static_cast<std::ptrdiff_t>(j) * n_pw;
        s_op(col_j, scol_j, n_pw, 1);

        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < n_good; ++k) {
                const Complex* col_k = V + static_cast<std::ptrdiff_t>(k) * n_pw;
                const Complex* scol_k = SV + static_cast<std::ptrdiff_t>(k) * n_pw;
                const Complex coeff = s_inner_product(col_k, scol_j, n_pw);
                for (int i = 0; i < n_pw; ++i) {
                    col_j[i] -= coeff * col_k[i];
                    scol_j[i] -= coeff * scol_k[i];
                }
            }
        }

        const Complex norm_sq_c = s_inner_product(col_j, scol_j, n_pw);
        const double norm_sq = std::real(norm_sq_c);
        if (norm_sq < 1e-28 || std::abs(std::imag(norm_sq_c)) > 1e-8 * std::max(1.0, std::abs(norm_sq))) {
            continue;
        }
        const double inv_nrm = 1.0 / std::sqrt(norm_sq);
        for (int i = 0; i < n_pw; ++i) {
            col_j[i] *= inv_nrm;
            scol_j[i] *= inv_nrm;
        }

        if (j != n_good) {
            Complex* col_good = V + static_cast<std::ptrdiff_t>(n_good) * n_pw;
            Complex* scol_good = SV + static_cast<std::ptrdiff_t>(n_good) * n_pw;
            for (int i = 0; i < n_pw; ++i) {
                std::swap(col_good[i], col_j[i]);
                std::swap(scol_good[i], scol_j[i]);
            }
        }
        ++n_good;
    }
    return n_good;
}

// Project V out of T using the S inner product. SV=S*V and ST=S*T.
void s_orthogonalize_against(
    const Complex* V,
    const Complex* SV,
    int n_sub,
    Complex* T,
    Complex* ST,
    int n_new,
    int n_pw
) {
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < n_new; ++j) {
            Complex* t_j = T + static_cast<std::ptrdiff_t>(j) * n_pw;
            Complex* st_j = ST + static_cast<std::ptrdiff_t>(j) * n_pw;
            for (int k = 0; k < n_sub; ++k) {
                const Complex* v_k = V + static_cast<std::ptrdiff_t>(k) * n_pw;
                const Complex* sv_k = SV + static_cast<std::ptrdiff_t>(k) * n_pw;
                const Complex coeff = s_inner_product(v_k, st_j, n_pw);
                for (int i = 0; i < n_pw; ++i) {
                    t_j[i] -= coeff * v_k[i];
                    st_j[i] -= coeff * sv_k[i];
                }
            }
        }
    }
}

void hermitianize_col_major(std::vector<Complex>& a, int n) {
    for (int j = 0; j < n; ++j) {
        a[static_cast<std::size_t>(j + n * j)] =
            Complex{std::real(a[static_cast<std::size_t>(j + n * j)]), 0.0};
        for (int i = 0; i < j; ++i) {
            const Complex upper = a[static_cast<std::size_t>(i + n * j)];
            const Complex lower = std::conj(a[static_cast<std::size_t>(j + n * i)]);
            const Complex avg = 0.5 * (upper + lower);
            a[static_cast<std::size_t>(i + n * j)] = avg;
            a[static_cast<std::size_t>(j + n * i)] = std::conj(avg);
        }
    }
}

double cholesky_pivot_floor() {
    const double eps = std::numeric_limits<double>::epsilon();
    return eps * eps;
}

double overlap_residual_tolerance(int n) {
    const double eps = std::numeric_limits<double>::epsilon();
    return 4096.0 * static_cast<double>(std::max(1, n)) * eps;
}

bool factor_hermitian_positive_definite_lower(
    const std::vector<Complex>& matrix,
    int n,
    std::vector<Complex>* lower_out
) {
    if (lower_out == nullptr) {
        return false;
    }
    lower_out->assign(static_cast<std::size_t>(n) * n, Complex{0.0, 0.0});
    auto& lower = *lower_out;
    const double pivot_floor = cholesky_pivot_floor();
    const double diagonal_imag_tol = overlap_residual_tolerance(n);

    for (int col = 0; col < n; ++col) {
        Complex diagonal = matrix[static_cast<std::size_t>(col + n * col)];
        for (int k = 0; k < col; ++k) {
            const Complex l_col_k = lower[static_cast<std::size_t>(col + n * k)];
            diagonal -= l_col_k * std::conj(l_col_k);
        }
        const double diagonal_real = std::real(diagonal);
        if (std::abs(std::imag(diagonal))
            > diagonal_imag_tol * std::max(1.0, std::abs(diagonal_real))) {
            return false;
        }
        if (!(diagonal_real > pivot_floor)) {
            return false;
        }
        lower[static_cast<std::size_t>(col + n * col)] =
            Complex{std::sqrt(diagonal_real), 0.0};

        for (int row = col + 1; row < n; ++row) {
            Complex value = matrix[static_cast<std::size_t>(row + n * col)];
            for (int k = 0; k < col; ++k) {
                value -= lower[static_cast<std::size_t>(row + n * k)]
                    * std::conj(lower[static_cast<std::size_t>(col + n * k)]);
            }
            const Complex pivot = lower[static_cast<std::size_t>(col + n * col)];
            if (std::abs(pivot) <= pivot_floor) {
                return false;
            }
            lower[static_cast<std::size_t>(row + n * col)] = value / pivot;
        }
    }
    return true;
}

bool right_solve_lower_adjoint(
    const Complex* input,
    const std::vector<Complex>& lower,
    int n_pw,
    int n_col,
    Complex* output
) {
    const double pivot_floor = cholesky_pivot_floor();
    for (int pw = 0; pw < n_pw; ++pw) {
        for (int col = 0; col < n_col; ++col) {
            Complex value = input[static_cast<std::size_t>(pw + n_pw * col)];
            for (int prev_col = 0; prev_col < col; ++prev_col) {
                value -= output[static_cast<std::size_t>(pw + n_pw * prev_col)]
                    * std::conj(lower[static_cast<std::size_t>(col + n_col * prev_col)]);
            }
            const Complex pivot = std::conj(lower[static_cast<std::size_t>(col + n_col * col)]);
            if (std::abs(pivot) <= pivot_floor) {
                return false;
            }
            output[static_cast<std::size_t>(pw + n_pw * col)] = value / pivot;
        }
    }
    return true;
}

double max_identity_deviation_col_major(const std::vector<Complex>& matrix, int n) {
    double max_err = 0.0;
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            const Complex expected = (row == col) ? Complex{1.0, 0.0} : Complex{0.0, 0.0};
            max_err = std::max(
                max_err,
                std::abs(matrix[static_cast<std::size_t>(row + n * col)] - expected)
            );
        }
    }
    return max_err;
}

bool s_cholesky_orthonormalize_columns(
    Complex* V,
    Complex* SV,
    int n_pw,
    int n_col,
    const HamiltonianOp& s_op
) {
    if (n_pw <= 0 || n_col <= 0) {
        return false;
    }

    s_op(V, SV, n_pw, n_col);

    std::vector<Complex> s_overlap = gemm_ct_n(V, n_col, SV, n_col, n_pw);
    hermitianize_col_major(s_overlap, n_col);

    std::vector<Complex> cholesky_lower;
    if (!factor_hermitian_positive_definite_lower(s_overlap, n_col, &cholesky_lower)) {
        return false;
    }

    std::vector<Complex> orthonormalized(static_cast<std::size_t>(n_pw) * n_col, Complex{0.0, 0.0});
    if (!right_solve_lower_adjoint(V, cholesky_lower, n_pw, n_col, orthonormalized.data())) {
        return false;
    }
    std::copy(orthonormalized.begin(), orthonormalized.end(), V);

    s_op(V, SV, n_pw, n_col);
    auto identity_check = gemm_ct_n(V, n_col, SV, n_col, n_pw);
    return max_identity_deviation_col_major(identity_check, n_col)
        <= overlap_residual_tolerance(n_col);
}

bool has_complete_initial_subspace(
    const std::vector<Complex>& initial_subspace,
    int n_pw,
    int n_bands
) {
    return !initial_subspace.empty()
        && static_cast<int>(initial_subspace.size()) == n_pw * n_bands;
}

void fill_kinetic_ordered_seed_subspace(
    const std::vector<double>& kinetic_diag,
    int n_pw,
    int n_bands,
    std::vector<Complex>* states
) {
    states->assign(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
    std::vector<int> sorted_idx(static_cast<std::size_t>(n_pw));
    std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
    std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int a, int b) {
        return kinetic_diag[static_cast<std::size_t>(a)] < kinetic_diag[static_cast<std::size_t>(b)];
    });
    for (int band = 0; band < n_bands; ++band) {
        (*states)[static_cast<std::size_t>(sorted_idx[static_cast<std::size_t>(band)] + n_pw * band)] =
            Complex{1.0, 0.0};
    }
}

void require_s_orthonormal_initial_subspace(
    std::vector<Complex>* states,
    int n_pw,
    int n_bands,
    const HamiltonianOp& s_op,
    const char* failure_context
) {
    std::vector<Complex> s_workspace(states->size(), Complex{0.0, 0.0});
    if (!s_cholesky_orthonormalize_columns(
            states->data(), s_workspace.data(), n_pw, n_bands, s_op)) {
        throw std::runtime_error(std::string(
            "generalized_vasp_blocked_davidson_eigensolver: ")
            + failure_context + " initial vectors are not full rank in S metric");
    }
}

void prepare_generalized_initial_subspace(
    const std::vector<Complex>& initial_subspace,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    int n_bands,
    bool caller_supplies_s_orthonormal_subspace,
    const HamiltonianOp& s_op,
    std::vector<Complex>* states
) {
    if (has_complete_initial_subspace(initial_subspace, n_pw, n_bands)) {
        states->assign(initial_subspace.begin(), initial_subspace.end());
        if (!caller_supplies_s_orthonormal_subspace) {
            require_s_orthonormal_initial_subspace(
                states, n_pw, n_bands, s_op, "supplied");
        }
        return;
    }

    fill_kinetic_ordered_seed_subspace(kinetic_diag, n_pw, n_bands, states);
    require_s_orthonormal_initial_subspace(
        states, n_pw, n_bands, s_op, "generated");
}

struct LocalEigenvalueDeltaPolicy {
    double absolute_break_ha = 2.5e-8 * EV_TO_HA;
    double relative_break = 0.3;
    double relative_limit_ha = 0.0;
    bool has_relative_limit = false;
};

LocalEigenvalueDeltaPolicy make_local_eigenvalue_delta_policy(const MatFreeDavidsonOptions& opts) {
    LocalEigenvalueDeltaPolicy policy;
    if (opts.eigenvalue_abs_break_ha > 0.0) {
        policy.absolute_break_ha = opts.eigenvalue_abs_break_ha;
    }
    if (opts.eigenvalue_rel_break > 0.0) {
        policy.relative_break = opts.eigenvalue_rel_break;
    }
    return policy;
}

bool blocked_davidson_depth_limit_reached(int iter, int max_iter) {
    return iter >= max_iter;
}

bool local_delta_policy_accepts_iteration(
    int iter,
    double max_delta_ha,
    LocalEigenvalueDeltaPolicy* policy
) {
    if (policy != nullptr && iter == 2) {
        policy->relative_limit_ha = max_delta_ha * policy->relative_break;
        policy->has_relative_limit = true;
    }
    if (policy != nullptr && iter > 1 && max_delta_ha < policy->absolute_break_ha) {
        return true;
    }
    if (policy != nullptr && iter > 2 && policy->has_relative_limit
        && max_delta_ha < policy->relative_limit_ha) {
        return true;
    }
    return false;
}

bool blocked_davidson_iteration_is_complete(
    int iter,
    int max_iter,
    double max_delta_ha,
    LocalEigenvalueDeltaPolicy* local_policy
) {
    return local_delta_policy_accepts_iteration(iter, max_delta_ha, local_policy)
        || blocked_davidson_depth_limit_reached(iter, max_iter);
}

struct GeneralizedSubspaceRotation {
    std::vector<double> eigenvalues_ha;
    std::vector<Complex> eigenvectors_col_major;
    int h_applications = 0;
};

GeneralizedSubspaceRotation rotate_generalized_subspace(
    const std::vector<Complex>& basis,
    int n_pw,
    int n_vec,
    const HamiltonianOp& h_op,
    const HamiltonianOp& s_op
) {
    std::vector<Complex> h_basis(static_cast<std::size_t>(n_pw) * n_vec, Complex{0.0, 0.0});
    std::vector<Complex> s_basis(static_cast<std::size_t>(n_pw) * n_vec, Complex{0.0, 0.0});
    h_op(basis.data(), h_basis.data(), n_pw, n_vec);
    s_op(basis.data(), s_basis.data(), n_pw, n_vec);

    auto projected_h = gemm_ct_n(basis.data(), n_vec, h_basis.data(), n_vec, n_pw);
    auto projected_s = gemm_ct_n(basis.data(), n_vec, s_basis.data(), n_vec, n_pw);
    hermitianize_col_major(projected_h, n_vec);
    hermitianize_col_major(projected_s, n_vec);

    const auto rr = diagonalize_hermitian_generalized_dense(projected_h, projected_s, n_vec);
    std::vector<Complex> rotated(static_cast<std::size_t>(n_pw) * n_vec, Complex{0.0, 0.0});
    gemm_n_n(basis.data(), n_pw, n_vec, rr.eigenvectors_col_major.data(), n_vec, rotated.data());

    GeneralizedSubspaceRotation rotation;
    rotation.eigenvalues_ha.assign(
        rr.eigenvalues_ha.begin(),
        rr.eigenvalues_ha.begin() + n_vec);
    rotation.eigenvectors_col_major = std::move(rotated);
    rotation.h_applications = n_vec;
    return rotation;
}

double build_preconditioned_residual_correction(
    const Complex* h_col,
    const Complex* s_col,
    double ritz_value_ha,
    const std::vector<double>& preconditioner,
    int n_pw,
    Complex* correction
) {
    double residual_norm_sq = 0.0;
    for (int i = 0; i < n_pw; ++i) {
        const Complex residual = h_col[i] - ritz_value_ha * s_col[i];
        correction[i] = preconditioner[static_cast<std::size_t>(i)] * residual;
        residual_norm_sq += std::norm(residual);
    }
    return std::sqrt(residual_norm_sq);
}

struct EigenvalueBreakState {
    std::vector<double> previous_ritz_values_ha;
    std::vector<double> first_step_delta_ha;
    bool have_previous = false;
    bool have_first_step_delta = false;
};

bool should_stop_vasp_like(
    const std::vector<double>& current_ritz_values_ha,
    int n_bands,
    const MatFreeDavidsonOptions& opts,
    EigenvalueBreakState* state,
    double* max_eigenvalue_change_ha_out
) {
    if (max_eigenvalue_change_ha_out != nullptr) {
        *max_eigenvalue_change_ha_out = 0.0;
    }
    if (!opts.use_vasp_like_stop || state == nullptr || n_bands <= 0) {
        return false;
    }

    if (!state->have_previous) {
        state->previous_ritz_values_ha.assign(
            current_ritz_values_ha.begin(),
            current_ritz_values_ha.begin() + n_bands
        );
        state->have_previous = true;
        return false;
    }

    std::vector<double> deltas_ha(static_cast<std::size_t>(n_bands), 0.0);
    double max_delta_ha = 0.0;
    for (int j = 0; j < n_bands; ++j) {
        const double delta_ha = std::abs(
            current_ritz_values_ha[static_cast<std::size_t>(j)]
            - state->previous_ritz_values_ha[static_cast<std::size_t>(j)]
        );
        deltas_ha[static_cast<std::size_t>(j)] = delta_ha;
        max_delta_ha = std::max(max_delta_ha, delta_ha);
    }
    if (max_eigenvalue_change_ha_out != nullptr) {
        *max_eigenvalue_change_ha_out = max_delta_ha;
    }

    if (!state->have_first_step_delta) {
        state->first_step_delta_ha = deltas_ha;
        state->have_first_step_delta = true;
    }

    int n_satisfied = 0;
    for (int j = 0; j < n_bands; ++j) {
        const double delta_ha = deltas_ha[static_cast<std::size_t>(j)];
        const bool abs_ok = opts.eigenvalue_abs_break_ha > 0.0
            && delta_ha <= opts.eigenvalue_abs_break_ha;

        bool rel_ok = false;
        if (opts.eigenvalue_rel_break > 0.0 && state->have_first_step_delta) {
            const double first_delta_ha = state->first_step_delta_ha[static_cast<std::size_t>(j)];
            rel_ok = delta_ha <= opts.eigenvalue_rel_break * first_delta_ha;
        }

        if (abs_ok || rel_ok) {
            ++n_satisfied;
        }
    }

    state->previous_ritz_values_ha.assign(
        current_ritz_values_ha.begin(),
        current_ritz_values_ha.begin() + n_bands
    );
    return n_satisfied == n_bands;
}

void finalize_result(
    MatFreeDavidsonResult* result,
    const std::vector<double>& eigenvalues_ha,
    const std::vector<Complex>& eigenvectors_col_major,
    int n_bands,
    bool converged,
    const std::string& stop_reason
) {
    if (result == nullptr) {
        return;
    }
    result->converged = converged;
    result->stop_reason = stop_reason;
    result->eigenvalues_ha.assign(
        eigenvalues_ha.begin(),
        eigenvalues_ha.begin() + n_bands
    );
    result->eigenvectors_col_major = eigenvectors_col_major;
}

} // anonymous namespace

MatFreeDavidsonResult davidson_eigensolver(
    const HamiltonianOp& h_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeDavidsonOptions& opts,
    const std::vector<Complex>& X0
) {
    if (n_pw <= 0) {
        throw std::invalid_argument("davidson_eigensolver: n_pw must be positive");
    }
    if (static_cast<int>(kinetic_diag.size()) != n_pw) {
        throw std::invalid_argument("davidson_eigensolver: kinetic_diag size must match n_pw");
    }

    const int n_bands = (opts.n_bands > 0) ? std::min(opts.n_bands, n_pw) : n_pw;

    // Dense fallback for small systems
    if (n_pw <= opts.dense_fallback_threshold) {
        return dense_fallback(h_op, n_pw, n_bands);
    }

    const int max_subspace = std::min(n_pw, n_bands * opts.max_subspace_factor);
    const int max_iter = opts.max_iter;
    const double tol = opts.tol;

    // Initial guess: sort PW indices by kinetic energy, pick n_bands lowest
    std::vector<int> sorted_idx(static_cast<std::size_t>(n_pw));
    std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
    std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int a, int b) {
        return kinetic_diag[static_cast<std::size_t>(a)] < kinetic_diag[static_cast<std::size_t>(b)];
    });

    // Subspace V: n_pw × n_sub (column-major), starts with n_bands columns
    int n_sub = 0;
    std::vector<Complex> V(static_cast<std::size_t>(n_pw) * max_subspace, Complex{0.0, 0.0});
    std::vector<Complex> HV(static_cast<std::size_t>(n_pw) * max_subspace, Complex{0.0, 0.0});

    if (!X0.empty() && static_cast<int>(X0.size()) == n_pw * n_bands) {
        // Use provided initial guess
        for (int j = 0; j < n_bands; ++j) {
            for (int i = 0; i < n_pw; ++i) {
                V[static_cast<std::size_t>(i + n_pw * j)] = X0[static_cast<std::size_t>(i + n_pw * j)];
            }
        }
        n_sub = orthonormalize_columns(V.data(), n_pw, n_bands);
    } else {
        // Identity-like initial guess based on sorted kinetic energy
        for (int j = 0; j < n_bands; ++j) {
            V[static_cast<std::size_t>(sorted_idx[static_cast<std::size_t>(j)] + n_pw * j)] = Complex{1.0, 0.0};
        }
        n_sub = orthonormalize_columns(V.data(), n_pw, n_bands);
    }

    if (n_sub < n_bands) {
        throw std::runtime_error("davidson_eigensolver: could not form enough initial vectors");
    }

    // Apply H to initial subspace
    int n_matvec = 0;
    h_op(V.data(), HV.data(), n_pw, n_sub);
    n_matvec += n_sub;

    // Projected Hamiltonian H_proj = V† · HV (n_sub × n_sub)
    auto H_proj = gemm_ct_n(V.data(), n_sub, HV.data(), n_sub, n_pw);

    MatFreeDavidsonResult result;
    result.n_pw = n_pw;
    result.n_bands = n_bands;
    result.method = "davidson";
    EigenvalueBreakState eigenvalue_break_state;

    for (int iter = 1; iter <= max_iter; ++iter) {
        // Rayleigh-Ritz: diagonalize projected H
        auto rr = diagonalize_hermitian_dense(H_proj, n_sub);

        // Compute Ritz vectors X = V · S and HX = HV · S (only first n_bands)
        std::vector<Complex> X(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        std::vector<Complex> HX(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        gemm_n_n(V.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), n_bands, X.data());
        gemm_n_n(HV.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), n_bands, HX.data());

        // Compute residuals R = HX - X * diag(theta)
        std::vector<Complex> R(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        double max_rnorm = 0.0;
        int n_converged = 0;
        std::vector<double> rnorms(static_cast<std::size_t>(n_bands), 0.0);

        for (int j = 0; j < n_bands; ++j) {
            const double theta = rr.eigenvalues_ha[static_cast<std::size_t>(j)];
            double rnorm_sq = 0.0;
            for (int i = 0; i < n_pw; ++i) {
                const auto idx = static_cast<std::size_t>(i + n_pw * j);
                R[idx] = HX[idx] - theta * X[idx];
                rnorm_sq += std::norm(R[idx]);
            }
            const double rnorm = std::sqrt(rnorm_sq);
            rnorms[static_cast<std::size_t>(j)] = rnorm;
            max_rnorm = std::max(max_rnorm, rnorm);
            if (rnorm < tol) {
                ++n_converged;
            }
        }

        result.max_residual_norm = max_rnorm;
        result.iterations = iter;
        result.n_matvec = n_matvec;

        // Residual-based convergence for the exact eigensolver mode.
        if (n_converged == n_bands) {
            finalize_result(
                &result,
                rr.eigenvalues_ha,
                X,
                n_bands,
                true,
                "residual_tolerance"
            );
            return result;
        }

        if (opts.use_vasp_like_stop) {
            double max_eigenvalue_change_ha = 0.0;
            const bool eigenvalue_stop = should_stop_vasp_like(
                rr.eigenvalues_ha,
                n_bands,
                opts,
                &eigenvalue_break_state,
                &max_eigenvalue_change_ha
            );
            result.max_eigenvalue_change_ha = max_eigenvalue_change_ha;
            if (eigenvalue_stop) {
                finalize_result(
                    &result,
                    rr.eigenvalues_ha,
                    X,
                    n_bands,
                    true,
                    "eigenvalue_change"
                );
                return result;
            }
            if (iter == max_iter) {
                finalize_result(
                    &result,
                    rr.eigenvalues_ha,
                    X,
                    n_bands,
                    true,
                    "max_depth"
                );
                return result;
            }
        }

        // Precondition residuals (TPA preconditioner)
        // For each unconverged band j, compute mean kinetic energy
        // mean_kin[j] = sum_i |X_j(G_i)|^2 * T(G_i)
        // P[i,j] = mean_kin[j] / (mean_kin[j] + T(G_i))
        int n_new = 0;
        std::vector<Complex> T_new(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});

        for (int j = 0; j < n_bands; ++j) {
            if (rnorms[static_cast<std::size_t>(j)] < tol) {
                continue; // Already converged
            }

            // Compute mean kinetic energy for band j
            double mean_kin = 0.0;
            for (int i = 0; i < n_pw; ++i) {
                mean_kin += std::norm(X[static_cast<std::size_t>(i + n_pw * j)]) *
                            kinetic_diag[static_cast<std::size_t>(i)];
            }

            Complex* t_j = T_new.data() + static_cast<std::ptrdiff_t>(n_new) * n_pw;
            if (mean_kin > 1e-10) {
                // TPA preconditioner
                for (int i = 0; i < n_pw; ++i) {
                    const double t_i = kinetic_diag[static_cast<std::size_t>(i)];
                    const double p = mean_kin / (mean_kin + t_i);
                    t_j[i] = p * R[static_cast<std::size_t>(i + n_pw * j)];
                }
            } else {
                // Fallback: simple preconditioner
                const double ecut_ref = std::max(1e-10, ecut_ha);
                for (int i = 0; i < n_pw; ++i) {
                    const double t_i = kinetic_diag[static_cast<std::size_t>(i)];
                    const double p = 1.0 / std::max(1.0, t_i / (1.5 * ecut_ref));
                    t_j[i] = p * R[static_cast<std::size_t>(i + n_pw * j)];
                }
            }
            ++n_new;
        }

        if (n_new == 0) {
            // No new directions — shouldn't happen if not converged
            break;
        }

        // Orthogonalize new directions against V
        orthogonalize_against(V.data(), n_sub, T_new.data(), n_new, n_pw);
        // Orthonormalize among themselves
        n_new = orthonormalize_columns(T_new.data(), n_pw, n_new);
        if (n_new == 0) {
            // All directions were linearly dependent
            break;
        }

        // Check if restart is needed
        if (n_sub + n_new > max_subspace) {
            // Restart: collapse V → X_ritz, HV → HX_ritz
            for (int j = 0; j < n_bands; ++j) {
                Complex* v_j = V.data() + static_cast<std::ptrdiff_t>(j) * n_pw;
                Complex* hv_j = HV.data() + static_cast<std::ptrdiff_t>(j) * n_pw;
                for (int i = 0; i < n_pw; ++i) {
                    v_j[i] = X[static_cast<std::size_t>(i + n_pw * j)];
                    hv_j[i] = HX[static_cast<std::size_t>(i + n_pw * j)];
                }
            }
            n_sub = orthonormalize_columns(V.data(), n_pw, n_bands);
            if (n_sub < n_bands) {
                throw std::runtime_error("davidson_eigensolver: restart rank collapse");
            }

            // Re-apply H to the restarted basis (it changed due to reorthonormalization)
            h_op(V.data(), HV.data(), n_pw, n_sub);
            n_matvec += n_sub;

            // Recompute H_proj
            H_proj = gemm_ct_n(V.data(), n_sub, HV.data(), n_sub, n_pw);

            // Re-orthogonalize new directions against restarted V
            orthogonalize_against(V.data(), n_sub, T_new.data(), n_new, n_pw);
            n_new = orthonormalize_columns(T_new.data(), n_pw, n_new);
            if (n_new == 0) {
                continue;
            }

            // Truncate if still exceeding
            if (n_sub + n_new > max_subspace) {
                n_new = max_subspace - n_sub;
            }
            if (n_new <= 0) {
                continue;
            }
        }

        // Append new directions to V
        for (int j = 0; j < n_new; ++j) {
            Complex* v_new = V.data() + static_cast<std::ptrdiff_t>(n_sub + j) * n_pw;
            const Complex* t_j = T_new.data() + static_cast<std::ptrdiff_t>(j) * n_pw;
            for (int i = 0; i < n_pw; ++i) {
                v_new[i] = t_j[i];
            }
        }

        // Apply H to new directions only
        Complex* hv_new = HV.data() + static_cast<std::ptrdiff_t>(n_sub) * n_pw;
        const Complex* v_new = V.data() + static_cast<std::ptrdiff_t>(n_sub) * n_pw;
        h_op(v_new, hv_new, n_pw, n_new);
        n_matvec += n_new;

        // Update projected Hamiltonian incrementally
        const int old_sub = n_sub;
        n_sub += n_new;

        // Resize H_proj to n_sub × n_sub
        std::vector<Complex> H_proj_new(static_cast<std::size_t>(n_sub) * n_sub, Complex{0.0, 0.0});
        // Copy old block
        for (int j = 0; j < old_sub; ++j) {
            for (int i = 0; i < old_sub; ++i) {
                H_proj_new[static_cast<std::size_t>(i + n_sub * j)] =
                    H_proj[static_cast<std::size_t>(i + old_sub * j)];
            }
        }
        // Compute new columns: V_old† · HV_new (old_sub × n_new)
        auto block_top = gemm_ct_n(V.data(), old_sub, hv_new, n_new, n_pw);
        for (int j = 0; j < n_new; ++j) {
            for (int i = 0; i < old_sub; ++i) {
                H_proj_new[static_cast<std::size_t>(i + n_sub * (old_sub + j))] =
                    block_top[static_cast<std::size_t>(i + old_sub * j)];
                // Hermitian: fill lower-left
                H_proj_new[static_cast<std::size_t>((old_sub + j) + n_sub * i)] =
                    std::conj(block_top[static_cast<std::size_t>(i + old_sub * j)]);
            }
        }
        // Compute new diagonal block: V_new† · HV_new (n_new × n_new)
        auto block_diag = gemm_ct_n(v_new, n_new, hv_new, n_new, n_pw);
        for (int j = 0; j < n_new; ++j) {
            for (int i = 0; i < n_new; ++i) {
                H_proj_new[static_cast<std::size_t>((old_sub + i) + n_sub * (old_sub + j))] =
                    block_diag[static_cast<std::size_t>(i + n_new * j)];
            }
        }

        H_proj = std::move(H_proj_new);
    }

    // Did not converge — return best result so far
    // Do one last Rayleigh-Ritz
    auto rr = diagonalize_hermitian_dense(H_proj, n_sub);
    result.eigenvalues_ha.assign(
        rr.eigenvalues_ha.begin(),
        rr.eigenvalues_ha.begin() + std::min(n_bands, n_sub)
    );

    std::vector<Complex> X(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
    const int n_extract = std::min(n_bands, n_sub);
    gemm_n_n(V.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), n_extract, X.data());
    result.stop_reason = "stagnated";
    result.eigenvectors_col_major = std::move(X);
    return result;
}

namespace {

void copy_column(
    const std::vector<Complex>& src,
    int src_col,
    int n_pw,
    Complex* dst
) {
    const Complex* col = src.data() + static_cast<std::ptrdiff_t>(src_col) * n_pw;
    for (int i = 0; i < n_pw; ++i) {
        dst[i] = col[i];
    }
}

void store_column(
    const Complex* src,
    int n_pw,
    int dst_col,
    std::vector<Complex>* dst
) {
    Complex* col = dst->data() + static_cast<std::ptrdiff_t>(dst_col) * n_pw;
    for (int i = 0; i < n_pw; ++i) {
        col[i] = src[i];
    }
}

std::vector<double> vasp_tap_preconditioner_ha(
    const Complex* x,
    const std::vector<double>& kinetic_diag_ha,
    int n_pw
) {
    double ekin = 0.0;
    for (int i = 0; i < n_pw; ++i) {
        ekin += std::norm(x[i]) * kinetic_diag_ha[static_cast<std::size_t>(i)];
    }
    ekin = std::max(ekin, 2.0 * EV_TO_HA);
    ekin *= 1.5;
    const double fakt = 2.0 / ekin;

    std::vector<double> precon(static_cast<std::size_t>(n_pw), 0.0);
    for (int i = 0; i < n_pw; ++i) {
        const double xratio = kinetic_diag_ha[static_cast<std::size_t>(i)] / ekin;
        const double x2 = 27.0 + xratio * (18.0 + xratio * (12.0 + 8.0 * xratio));
        const double x4 = xratio * xratio * xratio * xratio;
        precon[static_cast<std::size_t>(i)] = x2 / (x2 + 16.0 * x4) * fakt;
    }
    return precon;
}

std::vector<Complex> first_columns(
    const std::vector<Complex>& matrix,
    int rows,
    int cols,
    int keep_cols
) {
    (void)cols;
    std::vector<Complex> out(static_cast<std::size_t>(rows) * keep_cols, Complex{0.0, 0.0});
    for (int col = 0; col < keep_cols; ++col) {
        for (int row = 0; row < rows; ++row) {
            out[static_cast<std::size_t>(row + rows * col)] =
                matrix[static_cast<std::size_t>(row + rows * col)];
        }
    }
    return out;
}

} // anonymous namespace

InitialSubspacePreparationDiagnostic diagnose_generalized_initial_subspace_preparation(
    const HamiltonianOp& s_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    int n_bands,
    bool assume_initial_guess_is_orthonormal,
    const std::vector<Complex>& X0
) {
    if (n_pw <= 0) {
        throw std::invalid_argument("diagnose_generalized_initial_subspace_preparation: n_pw must be positive");
    }
    if (n_bands <= 0 || n_bands > n_pw) {
        throw std::invalid_argument("diagnose_generalized_initial_subspace_preparation: invalid n_bands");
    }
    if (static_cast<int>(kinetic_diag.size()) != n_pw) {
        throw std::invalid_argument(
            "diagnose_generalized_initial_subspace_preparation: kinetic_diag size must match n_pw");
    }

    InitialSubspacePreparationDiagnostic diagnostic;
    diagnostic.used_supplied_subspace = has_complete_initial_subspace(X0, n_pw, n_bands);
    diagnostic.n_vectors = n_bands;
    prepare_generalized_initial_subspace(
        X0,
        kinetic_diag,
        n_pw,
        n_bands,
        assume_initial_guess_is_orthonormal,
        s_op,
        &diagnostic.prepared_vectors_col_major);

    std::vector<Complex> s_prepared(
        static_cast<std::size_t>(n_pw) * n_bands,
        Complex{0.0, 0.0});
    s_op(
        diagnostic.prepared_vectors_col_major.data(),
        s_prepared.data(),
        n_pw,
        n_bands);
    const auto prepared_overlap = gemm_ct_n(
        diagnostic.prepared_vectors_col_major.data(),
        n_bands,
        s_prepared.data(),
        n_bands,
        n_pw);
    diagnostic.prepared_s_orthonormality_err =
        max_identity_deviation_col_major(prepared_overlap, n_bands);
    return diagnostic;
}

BlockedDavidsonCorrectionDiagnostic diagnose_blocked_davidson_preconditioned_residual(
    const std::vector<Complex>& h_col,
    const std::vector<Complex>& s_col,
    const std::vector<double>& preconditioner,
    double ritz_value_ha,
    int n_pw
) {
    if (n_pw <= 0) {
        throw std::invalid_argument("diagnose_blocked_davidson_preconditioned_residual: n_pw must be positive");
    }
    if (static_cast<int>(h_col.size()) != n_pw
        || static_cast<int>(s_col.size()) != n_pw
        || static_cast<int>(preconditioner.size()) != n_pw) {
        throw std::invalid_argument(
            "diagnose_blocked_davidson_preconditioned_residual: input sizes must match n_pw");
    }

    BlockedDavidsonCorrectionDiagnostic diagnostic;
    diagnostic.n_pw = n_pw;
    diagnostic.residual_col.assign(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0});
    diagnostic.correction_col.assign(static_cast<std::size_t>(n_pw), Complex{0.0, 0.0});
    for (int i = 0; i < n_pw; ++i) {
        diagnostic.residual_col[static_cast<std::size_t>(i)] =
            h_col[static_cast<std::size_t>(i)] - ritz_value_ha * s_col[static_cast<std::size_t>(i)];
    }
    diagnostic.residual_norm = build_preconditioned_residual_correction(
        h_col.data(),
        s_col.data(),
        ritz_value_ha,
        preconditioner,
        n_pw,
        diagnostic.correction_col.data());
    double correction_norm_sq = 0.0;
    for (const auto& value : diagnostic.correction_col) {
        correction_norm_sq += std::norm(value);
    }
    diagnostic.correction_norm = std::sqrt(correction_norm_sq);
    return diagnostic;
}

MatFreeDavidsonResult generalized_vasp_blocked_davidson_eigensolver(
    const HamiltonianOp& h_op,
    const HamiltonianOp& s_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeDavidsonOptions& opts,
    int nsim,
    const std::vector<Complex>& X0
) {
    (void)ecut_ha;
    if (n_pw <= 0) {
        throw std::invalid_argument("generalized_vasp_blocked_davidson_eigensolver: n_pw must be positive");
    }
    if (static_cast<int>(kinetic_diag.size()) != n_pw) {
        throw std::invalid_argument(
            "generalized_vasp_blocked_davidson_eigensolver: kinetic_diag size must match n_pw");
    }
    const int n_bands = (opts.n_bands > 0) ? std::min(opts.n_bands, n_pw) : n_pw;
    const int niter = std::max(2, opts.max_iter);
    const int block_nsim = std::max(1, std::min(nsim, n_bands));

    std::vector<Complex> states;
    prepare_generalized_initial_subspace(
        X0,
        kinetic_diag,
        n_pw,
        n_bands,
        opts.assume_initial_guess_is_orthonormal,
        s_op,
        &states);

    std::vector<Complex> s_states(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
    s_op(states.data(), s_states.data(), n_pw, n_bands);

    std::vector<Complex> h_initial(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
    h_op(states.data(), h_initial.data(), n_pw, n_bands);
    int n_matvec = n_bands;
    int n_eigen_minimizations = 0;

    std::vector<double> eps_initial_ha(static_cast<std::size_t>(n_bands), 0.0);
    std::vector<std::vector<double>> precon_by_band(static_cast<std::size_t>(n_bands));
    for (int band = 0; band < n_bands; ++band) {
        const Complex* x = states.data() + static_cast<std::ptrdiff_t>(band) * n_pw;
        const Complex* hx = h_initial.data() + static_cast<std::ptrdiff_t>(band) * n_pw;
        const Complex* sx = s_states.data() + static_cast<std::ptrdiff_t>(band) * n_pw;
        const Complex num = s_inner_product(x, hx, n_pw);
        const Complex den = s_inner_product(x, sx, n_pw);
        eps_initial_ha[static_cast<std::size_t>(band)] = std::real(num / den);
        precon_by_band[static_cast<std::size_t>(band)] =
            vasp_tap_preconditioner_ha(x, kinetic_diag, n_pw);
    }
    MatFreeDavidsonResult result;
    result.n_pw = n_pw;
    result.n_bands = n_bands;
    result.method = "generalized_vasp_blocked_davidson";

    double max_last_residual = 0.0;
    double weighted_eigenvalue_change_ha = 0.0;
    bool has_weighted_eigenvalue_change = !opts.raw_occupations.empty();
    std::vector<double> eigenvalue_change_by_band_ha(
        static_cast<std::size_t>(n_bands),
        0.0);
    int max_actual_iter = 0;
    for (int block_start = 0; block_start < n_bands; block_start += block_nsim) {
        const int m = std::min(block_nsim, n_bands - block_start);
        const int max_sub = niter * m;
        std::vector<Complex> V(static_cast<std::size_t>(n_pw) * max_sub, Complex{0.0, 0.0});
        std::vector<Complex> SV(static_cast<std::size_t>(n_pw) * max_sub, Complex{0.0, 0.0});
        std::vector<Complex> HV(static_cast<std::size_t>(n_pw) * max_sub, Complex{0.0, 0.0});
        for (int p = 0; p < m; ++p) {
            copy_column(states, block_start + p, n_pw, V.data() + static_cast<std::ptrdiff_t>(p) * n_pw);
            copy_column(s_states, block_start + p, n_pw, SV.data() + static_cast<std::ptrdiff_t>(p) * n_pw);
        }
        h_op(V.data(), HV.data(), n_pw, m);
        n_matvec += m;

        std::vector<Complex> ceig_keep;
        std::vector<double> current_eval(static_cast<std::size_t>(m), 0.0);
        for (int p = 0; p < m; ++p) {
            current_eval[static_cast<std::size_t>(p)] =
                eps_initial_ha[static_cast<std::size_t>(block_start + p)];
        }
        int n_sub = m;
        auto delta_policy = make_local_eigenvalue_delta_policy(opts);
        for (int iter = 1; iter <= niter; ++iter) {
            auto H_proj = gemm_ct_n(V.data(), n_sub, HV.data(), n_sub, n_pw);
            auto S_proj = gemm_ct_n(V.data(), n_sub, SV.data(), n_sub, n_pw);
            hermitianize_col_major(H_proj, n_sub);
            hermitianize_col_major(S_proj, n_sub);
            const auto rr = diagonalize_hermitian_generalized_dense(H_proj, S_proj, n_sub);
            ceig_keep = first_columns(rr.eigenvectors_col_major, n_sub, n_sub, m);
            std::vector<Complex> block_ritz(static_cast<std::size_t>(n_pw) * m, Complex{0.0, 0.0});
            std::vector<Complex> h_block_ritz(static_cast<std::size_t>(n_pw) * m, Complex{0.0, 0.0});
            std::vector<Complex> s_block_ritz(static_cast<std::size_t>(n_pw) * m, Complex{0.0, 0.0});
            gemm_n_n(V.data(), n_pw, n_sub, ceig_keep.data(), m, block_ritz.data());
            gemm_n_n(HV.data(), n_pw, n_sub, ceig_keep.data(), m, h_block_ritz.data());
            gemm_n_n(SV.data(), n_pw, n_sub, ceig_keep.data(), m, s_block_ritz.data());

            double demax = 0.0;
            for (int p = 0; p < m; ++p) {
                const double eval = rr.eigenvalues_ha[static_cast<std::size_t>(p)];
                const double delta_eval =
                    eval - current_eval[static_cast<std::size_t>(p)];
                demax = std::max(demax, std::abs(delta_eval));
                const int band = block_start + p;
                eigenvalue_change_by_band_ha[static_cast<std::size_t>(band)] += delta_eval;
                if (has_weighted_eigenvalue_change
                    && band < static_cast<int>(opts.raw_occupations.size())) {
                    weighted_eigenvalue_change_ha +=
                        opts.raw_occupations[static_cast<std::size_t>(band)] * delta_eval;
                }
                current_eval[static_cast<std::size_t>(p)] = eval;
            }

            const bool stop = blocked_davidson_iteration_is_complete(
                iter, niter, demax, &delta_policy);
            if (stop) {
                max_actual_iter = std::max(max_actual_iter, iter);
                break;
            }
            n_eigen_minimizations += m;

            if (n_sub >= max_sub) {
                max_actual_iter = std::max(max_actual_iter, iter);
                break;
            }

            int n_new = 0;
            std::vector<Complex> T_new(static_cast<std::size_t>(n_pw) * m, Complex{0.0, 0.0});
            std::vector<Complex> ST_new(static_cast<std::size_t>(n_pw) * m, Complex{0.0, 0.0});
            for (int p = 0; p < m; ++p) {
                const int band = block_start + p;
                const Complex* h_col = h_block_ritz.data() + static_cast<std::ptrdiff_t>(p) * n_pw;
                const Complex* s_col = s_block_ritz.data() + static_cast<std::ptrdiff_t>(p) * n_pw;
                Complex* next = T_new.data() + static_cast<std::ptrdiff_t>(n_new) * n_pw;
                const double residual_norm = build_preconditioned_residual_correction(
                    h_col,
                    s_col,
                    current_eval[static_cast<std::size_t>(p)],
                    precon_by_band[static_cast<std::size_t>(band)],
                    n_pw,
                    next);
                max_last_residual = std::max(max_last_residual, residual_norm);
                ++n_new;
            }

            s_op(T_new.data(), ST_new.data(), n_pw, n_new);
            if (block_start > 0) {
                s_orthogonalize_against(
                    states.data(),
                    s_states.data(),
                    block_start,
                    T_new.data(),
                    ST_new.data(),
                    n_new,
                    n_pw);
            }
            const int right_count = n_bands - (block_start + m);
            if (right_count > 0) {
                s_orthogonalize_against(
                    states.data() + static_cast<std::ptrdiff_t>(block_start + m) * n_pw,
                    s_states.data() + static_cast<std::ptrdiff_t>(block_start + m) * n_pw,
                    right_count,
                    T_new.data(),
                    ST_new.data(),
                    n_new,
                    n_pw);
            }
            s_orthogonalize_against(V.data(), SV.data(), n_sub, T_new.data(), ST_new.data(), n_new, n_pw);
            n_new = s_orthonormalize_columns(T_new.data(), ST_new.data(), n_pw, n_new, s_op);
            if (n_new == 0) {
                max_actual_iter = std::max(max_actual_iter, iter);
                break;
            }
            if (n_sub + n_new > max_sub) {
                n_new = max_sub - n_sub;
            }
            if (n_new <= 0) {
                max_actual_iter = std::max(max_actual_iter, iter);
                break;
            }

            for (int p = 0; p < n_new; ++p) {
                for (int i = 0; i < n_pw; ++i) {
                    V[static_cast<std::size_t>(i + n_pw * (n_sub + p))] =
                        T_new[static_cast<std::size_t>(i + n_pw * p)];
                    SV[static_cast<std::size_t>(i + n_pw * (n_sub + p))] =
                        ST_new[static_cast<std::size_t>(i + n_pw * p)];
                }
            }
            h_op(
                V.data() + static_cast<std::ptrdiff_t>(n_sub) * n_pw,
                HV.data() + static_cast<std::ptrdiff_t>(n_sub) * n_pw,
                n_pw,
                n_new);
            n_matvec += n_new;
            n_sub += n_new;

            const bool full_subspace_is_s_orthonormal = s_cholesky_orthonormalize_columns(
                V.data(),
                SV.data(),
                n_pw,
                n_sub,
                s_op);
            if (!full_subspace_is_s_orthonormal) {
                max_actual_iter = std::max(max_actual_iter, iter);
                break;
            }
            h_op(V.data(), HV.data(), n_pw, n_sub);
            n_matvec += n_sub;
        }

        std::vector<Complex> block_states(static_cast<std::size_t>(n_pw) * m, Complex{0.0, 0.0});
        gemm_n_n(V.data(), n_pw, n_sub, ceig_keep.data(), m, block_states.data());
        for (int p = 0; p < m; ++p) {
            store_column(
                block_states.data() + static_cast<std::ptrdiff_t>(p) * n_pw,
                n_pw,
                block_start + p,
                &states);
        }
        s_op(states.data(), s_states.data(), n_pw, n_bands);
    }

    const int final_s_rank = s_orthonormalize_columns(
        states.data(),
        s_states.data(),
        n_pw,
        n_bands,
        s_op);
    if (final_s_rank < n_bands) {
        throw std::runtime_error(
            "generalized_vasp_blocked_davidson_eigensolver: final states are not full rank in S metric");
    }

    auto final_rotation = rotate_generalized_subspace(states, n_pw, n_bands, h_op, s_op);
    n_matvec += final_rotation.h_applications;

    result.eigenvalues_ha = std::move(final_rotation.eigenvalues_ha);
    result.eigenvectors_col_major = std::move(final_rotation.eigenvectors_col_major);
    result.iterations = max_actual_iter;
    result.n_matvec = n_matvec;
    result.n_eigen_minimizations = n_eigen_minimizations;
    result.max_residual_norm = max_last_residual;
    if (has_weighted_eigenvalue_change) {
        result.weighted_eigenvalue_change_ha = weighted_eigenvalue_change_ha;
    }
    result.eigenvalue_change_by_band_ha = std::move(eigenvalue_change_by_band_ha);
    result.initial_eigenvalues_ha = std::move(eps_initial_ha);
    result.converged = false;
    result.stop_reason = "generalized_vasp_blocked_davidson";
    return result;
}

MatFreeDavidsonResult generalized_davidson_eigensolver(
    const HamiltonianOp& h_op,
    const HamiltonianOp& s_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeDavidsonOptions& opts,
    const std::vector<Complex>& X0
) {
    if (n_pw <= 0) {
        throw std::invalid_argument("generalized_davidson_eigensolver: n_pw must be positive");
    }
    if (static_cast<int>(kinetic_diag.size()) != n_pw) {
        throw std::invalid_argument(
            "generalized_davidson_eigensolver: kinetic_diag size must match n_pw");
    }

    const int n_bands = (opts.n_bands > 0) ? std::min(opts.n_bands, n_pw) : n_pw;
    if (n_pw <= opts.dense_fallback_threshold) {
        return dense_generalized_fallback(h_op, s_op, n_pw, n_bands);
    }

    const int subspace_factor = std::max(2, opts.max_subspace_factor);
    const int max_subspace = std::min(n_pw, std::max(n_bands, n_bands * subspace_factor));
    const int max_iter = opts.max_iter;
    const double tol = opts.tol;

    std::vector<int> sorted_idx(static_cast<std::size_t>(n_pw));
    std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
    std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int a, int b) {
        return kinetic_diag[static_cast<std::size_t>(a)] < kinetic_diag[static_cast<std::size_t>(b)];
    });

    int n_sub = 0;
    std::vector<Complex> V(static_cast<std::size_t>(n_pw) * max_subspace, Complex{0.0, 0.0});
    std::vector<Complex> SV(static_cast<std::size_t>(n_pw) * max_subspace, Complex{0.0, 0.0});
    std::vector<Complex> HV(static_cast<std::size_t>(n_pw) * max_subspace, Complex{0.0, 0.0});

    if (!X0.empty() && static_cast<int>(X0.size()) == n_pw * n_bands) {
        for (int j = 0; j < n_bands; ++j) {
            for (int i = 0; i < n_pw; ++i) {
                V[static_cast<std::size_t>(i + n_pw * j)] =
                    X0[static_cast<std::size_t>(i + n_pw * j)];
            }
        }
        n_sub = s_orthonormalize_columns(V.data(), SV.data(), n_pw, n_bands, s_op);
    } else {
        for (int j = 0; j < n_bands; ++j) {
            V[static_cast<std::size_t>(sorted_idx[static_cast<std::size_t>(j)] + n_pw * j)] =
                Complex{1.0, 0.0};
        }
        n_sub = s_orthonormalize_columns(V.data(), SV.data(), n_pw, n_bands, s_op);
    }

    if (n_sub < n_bands) {
        throw std::runtime_error(
            "generalized_davidson_eigensolver: could not form enough initial vectors");
    }

    int n_matvec = 0;
    h_op(V.data(), HV.data(), n_pw, n_sub);
    n_matvec += n_sub;

    auto H_proj = gemm_ct_n(V.data(), n_sub, HV.data(), n_sub, n_pw);
    auto S_proj = gemm_ct_n(V.data(), n_sub, SV.data(), n_sub, n_pw);
    hermitianize_col_major(H_proj, n_sub);
    hermitianize_col_major(S_proj, n_sub);

    MatFreeDavidsonResult result;
    result.n_pw = n_pw;
    result.n_bands = n_bands;
    result.method = "generalized_davidson";
    EigenvalueBreakState eigenvalue_break_state;

    for (int iter = 1; iter <= max_iter; ++iter) {
        auto rr = diagonalize_hermitian_generalized_dense(H_proj, S_proj, n_sub);

        std::vector<Complex> X(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        std::vector<Complex> HX(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        std::vector<Complex> SX(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        gemm_n_n(V.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), n_bands, X.data());
        gemm_n_n(HV.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), n_bands, HX.data());
        gemm_n_n(SV.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), n_bands, SX.data());

        std::vector<Complex> R(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        double max_rnorm = 0.0;
        int n_converged = 0;
        std::vector<double> rnorms(static_cast<std::size_t>(n_bands), 0.0);

        for (int j = 0; j < n_bands; ++j) {
            const double theta = rr.eigenvalues_ha[static_cast<std::size_t>(j)];
            double rnorm_sq = 0.0;
            for (int i = 0; i < n_pw; ++i) {
                const auto idx = static_cast<std::size_t>(i + n_pw * j);
                R[idx] = HX[idx] - theta * SX[idx];
                rnorm_sq += std::norm(R[idx]);
            }
            const double rnorm = std::sqrt(rnorm_sq);
            rnorms[static_cast<std::size_t>(j)] = rnorm;
            max_rnorm = std::max(max_rnorm, rnorm);
            if (rnorm < tol) {
                ++n_converged;
            }
        }

        result.max_residual_norm = max_rnorm;
        result.iterations = iter;
        result.n_matvec = n_matvec;

        if (n_converged == n_bands) {
            finalize_result(
                &result,
                rr.eigenvalues_ha,
                X,
                n_bands,
                true,
                "residual_tolerance"
            );
            return result;
        }

        if (opts.use_vasp_like_stop) {
            double max_eigenvalue_change_ha = 0.0;
            const bool eigenvalue_stop = should_stop_vasp_like(
                rr.eigenvalues_ha,
                n_bands,
                opts,
                &eigenvalue_break_state,
                &max_eigenvalue_change_ha
            );
            result.max_eigenvalue_change_ha = max_eigenvalue_change_ha;
            if (eigenvalue_stop) {
                finalize_result(
                    &result,
                    rr.eigenvalues_ha,
                    X,
                    n_bands,
                    true,
                    "eigenvalue_change"
                );
                return result;
            }
            if (iter == max_iter) {
                finalize_result(
                    &result,
                    rr.eigenvalues_ha,
                    X,
                    n_bands,
                    true,
                    "max_depth"
                );
                return result;
            }
        }

        int n_new = 0;
        std::vector<Complex> T_new(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        std::vector<Complex> ST_new(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});

        for (int j = 0; j < n_bands; ++j) {
            if (rnorms[static_cast<std::size_t>(j)] < tol) {
                continue;
            }

            double mean_kin = 0.0;
            for (int i = 0; i < n_pw; ++i) {
                mean_kin += std::norm(X[static_cast<std::size_t>(i + n_pw * j)])
                    * kinetic_diag[static_cast<std::size_t>(i)];
            }

            Complex* t_j = T_new.data() + static_cast<std::ptrdiff_t>(n_new) * n_pw;
            if (mean_kin > 1e-10) {
                for (int i = 0; i < n_pw; ++i) {
                    const double t_i = kinetic_diag[static_cast<std::size_t>(i)];
                    const double p = mean_kin / (mean_kin + t_i);
                    t_j[i] = p * R[static_cast<std::size_t>(i + n_pw * j)];
                }
            } else {
                const double ecut_ref = std::max(1e-10, ecut_ha);
                for (int i = 0; i < n_pw; ++i) {
                    const double t_i = kinetic_diag[static_cast<std::size_t>(i)];
                    const double p = 1.0 / std::max(1.0, t_i / (1.5 * ecut_ref));
                    t_j[i] = p * R[static_cast<std::size_t>(i + n_pw * j)];
                }
            }
            ++n_new;
        }

        if (n_new == 0) {
            break;
        }

        s_op(T_new.data(), ST_new.data(), n_pw, n_new);
        s_orthogonalize_against(
            V.data(), SV.data(), n_sub, T_new.data(), ST_new.data(), n_new, n_pw);
        n_new = s_orthonormalize_columns(
            T_new.data(), ST_new.data(), n_pw, n_new, s_op);
        if (n_new == 0) {
            break;
        }

        if (n_sub + n_new > max_subspace) {
            for (int j = 0; j < n_bands; ++j) {
                Complex* v_j = V.data() + static_cast<std::ptrdiff_t>(j) * n_pw;
                for (int i = 0; i < n_pw; ++i) {
                    v_j[i] = X[static_cast<std::size_t>(i + n_pw * j)];
                }
            }
            n_sub = s_orthonormalize_columns(V.data(), SV.data(), n_pw, n_bands, s_op);
            if (n_sub < n_bands) {
                throw std::runtime_error("generalized_davidson_eigensolver: restart rank collapse");
            }
            h_op(V.data(), HV.data(), n_pw, n_sub);
            n_matvec += n_sub;
            H_proj = gemm_ct_n(V.data(), n_sub, HV.data(), n_sub, n_pw);
            S_proj = gemm_ct_n(V.data(), n_sub, SV.data(), n_sub, n_pw);
            hermitianize_col_major(H_proj, n_sub);
            hermitianize_col_major(S_proj, n_sub);

            s_op(T_new.data(), ST_new.data(), n_pw, n_new);
            s_orthogonalize_against(
                V.data(), SV.data(), n_sub, T_new.data(), ST_new.data(), n_new, n_pw);
            n_new = s_orthonormalize_columns(
                T_new.data(), ST_new.data(), n_pw, n_new, s_op);
            if (n_new == 0) {
                continue;
            }
            if (n_sub + n_new > max_subspace) {
                n_new = max_subspace - n_sub;
            }
            if (n_new <= 0) {
                continue;
            }
        }

        for (int j = 0; j < n_new; ++j) {
            Complex* v_new = V.data() + static_cast<std::ptrdiff_t>(n_sub + j) * n_pw;
            Complex* sv_new = SV.data() + static_cast<std::ptrdiff_t>(n_sub + j) * n_pw;
            const Complex* t_j = T_new.data() + static_cast<std::ptrdiff_t>(j) * n_pw;
            const Complex* st_j = ST_new.data() + static_cast<std::ptrdiff_t>(j) * n_pw;
            for (int i = 0; i < n_pw; ++i) {
                v_new[i] = t_j[i];
                sv_new[i] = st_j[i];
            }
        }

        Complex* hv_new = HV.data() + static_cast<std::ptrdiff_t>(n_sub) * n_pw;
        const Complex* v_new = V.data() + static_cast<std::ptrdiff_t>(n_sub) * n_pw;
        h_op(v_new, hv_new, n_pw, n_new);
        n_matvec += n_new;
        n_sub += n_new;

        H_proj = gemm_ct_n(V.data(), n_sub, HV.data(), n_sub, n_pw);
        S_proj = gemm_ct_n(V.data(), n_sub, SV.data(), n_sub, n_pw);
        hermitianize_col_major(H_proj, n_sub);
        hermitianize_col_major(S_proj, n_sub);
    }

    auto rr = diagonalize_hermitian_generalized_dense(H_proj, S_proj, n_sub);
    const int n_extract = std::min(n_bands, n_sub);
    result.eigenvalues_ha.assign(
        rr.eigenvalues_ha.begin(),
        rr.eigenvalues_ha.begin() + n_extract
    );
    std::vector<Complex> X(static_cast<std::size_t>(n_pw) * n_extract, Complex{0.0, 0.0});
    gemm_n_n(V.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), n_extract, X.data());
    result.stop_reason = "stagnated";
    result.eigenvectors_col_major = std::move(X);
    return result;
}

namespace {

std::vector<double> rayleigh_quotients_standard(
    const std::vector<Complex>& X,
    const std::vector<Complex>& HX,
    int n_pw,
    int n_vec
) {
    std::vector<double> values(static_cast<std::size_t>(n_vec), 0.0);
    for (int j = 0; j < n_vec; ++j) {
        Complex energy{0.0, 0.0};
        for (int i = 0; i < n_pw; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i + n_pw * j);
            energy += std::conj(X[idx]) * HX[idx];
        }
        values[static_cast<std::size_t>(j)] = std::real(energy);
    }
    return values;
}

std::vector<double> rayleigh_quotients_generalized(
    const std::vector<Complex>& X,
    const std::vector<Complex>& HX,
    const std::vector<Complex>& SX,
    int n_pw,
    int n_vec
) {
    std::vector<double> values(static_cast<std::size_t>(n_vec), 0.0);
    for (int j = 0; j < n_vec; ++j) {
        Complex num{0.0, 0.0};
        Complex den{0.0, 0.0};
        for (int i = 0; i < n_pw; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i + n_pw * j);
            num += std::conj(X[idx]) * HX[idx];
            den += std::conj(X[idx]) * SX[idx];
        }
        const double denom = std::max(1e-14, std::real(den));
        values[static_cast<std::size_t>(j)] = std::real(num) / denom;
    }
    return values;
}

void copy_column_block(
    const std::vector<Complex>& src,
    int n_pw,
    int src_offset,
    int n_cols,
    std::vector<Complex>* dst
) {
    dst->assign(static_cast<std::size_t>(n_pw * n_cols), Complex{0.0, 0.0});
    for (int j = 0; j < n_cols; ++j) {
        for (int i = 0; i < n_pw; ++i) {
            (*dst)[static_cast<std::size_t>(i + n_pw * j)] =
                src[static_cast<std::size_t>(i + n_pw * (src_offset + j))];
        }
    }
}

void write_column_block(
    const std::vector<Complex>& src,
    int n_pw,
    int dst_offset,
    int n_cols,
    std::vector<Complex>* dst
) {
    for (int j = 0; j < n_cols; ++j) {
        for (int i = 0; i < n_pw; ++i) {
            (*dst)[static_cast<std::size_t>(i + n_pw * (dst_offset + j))] =
                src[static_cast<std::size_t>(i + n_pw * j)];
        }
    }
}

std::vector<int> make_block_depth_limits(
    int block_start,
    int block_len,
    const MatFreeDavidsonOptions& opts
) {
    std::vector<int> limits(static_cast<std::size_t>(block_len), std::max(1, opts.max_iter));
    const bool have_raw_occ = static_cast<int>(opts.raw_occupations.size()) >= block_start + block_len;
    for (int j = 0; j < block_len; ++j) {
        if (!have_raw_occ) {
            continue;
        }
        const double raw_occ = opts.raw_occupations[static_cast<std::size_t>(block_start + j)];
        if (raw_occ < opts.weimin) {
            limits[static_cast<std::size_t>(j)] = std::min(2, std::max(1, opts.max_iter));
        }
    }
    return limits;
}

} // anonymous namespace

MatFreeDavidsonResult blocked_davidson_eigensolver(
    const HamiltonianOp& h_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeDavidsonOptions& opts,
    const std::vector<Complex>& X0
) {
    if (n_pw <= 0) {
        throw std::invalid_argument("blocked_davidson_eigensolver: n_pw must be positive");
    }
    if (static_cast<int>(kinetic_diag.size()) != n_pw) {
        throw std::invalid_argument("blocked_davidson_eigensolver: kinetic_diag size must match n_pw");
    }

    const int n_bands = (opts.n_bands > 0) ? std::min(opts.n_bands, n_pw) : n_pw;
    if (n_pw <= opts.dense_fallback_threshold) {
        return dense_fallback(h_op, n_pw, n_bands);
    }

    const int block_size = std::min(
        n_bands,
        (opts.block_size > 0) ? opts.block_size : n_bands
    );
    const int max_subspace = std::min(
        n_pw,
        std::max(block_size, block_size * std::max(2, std::max(opts.max_subspace_factor, opts.max_iter)))
    );

    std::vector<int> sorted_idx(static_cast<std::size_t>(n_pw));
    std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
    std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int a, int b) {
        return kinetic_diag[static_cast<std::size_t>(a)] < kinetic_diag[static_cast<std::size_t>(b)];
    });

    std::vector<Complex> X_all(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
    if (!X0.empty() && static_cast<int>(X0.size()) == n_pw * n_bands) {
        X_all = X0;
    } else {
        for (int j = 0; j < n_bands; ++j) {
            X_all[static_cast<std::size_t>(sorted_idx[static_cast<std::size_t>(j)] + n_pw * j)] =
                Complex{1.0, 0.0};
        }
    }
    if (!opts.assume_initial_guess_is_orthonormal) {
        const int init_rank = orthonormalize_columns(X_all.data(), n_pw, n_bands);
        if (init_rank < n_bands) {
            throw std::runtime_error("blocked_davidson_eigensolver: could not form enough initial vectors");
        }
    }

    std::vector<double> eigenvalues_all(static_cast<std::size_t>(n_bands), 0.0);
    int n_matvec = 0;
    int n_eigen_minimizations = 0;
    int max_depth_used = 1;
    double max_residual_norm = 0.0;
    double max_eigenvalue_change_ha = 0.0;

    for (int block_start = 0; block_start < n_bands; block_start += block_size) {
        const int block_len = std::min(block_size, n_bands - block_start);
        const std::vector<int> depth_limits = make_block_depth_limits(block_start, block_len, opts);
        const int block_max_depth = *std::max_element(depth_limits.begin(), depth_limits.end());

        std::vector<Complex> psi_cur;
        copy_column_block(X_all, n_pw, block_start, block_len, &psi_cur);
        std::vector<Complex> hpsi_cur(static_cast<std::size_t>(n_pw * block_len), Complex{0.0, 0.0});
        h_op(psi_cur.data(), hpsi_cur.data(), n_pw, block_len);
        n_matvec += block_len;

        const std::vector<double> shift_init = rayleigh_quotients_standard(
            psi_cur, hpsi_cur, n_pw, block_len);
        std::vector<double> lambda_prev = shift_init;
        std::vector<double> first_delta(block_len, 0.0);

        int n_sub = block_len;
        std::vector<Complex> V(static_cast<std::size_t>(n_pw) * max_subspace, Complex{0.0, 0.0});
        std::vector<Complex> HV(static_cast<std::size_t>(n_pw) * max_subspace, Complex{0.0, 0.0});
        for (int j = 0; j < block_len; ++j) {
            for (int i = 0; i < n_pw; ++i) {
                V[static_cast<std::size_t>(i + n_pw * j)] = psi_cur[static_cast<std::size_t>(i + n_pw * j)];
                HV[static_cast<std::size_t>(i + n_pw * j)] = hpsi_cur[static_cast<std::size_t>(i + n_pw * j)];
            }
        }

        for (int depth = 2; depth <= block_max_depth; ++depth) {
            max_depth_used = std::max(max_depth_used, depth);
            // Blocked-Davidson grows a fixed block by one residual per band
            // at each depth; convergence only stops the whole block.
            n_eigen_minimizations += block_len;
            int n_new = block_len;
            std::vector<Complex> T_new(static_cast<std::size_t>(n_pw) * block_len, Complex{0.0, 0.0});

            for (int j = 0; j < block_len; ++j) {
                const double ref_eval = opts.use_fixed_block_shift
                    ? shift_init[static_cast<std::size_t>(j)]
                    : lambda_prev[static_cast<std::size_t>(j)];
                double mean_kin = 0.0;
                for (int i = 0; i < n_pw; ++i) {
                    mean_kin += std::norm(psi_cur[static_cast<std::size_t>(i + n_pw * j)])
                        * kinetic_diag[static_cast<std::size_t>(i)];
                }

                Complex* t_j = T_new.data() + static_cast<std::ptrdiff_t>(j) * n_pw;
                if (mean_kin > 1e-10) {
                    for (int i = 0; i < n_pw; ++i) {
                        const std::size_t idx = static_cast<std::size_t>(i + n_pw * j);
                        const double t_i = kinetic_diag[static_cast<std::size_t>(i)];
                        const double p = mean_kin / (mean_kin + t_i);
                        t_j[i] = p * (hpsi_cur[idx] - ref_eval * psi_cur[idx]);
                    }
                } else {
                    const double ecut_ref = std::max(1e-10, ecut_ha);
                    for (int i = 0; i < n_pw; ++i) {
                        const std::size_t idx = static_cast<std::size_t>(i + n_pw * j);
                        const double t_i = kinetic_diag[static_cast<std::size_t>(i)];
                        const double p = 1.0 / std::max(1.0, t_i / (1.5 * ecut_ref));
                        t_j[i] = p * (hpsi_cur[idx] - ref_eval * psi_cur[idx]);
                    }
                }
            }

            if (n_new == 0) {
                break;
            }

            if (block_start > 0) {
                orthogonalize_against(X_all.data(), block_start, T_new.data(), n_new, n_pw);
            }
            const int right_count = n_bands - (block_start + block_len);
            if (right_count > 0) {
                orthogonalize_against(
                    X_all.data() + static_cast<std::ptrdiff_t>(block_start + block_len) * n_pw,
                    right_count,
                    T_new.data(),
                    n_new,
                    n_pw
                );
            }
            orthogonalize_against(V.data(), n_sub, T_new.data(), n_new, n_pw);
            n_new = orthonormalize_columns(T_new.data(), n_pw, n_new);
            if (n_new == 0) {
                break;
            }
            if (n_sub + n_new > max_subspace) {
                n_new = max_subspace - n_sub;
            }
            if (n_new <= 0) {
                break;
            }

            for (int j = 0; j < n_new; ++j) {
                for (int i = 0; i < n_pw; ++i) {
                    V[static_cast<std::size_t>(i + n_pw * (n_sub + j))] =
                        T_new[static_cast<std::size_t>(i + n_pw * j)];
                }
            }
            h_op(
                V.data() + static_cast<std::ptrdiff_t>(n_sub) * n_pw,
                HV.data() + static_cast<std::ptrdiff_t>(n_sub) * n_pw,
                n_pw,
                n_new
            );
            n_matvec += n_new;
            n_sub += n_new;

            auto H_proj = gemm_ct_n(V.data(), n_sub, HV.data(), n_sub, n_pw);
            auto rr = diagonalize_hermitian_dense(H_proj, n_sub);
            gemm_n_n(V.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), block_len, psi_cur.data());
            gemm_n_n(HV.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), block_len, hpsi_cur.data());

            std::vector<double> lambda_cur(
                rr.eigenvalues_ha.begin(),
                rr.eigenvalues_ha.begin() + block_len
            );
            bool first_step = (depth == 2);
            bool block_residual_ok = true;
            bool block_eigenvalue_ok = opts.use_vasp_like_stop;
            for (int j = 0; j < block_len; ++j) {
                double rnorm_sq = 0.0;
                for (int i = 0; i < n_pw; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(i + n_pw * j);
                    const Complex residual = hpsi_cur[idx] - lambda_cur[static_cast<std::size_t>(j)] * psi_cur[idx];
                    rnorm_sq += std::norm(residual);
                }
                const double rnorm = std::sqrt(rnorm_sq);
                max_residual_norm = std::max(max_residual_norm, rnorm);

                const double delta = std::abs(
                    lambda_cur[static_cast<std::size_t>(j)] - lambda_prev[static_cast<std::size_t>(j)]);
                max_eigenvalue_change_ha = std::max(max_eigenvalue_change_ha, delta);
                if (first_step) {
                    first_delta[static_cast<std::size_t>(j)] = delta;
                }

                const bool abs_ok = opts.use_vasp_like_stop
                    && opts.eigenvalue_abs_break_ha > 0.0
                    && delta <= opts.eigenvalue_abs_break_ha;
                const bool rel_ok = opts.use_vasp_like_stop
                    && !first_step
                    && opts.eigenvalue_rel_break > 0.0
                    && delta <= opts.eigenvalue_rel_break * first_delta[static_cast<std::size_t>(j)];
                const bool residual_ok = rnorm < opts.tol;
                block_residual_ok = block_residual_ok && residual_ok;
                block_eigenvalue_ok = block_eigenvalue_ok && (abs_ok || rel_ok);
            }

            lambda_prev = lambda_cur;
            if (block_residual_ok || block_eigenvalue_ok || depth >= block_max_depth) {
                break;
            }
        }

        write_column_block(psi_cur, n_pw, block_start, block_len, &X_all);
        for (int j = 0; j < block_len; ++j) {
            eigenvalues_all[static_cast<std::size_t>(block_start + j)] = lambda_prev[static_cast<std::size_t>(j)];
        }
    }

    MatFreeDavidsonResult result;
    result.n_pw = n_pw;
    result.n_bands = n_bands;
    result.method = "blocked_davidson";
    result.converged = true;
    result.iterations = max_depth_used;
    result.n_matvec = n_matvec;
    result.n_eigen_minimizations = n_eigen_minimizations;
    result.max_residual_norm = max_residual_norm;
    result.max_eigenvalue_change_ha = max_eigenvalue_change_ha;
    result.stop_reason = "blocked_sweep";

    if (opts.perform_global_subspace_rotation) {
        std::vector<Complex> HX_all(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        h_op(X_all.data(), HX_all.data(), n_pw, n_bands);
        result.n_matvec += n_bands;
        auto H_proj = gemm_ct_n(X_all.data(), n_bands, HX_all.data(), n_bands, n_pw);
        auto rr = diagonalize_hermitian_dense(H_proj, n_bands);
        std::vector<Complex> X_rot(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        gemm_n_n(X_all.data(), n_pw, n_bands, rr.eigenvectors_col_major.data(), n_bands, X_rot.data());
        result.eigenvalues_ha.assign(rr.eigenvalues_ha.begin(), rr.eigenvalues_ha.begin() + n_bands);
        result.eigenvectors_col_major = std::move(X_rot);
        result.stop_reason = "global_subspace_rotation";
        return result;
    }

    result.eigenvalues_ha = std::move(eigenvalues_all);
    result.eigenvectors_col_major = std::move(X_all);
    return result;
}

MatFreeDavidsonResult generalized_blocked_davidson_eigensolver(
    const HamiltonianOp& h_op,
    const HamiltonianOp& s_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeDavidsonOptions& opts,
    const std::vector<Complex>& X0
) {
    if (n_pw <= 0) {
        throw std::invalid_argument("generalized_blocked_davidson_eigensolver: n_pw must be positive");
    }
    if (static_cast<int>(kinetic_diag.size()) != n_pw) {
        throw std::invalid_argument(
            "generalized_blocked_davidson_eigensolver: kinetic_diag size must match n_pw");
    }

    const int n_bands = (opts.n_bands > 0) ? std::min(opts.n_bands, n_pw) : n_pw;
    if (n_pw <= opts.dense_fallback_threshold) {
        return dense_generalized_fallback(h_op, s_op, n_pw, n_bands);
    }

    const int block_size = std::min(
        n_bands,
        (opts.block_size > 0) ? opts.block_size : n_bands
    );
    const int max_subspace = std::min(
        n_pw,
        std::max(block_size, block_size * std::max(2, std::max(opts.max_subspace_factor, opts.max_iter)))
    );

    std::vector<int> sorted_idx(static_cast<std::size_t>(n_pw));
    std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
    std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int a, int b) {
        return kinetic_diag[static_cast<std::size_t>(a)] < kinetic_diag[static_cast<std::size_t>(b)];
    });

    std::vector<Complex> X_all(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
    std::vector<Complex> SX_all(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
    if (!X0.empty() && static_cast<int>(X0.size()) == n_pw * n_bands) {
        X_all = X0;
    } else {
        for (int j = 0; j < n_bands; ++j) {
            X_all[static_cast<std::size_t>(sorted_idx[static_cast<std::size_t>(j)] + n_pw * j)] =
                Complex{1.0, 0.0};
        }
    }
    if (opts.assume_initial_guess_is_orthonormal) {
        s_op(X_all.data(), SX_all.data(), n_pw, n_bands);
    } else {
        const int init_rank = s_orthonormalize_columns(X_all.data(), SX_all.data(), n_pw, n_bands, s_op);
        if (init_rank < n_bands) {
            throw std::runtime_error(
                "generalized_blocked_davidson_eigensolver: could not form enough initial vectors");
        }
    }

    std::vector<double> eigenvalues_all(static_cast<std::size_t>(n_bands), 0.0);
    int n_matvec = 0;
    int n_eigen_minimizations = 0;
    int max_depth_used = 1;
    double max_residual_norm = 0.0;
    double max_eigenvalue_change_ha = 0.0;

    for (int block_start = 0; block_start < n_bands; block_start += block_size) {
        const int block_len = std::min(block_size, n_bands - block_start);
        const std::vector<int> depth_limits = make_block_depth_limits(block_start, block_len, opts);
        const int block_max_depth = *std::max_element(depth_limits.begin(), depth_limits.end());

        std::vector<Complex> psi_cur;
        std::vector<Complex> spsi_cur;
        copy_column_block(X_all, n_pw, block_start, block_len, &psi_cur);
        copy_column_block(SX_all, n_pw, block_start, block_len, &spsi_cur);
        std::vector<Complex> hpsi_cur(static_cast<std::size_t>(n_pw * block_len), Complex{0.0, 0.0});
        h_op(psi_cur.data(), hpsi_cur.data(), n_pw, block_len);
        n_matvec += block_len;

        const std::vector<double> shift_init = rayleigh_quotients_generalized(
            psi_cur, hpsi_cur, spsi_cur, n_pw, block_len);
        std::vector<double> lambda_prev = shift_init;
        std::vector<double> first_delta(block_len, 0.0);

        int n_sub = block_len;
        std::vector<Complex> V(static_cast<std::size_t>(n_pw) * max_subspace, Complex{0.0, 0.0});
        std::vector<Complex> SV(static_cast<std::size_t>(n_pw) * max_subspace, Complex{0.0, 0.0});
        std::vector<Complex> HV(static_cast<std::size_t>(n_pw) * max_subspace, Complex{0.0, 0.0});
        for (int j = 0; j < block_len; ++j) {
            for (int i = 0; i < n_pw; ++i) {
                V[static_cast<std::size_t>(i + n_pw * j)] = psi_cur[static_cast<std::size_t>(i + n_pw * j)];
                SV[static_cast<std::size_t>(i + n_pw * j)] = spsi_cur[static_cast<std::size_t>(i + n_pw * j)];
                HV[static_cast<std::size_t>(i + n_pw * j)] = hpsi_cur[static_cast<std::size_t>(i + n_pw * j)];
            }
        }

        for (int depth = 2; depth <= block_max_depth; ++depth) {
            max_depth_used = std::max(max_depth_used, depth);
            // Blocked-Davidson grows a fixed block by one residual per band
            // at each depth; convergence only stops the whole block.
            n_eigen_minimizations += block_len;
            int n_new = block_len;
            std::vector<Complex> T_new(static_cast<std::size_t>(n_pw) * block_len, Complex{0.0, 0.0});
            std::vector<Complex> ST_new(static_cast<std::size_t>(n_pw) * block_len, Complex{0.0, 0.0});

            for (int j = 0; j < block_len; ++j) {
                const double ref_eval = opts.use_fixed_block_shift
                    ? shift_init[static_cast<std::size_t>(j)]
                    : lambda_prev[static_cast<std::size_t>(j)];
                double mean_kin = 0.0;
                for (int i = 0; i < n_pw; ++i) {
                    mean_kin += std::norm(psi_cur[static_cast<std::size_t>(i + n_pw * j)])
                        * kinetic_diag[static_cast<std::size_t>(i)];
                }

                Complex* t_j = T_new.data() + static_cast<std::ptrdiff_t>(j) * n_pw;
                if (mean_kin > 1e-10) {
                    for (int i = 0; i < n_pw; ++i) {
                        const std::size_t idx = static_cast<std::size_t>(i + n_pw * j);
                        const double t_i = kinetic_diag[static_cast<std::size_t>(i)];
                        const double p = mean_kin / (mean_kin + t_i);
                        t_j[i] = p * (hpsi_cur[idx] - ref_eval * spsi_cur[idx]);
                    }
                } else {
                    const double ecut_ref = std::max(1e-10, ecut_ha);
                    for (int i = 0; i < n_pw; ++i) {
                        const std::size_t idx = static_cast<std::size_t>(i + n_pw * j);
                        const double t_i = kinetic_diag[static_cast<std::size_t>(i)];
                        const double p = 1.0 / std::max(1.0, t_i / (1.5 * ecut_ref));
                        t_j[i] = p * (hpsi_cur[idx] - ref_eval * spsi_cur[idx]);
                    }
                }
            }

            if (n_new == 0) {
                break;
            }

            s_op(T_new.data(), ST_new.data(), n_pw, n_new);
            if (block_start > 0) {
                s_orthogonalize_against(
                    X_all.data(),
                    SX_all.data(),
                    block_start,
                    T_new.data(),
                    ST_new.data(),
                    n_new,
                    n_pw
                );
            }
            const int right_count = n_bands - (block_start + block_len);
            if (right_count > 0) {
                s_orthogonalize_against(
                    X_all.data() + static_cast<std::ptrdiff_t>(block_start + block_len) * n_pw,
                    SX_all.data() + static_cast<std::ptrdiff_t>(block_start + block_len) * n_pw,
                    right_count,
                    T_new.data(),
                    ST_new.data(),
                    n_new,
                    n_pw
                );
            }
            s_orthogonalize_against(
                V.data(),
                SV.data(),
                n_sub,
                T_new.data(),
                ST_new.data(),
                n_new,
                n_pw
            );
            n_new = s_orthonormalize_columns(T_new.data(), ST_new.data(), n_pw, n_new, s_op);
            if (n_new == 0) {
                break;
            }
            if (n_sub + n_new > max_subspace) {
                n_new = max_subspace - n_sub;
            }
            if (n_new <= 0) {
                break;
            }

            for (int j = 0; j < n_new; ++j) {
                for (int i = 0; i < n_pw; ++i) {
                    V[static_cast<std::size_t>(i + n_pw * (n_sub + j))] =
                        T_new[static_cast<std::size_t>(i + n_pw * j)];
                    SV[static_cast<std::size_t>(i + n_pw * (n_sub + j))] =
                        ST_new[static_cast<std::size_t>(i + n_pw * j)];
                }
            }
            h_op(
                V.data() + static_cast<std::ptrdiff_t>(n_sub) * n_pw,
                HV.data() + static_cast<std::ptrdiff_t>(n_sub) * n_pw,
                n_pw,
                n_new
            );
            n_matvec += n_new;
            n_sub += n_new;

            auto H_proj = gemm_ct_n(V.data(), n_sub, HV.data(), n_sub, n_pw);
            auto S_proj = gemm_ct_n(V.data(), n_sub, SV.data(), n_sub, n_pw);
            hermitianize_col_major(H_proj, n_sub);
            hermitianize_col_major(S_proj, n_sub);
            auto rr = diagonalize_hermitian_generalized_dense(H_proj, S_proj, n_sub);
            gemm_n_n(V.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), block_len, psi_cur.data());
            gemm_n_n(SV.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), block_len, spsi_cur.data());
            gemm_n_n(HV.data(), n_pw, n_sub, rr.eigenvectors_col_major.data(), block_len, hpsi_cur.data());

            std::vector<double> lambda_cur(
                rr.eigenvalues_ha.begin(),
                rr.eigenvalues_ha.begin() + block_len
            );
            const bool first_step = (depth == 2);
            bool block_residual_ok = true;
            bool block_eigenvalue_ok = opts.use_vasp_like_stop;
            for (int j = 0; j < block_len; ++j) {
                double rnorm_sq = 0.0;
                for (int i = 0; i < n_pw; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(i + n_pw * j);
                    const Complex residual =
                        hpsi_cur[idx] - lambda_cur[static_cast<std::size_t>(j)] * spsi_cur[idx];
                    rnorm_sq += std::norm(residual);
                }
                const double rnorm = std::sqrt(rnorm_sq);
                max_residual_norm = std::max(max_residual_norm, rnorm);

                const double delta = std::abs(
                    lambda_cur[static_cast<std::size_t>(j)] - lambda_prev[static_cast<std::size_t>(j)]);
                max_eigenvalue_change_ha = std::max(max_eigenvalue_change_ha, delta);
                if (first_step) {
                    first_delta[static_cast<std::size_t>(j)] = delta;
                }

                const bool abs_ok = opts.use_vasp_like_stop
                    && opts.eigenvalue_abs_break_ha > 0.0
                    && delta <= opts.eigenvalue_abs_break_ha;
                const bool rel_ok = opts.use_vasp_like_stop
                    && !first_step
                    && opts.eigenvalue_rel_break > 0.0
                    && delta <= opts.eigenvalue_rel_break * first_delta[static_cast<std::size_t>(j)];
                const bool residual_ok = rnorm < opts.tol;
                block_residual_ok = block_residual_ok && residual_ok;
                block_eigenvalue_ok = block_eigenvalue_ok && (abs_ok || rel_ok);
            }

            lambda_prev = lambda_cur;
            if (block_residual_ok || block_eigenvalue_ok || depth >= block_max_depth) {
                break;
            }
        }

        write_column_block(psi_cur, n_pw, block_start, block_len, &X_all);
        write_column_block(spsi_cur, n_pw, block_start, block_len, &SX_all);
        for (int j = 0; j < block_len; ++j) {
            eigenvalues_all[static_cast<std::size_t>(block_start + j)] = lambda_prev[static_cast<std::size_t>(j)];
        }
    }

    MatFreeDavidsonResult result;
    result.n_pw = n_pw;
    result.n_bands = n_bands;
    result.method = "generalized_blocked_davidson";
    result.converged = true;
    result.iterations = max_depth_used;
    result.n_matvec = n_matvec;
    result.n_eigen_minimizations = n_eigen_minimizations;
    result.max_residual_norm = max_residual_norm;
    result.max_eigenvalue_change_ha = max_eigenvalue_change_ha;
    result.stop_reason = "blocked_sweep";

    if (opts.perform_global_subspace_rotation) {
        std::vector<Complex> HX_all(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        h_op(X_all.data(), HX_all.data(), n_pw, n_bands);
        result.n_matvec += n_bands;
        auto H_proj = gemm_ct_n(X_all.data(), n_bands, HX_all.data(), n_bands, n_pw);
        auto S_proj = gemm_ct_n(X_all.data(), n_bands, SX_all.data(), n_bands, n_pw);
        hermitianize_col_major(H_proj, n_bands);
        hermitianize_col_major(S_proj, n_bands);
        auto rr = diagonalize_hermitian_generalized_dense(H_proj, S_proj, n_bands);
        std::vector<Complex> X_rot(static_cast<std::size_t>(n_pw) * n_bands, Complex{0.0, 0.0});
        gemm_n_n(X_all.data(), n_pw, n_bands, rr.eigenvectors_col_major.data(), n_bands, X_rot.data());
        result.eigenvalues_ha.assign(rr.eigenvalues_ha.begin(), rr.eigenvalues_ha.begin() + n_bands);
        result.eigenvectors_col_major = std::move(X_rot);
        result.stop_reason = "global_subspace_rotation";
        return result;
    }

    result.eigenvalues_ha = std::move(eigenvalues_all);
    result.eigenvectors_col_major = std::move(X_all);
    return result;
}

std::vector<Complex> expand_eigenvectors_to_full(
    const std::vector<Complex>& evecs,
    int n_pw,
    int n_bands
) {
    if (static_cast<int>(evecs.size()) != n_pw * n_bands) {
        throw std::invalid_argument("expand_eigenvectors_to_full: size mismatch");
    }
    std::vector<Complex> full(static_cast<std::size_t>(n_pw) * n_pw, Complex{0.0, 0.0});
    for (int band = 0; band < n_bands; ++band) {
        for (int i = 0; i < n_pw; ++i) {
            full[static_cast<std::size_t>(i + n_pw * band)] =
                evecs[static_cast<std::size_t>(i + n_pw * band)];
        }
    }
    return full;
}

} // namespace materialdft
