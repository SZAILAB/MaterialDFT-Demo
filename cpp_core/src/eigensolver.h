#pragma once

#include "types.h"

#include <vector>

namespace materialdft {

struct EigensystemResult {
    int n;
    std::vector<double> eigenvalues_ha;
    // Column-major eigenvectors: vec(i,j) = eigenvectors_col_major[i + n*j].
    std::vector<Complex> eigenvectors_col_major;
};

struct DavidsonOptions {
    int n_roots = 0;
    int max_outer_iter = 80;
    int max_subspace = 0;
    int block_size = 0;
    double residual_tol = 1e-10;
    // Optional diagonal preconditioner denominator d_i in q_i = r_i / d_i.
    // If empty, a diagonal-energy Davidson denominator is used.
    std::vector<double> preconditioner_denominator;
};

struct DavidsonStats {
    bool converged = false;
    int outer_iterations = 0;
    int converged_roots = 0;
    int final_subspace_dim = 0;
    double max_residual_norm = 0.0;
};

bool lapack_available();

EigensystemResult diagonalize_hermitian_dense(
    const std::vector<Complex>& h_col_major,
    int n
);

EigensystemResult diagonalize_hermitian_generalized_dense(
    const std::vector<Complex>& h_col_major,
    const std::vector<Complex>& s_col_major,
    int n
);

EigensystemResult diagonalize_hermitian_generalized_davidson(
    const std::vector<Complex>& h_col_major,
    const std::vector<Complex>& s_col_major,
    int n,
    const DavidsonOptions& options,
    DavidsonStats* stats_out = nullptr
);

EigensystemResult diagonalize_hermitian_davidson(
    const std::vector<Complex>& h_col_major,
    int n,
    const DavidsonOptions& options,
    DavidsonStats* stats_out = nullptr
);

} // namespace materialdft
