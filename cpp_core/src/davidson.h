#pragma once

#include "types.h"

#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace materialdft {

// Callback type for matrix-free H|ψ⟩ application.
// X is column-major (n_pw × n_vec), HX is output (same layout).
using HamiltonianOp = std::function<void(
    const Complex* X, Complex* HX, int n_pw, int n_vec
)>;

struct MatFreeDavidsonOptions {
    int n_bands = 0;
    int block_size = 0;
    int max_iter = 100;
    double tol = 1e-10;
    int max_subspace_factor = 3;
    int dense_fallback_threshold = 500;
    bool use_fixed_block_shift = false;
    bool perform_global_subspace_rotation = false;
    std::vector<double> raw_occupations;
    double weimin = 0.0;
    // VASP-like blocked-Davidson inner-loop stopping policy.
    // When enabled, accept the current Ritz pairs once either:
    // 1) the eigenvalue change drops below eigenvalue_abs_break_ha, or
    // 2) after the first update, the eigenvalue change drops below
    //    eigenvalue_rel_break times the first-step eigenvalue change, or
    // 3) the configured inner-loop depth (max_iter) has been used.
    bool use_vasp_like_stop = false;
    double eigenvalue_abs_break_ha = 0.0;
    double eigenvalue_rel_break = 0.0;
    bool assume_initial_guess_is_orthonormal = false;
};

struct MatFreeDavidsonResult {
    std::vector<double> eigenvalues_ha;
    // Column-major eigenvectors: n_pw × n_bands
    std::vector<Complex> eigenvectors_col_major;
    bool converged = false;
    int iterations = 0;
    int n_matvec = 0;
    int n_eigen_minimizations = 0;
    double max_residual_norm = 0.0;
    double max_eigenvalue_change_ha = 0.0;
    double weighted_eigenvalue_change_ha = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> eigenvalue_change_by_band_ha;
    std::vector<double> initial_eigenvalues_ha;
    std::vector<double> residual_norms_ha;
    std::string method;
    std::string stop_reason;
    int n_bands = 0;
    int n_pw = 0;
};

struct InitialSubspacePreparationDiagnostic {
    std::vector<Complex> prepared_vectors_col_major;
    double prepared_s_orthonormality_err = 0.0;
    int n_vectors = 0;
    bool used_supplied_subspace = false;
};

struct BlockedDavidsonCorrectionDiagnostic {
    std::vector<Complex> residual_col;
    std::vector<Complex> correction_col;
    double residual_norm = 0.0;
    double correction_norm = 0.0;
    int n_pw = 0;
};

// Matrix-free Davidson iterative eigensolver.
// h_op: applies Hamiltonian to block of vectors
// kinetic_diag: diagonal kinetic energies for each PW (length n_pw), used for preconditioner
// n_pw: number of plane waves
// ecut_ha: energy cutoff in Hartree
// opts: solver options
// X0: optional initial guess (column-major n_pw × n_bands), empty = auto
MatFreeDavidsonResult davidson_eigensolver(
    const HamiltonianOp& h_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeDavidsonOptions& opts,
    const std::vector<Complex>& X0 = {}
);

// Matrix-free generalized Davidson iterative eigensolver for H|psi> = e S|psi>.
// s_op applies the full positive-definite overlap operator S to a block.
MatFreeDavidsonResult generalized_davidson_eigensolver(
    const HamiltonianOp& h_op,
    const HamiltonianOp& s_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeDavidsonOptions& opts,
    const std::vector<Complex>& X0 = {}
);

// Blocked generalized Davidson trajectory matching the target iteration pattern.
MatFreeDavidsonResult generalized_vasp_blocked_davidson_eigensolver(
    const HamiltonianOp& h_op,
    const HamiltonianOp& s_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeDavidsonOptions& opts,
    int nsim,
    const std::vector<Complex>& X0 = {}
);

InitialSubspacePreparationDiagnostic diagnose_generalized_initial_subspace_preparation(
    const HamiltonianOp& s_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    int n_bands,
    bool assume_initial_guess_is_orthonormal,
    const std::vector<Complex>& X0 = {}
);

BlockedDavidsonCorrectionDiagnostic diagnose_blocked_davidson_preconditioned_residual(
    const std::vector<Complex>& h_col,
    const std::vector<Complex>& s_col,
    const std::vector<double>& preconditioner,
    double ritz_value_ha,
    int n_pw
);

MatFreeDavidsonResult blocked_davidson_eigensolver(
    const HamiltonianOp& h_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeDavidsonOptions& opts,
    const std::vector<Complex>& X0 = {}
);

MatFreeDavidsonResult generalized_blocked_davidson_eigensolver(
    const HamiltonianOp& h_op,
    const HamiltonianOp& s_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeDavidsonOptions& opts,
    const std::vector<Complex>& X0 = {}
);

// Pad n_pw × n_bands eigenvectors to n_pw × n_pw for backward compatibility.
std::vector<Complex> expand_eigenvectors_to_full(
    const std::vector<Complex>& evecs,
    int n_pw,
    int n_bands
);

} // namespace materialdft
