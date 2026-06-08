#pragma once

#include "davidson.h"
#include "types.h"

#include <string>
#include <vector>

namespace materialdft {

struct MatFreeRmmDiisOptions {
    int n_bands = 0;
    int max_iter = 80;
    double tol = 1e-8;
    int diis_history = 4;
    int dense_fallback_threshold = 500;
};

struct MatFreeRmmDiisResult {
    std::vector<double> eigenvalues_ha;
    // Column-major eigenvectors: n_pw × n_bands
    std::vector<Complex> eigenvectors_col_major;
    bool converged = false;
    int iterations = 0;
    int n_matvec = 0;
    double max_residual_norm = 0.0;
    std::string method;
    int n_bands = 0;
    int n_pw = 0;
};

// Matrix-free blocked RMM-DIIS eigensolver.
// h_op: applies Hamiltonian to block of vectors
// kinetic_diag: diagonal kinetic energies for each PW (length n_pw), used for preconditioning
// n_pw: number of plane waves
// ecut_ha: energy cutoff in Hartree
// opts: solver options
// X0: optional initial guess (column-major n_pw × n_bands), empty = auto
MatFreeRmmDiisResult rmm_diis_eigensolver(
    const HamiltonianOp& h_op,
    const std::vector<double>& kinetic_diag,
    int n_pw,
    double ecut_ha,
    const MatFreeRmmDiisOptions& opts,
    const std::vector<Complex>& X0 = {}
);

} // namespace materialdft

