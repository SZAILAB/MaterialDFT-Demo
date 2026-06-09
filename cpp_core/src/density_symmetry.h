#pragma once

#include "types.h"

#include <array>
#include <vector>

namespace materialdft {

/// 3x3 integer rotation matrix, row-major: rot[row][col].
using Mat3i = std::array<std::array<int, 3>, 3>;

/// A single symmetry operation for density symmetrization.
/// Stores the rotation in fractional coordinates (integer) and the fractional
/// translation.  The grid-specific translation is computed at table-build time
/// so that ScfSettings remains grid-independent.
struct DensitySymmetryOp {
    Mat3i rot;                       // integer rotation in fractional coords
    std::array<double, 3> t_frac;    // fractional translation
};

/// Precomputed grid permutation table for density symmetrization.
struct DensitySymmetryTable {
    int n_ops = 0;           // number of grid-compatible operations applied
    int n_requested = 0;     // total operations requested (before filtering)
    int n_skipped = 0;       // operations skipped due to translation incompatibility
    int n_grid = 0;          // total grid points (nx * ny * nz)
    /// Flat permutation array of size n_ops * n_grid.
    /// permutations[op * n_grid + g] = grid index that op maps grid point g to.
    std::vector<int> permutations;
};

/// Build the permutation table from symmetry operations and FFT grid dimensions.
///
/// For each operation (R, t_frac), checks that t_frac[i] * N[i] is close to an
/// integer (within @p tol).  Operations with grid-incompatible translations are
/// skipped and counted in table.n_skipped.
///
/// For compatible operations, the grid mapping is:
///   (i', j', k') = (R * (i, j, k) + t_grid) mod (N1, N2, N3)
/// where t_grid = round(t_frac * N).
DensitySymmetryTable build_density_symmetry_table(
    const std::vector<DensitySymmetryOp>& ops,
    int nx, int ny, int nz,
    double tol = 1e-6
);

/// Symmetrize a real-space density array in-place.
/// Replaces rho_r[g] with the average over all symmetry images.
/// No-op if table.n_ops == 0.
void symmetrize_density_inplace(
    std::vector<double>& rho_r,
    const DensitySymmetryTable& table
);

} // namespace materialdft
