#pragma once

#include "types.h"
#include "kpoints.h"

#include <map>
#include <set>
#include <string>
#include <vector>

namespace materialdft {

struct SymmetryOperation {
    Mat3i rot_frac;            // integer rotation (fractional coords), column-major
    Vec3d translation_frac;    // fractional translation
    Mat3d cart_rotation;       // Cartesian rotation, column-major
    std::vector<int> permutation;  // atom i -> permutation[i]
};

struct SymmetryInfo {
    std::vector<SymmetryOperation> operations;
    std::vector<std::vector<int>> equivalent_groups;
};

struct IbzMap {
    std::vector<KPoint> ibz_points;
    std::vector<int> full_to_ibz;
};

SymmetryInfo detect_symmetry_operations(
    const Mat3d& lattice_ang,
    const std::vector<std::string>& elements,
    const std::vector<Vec3d>& frac_positions,
    double tol_metric = 1.0e-8,
    double tol_frac = 1.0e-5
);

// k-lattice compatibility checks
void check_klattice_basic(
    const Mat3d& lattice_ang,
    const std::array<int, 3>& grid
);

void check_grid_rotation_compatibility(
    const std::array<int, 3>& grid,
    const std::string& scheme,
    const Vec3d& shift,
    const std::vector<SymmetryOperation>& operations
);

// IBZ reduction — public API (dispatches to integer or float path)
IbzMap reduce_kmesh_to_ibz(
    const std::vector<KPoint>& kpoints,
    const std::array<int, 3>& grid,
    const std::string& scheme,
    const Vec3d& shift,
    const std::vector<SymmetryOperation>& operations,
    bool include_time_reversal,
    double tol = 1.0e-8
);

} // namespace materialdft
