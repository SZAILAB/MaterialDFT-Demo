#pragma once

#include "types.h"

namespace materialdft {

/// Crystal lattice with real-space and reciprocal-space matrices.
/// Internal units: Bohr / Bohr^{-1}.
struct Lattice {
    Mat3d R;       // real-space lattice vectors (Bohr), columns = a1, a2, a3
    Mat3d G;       // reciprocal lattice = 2π inv(R)^T  (Bohr^{-1})
    double volume; // |det(R)|  (Bohr^3)

    /// Build from real-space lattice in Bohr.
    static Lattice from_bohr(const Mat3d& R_bohr);

    /// Build from real-space lattice in Angstrom (converts internally).
    static Lattice from_angstrom(const Mat3d& R_ang);
};

} // namespace materialdft
