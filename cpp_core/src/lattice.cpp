#include "lattice.h"

namespace materialdft {

Lattice Lattice::from_bohr(const Mat3d& R_bohr) {
    Lattice lat;
    lat.R = R_bohr;
    lat.volume = std::abs(det3(R_bohr));

    // G = 2π (R^{-1})^T
    Mat3d Rinv = inv3(R_bohr);
    Mat3d RinvT = transpose3(Rinv);
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r)
            lat.G[c][r] = TWO_PI * RinvT[c][r];
    return lat;
}

Lattice Lattice::from_angstrom(const Mat3d& R_ang) {
    Mat3d R_bohr;
    for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r)
            R_bohr[c][r] = R_ang[c][r] * ANG_TO_BOHR;
    return from_bohr(R_bohr);
}

} // namespace materialdft
