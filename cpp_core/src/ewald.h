#pragma once

#include "lattice.h"
#include "types.h"

#include <vector>

namespace materialdft {

struct EwaldOptions {
    // If <= 0, an automatic value based on cell geometry is used.
    double alpha_bohr_inv = 0.0;
    double real_tolerance = 1e-12;
    double reciprocal_tolerance = 1e-12;
    bool compute_stress = false;
    double stress_strain_delta = 1e-5;
};

struct EwaldResult {
    double energy_ha = 0.0;
    std::vector<Vec3d> forces_ha_per_bohr;
    Mat3d stress_ha_per_bohr3{};
    double alpha_bohr_inv = 0.0;
    int n_real_vectors = 0;
    int n_recip_vectors = 0;
};

EwaldResult compute_ewald_ion_ion(
    const Lattice& lattice,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<double>& ion_charges,
    const EwaldOptions& options = EwaldOptions{}
);

} // namespace materialdft

