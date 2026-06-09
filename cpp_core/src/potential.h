#pragma once

#include "lattice.h"
#include "potcar_parser.h"
#include "pseudo_upf.h"
#include "pw_basis.h"
#include "types.h"

#include <string>
#include <vector>

namespace materialdft {

// Hartree potential in G-space (eV-Ang unit system).
// V_H(G) = 4*pi*HA_TO_EV / |G_bohr|^2 * rho(G), G=0 zeroed.
std::vector<Complex> hartree_potential_g(
    const std::vector<Complex>& rho_g,
    const std::vector<double>& g2_bohr_inv2
);

struct LdaXcResult {
    std::vector<double> eps_xc_ha;
    std::vector<double> v_xc_ha;
    std::string functional_name;
};

bool libxc_available();
LdaXcResult evaluate_lda_xc_unpolarized(const std::vector<double>& rho_per_bohr3);

double spherical_fourier_from_radial(
    const std::vector<double>& r_bohr,
    const std::vector<double>& values,
    double gnorm_bohr_inv
);

std::vector<Complex> local_potential_g_single_species(
    const UpfPseudoData& pseudo,
    const Lattice& lattice,
    const std::vector<Vec3i>& gvecs,
    const std::vector<Vec3d>& atom_frac_positions
);

std::vector<Complex> local_potential_g_multi_species(
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const Lattice& lattice,
    const std::vector<Vec3i>& gvecs,
    const std::vector<Vec3d>& atom_frac_positions
);

std::vector<double> local_potential_r_single_species(
    const UpfPseudoData& pseudo,
    const PlaneWaveBasis& pw,
    const std::vector<Vec3d>& atom_frac_positions
);

std::vector<double> local_potential_r_multi_species(
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const PlaneWaveBasis& pw,
    const std::vector<Vec3d>& atom_frac_positions
);

/// Interpolate local potential from POTCAR reciprocal-space table at given |G|.
/// Input gnorm is in 1/bohr (internal units), converted to 1/Ang for table lookup.
/// Returns v_loc(|G|) in Hartree*bohr^3. Returns 0.0 for G=0.
double interpolate_potcar_local_potential_q(
    const PotcarDataset& dataset,
    double gnorm_bohr_inv
);

/// Compute local potential in G-space from POTCAR reciprocal-space tables.
/// Returns V_ext(G) = sum_alpha v_loc^alpha(|G|) * S_alpha(G), without 1/Omega.
std::vector<Complex> local_potential_g_from_potcar(
    const std::vector<PotcarDataset>& datasets,
    const std::vector<int>& atom_species,
    const Lattice& lattice,
    const std::vector<Vec3i>& gvecs,
    const std::vector<Vec3d>& atom_frac_positions
);

/// Compute local potential in real space from POTCAR reciprocal-space tables.
/// Performs G-space assembly over full FFT grid then inverse FFT.
std::vector<double> local_potential_r_from_potcar(
    const std::vector<PotcarDataset>& datasets,
    const std::vector<int>& atom_species,
    const PlaneWaveBasis& pw,
    const std::vector<Vec3d>& atom_frac_positions
);

} // namespace materialdft
