#pragma once

#include <string>
#include <vector>

namespace materialdft {

struct UpfPseudoData {
    std::string element;
    double z_valence;
    int mesh_size;
    std::vector<double> radial_grid_bohr;
    // Converted to Hartree from UPF PP_LOCAL input values (Rydberg in UPF v2).
    std::vector<double> local_potential_ha;

    // Non-local projectors from PP_NONLOCAL (Step 9).
    int n_projectors = 0;
    // Per-projector angular momentum l.
    std::vector<int> projector_l;
    // Projector radial values on PP_R grid (UPF β_i(r)).
    std::vector<std::vector<double>> projector_beta_r;
    // Scale applied when transforming projector_beta_r -> beta(q). UPF PP_BETA
    // is Ry-based r*beta, while bridged POTCAR radial projectors follow a
    // different convention and can override this.
    double projector_radial_transform_scale = 0.5;
    // Optional reciprocal-space form factors on a shared q-grid. When present,
    // these can be used for Hamiltonian assembly without changing radial one-center data.
    // The table is sampled by the generic q-grid interpolant in nonlocal.cpp.
    std::vector<double> projector_q_grid_bohr_inv;
    std::vector<std::vector<double>> projector_beta_q;
    // Coupling matrix D_ij in the native units consumed by the shared
    // nonlocal operator path. The final Hamiltonian conversion is applied
    // by the operator prefactor, so avoid hard-coding a unit suffix here.
    std::vector<std::vector<double>> dij;
};

UpfPseudoData parse_upf_minimal(const std::string& upf_path);

} // namespace materialdft
