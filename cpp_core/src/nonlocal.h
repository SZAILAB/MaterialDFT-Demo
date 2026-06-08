#pragma once

#include "pseudo_upf.h"
#include "pw_basis.h"
#include "types.h"

#include <vector>

namespace materialdft {

struct NonLocalFormFactorCache {
    std::vector<double> q_grid_bohr_inv;
    // [projector][iq]
    std::vector<std::vector<double>> beta_q;
    std::vector<int> projector_l;
};

struct NonLocalSpeciesOperatorData {
    // [channel][ig]
    std::vector<std::vector<double>> beta_channels;
    // [channel][channel]
    std::vector<std::vector<double>> channel_coupling;
    // Optional atom-resolved coupling matrices for PAW runtime updates.
    // When present, size must match phase_minus_by_atom and each entry is
    // [channel][channel] for that atom.
    std::vector<std::vector<std::vector<double>>> channel_coupling_by_atom;
    // [atom][ig], stores exp(-i G·tau)
    std::vector<std::vector<Complex>> phase_minus_by_atom;
};

struct NonLocalHamiltonianOperatorData {
    int n_pw = 0;
    double prefactor = 0.0;
    std::vector<NonLocalSpeciesOperatorData> species_terms;
};

struct NonLocalProjectorTrace {
    int n_projector_rows = 0;
    std::vector<Complex> cproj_col_major;
    std::vector<Complex> dproj_col_major;
};

bool has_nonlocal_projectors(const UpfPseudoData& pseudo);

double spherical_bessel_j(int l, double x);

NonLocalFormFactorCache build_nonlocal_form_factor_cache(
    const UpfPseudoData& pseudo,
    double q_max_bohr_inv,
    int q_grid_size = 2048
);

double interpolate_projector_form_factor(
    const NonLocalFormFactorCache& cache,
    int projector_index,
    double q_bohr_inv
);

std::vector<Complex> build_nonlocal_hamiltonian_dense_single_species(
    const PlaneWaveBasis& pw,
    const UpfPseudoData& pseudo,
    const std::vector<Vec3d>& atom_frac_positions,
    const Vec3d& kpoint_frac,
    const NonLocalFormFactorCache& cache
);

std::vector<Complex> build_nonlocal_hamiltonian_dense_multi_species(
    const PlaneWaveBasis& pw,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const Vec3d& kpoint_frac,
    const std::vector<NonLocalFormFactorCache>& caches
);

NonLocalHamiltonianOperatorData build_nonlocal_hamiltonian_operator_data_multi_species(
    const PlaneWaveBasis& pw,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const Vec3d& kpoint_frac,
    const std::vector<NonLocalFormFactorCache>& caches,
    const std::vector<std::vector<std::vector<std::vector<double>>>>* channel_coupling_by_atom_by_species = nullptr
);

void apply_nonlocal_hamiltonian_operator(
    const NonLocalHamiltonianOperatorData& op_data,
    const Complex* x_col_major,
    Complex* hx_col_major,
    int n_pw,
    int n_vec
);

NonLocalProjectorTrace trace_nonlocal_projectors(
    const NonLocalHamiltonianOperatorData& op_data,
    const Complex* x_col_major,
    int n_pw,
    int n_vec
);

double nonlocal_energy_from_eigensystem(
    const std::vector<Complex>& h_nonlocal_col_major,
    int n_pw,
    const std::vector<Complex>& eigenvectors_col_major,
    const std::vector<double>& occupations
);

std::vector<Vec3d> compute_nonlocal_forces_gamma_single_species(
    const PlaneWaveBasis& pw,
    const UpfPseudoData& pseudo,
    const std::vector<Vec3d>& atom_frac_positions,
    const NonLocalFormFactorCache& cache,
    const std::vector<Complex>& eigenvectors_col_major,
    const std::vector<double>& occupations
);

std::vector<Vec3d> compute_nonlocal_forces_gamma_multi_species(
    const PlaneWaveBasis& pw,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<NonLocalFormFactorCache>& caches,
    const std::vector<Complex>& eigenvectors_col_major,
    const std::vector<double>& occupations
);

Mat3d compute_nonlocal_stress_gamma_single_species(
    const PlaneWaveBasis& pw,
    const UpfPseudoData& pseudo,
    const std::vector<Vec3d>& atom_frac_positions,
    const NonLocalFormFactorCache& cache,
    const std::vector<Complex>& eigenvectors_col_major,
    const std::vector<double>& occupations
);

Mat3d compute_nonlocal_stress_gamma_multi_species(
    const PlaneWaveBasis& pw,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<NonLocalFormFactorCache>& caches,
    const std::vector<Complex>& eigenvectors_col_major,
    const std::vector<double>& occupations
);

} // namespace materialdft
