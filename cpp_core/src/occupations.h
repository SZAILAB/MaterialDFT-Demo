#pragma once

#include <string>
#include <array>
#include <vector>

namespace materialdft {

struct OccupationInput {
    std::vector<std::vector<double>> eigenvalues_by_k;
    std::vector<double> kpoint_weights;
    double electron_count = 0.0;
    double sigma_ha = 0.0;
    int ismear = -1;
    double max_occupation_per_state = 2.0;
    // Required for ISMEAR=-5 Bloechl tetrahedra. The eigenvalue k-point order
    // is either the generated full-grid order, or a symmetry-reduced IBZ order
    // addressed by full_to_reduced_kpoint.
    std::array<int, 3> kpoint_grid{0, 0, 0};
    std::vector<int> full_to_reduced_kpoint;
};

struct OccupationResult {
    std::vector<std::vector<double>> occupations_by_k;
    std::vector<std::vector<double>> raw_occupations_by_k;
    double fermi_level_ha = 0.0;
    double electron_count = 0.0;
    double entropy_ha = 0.0; // T*S term in Hartree
};

double occupation_fraction(double x, int ismear);
std::string smearing_name(int ismear);
OccupationResult compute_occupations_kpoints(const OccupationInput& input);

} // namespace materialdft
