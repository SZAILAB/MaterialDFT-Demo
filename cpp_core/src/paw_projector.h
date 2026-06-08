#pragma once

#include "potcar_parser.h"

#include <complex>
#include <vector>

namespace materialdft {

struct PawProjectorDiagnostics {
    int n_projectors = 0;
    int n_bands = 0;
    int n_pw = 0;
    int q_grid_size = 0;
    int n_atoms_reference = 0;

    bool overlap_finite = false;
    double overlap_abs_min = 0.0;
    double overlap_abs_max = 0.0;

    double delta_rho_integral = 0.0;
    double delta_rho_integral_abs = 0.0;

    double augmentation_charge_qij_single_atom = 0.0;
    double augmentation_charge_qij_total = 0.0;
    double augmentation_charge_rhohat_single_atom = 0.0;
    double augmentation_charge_rhohat_total = 0.0;
    double compensation_abs_error = 0.0;
    double compensation_rel_error = 0.0;

    bool qij_g_monotonic = false;
    double qij_g0 = 0.0;
    double qij_gmax = 0.0;

    std::vector<std::vector<std::complex<double>>> overlaps_by_band;
};

PawProjectorDiagnostics run_paw_projector_infrastructure_diagnostic(
    const PotcarDataset& dataset,
    int n_atoms_reference = 2
);

} // namespace materialdft
