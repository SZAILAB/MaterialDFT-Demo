#pragma once

#include "types.h"

#include <string>
#include <vector>

namespace materialdft {

struct PotcarNonLocalChannel {
    int l = 0;
    int n_projectors = 0;
    double radius = 0.0;
    std::vector<std::vector<double>> d0_matrix;
    std::vector<std::vector<double>> projector_reciprocal;
    std::vector<std::vector<double>> projector_real;
};

struct PotcarDataset {
    std::string titel;
    std::string element;
    double enmax_ev = 0.0;
    double zval = 0.0;
    double mass_amu = 0.0;
    double eatom_ev = 0.0;
    double pscenc_ev = 0.0;
    double dexc_ev = 0.0;
    bool has_eatom = false;
    bool has_pscenc = false;
    bool has_dexc = false;
    double local_potential_qmax_ang_inv = 0.0; // local-potential table q max, in reciprocal Angstrom
    double nonlocal_projector_qmax_ang_inv = 0.0; // POTCAR nonlocal projector reciprocal q max
    double rmax_bohr = 0.0;
    double raug = 0.0;
    double rdep_bohr = 0.0;
    double rdept_bohr = 0.0;
    double paw_radial_sets_radius_ang = 0.0;
    double paw_radial_sets_radius_bohr = 0.0;
    bool has_kinetic_error_table = false;
    int kinetic_error_ndata = 0;
    double kinetic_error_step_start_ev = 0.0;
    double kinetic_error_step_factor = 0.0;
    std::vector<double> kinetic_error_values_ev;

    int radial_grid_size = 0;
    std::vector<double> radial_grid;

    std::vector<double> local_potential;
    // Cubic spline coefficients for local_potential.
    // Per-interval: b[i], c[i], d[i] such that
    //   f(x_i + rem) = local_potential[i] + rem*(b[i] + rem*(c[i] + rem*d[i]))
    std::vector<double> local_potential_spline_b;
    std::vector<double> local_potential_spline_c;
    std::vector<double> local_potential_spline_d;
    // Reciprocal-space partial core charge-density table.
    std::vector<double> core_charge_partial;
    double core_charge_partial_qmax = 0.0; // converted to internal reciprocal Bohr
    bool core_charge_partial_has_uniform_q_grid = false;
    std::vector<double> core_charge;
    std::vector<double> core_charge_pseudized;
    std::vector<double> augmentation_charges;
    std::vector<double> atomic_occupancies;
    std::vector<double> atomic_rho;
    double atomic_rho_qmax = 0.0; // converted to internal reciprocal Bohr
    bool atomic_rho_has_uniform_q_grid = false;

    std::vector<std::vector<double>> pseudo_partial_waves;
    std::vector<std::vector<double>> ae_partial_waves;
    std::vector<PotcarNonLocalChannel> nonlocal_channels;
};

std::vector<PotcarDataset> parse_potcar(const std::string& potcar_path);

std::vector<int> flatten_potcar_projector_l_values(const PotcarDataset& dataset);

std::vector<std::vector<double>> build_potcar_augmentation_qij_same_l(
    const PotcarDataset& dataset,
    int n_projectors
);

/// Interpolate the kinetic-energy error from the POTCAR table at the given ENCUT.
/// Returns 0.0 if the dataset has no kinetic-error table.
double interpolate_potcar_kinetic_error_ev(const PotcarDataset& dataset, double encut_ev);

} // namespace materialdft
