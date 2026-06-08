#pragma once

#include <vector>

#include "types.h"
#include "potcar_parser.h"
#include "pw_basis.h"

double interpolate_uniform_atomic_rho_q(
    const materialdft::PotcarDataset& dataset,
    double q_bohr_inv);

std::vector<double> build_potcar_atomic_rho_reciprocal_initial_density(
    const materialdft::PlaneWaveBasis& pw,
    const std::vector<materialdft::PotcarDataset>& species_datasets,
    const std::vector<materialdft::Vec3d>& atom_frac_positions,
    const std::vector<int>& atom_species,
    std::vector<double>* species_reference_charges_out,
    std::vector<double>* species_qmax_out,
    std::vector<materialdft::Complex>* rho_g_out = nullptr);
