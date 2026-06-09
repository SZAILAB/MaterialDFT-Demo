#pragma once

#include "potcar_parser.h"
#include "types.h"

#include <vector>

namespace materialdft {

struct PawForceStressDiagnostics {
    int n_atoms = 0;
    int n_projectors = 0;
    int n_active_waves = 0;

    double displacement_bohr = 0.0;
    double strain_delta = 0.0;

    double e_ewald_ha = 0.0;
    double e_onsite_ha = 0.0;
    double e_total_ha = 0.0;

    bool forces_finite = false;
    double force_max_abs_ha_per_bohr = 0.0;
    double force_balance_abs_ha_per_bohr = 0.0;
    double force_fd_max_abs_err_ha_per_bohr = 0.0;
    double force_fd_rms_err_ha_per_bohr = 0.0;

    bool stress_finite = false;
    double pressure_ha_per_bohr3 = 0.0;
    int stress_fd_components = 0;
    double stress_fd_max_abs_err_ha_per_bohr3 = 0.0;
    double stress_fd_rms_err_ha_per_bohr3 = 0.0;

    std::vector<Vec3d> forces_total_ha_per_bohr;
    std::vector<Vec3d> forces_ewald_ha_per_bohr;
    std::vector<Vec3d> forces_onsite_ha_per_bohr;
    Mat3d stress_total_ha_per_bohr3{};
    Mat3d stress_ewald_ha_per_bohr3{};
    Mat3d stress_onsite_ha_per_bohr3{};
};

struct PawForceStressFormulaDiagnostics {
    double displacement_bohr = 0.0;
    double strain_delta = 0.0;
    double volume_bohr3 = 0.0;
    double pstress_kbar = 0.0;
    double force_component_ha_per_bohr = 0.0;
    double force_formula_residual = 0.0;
    double stress_component_ha_per_bohr3 = 0.0;
    double stress_formula_residual = 0.0;
    double pstress_offset_ha_per_bohr3 = 0.0;
    double pstress_formula_residual = 0.0;
    int stress_independent_components = 0;
    bool fd_force_uses_central_difference = false;
    bool stress_tensor_symmetric = false;
};

PawForceStressDiagnostics run_paw_force_stress_diagnostic(
    const PotcarDataset& dataset,
    double displacement_bohr = 1e-3,
    double strain_delta = 1e-3
);

PawForceStressFormulaDiagnostics run_paw_force_stress_formula_diagnostic();

} // namespace materialdft
