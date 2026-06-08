#pragma once

#include "ewald.h"
#include "module_case_types.h"
#include "nonlocal.h"
#include "paw_energy_terms.h"
#include "pseudo_upf.h"
#include "pw_basis.h"
#include "scf.h"
#include "types.h"

#include <functional>
#include <string>
#include <vector>

namespace materialdft {

struct PawForceEvaluationData {
    std::vector<Vec3d> forces_total_ha_per_bohr;
    Mat3d stress_nl_ha_per_bohr3 = zero_mat3();
    bool stress_nl_available = false;
    bool paw_force_fd_guard_by_overlap = false;
    bool paw_force_fd_guard_by_overlap_fallback = false;
    bool paw_force_fd_guard_triggered = false;
    bool force_fd_fallback_used = false;
    bool force_fd_use_nonlocal = false;
    int n_fd_tasks_force = 0;
    double wall_fd_force_s = 0.0;
};

struct PawForceStressRuntimePolicy {
    bool paw_force_fd_on_overlap_fallback = true;
    double paw_force_fd_projector_overlap_threshold = 110.0;
    bool force_fd_local_only_protection_mode = false;
};

PawForceEvaluationData compute_paw_force_evaluation_data(
    const Lattice& lattice,
    const PlaneWaveBasis& pw,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<NonLocalFormFactorCache>& h_nonlocal_caches,
    const ScfResult& scf,
    const ScfSettings& scf_settings,
    const ParsedKpoints& parsed_kpoints,
    const EwaldResult& ewald,
    const PawForceStressRuntimePolicy& runtime_policy,
    int ispin,
    bool paw_mode,
    bool nonlocal_active,
    bool use_nonlocal,
    bool compute_stress,
    bool gamma_only_forces,
    double ecut_ha);

struct PawStressDriverResult {
    StressBreakdown stress_breakdown;
    Mat3d stress_nl_analytic_ha_per_bohr3 = zero_mat3();
    Mat3d pstress_offset_ha_per_bohr3 = zero_mat3();
    bool paw_stress_fd_nonlocal_disabled = false;
    bool stress_fd_use_nonlocal = false;
    bool paw_stress_fd_pulay_disabled = false;
    bool stress_fd_use_pulay = false;
    bool paw_stress_fd_callbacks_cleared = false;
    bool paw_stress_total_full_energy_override_applied = false;
    int n_fd_tasks_stress = 0;
    double wall_fd_stress_s = 0.0;
    bool stress_available = false;
    std::string stress_failure_reason;
    std::string stress_path1_disabled_reason;
};

using PawTotalPath1StressProbe = std::function<double(const Mat3d& strained_lattice_bohr)>;

PawStressDriverResult compute_paw_stress_driver(
    const Lattice& lattice,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const ParsedKpoints& parsed_kpoints,
    const ScfSettings& scf_settings,
    const PawForceStressRuntimePolicy& runtime_policy,
    const Mat3d& stress_nl_ha_per_bohr3,
    double ecut_ha,
    double pstress_kbar,
    bool paw_mode,
    bool nonlocal_active,
    bool gamma_only_forces,
    bool compute_stress,
    const PawTotalPath1StressProbe& total_path1_stress_probe);

} // namespace materialdft
