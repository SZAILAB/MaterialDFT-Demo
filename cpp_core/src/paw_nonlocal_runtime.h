#pragma once

#include "nonlocal.h"
#include "paw_runtime.h"
#include "pw_basis.h"
#include "scf.h"
#include "types.h"

#include <vector>

namespace materialdft {

struct PawNonlocalRuntimeSetup {
  bool any_nonlocal_projectors = false;
  bool nonlocal_active = false;
  double nonlocal_q_max = 0.0;
  std::vector<std::vector<Complex>> h_nonlocal_by_k;
  std::vector<NonlocalMatvecOp> h_nonlocal_ops_by_k;
  std::vector<NonLocalFormFactorCache> h_nonlocal_caches;
};

std::vector<NonlocalMatvecOp> build_paw_labeled_nonlocal_ops_from_pseudos(
    const PlaneWaveBasis& pw,
    const std::vector<KPointPWMapping>& kpoint_pw_mappings,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<NonLocalFormFactorCache>& caches,
    const char* dump_label,
    double op_prefactor);

PawNonlocalRuntimeSetup prepare_paw_nonlocal_runtime(
    bool use_nonlocal,
    const PlaneWaveBasis& pw,
    const std::vector<KPointPWMapping>& kpoint_pw_mappings,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions);

}  // namespace materialdft
