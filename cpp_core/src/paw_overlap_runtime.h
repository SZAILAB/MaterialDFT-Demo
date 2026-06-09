#pragma once

#include "paw_nonlocal_runtime.h"
#include "scf.h"

#include <vector>

namespace materialdft {

struct PawOverlapRuntimeSetup {
  std::vector<NonLocalFormFactorCache> overlap_nonlocal_caches;
  std::vector<NonlocalMatvecOp> overlap_ops_by_k;
};

PawOverlapRuntimeSetup prepare_paw_overlap_runtime(
    bool enable_overlap,
    double nonlocal_q_max,
    const PlaneWaveBasis& pw,
    const std::vector<KPointPWMapping>& kpoint_pw_mappings,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<UpfPseudoData>& pseudo_qij,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions);

void assign_paw_overlap_runtime_ops(
    bool enable_overlap,
    const std::vector<NonlocalMatvecOp>& overlap_ops,
    std::vector<NonlocalMatvecOp>* overlap_ops_out);

}  // namespace materialdft
