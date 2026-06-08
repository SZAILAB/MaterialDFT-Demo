#include "paw_overlap_runtime.h"

#include <stdexcept>

namespace materialdft {

PawOverlapRuntimeSetup prepare_paw_overlap_runtime(
    bool enable_overlap,
    double nonlocal_q_max,
    const PlaneWaveBasis& pw,
    const std::vector<KPointPWMapping>& kpoint_pw_mappings,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<UpfPseudoData>& pseudo_qij,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions) {
  PawOverlapRuntimeSetup setup;
  setup.overlap_nonlocal_caches = build_nonlocal_form_factor_caches_for_pseudos(
      pseudo_qij, nonlocal_q_max, 8192, 1.05);
  if (enable_overlap) {
    setup.overlap_ops_by_k = build_paw_labeled_nonlocal_ops_from_pseudos(
        pw,
        kpoint_pw_mappings,
        kpoints_frac,
        pseudo_qij,
        atom_species,
        atom_frac_positions,
        setup.overlap_nonlocal_caches,
        "overlap_initial",
        1.0);
  }
  return setup;
}

void assign_paw_overlap_runtime_ops(
    bool enable_overlap,
    const std::vector<NonlocalMatvecOp>& overlap_ops,
    std::vector<NonlocalMatvecOp>* overlap_ops_out) {
  if (overlap_ops_out == nullptr) {
    throw std::invalid_argument("assign_paw_overlap_runtime_ops: null output pointer");
  }
  if (enable_overlap) {
    *overlap_ops_out = overlap_ops;
  } else {
    overlap_ops_out->clear();
  }
}

}  // namespace materialdft
