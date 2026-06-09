#include "paw_nonlocal_runtime.h"

#include "module_case_input.h"
#include "paw_runtime.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace materialdft {

std::vector<NonlocalMatvecOp> build_paw_labeled_nonlocal_ops_from_pseudos(
    const PlaneWaveBasis& pw,
    const std::vector<KPointPWMapping>& kpoint_pw_mappings,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions,
    const std::vector<NonLocalFormFactorCache>& caches,
    const char* dump_label,
    double op_prefactor) {
  if (caches.size() != pseudos.size()) {
    throw std::invalid_argument(
        "build_paw_labeled_nonlocal_ops_from_pseudos: cache/pseudo size mismatch");
  }
  (void)dump_label;
  return build_nonlocal_matvec_ops_multi_species(
      pw,
      kpoint_pw_mappings,
      kpoints_frac,
      pseudos,
      atom_species,
      atom_frac_positions,
      caches,
      op_prefactor);
}

PawNonlocalRuntimeSetup prepare_paw_nonlocal_runtime(
    bool use_nonlocal,
    const PlaneWaveBasis& pw,
    const std::vector<KPointPWMapping>& kpoint_pw_mappings,
    const std::vector<Vec3d>& kpoints_frac,
    const std::vector<UpfPseudoData>& pseudos,
    const std::vector<int>& atom_species,
    const std::vector<Vec3d>& atom_frac_positions) {
  PawNonlocalRuntimeSetup setup;
  for (const auto& pseudo : pseudos) {
    setup.any_nonlocal_projectors =
        setup.any_nonlocal_projectors || has_nonlocal_projectors(pseudo);
  }
  setup.nonlocal_active = use_nonlocal && setup.any_nonlocal_projectors;
  setup.nonlocal_q_max =
      setup.nonlocal_active ? max_q_for_pw_and_kpoints(pw, kpoints_frac) : 0.0;
  if (setup.nonlocal_active) {
    setup.h_nonlocal_caches = build_nonlocal_form_factor_caches_for_pseudos(
        pseudos, setup.nonlocal_q_max, 8192, 1.05);
    setup.h_nonlocal_ops_by_k = build_paw_labeled_nonlocal_ops_from_pseudos(
        pw,
        kpoint_pw_mappings,
        kpoints_frac,
        pseudos,
        atom_species,
        atom_frac_positions,
        setup.h_nonlocal_caches,
        "h_initial",
        EV_TO_HA);
  }
  return setup;
}

}  // namespace materialdft
