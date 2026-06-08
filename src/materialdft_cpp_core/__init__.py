from __future__ import annotations

import importlib
from typing import Any

_IMPORT_ERROR: Exception | None = None


def _load_native() -> Any:
    try:
        return importlib.import_module("_materialdft_cpp_core")
    except Exception as top_level_exc:
        try:
            return importlib.import_module("._materialdft_cpp_core", __name__)
        except Exception as relative_exc:
            raise relative_exc from top_level_exc


try:
    _native = _load_native()
except Exception as exc:  # pragma: no cover - used only when binary module is unavailable
    _IMPORT_ERROR = exc
    _native = None


def _unavailable(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError(f"materialdft_cpp_core is unavailable: {_IMPORT_ERROR}")


def is_available() -> bool:
    return _IMPORT_ERROR is None


_EXPORTS = [
    "core_info",
    "execute_case",
    "test_eigensolver_davidson_vs_dense",
    "test_eigensolver_generalized_davidson_vs_dense",
    "test_matfree_generalized_davidson_vs_dense",
    "test_vasp_blocked_generalized_initial_subspace",
    "test_vasp_blocked_davidson_correction_vector_surface",
    "test_generalized_vasp_blocked_davidson_contract",
    "test_paw_side_brpre_metric_surface",
    "test_broyden_wc_policy_surface",
    "test_fft_roundtrip",
    "test_eigensolver_free_electron",
    "test_ewald_ion_ion",
    "test_hartree_kernel",
    "test_hamiltonian_t_local_constant_diag",
    "test_kpoint_monkhorst_pack",
    "test_reduce_to_ibz",
    "test_lattice",
    "test_libxc_lda",
    "test_local_hamiltonian_stats",
    "test_ionic_hamiltonian_eigs_single_species",
    "test_local_potential_g",
    "test_matfree_davidson_vs_dense",
    "test_matfree_rmm_diis_vs_dense",
    "test_nonlocal_hamiltonian_stats",
    "test_nonlocal_potcar_projector_interpolation",
    "test_potcar_projector_cubic_lagrange_surface",
    "test_nonlocal_operator_vs_dense",
    "test_paw_forces_stress",
    "test_paw_force_stress_formula_surface",
    "test_paw_initial_atomic_density_formula_surface",
    "test_paw_energy_double_counting_formula_surface",
    "test_paw_hamiltonian_energy",
    "test_potcar_atomic_rho_reciprocal_initial_density",
    "test_paw_projector_partial_wave_overlap",
    "test_paw_onsite_hamiltonian_multipole_grid_unit_conversion",
    "test_projection_density_moment_surface",
    "test_radial_one_center_hartree_placeholder",
    "test_nonspherical_lda_xc_response_surface",
    "test_vasp_lda_xc_kernel_surface",
    "test_vasp_pbe_gradient_driver_surface",
    "test_onsite_paw_correction_functional_synthetic",
    "test_paw_runtime_onsite_matrices",
    "test_paw_projector_infrastructure",
    "test_potcar_kinetic_error",
    "test_potcar_parse",
    "test_pw_basis",
    "test_compute_raw_spectrum_surface",
    "test_select_effective_nbands",
    "test_scf_gamma_hartree",
    "test_scf_kpoints_hartree",
    "test_scf_gamma_local_pseudo_single_species",
    "test_upf_parse",
]

for _name in _EXPORTS:
    globals()[_name] = getattr(_native, _name, _unavailable) if _native is not None else _unavailable


__all__ = ["is_available", *_EXPORTS]
