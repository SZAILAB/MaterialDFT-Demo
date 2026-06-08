from __future__ import annotations

import copy
import contextlib
import json
import math
import os
import warnings
from pathlib import Path
from typing import Any

from materialdft.backends.types import BackendExecutionError, BackendRunResult
from materialdft.backends.symmetry import (
    detect_symmetry_operations,
    reduce_kmesh_to_ibz,
    symmetrize_forces,
    symmetrize_stress,
)
from materialdft.backends.vasp_like_io import write_truncated_paw_json_outputs, write_vasp_like_outputs
from materialdft.core.store import RunPaths
from materialdft.models import SimulationSpec

RELAX_DEFAULT_NSW = 60
RELAX_DEFAULT_POTIM_ANG = 0.2
RELAX_DEFAULT_FORCE_TOL_EV_PER_A = 0.02
RELAX_DEFAULT_CELL_TOL_KBAR = 1.0
LBFGS_HISTORY = 20
VASP_DEFAULT_EDIFF = 1.0e-4


def _write_debug_payload(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@contextlib.contextmanager
def _temporary_env(name: str, value: str):
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _inverse3(m: list[list[float]]) -> list[list[float]]:
    a00, a01, a02 = m[0]
    a10, a11, a12 = m[1]
    a20, a21, a22 = m[2]

    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20
    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)
    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10

    det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) <= 1e-18:
        raise ValueError("singular lattice matrix")
    inv_det = 1.0 / det
    return [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ]


def _det3(m: list[list[float]]) -> float:
    a00, a01, a02 = m[0]
    a10, a11, a12 = m[1]
    a20, a21, a22 = m[2]
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


def _frac_from_cart(cart: list[float], lattice: list[list[float]]) -> list[float]:
    # cart = A * frac, where A columns are lattice vectors.
    a = [
        [lattice[0][0], lattice[1][0], lattice[2][0]],
        [lattice[0][1], lattice[1][1], lattice[2][1]],
        [lattice[0][2], lattice[1][2], lattice[2][2]],
    ]
    ainv = _inverse3(a)
    return [
        ainv[0][0] * cart[0] + ainv[0][1] * cart[1] + ainv[0][2] * cart[2],
        ainv[1][0] * cart[0] + ainv[1][1] * cart[1] + ainv[1][2] * cart[2],
        ainv[2][0] * cart[0] + ainv[2][1] * cart[1] + ainv[2][2] * cart[2],
    ]


def _cart_from_frac(frac: list[float], lattice: list[list[float]]) -> list[float]:
    return [
        lattice[0][0] * frac[0] + lattice[1][0] * frac[1] + lattice[2][0] * frac[2],
        lattice[0][1] * frac[0] + lattice[1][1] * frac[1] + lattice[2][1] * frac[2],
        lattice[0][2] * frac[0] + lattice[1][2] * frac[1] + lattice[2][2] * frac[2],
    ]


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _setting_value_case_insensitive(settings: dict[str, Any], key: str, default: Any = None) -> Any:
    lowered = key.lower()
    for existing_key, value in settings.items():
        if isinstance(existing_key, str) and existing_key.lower() == lowered:
            return value
    return default


def _settings_has_key_case_insensitive(settings: dict[str, Any], key: str) -> bool:
    lowered = key.lower()
    return any(isinstance(existing_key, str) and existing_key.lower() == lowered for existing_key in settings)


def _as_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _vec_norm(vec: list[float]) -> float:
    return math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])


def _dot_flat(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _max_atom_norm_flat(vec: list[float]) -> float:
    max_norm = 0.0
    for idx in range(0, len(vec), 3):
        atom_norm = math.sqrt(
            vec[idx] * vec[idx] + vec[idx + 1] * vec[idx + 1] + vec[idx + 2] * vec[idx + 2]
        )
        if atom_norm > max_norm:
            max_norm = atom_norm
    return max_norm


def _wrap01(x: float) -> float:
    y = math.fmod(x, 1.0)
    if y < 0.0:
        y += 1.0
    return y


def _lattice_volume(lattice: list[list[float]]) -> float:
    a = [
        [lattice[0][0], lattice[1][0], lattice[2][0]],
        [lattice[0][1], lattice[1][1], lattice[2][1]],
        [lattice[0][2], lattice[1][2], lattice[2][2]],
    ]
    return _det3(a)


class CppCoreBackend:
    name = "cpp_core"

    def __init__(
        self,
        *,
        default_potcar_root: Path | None = None,
        default_potcar_set: str | None = None,
    ):
        self._module: Any | None = None
        self._import_error: Exception | None = None
        self.default_potcar_root = default_potcar_root.resolve() if default_potcar_root is not None else None
        self.default_potcar_set = default_potcar_set
        try:
            import materialdft_cpp_core as cpp_core

            self._module = cpp_core
        except Exception as exc:  # pragma: no cover - import failure path is exercised via runtime backend selection
            self._import_error = exc

    def _ensure_module(self) -> Any:
        if self._module is None:
            msg = "cpp_core backend is unavailable: pybind11 module import failed"
            if self._import_error is not None:
                msg = f"{msg}: {self._import_error}"
            raise BackendExecutionError(msg, "RUNTIME_ERROR", "PREPARE")
        return self._module

    def _input_obj(self, spec: SimulationSpec) -> dict[str, Any]:
        if isinstance(spec.input, dict):
            return spec.input
        return {}

    def _runtime_policy(self, spec: SimulationSpec) -> dict[str, Any]:
        if isinstance(spec.runtime_policy, dict):
            return spec.runtime_policy
        return {}

    def _resources(self, spec: SimulationSpec) -> dict[str, Any]:
        if isinstance(spec.resources, dict):
            return spec.resources
        return {}

    def _dump_cpp_core_payload_enabled(self, spec: SimulationSpec) -> bool:
        runtime_policy = self._runtime_policy(spec)
        if "dump_cpp_core_payload" in runtime_policy:
            return _as_bool(runtime_policy.get("dump_cpp_core_payload"), False)
        return _as_bool(os.environ.get("MaterialDFT_DUMP_CPP_CORE_PAYLOAD"), False)

    def _gate_min_nelm(self, spec: SimulationSpec) -> int | None:
        gate_profile = self._runtime_policy(spec).get("gate_profile")
        if not isinstance(gate_profile, dict):
            return None
        min_nelm = _as_int(gate_profile.get("min_nelm"), 0)
        if min_nelm <= 0:
            return None
        return min_nelm

    def _apply_gate_min_nelm(self, spec: SimulationSpec, settings: dict[str, Any]) -> None:
        min_nelm = self._gate_min_nelm(spec)
        if min_nelm is None:
            return
        nelm = _as_int(settings.get("nelm"), 0)
        if nelm <= 0 or nelm < min_nelm:
            settings["nelm"] = min_nelm

    def _apply_relax_nelmdl_ionic_step(self, settings: dict[str, Any], ionic_step: int) -> None:
        nelmdl = _as_int(_setting_value_case_insensitive(settings, "nelmdl", 0), 0)
        if nelmdl < 0 and ionic_step > 1:
            settings["nelmdl"] = 0

    def _potential_entries(self, spec: SimulationSpec) -> list[dict[str, Any]]:
        potentials = self._input_obj(spec).get("potentials")
        if not isinstance(potentials, list):
            return []
        out: list[dict[str, Any]] = []
        for item in potentials:
            if isinstance(item, dict):
                out.append(item)
        return out

    def _species_order_from_structure(self, spec: SimulationSpec) -> list[str]:
        structure = self._input_obj(spec).get("structure")
        if not isinstance(structure, dict):
            return []
        atoms = structure.get("atoms")
        if not isinstance(atoms, list):
            return []
        out: list[str] = []
        for atom in atoms:
            if not isinstance(atom, dict):
                continue
            element = atom.get("element")
            if not isinstance(element, str) or not element:
                continue
            if element not in out:
                out.append(element)
        return out

    def _resolve_source_case_dir(self, spec: SimulationSpec) -> Path | None:
        raw = self._runtime_policy(spec).get("source_case_dir")
        if isinstance(raw, str) and raw.strip():
            return Path(raw).expanduser().resolve()
        return None

    def _resolve_existing_file_path(self, raw_path: str, spec: SimulationSpec) -> Path:
        source_case_dir = self._resolve_source_case_dir(spec)
        path_obj = Path(raw_path).expanduser()
        candidates: list[Path] = []
        if path_obj.is_absolute():
            candidates.append(path_obj.resolve())
        else:
            if source_case_dir is not None:
                candidates.append((source_case_dir / path_obj).resolve())
            candidates.append(path_obj.resolve())

        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                return candidate

        raise BackendExecutionError(
            f"POTCAR file does not exist: {raw_path}",
            "POTENTIAL_MISSING",
            "PREPARE",
        )

    def _normalize_runtime_policy_for_request(
        self,
        spec: SimulationSpec,
        runtime_policy: dict[str, Any],
    ) -> dict[str, Any]:
        return dict(runtime_policy)

    def _resolve_paw_root(self, spec: SimulationSpec) -> Path | None:
        runtime_policy = self._runtime_policy(spec)
        raw_root = runtime_policy.get("potcar_root")
        raw_set = runtime_policy.get("potcar_set")

        if isinstance(raw_root, str) and raw_root.strip():
            root = Path(raw_root).expanduser().resolve()
        else:
            root = self.default_potcar_root

        potcar_set: str | None = None
        if isinstance(raw_set, str) and raw_set.strip():
            potcar_set = raw_set
        elif isinstance(self.default_potcar_set, str) and self.default_potcar_set.strip():
            potcar_set = self.default_potcar_set

        if root is not None and potcar_set:
            candidate = root / potcar_set
            if candidate.exists():
                root = candidate
            elif root.name != potcar_set:
                warnings.warn(
                    f"potcar_set={potcar_set!r} not found under potcar_root={root}; "
                    "falling back to root directory",
                    RuntimeWarning,
                    stacklevel=2,
                )

        return root

    def _detect_potential_mode(self, spec: SimulationSpec) -> str:
        runtime_policy = self._runtime_policy(spec)
        resources = self._resources(spec)

        mode_raw = runtime_policy.get("potential_mode")
        if isinstance(mode_raw, str):
            mode_up = mode_raw.strip().upper()
            if mode_up in {"PAW", "NC_PP"}:
                return mode_up

        has_potcar_ref = False
        has_upf_ref = False
        for item in self._potential_entries(spec):
            if isinstance(item.get("potcar_path"), str) and str(item.get("potcar_path")).strip():
                has_potcar_ref = True
            if isinstance(item.get("upf_path"), str) and str(item.get("upf_path")).strip():
                has_upf_ref = True

        potcar_by_element = resources.get("potcar_by_element")
        if isinstance(potcar_by_element, dict) and potcar_by_element:
            has_potcar_ref = True
        potcar_path = resources.get("potcar_path")
        if isinstance(potcar_path, str) and potcar_path.strip():
            has_potcar_ref = True

        has_potcar_root_hint = False
        for key in ("potcar_root", "potcar_set"):
            value = runtime_policy.get(key)
            if isinstance(value, str) and value.strip():
                has_potcar_root_hint = True
                break

        if has_upf_ref:
            return "NC_PP"
        if has_potcar_ref or has_potcar_root_hint:
            return "PAW"
        return "NC_PP"

    def _resolve_paw_potcar_by_element(self, spec: SimulationSpec) -> dict[str, str]:
        species = self._species_order_from_structure(spec)
        if not species:
            raise BackendExecutionError(
                "unable to resolve POTCAR species order from input.structure.atoms",
                "INPUT_INVALID",
                "PREPARE",
            )

        explicit_paths: dict[str, str] = {}
        tag_hints: dict[str, str] = {}
        for item in self._potential_entries(spec):
            element = item.get("element")
            if not isinstance(element, str) or not element:
                continue
            potcar_path = item.get("potcar_path")
            if isinstance(potcar_path, str) and potcar_path.strip():
                explicit_paths[element] = potcar_path
            tag = item.get("tag")
            if isinstance(tag, str) and tag.strip():
                tag_hints[element] = tag.split()[-1]

        resources = self._resources(spec)
        resource_map_raw = resources.get("potcar_by_element")
        if isinstance(resource_map_raw, dict):
            for key, value in resource_map_raw.items():
                if isinstance(key, str) and isinstance(value, str) and value.strip():
                    explicit_paths.setdefault(key, value)

        root = self._resolve_paw_root(spec)
        if root is not None and not root.exists():
            raise BackendExecutionError(
                f"POTCAR root not found: {root}",
                "POTENTIAL_MISSING",
                "PREPARE",
            )

        out: dict[str, str] = {}
        for element in species:
            if element in explicit_paths:
                out[element] = str(self._resolve_existing_file_path(explicit_paths[element], spec))
                continue

            if root is None:
                raise BackendExecutionError(
                    f"missing POTCAR path for element={element}; provide input.potentials[].potcar_path "
                    "or configure runtime_policy.potcar_root/potcar_set",
                    "POTENTIAL_MISSING",
                    "PREPARE",
                )

            names: list[str] = []
            hint = tag_hints.get(element)
            if hint:
                names.append(hint)
            names.append(element)

            resolved: Path | None = None
            for name in names:
                candidate = (root / name / "POTCAR").resolve()
                if candidate.exists() and candidate.is_file():
                    resolved = candidate
                    break
            if resolved is None:
                raise BackendExecutionError(
                    f"missing POTCAR for element={element} under {root}",
                    "POTENTIAL_MISSING",
                    "PREPARE",
                )
            out[element] = str(resolved)

        return out

    def _build_potential_overrides(self, spec: SimulationSpec) -> dict[str, Any]:
        mode = self._detect_potential_mode(spec)
        overrides: dict[str, Any] = {
            "runtime_policy": {"potential_mode": mode},
            "resources": {"potential_mode": mode},
        }
        if mode == "PAW":
            potcar_by_element = self._resolve_paw_potcar_by_element(spec)
            overrides["resources"]["potcar_by_element"] = potcar_by_element
            if len(potcar_by_element) == 1:
                overrides["resources"]["potcar_path"] = next(iter(potcar_by_element.values()))
        return overrides

    def _apply_potential_overrides(
        self,
        spec: SimulationSpec,
        request: dict[str, Any],
        overrides: dict[str, Any],
    ) -> dict[str, Any]:
        out = dict(request)
        request_resources = out.get("resources")
        if not isinstance(request_resources, dict):
            request_resources = {}
        request_resources = dict(request_resources)
        request_resources.update(overrides.get("resources", {}))
        out["resources"] = request_resources

        request_runtime_policy = out.get("runtime_policy")
        if not isinstance(request_runtime_policy, dict):
            request_runtime_policy = {}
        request_runtime_policy = dict(request_runtime_policy)
        request_runtime_policy.update(overrides.get("runtime_policy", {}))
        out["runtime_policy"] = self._normalize_runtime_policy_for_request(spec, request_runtime_policy)
        return out

    def _invoke_cpp(self, module: Any, request: dict[str, Any]) -> dict[str, Any]:
        try:
            payload = module.execute_case(request)
        except Exception as exc:
            raise BackendExecutionError(f"cpp_core execution failed: {exc}", "RUNTIME_ERROR", "SCF") from exc
        if not isinstance(payload, dict):
            raise BackendExecutionError("cpp_core returned invalid payload type", "RUNTIME_ERROR", "POSTPROCESS")
        output = payload.get("output")
        if not isinstance(output, dict):
            raise BackendExecutionError("cpp_core payload missing output object", "RUNTIME_ERROR", "POSTPROCESS")
        return payload

    def _normalize_diagnostics(self, mode: str, output: dict[str, Any], diagnostics: dict[str, Any]) -> dict[str, Any]:
        out = dict(diagnostics)
        out["backend"] = self.name
        out.setdefault(
            "scf",
            {
                "steps": output.get("scf_steps"),
                "converged": output.get("converged_electronic"),
                "stop_reason": output.get("electronic_stop_reason"),
            },
        )
        if mode == "relax":
            out.setdefault(
                "ionic",
                {
                    "available": True,
                    "steps": output.get("ionic_steps"),
                    "converged": output.get("converged_ionic"),
                    "stop_reason": output.get("ionic_stop_reason"),
                },
            )
        else:
            out.setdefault("ionic", {"available": False, "reason": "mode_is_static"})

        errors = out.get("errors")
        if not isinstance(errors, list):
            errors = []
        if output.get("status") == "error":
            err = output.get("error", {})
            errors.append(
                {
                    "type": err.get("type"),
                    "stage": err.get("stage"),
                    "message": err.get("message"),
                    "exit_code": err.get("exit_code"),
                    "raw_vasp_termination_msg": output.get("raw_vasp_termination_msg"),
                }
            )
        out["errors"] = errors
        return out

    def _parse_relax_structure(
        self, structure: dict[str, Any]
    ) -> tuple[list[list[float]], list[dict[str, Any]], list[list[float]]]:
        lattice_raw = structure.get("lattice")
        if not (
            isinstance(lattice_raw, list)
            and len(lattice_raw) == 3
            and all(isinstance(row, list) and len(row) == 3 for row in lattice_raw)
        ):
            raise BackendExecutionError(
                "input.structure.lattice must be a 3x3 matrix",
                "INPUT_INVALID",
                "PREPARE",
            )
        lattice: list[list[float]] = []
        for row in lattice_raw:
            try:
                lattice.append([float(row[0]), float(row[1]), float(row[2])])
            except (TypeError, ValueError) as exc:
                raise BackendExecutionError(
                    "input.structure.lattice must contain numeric values",
                    "INPUT_INVALID",
                    "PREPARE",
                ) from exc

        coordinate_mode = str(structure.get("coordinate_mode", "Direct"))
        atoms_raw = structure.get("atoms")
        if not isinstance(atoms_raw, list) or not atoms_raw:
            raise BackendExecutionError(
                "input.structure.atoms must not be empty",
                "INPUT_INVALID",
                "PREPARE",
            )

        atoms_meta: list[dict[str, Any]] = []
        frac_positions: list[list[float]] = []
        for atom in atoms_raw:
            if not isinstance(atom, dict):
                raise BackendExecutionError(
                    "input.structure.atoms entries must be objects",
                    "INPUT_INVALID",
                    "PREPARE",
                )
            element = atom.get("element")
            position = atom.get("position")
            if not isinstance(element, str) or not element:
                raise BackendExecutionError(
                    "input.structure.atoms[].element must be a non-empty string",
                    "INPUT_INVALID",
                    "PREPARE",
                )
            if not (isinstance(position, list) and len(position) == 3):
                raise BackendExecutionError(
                    "input.structure.atoms[].position must be a length-3 array",
                    "INPUT_INVALID",
                    "PREPARE",
                )
            try:
                pos_vec = [float(position[0]), float(position[1]), float(position[2])]
            except (TypeError, ValueError) as exc:
                raise BackendExecutionError(
                    "input.structure.atoms[].position must contain numeric values",
                    "INPUT_INVALID",
                    "PREPARE",
                ) from exc

            if coordinate_mode == "Direct":
                frac = pos_vec
            elif coordinate_mode == "Cartesian":
                try:
                    frac = _frac_from_cart(pos_vec, lattice)
                except ValueError as exc:
                    raise BackendExecutionError(
                        f"failed to convert Cartesian positions to Direct coordinates: {exc}",
                        "INPUT_INVALID",
                        "PREPARE",
                    ) from exc
            else:
                raise BackendExecutionError(
                    "input.structure.coordinate_mode must be Direct or Cartesian",
                    "INPUT_INVALID",
                    "PREPARE",
                )

            meta: dict[str, Any] = {"element": element}
            selective = atom.get("selective_dynamics")
            if isinstance(selective, list) and len(selective) == 3:
                meta["selective_dynamics"] = [bool(selective[0]), bool(selective[1]), bool(selective[2])]
            atoms_meta.append(meta)
            frac_positions.append([frac[0], frac[1], frac[2]])
        return lattice, atoms_meta, frac_positions

    def _structure_from_frac(
        self,
        lattice: list[list[float]],
        atoms_meta: list[dict[str, Any]],
        frac_positions: list[list[float]],
        *,
        wrap: bool,
    ) -> dict[str, Any]:
        atoms: list[dict[str, Any]] = []
        for meta, frac in zip(atoms_meta, frac_positions):
            atom = {
                "element": meta["element"],
                "position": [
                    _wrap01(frac[0]) if wrap else frac[0],
                    _wrap01(frac[1]) if wrap else frac[1],
                    _wrap01(frac[2]) if wrap else frac[2],
                ],
            }
            if "selective_dynamics" in meta:
                atom["selective_dynamics"] = list(meta["selective_dynamics"])
            atoms.append(atom)
        return {
            "lattice": copy.deepcopy(lattice),
            "coordinate_mode": "Direct",
            "atoms": atoms,
        }

    def _parse_forces(self, output: dict[str, Any], n_atoms: int) -> list[list[float]]:
        forces_raw = output.get("forces_ev_per_a")
        if not isinstance(forces_raw, list) or len(forces_raw) != n_atoms:
            raise BackendExecutionError(
                "cpp_core output forces_ev_per_a is missing or size-mismatched for relax",
                "RUNTIME_ERROR",
                "POSTPROCESS",
            )
        forces: list[list[float]] = []
        for row in forces_raw:
            if not (isinstance(row, list) and len(row) == 3):
                raise BackendExecutionError(
                    "cpp_core output forces_ev_per_a rows must be length-3 arrays",
                    "RUNTIME_ERROR",
                    "POSTPROCESS",
                )
            try:
                forces.append([float(row[0]), float(row[1]), float(row[2])])
            except (TypeError, ValueError) as exc:
                raise BackendExecutionError(
                    "cpp_core output forces_ev_per_a rows must contain numeric values",
                    "RUNTIME_ERROR",
                    "POSTPROCESS",
                ) from exc
        return forces

    def _parse_stress(self, output: dict[str, Any]) -> list[list[float]] | None:
        stress_raw = output.get("stress_kbar")
        if stress_raw is None:
            return None
        if not (
            isinstance(stress_raw, list)
            and len(stress_raw) == 3
            and all(isinstance(row, list) and len(row) == 3 for row in stress_raw)
        ):
            raise BackendExecutionError(
                "cpp_core output stress_kbar must be a 3x3 matrix when provided",
                "RUNTIME_ERROR",
                "POSTPROCESS",
            )
        stress: list[list[float]] = []
        for row in stress_raw:
            try:
                stress.append([float(row[0]), float(row[1]), float(row[2])])
            except (TypeError, ValueError) as exc:
                raise BackendExecutionError(
                    "cpp_core output stress_kbar must contain numeric values",
                    "RUNTIME_ERROR",
                    "POSTPROCESS",
                ) from exc
        return stress

    def _convert_stress_to_vasp_convention(self, output: dict[str, Any]) -> None:
        if output.get("stress_convention") != "positive_tensile_fd_dE_deps":
            return
        stress = output.get("stress_kbar")
        if (
            not isinstance(stress, list)
            or len(stress) != 3
            or not all(isinstance(row, list) and len(row) == 3 for row in stress)
        ):
            return
        converted = [[-float(stress[r][c]) for c in range(3)] for r in range(3)]
        output["stress_kbar"] = converted
        output["stress_voigt_kbar"] = [
            converted[0][0],
            converted[1][1],
            converted[2][2],
            converted[0][1],
            converted[1][2],
            converted[2][0],
        ]
        output["stress_convention"] = "vasp_default_positive_compressive"

    def _compute_stress_requested(self, spec: SimulationSpec) -> bool:
        settings = self._input_obj(spec).get("settings")
        if not isinstance(settings, dict):
            return False
        for key, value in settings.items():
            if isinstance(key, str) and key.lower() == "compute_stress":
                return bool(value)
        return False

    def _mark_missing_requested_stress_error(
        self,
        output: dict[str, Any],
        diagnostics: dict[str, Any],
        run_meta: dict[str, Any],
    ) -> None:
        if output.get("status") != "ok" or output.get("stress_kbar") is not None:
            return
        reason = None
        stress_diag = diagnostics.get("stress")
        if isinstance(stress_diag, dict):
            raw_reason = stress_diag.get("message") or stress_diag.get("reason")
            if isinstance(raw_reason, str) and raw_reason:
                reason = raw_reason
        if reason is None:
            raw_reason = run_meta.get("stress_failure_reason")
            if isinstance(raw_reason, str) and raw_reason:
                reason = raw_reason
        message = "cpp_core output is missing stress_kbar despite input.settings.compute_stress=true"
        if reason:
            message = f"{message}: {reason}"
        output.clear()
        output.update(
            {
                "status": "error",
                "error": {
                    "type": "RUNTIME_ERROR",
                    "stage": "POSTPROCESS",
                    "message": message,
                },
            }
        )
        run_meta["stress_available"] = False
        stress_out = dict(stress_diag) if isinstance(stress_diag, dict) else {}
        stress_out.update({"available": False, "reason": "missing_required_stress"})
        diagnostics["stress"] = stress_out
        errors = diagnostics.get("errors")
        if not isinstance(errors, list):
            errors = []
        errors.append({"type": "RUNTIME_ERROR", "stage": "POSTPROCESS", "message": message})
        diagnostics["errors"] = errors

    def _parse_density_guess(self, output: dict[str, Any]) -> dict[str, list[float]]:
        guess: dict[str, list[float]] = {}
        for key in ("rho_r", "rho_up_r", "rho_dn_r"):
            raw = output.get(key)
            if raw is None:
                continue
            if not isinstance(raw, list):
                continue
            parsed: list[float] = []
            valid = True
            for value in raw:
                try:
                    parsed.append(float(value))
                except (TypeError, ValueError):
                    valid = False
                    break
            if valid and parsed:
                guess[key] = parsed
        return guess

    def _parse_isym(self, settings: dict[str, Any]) -> int:
        raw = settings.get("isym", settings.get("ISYM", 2))
        return _as_int(raw, 2)

    def _extract_symmetry_context(self, input_obj: dict[str, Any]) -> dict[str, Any] | None:
        settings = input_obj.get("settings")
        structure = input_obj.get("structure")
        if not isinstance(settings, dict) or not isinstance(structure, dict):
            return None
        if _as_int(settings.get("ismear", settings.get("ISMEAR")), -1) == -5:
            return None
        isym = self._parse_isym(settings)
        if isym not in (1, 2):
            return None

        lattice, atoms_meta, frac_positions = self._parse_relax_structure(structure)
        elements = [str(meta["element"]) for meta in atoms_meta]
        sym_info = detect_symmetry_operations(lattice, elements, frac_positions)

        kpoints = settings.get("kpoints")
        base_context = {
            "isym": isym,
            "operations": sym_info.operations,
            "equivalent_groups": sym_info.equivalent_groups,
            "include_time_reversal": _as_int(settings.get("ispin"), 1) == 1,
        }

        if not isinstance(kpoints, dict):
            return base_context

        scheme = str(kpoints.get("scheme", "Gamma"))
        if scheme in ("Gamma", "Monkhorst-Pack"):
            return base_context
        if scheme == "Explicit":
            points_raw = kpoints.get("points", [])
            weights_raw = kpoints.get("weights")
            if not isinstance(points_raw, list) or not points_raw:
                return base_context
            full_points = []
            try:
                for point in points_raw:
                    full_points.append([float(point[0]), float(point[1]), float(point[2])])
            except (TypeError, ValueError, IndexError):
                return base_context
            if isinstance(weights_raw, list) and len(weights_raw) == len(full_points):
                try:
                    full_weights = [float(w) for w in weights_raw]
                except (TypeError, ValueError):
                    full_weights = [1.0] * len(full_points)
            else:
                full_weights = [1.0] * len(full_points)
            weight_sum = sum(full_weights)
            if weight_sum <= 0.0:
                return base_context
            full_weights = [w / weight_sum for w in full_weights]
        else:
            return base_context

        ibz = reduce_kmesh_to_ibz(
            full_points,
            full_weights,
            sym_info.operations,
            include_time_reversal=bool(base_context["include_time_reversal"]),
        )
        return {
            **base_context,
            "n_kpoints_full": len(full_points),
            "n_kpoints_ibz": len(ibz.ibz_points),
            "ibz_points": ibz.ibz_points,
            "ibz_weights": ibz.ibz_weights,
        }

    def _apply_symmetry_postprocess(self, payload: dict[str, Any], sym_ctx: dict[str, Any]) -> dict[str, Any]:
        output = payload.get("output")
        if not isinstance(output, dict):
            return payload

        from .symmetry import SymmetryOperation

        operations: list[SymmetryOperation] = []
        raw_operations = sym_ctx.get("operations")
        if isinstance(raw_operations, list):
            for op in raw_operations:
                if isinstance(op, SymmetryOperation):
                    operations.append(op)
                    continue
                if not isinstance(op, dict):
                    continue
                rot_frac = op.get("rot_frac")
                translation_frac = op.get("translation_frac")
                cart_rotation = op.get("cart_rotation")
                permutation = op.get("permutation")
                if not (
                    isinstance(rot_frac, list)
                    and len(rot_frac) == 3
                    and all(isinstance(row, list) and len(row) == 3 for row in rot_frac)
                    and isinstance(translation_frac, list)
                    and len(translation_frac) == 3
                    and isinstance(cart_rotation, list)
                    and len(cart_rotation) == 3
                    and all(isinstance(row, list) and len(row) == 3 for row in cart_rotation)
                    and isinstance(permutation, list)
                ):
                    continue
                try:
                    operations.append(
                        SymmetryOperation(
                            rot_frac=[[float(rot_frac[r][c]) for c in range(3)] for r in range(3)],
                            translation_frac=[float(translation_frac[d]) for d in range(3)],
                            cart_rotation=[[float(cart_rotation[r][c]) for c in range(3)] for r in range(3)],
                            permutation=[int(idx) for idx in permutation],
                        )
                    )
                except (TypeError, ValueError, IndexError):
                    continue

        diagnostics = payload.get("diagnostics")
        if not isinstance(diagnostics, dict):
            diagnostics = {}
            payload["diagnostics"] = diagnostics
        run_meta = payload.get("run_meta")
        if not isinstance(run_meta, dict):
            run_meta = {}
            payload["run_meta"] = run_meta

        sym_diag_obj = diagnostics.get("symmetry")
        sym_diag = dict(sym_diag_obj) if isinstance(sym_diag_obj, dict) else {}
        if operations:
            sym_diag.setdefault("enabled", True)
            sym_diag["operation_count"] = len(operations)

        has_full_context = all(
            key in sym_ctx
            for key in (
                "isym",
                "equivalent_groups",
                "n_kpoints_full",
                "n_kpoints_ibz",
                "ibz_points",
                "ibz_weights",
                "include_time_reversal",
            )
        )
        if has_full_context:
            run_meta["isym"] = int(sym_ctx["isym"])
            run_meta["symmetry_enabled"] = True
            run_meta["symmetry_operation_count"] = len(operations)
            run_meta["n_kpoints_full"] = int(sym_ctx["n_kpoints_full"])
            run_meta["n_kpoints_ibz"] = int(sym_ctx["n_kpoints_ibz"])
            run_meta["symmetry_include_time_reversal"] = bool(sym_ctx["include_time_reversal"])
            sym_diag.update(
                {
                    "enabled": True,
                    "isym": int(sym_ctx["isym"]),
                    "operation_count": len(operations),
                    "equivalent_groups": [list(g) for g in sym_ctx["equivalent_groups"]],
                    "n_kpoints_full": int(sym_ctx["n_kpoints_full"]),
                    "n_kpoints_ibz": int(sym_ctx["n_kpoints_ibz"]),
                    "ibz_weight_sum": float(sum(float(w) for w in sym_ctx["ibz_weights"])),
                    "include_time_reversal": bool(sym_ctx["include_time_reversal"]),
                }
            )

        if output.get("status") == "ok" and operations:
            forces_raw = output.get("forces_ev_per_a")
            expected_atoms = len(operations[0].permutation)
            if isinstance(forces_raw, list) and len(forces_raw) == expected_atoms:
                try:
                    forces = [[float(row[0]), float(row[1]), float(row[2])] for row in forces_raw]
                except (TypeError, ValueError, IndexError):
                    forces = []
                if forces:
                    sym_forces = symmetrize_forces(forces, operations)
                    output["forces_ev_per_a"] = sym_forces
                    max_delta = 0.0
                    for f0, f1 in zip(forces, sym_forces):
                        delta = math.sqrt(
                            (f0[0] - f1[0]) ** 2 + (f0[1] - f1[1]) ** 2 + (f0[2] - f1[2]) ** 2
                        )
                        max_delta = max(max_delta, delta)
                    sym_diag["max_force_symmetrization_delta_ev_per_a"] = max_delta

            stress_raw = output.get("stress_kbar")
            if (
                isinstance(stress_raw, list)
                and len(stress_raw) == 3
                and all(isinstance(row, list) and len(row) == 3 for row in stress_raw)
            ):
                try:
                    stress = [[float(stress_raw[r][c]) for c in range(3)] for r in range(3)]
                except (TypeError, ValueError):
                    stress = None
                if stress is not None:
                    output["stress_kbar"] = symmetrize_stress(stress, operations)

        if has_full_context and output.get("status") == "ok":
            output["kpoints_ibz_frac"] = sym_ctx["ibz_points"]
            output["kpoint_weights_ibz"] = sym_ctx["ibz_weights"]

        if sym_diag:
            diagnostics["symmetry"] = sym_diag
        return payload

    def _invoke_cpp_with_symmetry(self, module: Any, request: dict[str, Any]) -> dict[str, Any]:
        input_obj = request.get("input")
        sym_ctx: dict[str, Any] | None = None
        if isinstance(input_obj, dict):
            try:
                sym_ctx = self._extract_symmetry_context(input_obj)
            except Exception:
                sym_ctx = None
        request_to_run = request
        if (
            sym_ctx is not None
            and sym_ctx.get("n_kpoints_full", 0) > 0
            and sym_ctx.get("n_kpoints_ibz", 0) > 0
        ):
            if sym_ctx["n_kpoints_ibz"] < sym_ctx["n_kpoints_full"]:
                request_to_run = copy.deepcopy(request)
                run_input = request_to_run.get("input")
                if isinstance(run_input, dict):
                    settings = run_input.get("settings")
                    if isinstance(settings, dict):
                        settings["kpoints"] = {
                            "scheme": "Explicit",
                            "points": sym_ctx["ibz_points"],
                            "weights": sym_ctx["ibz_weights"],
                        }
        # ISYM==2: inject density symmetry rotations for C++ SCF symmetrization (NC_PP only).
        if sym_ctx is not None and sym_ctx.get("isym", 0) == 2 and sym_ctx.get("operations"):
            if request_to_run is request:
                request_to_run = copy.deepcopy(request)
            run_input = request_to_run.get("input")
            if isinstance(run_input, dict):
                run_settings = run_input.get("settings")
                if isinstance(run_settings, dict):
                    run_settings["density_symmetry_rotations"] = [
                        [[int(round(r)) for r in row] for row in op.rot_frac]
                        for op in sym_ctx["operations"]
                    ]
                    run_settings["density_symmetry_translations"] = [
                        [float(t) for t in op.translation_frac]
                        for op in sym_ctx["operations"]
                    ]
        payload = self._invoke_cpp(module, request_to_run)
        if sym_ctx is not None:
            payload = self._apply_symmetry_postprocess(payload, sym_ctx)
        else:
            diagnostics = payload.get("diagnostics")
            sym_dict = diagnostics.get("symmetry") if isinstance(diagnostics, dict) else None
            if isinstance(sym_dict, dict) and sym_dict.get("operations"):
                payload = self._apply_symmetry_postprocess(payload, sym_dict)
        return payload

    def _build_selective_mask(self, atoms_meta: list[dict[str, Any]], *, isif: int) -> list[list[bool]]:
        mask: list[list[bool]] = []
        for meta in atoms_meta:
            selective = meta.get("selective_dynamics")
            if isinstance(selective, list) and len(selective) == 3:
                atom_mask = [bool(selective[0]), bool(selective[1]), bool(selective[2])]
            else:
                atom_mask = [True, True, True]
            if isif == 7:
                atom_mask = [False, False, False]
            mask.append(atom_mask)
        return mask

    def _apply_selective_projection(
        self, values: list[list[float]], selective_mask: list[list[bool]]
    ) -> list[list[float]]:
        projected: list[list[float]] = []
        for row, mask in zip(values, selective_mask):
            projected.append(
                [
                    row[0] if mask[0] else 0.0,
                    row[1] if mask[1] else 0.0,
                    row[2] if mask[2] else 0.0,
                ]
            )
        return projected

    def _flatten_cart_positions(self, lattice: list[list[float]], frac_positions: list[list[float]]) -> list[float]:
        flat: list[float] = []
        for frac in frac_positions:
            cart = _cart_from_frac(frac, lattice)
            flat.extend([cart[0], cart[1], cart[2]])
        return flat

    def _frac_positions_from_flat_cart(self, lattice: list[list[float]], x_flat: list[float]) -> list[list[float]]:
        out: list[list[float]] = []
        for idx in range(0, len(x_flat), 3):
            frac = _frac_from_cart([x_flat[idx], x_flat[idx + 1], x_flat[idx + 2]], lattice)
            out.append([frac[0], frac[1], frac[2]])
        return out

    def _run_relax_static_point(
        self,
        module: Any,
        spec: SimulationSpec,
        input_obj: dict[str, Any],
        lattice: list[list[float]],
        atoms_meta: list[dict[str, Any]],
        frac_positions: list[list[float]],
        *,
        compute_stress: bool,
        isif: int,
        ionic_step: int = 1,
        scf_density_guess: dict[str, list[float]] | None = None,
        potential_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        step_input = copy.deepcopy(input_obj)
        step_settings = step_input.get("settings")
        if not isinstance(step_settings, dict):
            raise BackendExecutionError("input.settings is required", "INPUT_INVALID", "PREPARE")
        if not _settings_has_key_case_insensitive(step_settings, "ediff"):
            step_settings["ediff"] = VASP_DEFAULT_EDIFF
        self._apply_gate_min_nelm(spec, step_settings)
        self._apply_relax_nelmdl_ionic_step(step_settings, ionic_step)
        step_settings["return_density"] = True
        for key in ("initial_rho_r", "initial_rho_up_r", "initial_rho_dn_r"):
            step_settings.pop(key, None)
        if scf_density_guess:
            if "rho_r" in scf_density_guess:
                step_settings["initial_rho_r"] = list(scf_density_guess["rho_r"])
            if "rho_up_r" in scf_density_guess and "rho_dn_r" in scf_density_guess:
                step_settings["initial_rho_up_r"] = list(scf_density_guess["rho_up_r"])
                step_settings["initial_rho_dn_r"] = list(scf_density_guess["rho_dn_r"])
        if compute_stress:
            step_settings["compute_stress"] = True

        step_input["structure"] = self._structure_from_frac(lattice, atoms_meta, frac_positions, wrap=True)
        request = {
            "case_id": spec.case_id,
            "mode": "static",
            "input": step_input,
            "resources": spec.resources,
            "runtime_policy": spec.runtime_policy,
        }
        if potential_overrides is not None:
            request = self._apply_potential_overrides(spec, request, potential_overrides)

        payload = self._invoke_cpp(module, request)
        output = payload.get("output")
        diagnostics = payload.get("diagnostics")
        run_meta = payload.get("run_meta")
        if not isinstance(output, dict):
            raise BackendExecutionError("cpp_core payload missing output object", "RUNTIME_ERROR", "POSTPROCESS")
        if not isinstance(diagnostics, dict):
            diagnostics = {}
        if not isinstance(run_meta, dict):
            run_meta = {}

        result: dict[str, Any] = {
            "payload": payload,
            "output": output,
            "diagnostics": diagnostics,
            "run_meta": run_meta,
        }
        if output.get("status") != "ok":
            return result

        n_atoms = len(frac_positions)
        forces = self._parse_forces(output, n_atoms)
        energy_free = _as_float(output.get("energy_free_ev"))
        if energy_free is None:
            raise BackendExecutionError(
                "cpp_core output missing numeric energy_free_ev required for relax",
                "RUNTIME_ERROR",
                "POSTPROCESS",
            )
        stress = self._parse_stress(output)
        if compute_stress and stress is None:
            raise BackendExecutionError(
                f"ISIF={isif} requires stress_kbar, but cpp_core static output has no stress_kbar",
                "RUNTIME_ERROR",
                "IONIC",
            )

        result["forces"] = forces
        result["energy_free_ev"] = energy_free
        result["stress_kbar"] = stress
        result["density_guess"] = self._parse_density_guess(output)
        return result

    def _cg_direction(
        self,
        force_flat: list[float],
        prev_force_flat: list[float] | None,
        prev_dir_flat: list[float] | None,
        ionic_step: int,
        dof_count: int,
    ) -> list[float]:
        if prev_force_flat is None or prev_dir_flat is None:
            return list(force_flat)

        reset_period = max(1, dof_count)
        if ionic_step % reset_period == 0:
            return list(force_flat)

        denom = _dot_flat(prev_force_flat, prev_force_flat)
        if denom <= 1e-20:
            return list(force_flat)
        num = _dot_flat(force_flat, [f - pf for f, pf in zip(force_flat, prev_force_flat)])
        beta = num / denom
        if (not math.isfinite(beta)) or beta < 0.0:
            return list(force_flat)

        direction = [f + beta * d for f, d in zip(force_flat, prev_dir_flat)]
        if _dot_flat(direction, force_flat) <= 0.0:
            return list(force_flat)
        return direction

    def _lbfgs_direction(
        self,
        grad: list[float],
        history: list[tuple[list[float], list[float], float]],
        mask_flat: list[bool],
    ) -> list[float]:
        if not history:
            direction = [-g for g in grad]
            for i, movable in enumerate(mask_flat):
                if not movable:
                    direction[i] = 0.0
            return direction

        q = list(grad)
        alphas: list[float] = []
        for s_vec, y_vec, rho in reversed(history):
            alpha = rho * _dot_flat(s_vec, q)
            alphas.append(alpha)
            q = [q_i - alpha * y_i for q_i, y_i in zip(q, y_vec)]

        s_last, y_last, _rho_last = history[-1]
        yy = _dot_flat(y_last, y_last)
        sy = _dot_flat(s_last, y_last)
        gamma = sy / yy if yy > 1e-20 else 1.0
        if (not math.isfinite(gamma)) or gamma <= 0.0:
            gamma = 1.0

        r = [gamma * q_i for q_i in q]
        for (s_vec, y_vec, rho), alpha in zip(history, reversed(alphas)):
            beta = rho * _dot_flat(y_vec, r)
            r = [r_i + s_i * (alpha - beta) for r_i, s_i in zip(r, s_vec)]

        direction = [-r_i for r_i in r]
        for i, movable in enumerate(mask_flat):
            if not movable:
                direction[i] = 0.0

        # Ensure a descent direction in gradient space.
        if _dot_flat(grad, direction) >= 0.0:
            direction = [-g for g in grad]
            for i, movable in enumerate(mask_flat):
                if not movable:
                    direction[i] = 0.0
        return direction

    def _cell_metric_kbar(self, stress_kbar: list[list[float]] | None, isif: int) -> float:
        if isif <= 2:
            return 0.0
        if stress_kbar is None:
            return float("inf")

        hydro = (stress_kbar[0][0] + stress_kbar[1][1] + stress_kbar[2][2]) / 3.0
        if isif == 7:
            return abs(hydro)
        if isif == 4:
            max_dev = 0.0
            for r in range(3):
                for c in range(3):
                    target = hydro if r == c else 0.0
                    max_dev = max(max_dev, abs(stress_kbar[r][c] - target))
            return max_dev
        max_all = 0.0
        for row in stress_kbar:
            for value in row:
                max_all = max(max_all, abs(value))
        return max_all

    def _update_lattice_from_stress(
        self,
        lattice: list[list[float]],
        stress_kbar: list[list[float]] | None,
        isif: int,
        potim_ang: float,
    ) -> list[list[float]]:
        if isif <= 2:
            return copy.deepcopy(lattice)
        if stress_kbar is None:
            raise BackendExecutionError(
                f"ISIF={isif} requires stress_kbar for cell update",
                "RUNTIME_ERROR",
                "IONIC",
            )

        hydro = (stress_kbar[0][0] + stress_kbar[1][1] + stress_kbar[2][2]) / 3.0
        target = [[0.0, 0.0, 0.0] for _ in range(3)]
        if isif == 7:
            for i in range(3):
                target[i][i] = hydro
        elif isif == 4:
            for r in range(3):
                for c in range(3):
                    target[r][c] = stress_kbar[r][c] - (hydro if r == c else 0.0)
        else:  # ISIF=3
            for r in range(3):
                for c in range(3):
                    target[r][c] = stress_kbar[r][c]

        strain_scale = max(1.0e-6, min(5.0e-4 * potim_ang, 5.0e-3))
        deformation = [[0.0, 0.0, 0.0] for _ in range(3)]
        for r in range(3):
            for c in range(3):
                deformation[r][c] = (1.0 if r == c else 0.0) - strain_scale * target[r][c]

        updated: list[list[float]] = []
        for vec in lattice:
            v0, v1, v2 = vec
            updated.append(
                [
                    deformation[0][0] * v0 + deformation[0][1] * v1 + deformation[0][2] * v2,
                    deformation[1][0] * v0 + deformation[1][1] * v1 + deformation[1][2] * v2,
                    deformation[2][0] * v0 + deformation[2][1] * v1 + deformation[2][2] * v2,
                ]
            )

        if isif == 4:
            vol_old = _lattice_volume(lattice)
            vol_new = _lattice_volume(updated)
            if abs(vol_new) > 1e-18 and vol_old > 0.0:
                scale = abs(vol_old / vol_new) ** (1.0 / 3.0)
                for r in range(3):
                    for c in range(3):
                        updated[r][c] *= scale

        return updated

    def _execute_relax(self, module: Any, spec: SimulationSpec) -> dict[str, Any]:
        input_obj = copy.deepcopy(spec.input)
        structure = input_obj.get("structure")
        settings = input_obj.get("settings")
        if not isinstance(structure, dict) or not isinstance(settings, dict):
            raise BackendExecutionError("input.structure and input.settings are required", "INPUT_INVALID", "PREPARE")

        lattice, atoms_meta, frac_positions = self._parse_relax_structure(structure)
        n_atoms = len(frac_positions)

        nsw = max(0, _as_int(settings.get("nsw"), RELAX_DEFAULT_NSW))
        potim = _as_float(settings.get("potim"), RELAX_DEFAULT_POTIM_ANG)
        if potim is None or not (potim > 0.0):
            raise BackendExecutionError("input.settings.potim must be positive for relax mode", "INPUT_INVALID", "PREPARE")
        ediffg = _as_float(settings.get("ediffg"), None)
        ibrion = _as_int(settings.get("ibrion"), 2)
        isif = _as_int(settings.get("isif"), 2)

        if isif not in (2, 3, 4, 7):
            raise BackendExecutionError(
                f"input.settings.isif={isif} is unsupported in cpp_core relax; supported values are 2, 3, 4, 7",
                "INPUT_INVALID",
                "PREPARE",
            )

        warnings: list[str] = []
        optimizer_ibrion = ibrion
        if ibrion not in (1, 2):
            optimizer_ibrion = 2
            warnings.append("unsupported IBRION; falling back to conjugate-gradient ionic optimizer")

        selective_mask = self._build_selective_mask(atoms_meta, isif=isif)
        mask_flat: list[bool] = []
        for atom_mask in selective_mask:
            mask_flat.extend(atom_mask)
        n_movable_dof = sum(1 for movable in mask_flat if movable)

        compute_stress = isif in (3, 4, 7)
        lbfgs_history: list[tuple[list[float], list[float], float]] = []
        prev_force_flat: list[float] | None = None
        prev_dir_flat: list[float] | None = None

        trajectory: list[dict[str, Any]] = []
        last_payload: dict[str, Any] | None = None
        last_output: dict[str, Any] | None = None
        last_diagnostics: dict[str, Any] = {}
        last_run_meta: dict[str, Any] = {}
        prev_energy: float | None = None
        converged_ionic = False
        ionic_stop_reason = "other"
        ionic_steps = 0
        scf_evaluations = 0
        line_search_evaluations = 0
        cached_eval: dict[str, Any] | None = None
        scf_density_guess: dict[str, list[float]] | None = None
        potential_overrides = self._build_potential_overrides(spec)

        n_iter = nsw if nsw > 0 else 1
        for ionic_step in range(1, n_iter + 1):
            if cached_eval is not None:
                point = cached_eval
                cached_eval = None
            else:
                point = self._run_relax_static_point(
                    module,
                    spec,
                    input_obj,
                    lattice,
                    atoms_meta,
                    frac_positions,
                    compute_stress=compute_stress,
                    isif=isif,
                    ionic_step=ionic_step,
                    scf_density_guess=scf_density_guess,
                    potential_overrides=potential_overrides,
                )
                scf_evaluations += 1

            output = point["output"]
            diagnostics = point["diagnostics"]
            run_meta = point["run_meta"]

            last_payload = point["payload"]
            last_output = output
            last_diagnostics = diagnostics
            last_run_meta = run_meta
            ionic_steps = ionic_step

            if output.get("status") != "ok":
                break

            step_density_guess = point.get("density_guess")
            if isinstance(step_density_guess, dict) and step_density_guess:
                scf_density_guess = step_density_guess

            forces_raw = point["forces"]
            stress_kbar = point.get("stress_kbar")
            energy_free = point["energy_free_ev"]

            forces_projected = self._apply_selective_projection(forces_raw, selective_mask)
            max_force = max((_vec_norm(force) for force in forces_projected), default=0.0)
            if isif == 7:
                max_force = 0.0
            cell_metric = self._cell_metric_kbar(stress_kbar, isif)
            cell_converged = (isif <= 2) or (cell_metric <= RELAX_DEFAULT_CELL_TOL_KBAR)

            step_structure = self._structure_from_frac(lattice, atoms_meta, frac_positions, wrap=True)
            step_trace: dict[str, Any] = {
                "ionic_step": ionic_step,
                "energy_free_ev": energy_free,
                "max_force_ev_per_a": max_force,
                "scf_steps": output.get("scf_steps"),
                "positions_direct": [
                    list(atom["position"]) for atom in step_structure["atoms"] if isinstance(atom, dict)
                ],
                "lattice_ang": copy.deepcopy(lattice),
                "forces_ev_per_a": copy.deepcopy(forces_raw),
            }
            if stress_kbar is not None:
                step_trace["stress_kbar"] = copy.deepcopy(stress_kbar)
                step_trace["cell_metric_kbar"] = cell_metric
            trajectory.append(step_trace)

            if ediffg is None:
                ionic_converged = max_force <= RELAX_DEFAULT_FORCE_TOL_EV_PER_A
                stop_reason = "force_threshold"
            elif ediffg < 0.0:
                ionic_converged = max_force <= abs(ediffg)
                stop_reason = "force_threshold"
            else:
                ionic_converged = prev_energy is not None and abs(energy_free - prev_energy) <= ediffg
                stop_reason = "energy_threshold"

            if isif > 2:
                ionic_converged = ionic_converged and cell_converged

            if ionic_converged:
                converged_ionic = True
                ionic_stop_reason = stop_reason
                break
            if ionic_step == n_iter:
                ionic_stop_reason = "nsw_limit"
                break

            x_old = self._flatten_cart_positions(lattice, frac_positions)
            force_flat = [component for row in forces_projected for component in row]

            if optimizer_ibrion == 1:
                grad_old = [-value for value in force_flat]
                direction = self._lbfgs_direction(grad_old, lbfgs_history, mask_flat)
                max_step = _max_atom_norm_flat(direction)
                x_new = list(x_old)
                grad_new: list[float] | None = None
                accepted_trial: dict[str, Any] | None = None

                if max_step > 1e-16:
                    alpha0 = potim / max_step
                    dphi0 = _dot_flat(grad_old, direction)
                    if alpha0 > 0.0 and dphi0 < 0.0:
                        alpha = alpha0
                        best_trial: tuple[dict[str, Any], list[float], list[float]] | None = None
                        for _ in range(8):
                            x_trial = [x_i + alpha * p_i for x_i, p_i in zip(x_old, direction)]
                            frac_trial = self._frac_positions_from_flat_cart(lattice, x_trial)
                            trial = self._run_relax_static_point(
                                module,
                                spec,
                                input_obj,
                                lattice,
                                atoms_meta,
                                frac_trial,
                                compute_stress=compute_stress,
                                isif=isif,
                                ionic_step=ionic_step,
                                scf_density_guess=scf_density_guess,
                                potential_overrides=potential_overrides,
                            )
                            scf_evaluations += 1
                            line_search_evaluations += 1

                            if trial["output"].get("status") != "ok":
                                break

                            trial_forces_raw = trial["forces"]
                            trial_forces_proj = self._apply_selective_projection(trial_forces_raw, selective_mask)
                            trial_force_flat = [component for row in trial_forces_proj for component in row]
                            trial_grad = [-value for value in trial_force_flat]
                            phi = trial["energy_free_ev"]
                            dphi = _dot_flat(trial_grad, direction)
                            armijo = phi <= energy_free + 1e-4 * alpha * dphi0
                            curvature = abs(dphi) <= 0.9 * abs(dphi0)

                            if armijo:
                                best_trial = (trial, x_trial, trial_grad)
                            if armijo and curvature:
                                accepted_trial = trial
                                x_new = x_trial
                                grad_new = trial_grad
                                break

                            if (not armijo) or dphi >= 0.0:
                                alpha *= 0.5
                            else:
                                alpha = min(alpha * 1.6, alpha0 * 4.0)

                            if alpha < 1e-6:
                                break

                        if accepted_trial is None and best_trial is not None:
                            accepted_trial, x_new, grad_new = best_trial

                    if accepted_trial is None:
                        alpha_fallback = alpha0
                        x_new = [x_i + alpha_fallback * p_i for x_i, p_i in zip(x_old, direction)]

                frac_positions = self._frac_positions_from_flat_cart(lattice, x_new)
                if accepted_trial is not None and grad_new is not None:
                    s_vec = [xn - xo for xn, xo in zip(x_new, x_old)]
                    y_vec = [gn - go for gn, go in zip(grad_new, grad_old)]
                    ys = _dot_flat(y_vec, s_vec)
                    if ys > 1e-10 and math.isfinite(ys):
                        lbfgs_history.append((s_vec, y_vec, 1.0 / ys))
                        if len(lbfgs_history) > LBFGS_HISTORY:
                            lbfgs_history.pop(0)
                    cached_eval = accepted_trial

            else:
                direction = self._cg_direction(
                    force_flat,
                    prev_force_flat,
                    prev_dir_flat,
                    ionic_step,
                    n_movable_dof,
                )
                max_dir = _max_atom_norm_flat(direction)
                used_cg_direction = False
                if max_dir > 1e-16:
                    alpha0 = potim / max_dir
                    grad0 = [-value for value in force_flat]
                    slope0 = _dot_flat(grad0, direction)
                    accepted_trial: tuple[dict[str, Any], list[float]] | None = None

                    if alpha0 > 0.0 and slope0 < 0.0:
                        alpha = alpha0
                        for _ in range(8):
                            x_trial = [x_i + alpha * d_i for x_i, d_i in zip(x_old, direction)]
                            frac_trial = self._frac_positions_from_flat_cart(lattice, x_trial)
                            trial = self._run_relax_static_point(
                                module,
                                spec,
                                input_obj,
                                lattice,
                                atoms_meta,
                                frac_trial,
                                compute_stress=compute_stress,
                                isif=isif,
                                ionic_step=ionic_step,
                                scf_density_guess=scf_density_guess,
                                potential_overrides=potential_overrides,
                            )
                            scf_evaluations += 1
                            line_search_evaluations += 1

                            if trial["output"].get("status") != "ok":
                                alpha *= 0.5
                                if alpha < 1e-6:
                                    break
                                continue

                            trial_energy = trial["energy_free_ev"]
                            if trial_energy <= energy_free:
                                accepted_trial = (trial, x_trial)

                                # Quadratic interpolation on E(alpha) using
                                # E(0), dE/dalpha|0 and one accepted trial point.
                                denom = trial_energy - energy_free - slope0 * alpha
                                if denom > 1e-12:
                                    alpha_quad = (-slope0 * alpha * alpha) / (2.0 * denom)
                                    alpha_quad = max(0.2 * alpha, min(2.0 * alpha, alpha_quad))
                                    if abs(alpha_quad - alpha) > 1e-8:
                                        x_quad = [x_i + alpha_quad * d_i for x_i, d_i in zip(x_old, direction)]
                                        frac_quad = self._frac_positions_from_flat_cart(lattice, x_quad)
                                        trial_quad = self._run_relax_static_point(
                                            module,
                                            spec,
                                            input_obj,
                                            lattice,
                                            atoms_meta,
                                            frac_quad,
                                            compute_stress=compute_stress,
                                            isif=isif,
                                            ionic_step=ionic_step,
                                            scf_density_guess=scf_density_guess,
                                            potential_overrides=potential_overrides,
                                        )
                                        scf_evaluations += 1
                                        line_search_evaluations += 1
                                        if (
                                            trial_quad["output"].get("status") == "ok"
                                            and trial_quad["energy_free_ev"] < trial_energy
                                        ):
                                            accepted_trial = (trial_quad, x_quad)
                                break

                            alpha *= 0.5
                            if alpha < 1e-6:
                                break

                    if accepted_trial is not None:
                        cached_eval, x_new = accepted_trial
                        frac_positions = self._frac_positions_from_flat_cart(lattice, x_new)
                        used_cg_direction = True
                    else:
                        # Fallback: very small fixed step and reset PR history.
                        alpha_fallback = 0.2 * potim / max(1.0, max_dir)
                        x_new = [x_i + alpha_fallback * d_i for x_i, d_i in zip(x_old, direction)]
                        frac_positions = self._frac_positions_from_flat_cart(lattice, x_new)
                prev_force_flat = force_flat
                prev_dir_flat = direction if used_cg_direction else None

            if isif in (3, 4, 7):
                lattice = self._update_lattice_from_stress(lattice, stress_kbar, isif, potim)
                cached_eval = None

            prev_energy = energy_free

        if last_payload is None or last_output is None:
            raise BackendExecutionError("cpp_core relax execution produced no payload", "RUNTIME_ERROR", "POSTPROCESS")

        final_output = dict(last_output)
        final_warnings = list(final_output.get("warnings", [])) if isinstance(final_output.get("warnings"), list) else []
        final_warnings.extend(warnings)
        if final_warnings:
            final_output["warnings"] = final_warnings

        final_output["converged_ionic"] = converged_ionic
        final_output["ionic_stop_reason"] = ionic_stop_reason
        final_output["ionic_steps"] = ionic_steps if nsw > 0 else 0
        final_output["final_structure"] = self._structure_from_frac(lattice, atoms_meta, frac_positions, wrap=True)
        final_output["ionic_trajectory"] = trajectory

        if final_output.get("status") == "ok" and not converged_ionic:
            final_output["status"] = "error"
            final_output["error"] = {
                "type": "IONIC_NOT_CONVERGED",
                "stage": "IONIC",
                "message": "Ionic optimization stopped before convergence criteria were met",
            }

        final_diagnostics = dict(last_diagnostics)
        final_diagnostics["ionic"] = {
            "available": True,
            "steps": final_output.get("ionic_steps"),
            "converged": converged_ionic,
            "stop_reason": ionic_stop_reason,
            "algorithm": "lbfgs" if optimizer_ibrion == 1 else "conjugate_gradient",
            "ibrion": ibrion,
            "isif": isif,
            "ediffg": ediffg,
            "potim_ang": potim,
            "cell_tol_kbar": RELAX_DEFAULT_CELL_TOL_KBAR if isif > 2 else None,
            "scf_evaluations": scf_evaluations,
            "line_search_evaluations": line_search_evaluations,
            "trace": trajectory,
        }
        final_diagnostics["relax_history"] = trajectory

        final_run_meta = dict(last_run_meta)
        final_run_meta["mode"] = "relax"
        final_run_meta["relax_driver"] = "python_cpp_core_ionic_optimizers"
        final_run_meta["nsw"] = nsw
        final_run_meta["ibrion"] = ibrion
        final_run_meta["isif"] = isif
        final_run_meta["potim_ang"] = potim
        final_run_meta["ediffg"] = ediffg
        final_run_meta["ionic_steps"] = final_output.get("ionic_steps")
        final_run_meta["converged_ionic"] = converged_ionic
        final_run_meta["ionic_stop_reason"] = ionic_stop_reason
        final_run_meta["scf_evaluations"] = scf_evaluations
        final_run_meta["line_search_evaluations"] = line_search_evaluations

        return {
            "output": final_output,
            "diagnostics": final_diagnostics,
            "run_meta": final_run_meta,
        }

    def execute(self, spec: SimulationSpec, paths: RunPaths) -> BackendRunResult:
        module = self._ensure_module()
        with _temporary_env("MaterialDFT_OSZICAR_PATH", str(paths.artifacts_dir / "OSZICAR")):
            if spec.mode == "relax":
                payload = self._execute_relax(module, spec)
            else:
                input_obj = copy.deepcopy(spec.input)
                settings = input_obj.get("settings")
                if isinstance(settings, dict):
                    if not _settings_has_key_case_insensitive(settings, "ediff"):
                        settings["ediff"] = VASP_DEFAULT_EDIFF
                    self._apply_gate_min_nelm(spec, settings)
                    settings["return_density"] = True
                potential_overrides = self._build_potential_overrides(spec)
                request = {
                    "case_id": spec.case_id,
                    "mode": spec.mode,
                    "input": input_obj,
                    "resources": spec.resources,
                    "runtime_policy": spec.runtime_policy,
                }
                request = self._apply_potential_overrides(spec, request, potential_overrides)
                payload = self._invoke_cpp_with_symmetry(module, request)

        output = payload.get("output")
        if not isinstance(output, dict):
            raise BackendExecutionError("cpp_core payload missing output object", "RUNTIME_ERROR", "POSTPROCESS")
        self._convert_stress_to_vasp_convention(output)

        diagnostics = payload.get("diagnostics")
        if not isinstance(diagnostics, dict):
            diagnostics = {}
        diagnostics = self._normalize_diagnostics(spec.mode, output, diagnostics)

        run_meta = payload.get("run_meta")
        if not isinstance(run_meta, dict):
            run_meta = {}
        spec_settings = self._input_obj(spec).get("settings")
        if isinstance(spec_settings, dict):
            run_meta.setdefault("isym", self._parse_isym(spec_settings))
        run_meta.setdefault("backend", self.name)
        run_meta.setdefault("case_id", spec.case_id)
        if self._compute_stress_requested(spec):
            self._mark_missing_requested_stress_error(output, diagnostics, run_meta)

        files: dict[str, Any] = {}
        if output.get("scf_truncated_before_diagonalization", False):
            files = write_truncated_paw_json_outputs(
                run_dir=paths.run_dir,
                artifacts_dir=paths.artifacts_dir,
                output=output,
            )
        else:
            files = write_vasp_like_outputs(
                run_dir=paths.run_dir,
                artifacts_dir=paths.artifacts_dir,
                spec_input=spec.input,
                output=output,
                diagnostics=diagnostics,
                run_meta=run_meta,
            )
        if files:
            existing = output.get("files")
            if not isinstance(existing, dict):
                existing = {}
            existing.update(files)
            output["files"] = existing

        if self._dump_cpp_core_payload_enabled(spec):
            _write_debug_payload(paths.artifacts_dir / "cpp_core_payload.json", payload)
        return BackendRunResult(output=output, diagnostics=diagnostics, run_meta=run_meta)
