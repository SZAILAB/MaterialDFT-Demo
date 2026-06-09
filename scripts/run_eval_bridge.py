#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from jsonschema import Draft202012Validator

from materialdft.config import default_vasp_bin
from materialdft.core.store import RunStore
from materialdft.execution.service import RunExecutionService
from materialdft.models import SimulationSpec


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0.0 else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_float_any(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value


def _available_cpu_count() -> int:
    try:
        affinity = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        affinity = None
    if affinity is not None:
        return max(1, len(affinity))
    cpu_count = os.cpu_count()
    if cpu_count is None:
        return 1
    return max(1, int(cpu_count))


def _default_omp_threads() -> int:
    # Optional escape hatch for CI tuning.
    raw_override = os.getenv("MaterialDFT_EVAL_BRIDGE_OMP_NUM_THREADS")
    if raw_override is not None:
        try:
            override = int(raw_override)
        except ValueError:
            override = 0
        if override > 0:
            return override
    available = _available_cpu_count()
    # Conservative by default: half of available CPUs, capped to avoid oversubscription.
    return max(1, min(8, (available + 1) // 2))


GATE_BOUNDED_PROFILE = _env_bool("MaterialDFT_GATE_BOUNDED_PROFILE", False)
GATE_MAX_ENCUT_EV = _env_float("MaterialDFT_GATE_MAX_ENCUT_EV", 300.0)
GATE_MAX_MP_GRID = _env_int("MaterialDFT_GATE_MAX_MP_GRID", 3)
GATE_MIN_EDIFF = _env_float("MaterialDFT_GATE_MIN_EDIFF", 5.0e-3)
GATE_MIN_NELM = _env_int("MaterialDFT_GATE_MIN_NELM", 60)
GATE_ALLOW_XC_FALLBACK = _env_bool("MaterialDFT_GATE_ALLOW_XC_FALLBACK", False)
GATE_FORCE_ISPIN1 = _env_bool("MaterialDFT_GATE_FORCE_ISPIN1", False)
EVAL_BRIDGE_TIMEOUT_SEC = _env_int("MaterialDFT_EVAL_BRIDGE_TIMEOUT_SEC", 0)
DEFAULT_ISYM = 2
PAW_ENABLE_ONSITE_CORRECTION = _env_bool("MaterialDFT_PAW_ENABLE_ONSITE_CORRECTION", True)
# Keep eval-bridge aligned with production execute_case defaults unless explicitly overridden.
PAW_USE_RADIAL_ONSITE_ENERGY_MODEL = _env_bool("MaterialDFT_PAW_USE_RADIAL_ONSITE_ENERGY_MODEL", False)
PAW_AUTO_DISABLE_ONSITE_FOR_FORCED_ISPIN1_MAGNETIC = _env_bool(
    "MaterialDFT_PAW_AUTO_DISABLE_ONSITE_FOR_FORCED_ISPIN1_MAGNETIC",
    True,
)
PAW_ONSITE_REFERENCE_OCCUPANCY_SCALE = _env_float_any(
    "MaterialDFT_PAW_ONSITE_REFERENCE_OCCUPANCY_SCALE",
    0.0,
)
PAW_RADIAL_ONSITE_CORE_MODE = os.getenv(
    "MaterialDFT_PAW_RADIAL_ONSITE_CORE_MODE",
    "xc_only",
).strip().lower()
if PAW_RADIAL_ONSITE_CORE_MODE not in {"none", "xc_only", "hartree_only", "hartree_and_xc"}:
    PAW_RADIAL_ONSITE_CORE_MODE = "xc_only"
PAW_RADIAL_ONSITE_CORE_DENSITY_MODE = os.getenv(
    "MaterialDFT_PAW_RADIAL_ONSITE_CORE_DENSITY_MODE",
    "rho",
).strip().lower()
if PAW_RADIAL_ONSITE_CORE_DENSITY_MODE not in {"rho", "fourpi_r2_rho", "y00_r2_rho", "y00_r2_rho_ang"}:
    PAW_RADIAL_ONSITE_CORE_DENSITY_MODE = "rho"
PAW_PAWAEDC_CORE_XC_SHIFT_SOURCE = os.getenv(
    "MaterialDFT_PAW_PAWAEDC_CORE_XC_SHIFT_SOURCE",
    "runtime_core_xc",
).strip().lower()
if PAW_PAWAEDC_CORE_XC_SHIFT_SOURCE not in {"runtime_core_xc", "potcar_dexc", "none"}:
    PAW_PAWAEDC_CORE_XC_SHIFT_SOURCE = "runtime_core_xc"
PAW_RADIAL_ONSITE_HARTREE_INCLUDE_CORE_AE = _env_bool(
    "MaterialDFT_PAW_RADIAL_ONSITE_HARTREE_INCLUDE_CORE_AE",
    True,
)
PAW_RADIAL_ONSITE_HARTREE_INCLUDE_CORE_PS = _env_bool(
    "MaterialDFT_PAW_RADIAL_ONSITE_HARTREE_INCLUDE_CORE_PS",
    True,
)
PAW_RADIAL_ONSITE_HARTREE_PS_USE_AE_CORE = _env_bool(
    "MaterialDFT_PAW_RADIAL_ONSITE_HARTREE_PS_USE_AE_CORE",
    PAW_RADIAL_ONSITE_CORE_MODE == "hartree_and_xc",
)
PAW_APPLY_ONSITE_NUCLEAR_LOCAL_TERMS = _env_bool(
    "MaterialDFT_PAW_APPLY_ONSITE_NUCLEAR_LOCAL_TERMS",
    False,
)
PAW_APPLY_ONSITE_EBAR_COMPENSATION_TERM = _env_bool(
    "MaterialDFT_PAW_APPLY_ONSITE_EBAR_COMPENSATION_TERM",
    False,
)
PAW_RADIAL_ONSITE_LOCAL_SUBTRACT_Z_OVER_R = _env_bool(
    "MaterialDFT_PAW_RADIAL_ONSITE_LOCAL_SUBTRACT_Z_OVER_R",
    True,
)
PAW_ONSITE_NUCLEAR_LOCAL_REFERENCE_SUBTRACTION_SCALE = _env_float_any(
    "MaterialDFT_PAW_ONSITE_NUCLEAR_LOCAL_REFERENCE_SUBTRACTION_SCALE",
    1.0 if (
        PAW_APPLY_ONSITE_NUCLEAR_LOCAL_TERMS
        and PAW_RADIAL_ONSITE_CORE_MODE == "hartree_and_xc"
    ) else 0.0,
)
PAW_APPLY_ALPHA_Z_CORRECTION = _env_bool("MaterialDFT_PAW_APPLY_ALPHA_Z_CORRECTION", True)
PAW_APPLY_EATOM_REFERENCE_SHIFT = _env_bool("MaterialDFT_PAW_APPLY_EATOM_REFERENCE_SHIFT", True)
PAW_APPLY_ONSITE_XC_CORE_SHIFT_CORRECTION = _env_bool(
    "MaterialDFT_PAW_APPLY_ONSITE_XC_CORE_SHIFT_CORRECTION",
    False,
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _path_is_regular_file(path: Path) -> bool:
    try:
        return path.is_file()
    except FileNotFoundError:
        return False


def _settings_has_key_case_insensitive(settings: dict[str, Any], key: str) -> bool:
    key_lower = key.lower()
    for existing_key in settings:
        if isinstance(existing_key, str) and existing_key.lower() == key_lower:
            return True
    return False


def _find_isym_in_vasprun(path: Path) -> int | None:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return None
    nodes = root.findall(".//parameters//i[@name='ISYM']")
    if not nodes:
        nodes = root.findall(".//i[@name='ISYM']")
    for node in reversed(nodes):
        text = node.text
        if text is None:
            continue
        try:
            return int(float(text.strip()))
        except ValueError:
            continue
    return None


def _find_isym_in_outcar(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    match = re.search(r"^\s*ISYM\s*=\s*(-?\d+)\b", text, re.MULTILINE)
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _resolve_missing_isym(source_case_dir: Path) -> tuple[int, str]:
    vasprun_path = source_case_dir / "oracle" / "vasprun.xml"
    if _path_is_regular_file(vasprun_path):
        inferred = _find_isym_in_vasprun(vasprun_path)
        if inferred is not None:
            return inferred, "oracle/vasprun.xml"

    outcar_path = source_case_dir / "oracle" / "OUTCAR"
    if _path_is_regular_file(outcar_path):
        inferred = _find_isym_in_outcar(outcar_path)
        if inferred is not None:
            return inferred, "oracle/OUTCAR"

    return DEFAULT_ISYM, "default"


def _parse_incar_scalar_settings(source_case_dir: Path) -> dict[str, int | float | bool | str]:
    incar_path = source_case_dir / "input" / "INCAR"
    if not _path_is_regular_file(incar_path):
        return {}
    try:
        lines = incar_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return {}
    supported: dict[str, str] = {
        "IMIX": "int",
        "AMIX": "float",
        "BMIX": "float",
        "NELM": "int",
        "NELMIN": "int",
        "NELMDL": "int",
        "ALGO": "str",
        "LREAL": "bool_or_str",
        "PREC": "str",
        "LMAXMIX": "int",
        "AMIN": "float",
        "MIXPRE": "int",
        "MAXMIX": "int",
    }
    parsed: dict[str, int | float | bool | str] = {}
    for raw_line in lines:
        line = raw_line.split("#", 1)[0].split("!", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().upper()
        if key not in supported:
            continue
        token = value.split(";", 1)[0].strip().split()[0] if value.strip() else ""
        if not token:
            continue
        kind = supported[key]
        try:
            if kind == "int":
                parsed[key] = int(float(token))
            elif kind == "float":
                parsed[key] = float(token)
            elif kind == "bool_or_str":
                lowered = token.strip().strip(".").lower()
                if lowered in {"true", "t"}:
                    parsed[key] = True
                elif lowered in {"false", "f"}:
                    parsed[key] = False
                else:
                    parsed[key] = token
            else:
                parsed[key] = token
        except ValueError:
            continue
    return parsed


def _fill_missing_incar_scalar_settings(
    settings: dict[str, Any],
    *,
    source_case_dir: Path,
) -> list[str]:
    inferred = _parse_incar_scalar_settings(source_case_dir)
    warnings: list[str] = []
    for key, value in inferred.items():
        if _settings_has_key_case_insensitive(settings, key):
            continue
        settings[key] = value
        warnings.append(f"input.settings.{key} missing; inferred {key}={value!r} from input/INCAR")
    return warnings


def _discover_case_manifests(cases_root: Path) -> list[Path]:
    return sorted(p.resolve() for p in cases_root.rglob("manifest.json"))


def _elements_from_manifest(manifest: dict[str, Any]) -> list[str]:
    atoms = manifest.get("input", {}).get("structure", {}).get("atoms", [])
    out: list[str] = []
    for atom in atoms:
        if not isinstance(atom, dict):
            continue
        element = atom.get("element")
        if not isinstance(element, str):
            continue
        if element not in out:
            out.append(element)
    return out


def _append_upf_path_candidates(candidates: list[Path], raw_path: str, source_case_dir: Path) -> None:
    path = Path(raw_path)
    candidates.append(path)
    if not path.is_absolute():
        candidates.append((source_case_dir / path).resolve())


def _append_potcar_path_candidates(candidates: list[Path], raw_path: str, source_case_dir: Path) -> None:
    path = Path(raw_path)
    candidates.append(path)
    if not path.is_absolute():
        candidates.append((source_case_dir / path).resolve())


def _extract_tag_hint(raw_tag: str) -> str:
    parts = [part for part in raw_tag.split() if part.strip()]
    return parts[-1] if parts else ""


def _resolved_potcar_library_root(potcar_root: Path, potcar_set: str | None) -> Path:
    root = potcar_root
    if potcar_set:
        candidate = root / potcar_set
        if candidate.exists() and candidate.is_dir():
            root = candidate
    return root


def _element_has_upf(manifest: dict[str, Any], *, source_case_dir: Path, upf_root: Path, element: str) -> bool:
    candidates: list[Path] = []

    resources = manifest.get("resources")
    if isinstance(resources, dict):
        by_element = resources.get("upf_by_element")
        if isinstance(by_element, dict):
            raw = by_element.get(element)
            if isinstance(raw, str):
                _append_upf_path_candidates(candidates, raw, source_case_dir)
        raw_upf_path = resources.get("upf_path")
        if isinstance(raw_upf_path, str):
            _append_upf_path_candidates(candidates, raw_upf_path, source_case_dir)

    runtime_policy = manifest.get("runtime_policy")
    if isinstance(runtime_policy, dict):
        raw_upf_root = runtime_policy.get("upf_root")
        if isinstance(raw_upf_root, str):
            candidates.append(Path(raw_upf_root) / f"{element}.upf")

    input_obj = manifest.get("input")
    if isinstance(input_obj, dict):
        potentials = input_obj.get("potentials")
        if isinstance(potentials, list):
            for item in potentials:
                if not isinstance(item, dict):
                    continue
                if str(item.get("element", "")) != element:
                    continue
                raw_path = item.get("upf_path")
                if isinstance(raw_path, str):
                    _append_upf_path_candidates(candidates, raw_path, source_case_dir)

    candidates.append(upf_root / f"{element}.upf")
    repo_root = Path(__file__).resolve().parents[1]
    candidates.append(repo_root / "data" / "pseudopotentials" / "sg15" / f"{element}.upf")

    for candidate in candidates:
        if _path_is_regular_file(candidate):
            return True
    return False


def _has_nc_pp_for_all_species(manifest: dict[str, Any], *, source_case_dir: Path, upf_root: Path) -> bool:
    elements = _elements_from_manifest(manifest)
    if not elements:
        return False
    return all(_element_has_upf(manifest, source_case_dir=source_case_dir, upf_root=upf_root, element=e) for e in elements)


def _element_has_potcar(
    manifest: dict[str, Any],
    *,
    source_case_dir: Path,
    potcar_root: Path,
    potcar_set: str | None,
    element: str,
) -> bool:
    candidates: list[Path] = []
    tag_hints: set[str] = set()

    resources = manifest.get("resources")
    if isinstance(resources, dict):
        by_element = resources.get("potcar_by_element")
        if isinstance(by_element, dict):
            raw = by_element.get(element)
            if isinstance(raw, str):
                _append_potcar_path_candidates(candidates, raw, source_case_dir)
        raw_potcar_path = resources.get("potcar_path")
        if isinstance(raw_potcar_path, str):
            _append_potcar_path_candidates(candidates, raw_potcar_path, source_case_dir)

    input_obj = manifest.get("input")
    if isinstance(input_obj, dict):
        potentials = input_obj.get("potentials")
        if isinstance(potentials, list):
            for item in potentials:
                if not isinstance(item, dict):
                    continue
                if str(item.get("element", "")) != element:
                    continue
                raw_path = item.get("potcar_path")
                if isinstance(raw_path, str):
                    _append_potcar_path_candidates(candidates, raw_path, source_case_dir)
                raw_tag = item.get("tag")
                if isinstance(raw_tag, str):
                    hint = _extract_tag_hint(raw_tag)
                    if hint:
                        tag_hints.add(hint)

    runtime_policy = manifest.get("runtime_policy")
    if isinstance(runtime_policy, dict):
        raw_potcar_root = runtime_policy.get("potcar_root")
        raw_potcar_set = runtime_policy.get("potcar_set")
        if isinstance(raw_potcar_root, str) and raw_potcar_root:
            rp_root = Path(raw_potcar_root)
            rp_set = raw_potcar_set if isinstance(raw_potcar_set, str) and raw_potcar_set else None
            root = _resolved_potcar_library_root(rp_root, rp_set)
            for tag in sorted(tag_hints):
                candidates.append(root / tag / "POTCAR")
            candidates.append(root / element / "POTCAR")

    root = _resolved_potcar_library_root(potcar_root, potcar_set)
    for tag in sorted(tag_hints):
        candidates.append(root / tag / "POTCAR")
    candidates.append(root / element / "POTCAR")

    for candidate in candidates:
        if _path_is_regular_file(candidate):
            return True
    return False


def _has_paw_for_all_species(
    manifest: dict[str, Any],
    *,
    source_case_dir: Path,
    potcar_root: Path,
    potcar_set: str | None,
) -> bool:
    elements = _elements_from_manifest(manifest)
    if not elements:
        return False
    return all(
        _element_has_potcar(
            manifest,
            source_case_dir=source_case_dir,
            potcar_root=potcar_root,
            potcar_set=potcar_set,
            element=e,
        )
        for e in elements
    )


def _make_spec(
    base_manifest: dict[str, Any],
    *,
    source_case_dir: Path,
    upf_root: Path,
    potential_mode: str,
    potcar_root: Path | None,
    potcar_set: str | None,
    paw_runtime_experimental: bool,
    timeout_sec: int | None,
) -> tuple[SimulationSpec, list[str]]:
    warnings: list[str] = []
    input_obj = copy.deepcopy(base_manifest.get("input", {}))
    if not isinstance(input_obj, dict):
        input_obj = {}
    settings = input_obj.get("settings")
    if not isinstance(settings, dict):
        settings = {}
        input_obj["settings"] = settings
    # Stage-A gate requires stress fields to be present.
    settings["compute_stress"] = True
    if potential_mode == "NC_PP":
        settings["use_nonlocal"] = True
    warnings.extend(_fill_missing_incar_scalar_settings(settings, source_case_dir=source_case_dir))
    if potential_mode == "NC_PP" and "mix_beta" not in settings:
        settings["mix_beta"] = 0.35
    if not _settings_has_key_case_insensitive(settings, "isym"):
        resolved_isym, isym_source = _resolve_missing_isym(source_case_dir)
        settings["isym"] = resolved_isym
        if isym_source == "default":
            warnings.append(
                f"input.settings.isym missing; defaulted to ISYM={resolved_isym} to match VASP default"
            )
        else:
            warnings.append(f"input.settings.isym missing; inferred ISYM={resolved_isym} from {isym_source}")

    xc_raw = str(settings.get("xc", "")).strip().upper()
    if xc_raw in {"PBE", "PBESOL"} and not _libxc_available():
        if GATE_ALLOW_XC_FALLBACK:
            settings["xc"] = "NONE"
            warnings.append(f"libxc unavailable; downgraded xc={xc_raw} to NONE")
        else:
            warnings.append(
                f"libxc unavailable for requested xc={xc_raw}; keeping requested xc and allowing case-level failure"
            )

    # Stage-A gate validates schema/contract compliance and requires true computed
    # outputs, but full train settings can be too heavy for iterative CI loops.
    # Keep calculations real while bounding pathological cost.
    if GATE_BOUNDED_PROFILE:
        try:
            encut_ev = float(settings.get("encut_ev"))
            settings["encut_ev"] = min(encut_ev, GATE_MAX_ENCUT_EV)
        except (TypeError, ValueError):
            pass
        try:
            ediff = float(settings.get("ediff"))
            if ediff < GATE_MIN_EDIFF:
                settings["ediff"] = GATE_MIN_EDIFF
                warnings.append(f"raised EDIFF to {GATE_MIN_EDIFF:.3e}")
        except (TypeError, ValueError):
            settings["ediff"] = GATE_MIN_EDIFF
            warnings.append(f"set EDIFF to default bounded minimum {GATE_MIN_EDIFF:.3e}")
        try:
            nelm = int(settings.get("nelm", 0) or 0)
            if 0 < nelm < GATE_MIN_NELM:
                settings["nelm"] = GATE_MIN_NELM
                warnings.append(f"raised NELM from {nelm} to {GATE_MIN_NELM}")
            elif nelm <= 0:
                settings["nelm"] = GATE_MIN_NELM
                warnings.append(f"set NELM to default bounded minimum {GATE_MIN_NELM}")
        except (TypeError, ValueError):
            settings["nelm"] = GATE_MIN_NELM
            warnings.append(f"set NELM to default bounded minimum {GATE_MIN_NELM}")
        kpoints = settings.get("kpoints")
        if isinstance(kpoints, dict):
            scheme = str(kpoints.get("scheme", "")).strip()
            if scheme == "Monkhorst-Pack":
                grid = kpoints.get("grid")
                if isinstance(grid, list) and len(grid) == 3:
                    clamped: list[int] = []
                    for value in grid:
                        try:
                            g = int(value)
                        except (TypeError, ValueError):
                            g = 1
                        clamped.append(max(1, min(g, GATE_MAX_MP_GRID)))
                    kpoints["grid"] = clamped
                    warnings.append(f"clamped Monkhorst-Pack grid to {clamped}")
        try:
            ismear = int(settings.get("ismear", 0))
            if ismear not in {-5, -1, 0, 1}:
                settings["ismear"] = 0
                # cpp_core currently implements only -5/-1/0/1 smearing modes; keep
                # bounded-profile runs executable and report this clamp explicitly.
                warnings.append(f"clamped ISMEAR from {ismear} to 0 for cpp_core support")
        except (TypeError, ValueError):
            settings["ismear"] = 0
            warnings.append("set ISMEAR=0 for cpp_core support due to invalid input")
        if GATE_FORCE_ISPIN1:
            try:
                if int(settings.get("ispin", 1)) > 1:
                    settings["ispin"] = 1
                    warnings.append("forced ISPIN=1 for bounded profile")
            except (TypeError, ValueError):
                settings["ispin"] = 1
                warnings.append("set ISPIN=1 for bounded profile due to invalid input")

    manifest_runtime_policy = base_manifest.get("runtime_policy")
    runtime_policy: dict[str, Any] = (
        dict(manifest_runtime_policy) if isinstance(manifest_runtime_policy, dict) else {}
    )
    runtime_policy["source_case_dir"] = str(source_case_dir)
    if potential_mode == "PAW":
        runtime_policy["potential_mode"] = "PAW"
        runtime_policy["paw_runtime_experimental"] = paw_runtime_experimental
        runtime_policy["paw_enable_onsite_correction"] = PAW_ENABLE_ONSITE_CORRECTION
        runtime_policy["paw_use_radial_onsite_energy_model"] = PAW_USE_RADIAL_ONSITE_ENERGY_MODEL
        runtime_policy["paw_auto_disable_onsite_for_forced_ispin1_magnetic"] = (
            PAW_AUTO_DISABLE_ONSITE_FOR_FORCED_ISPIN1_MAGNETIC
        )
        runtime_policy["paw_onsite_reference_occupancy_scale"] = PAW_ONSITE_REFERENCE_OCCUPANCY_SCALE
        runtime_policy["paw_radial_onsite_core_mode"] = PAW_RADIAL_ONSITE_CORE_MODE
        runtime_policy["paw_radial_onsite_core_density_mode"] = PAW_RADIAL_ONSITE_CORE_DENSITY_MODE
        runtime_policy["paw_pawaedc_core_xc_shift_source"] = PAW_PAWAEDC_CORE_XC_SHIFT_SOURCE
        runtime_policy["paw_radial_onsite_hartree_include_core_ae"] = (
            PAW_RADIAL_ONSITE_HARTREE_INCLUDE_CORE_AE
        )
        runtime_policy["paw_radial_onsite_hartree_include_core_ps"] = (
            PAW_RADIAL_ONSITE_HARTREE_INCLUDE_CORE_PS
        )
        runtime_policy["paw_radial_onsite_hartree_ps_use_ae_core"] = (
            PAW_RADIAL_ONSITE_HARTREE_PS_USE_AE_CORE
        )
        runtime_policy["paw_apply_onsite_nuclear_local_terms"] = (
            PAW_APPLY_ONSITE_NUCLEAR_LOCAL_TERMS
        )
        runtime_policy["paw_apply_onsite_ebar_compensation_term"] = (
            PAW_APPLY_ONSITE_EBAR_COMPENSATION_TERM
        )
        runtime_policy["paw_radial_onsite_local_subtract_z_over_r"] = (
            PAW_RADIAL_ONSITE_LOCAL_SUBTRACT_Z_OVER_R
        )
        runtime_policy["paw_onsite_nuclear_local_reference_subtraction_scale"] = (
            PAW_ONSITE_NUCLEAR_LOCAL_REFERENCE_SUBTRACTION_SCALE
        )
        runtime_policy["paw_apply_alpha_z_correction"] = PAW_APPLY_ALPHA_Z_CORRECTION
        runtime_policy["paw_apply_eatom_reference_shift"] = PAW_APPLY_EATOM_REFERENCE_SHIFT
        runtime_policy["paw_apply_onsite_xc_core_shift_correction"] = (
            PAW_APPLY_ONSITE_XC_CORE_SHIFT_CORRECTION
        )
        if potcar_root is not None:
            runtime_policy["potcar_root"] = str(potcar_root)
        if potcar_set:
            runtime_policy["potcar_set"] = potcar_set
    else:
        runtime_policy["upf_root"] = str(upf_root)
    if GATE_BOUNDED_PROFILE:
        runtime_policy["gate_profile"] = {
            "name": "bounded",
            "max_encut_ev": GATE_MAX_ENCUT_EV,
            "max_mp_grid": GATE_MAX_MP_GRID,
            "min_ediff": GATE_MIN_EDIFF,
            "min_nelm": GATE_MIN_NELM,
            "force_ispin1": GATE_FORCE_ISPIN1,
            "allow_xc_fallback": GATE_ALLOW_XC_FALLBACK,
        }
    description = base_manifest.get("description")
    if isinstance(description, str) and description.strip():
        runtime_policy["description"] = description
    tags = base_manifest.get("tags")
    if isinstance(tags, list):
        clean_tags = [str(t) for t in tags if isinstance(t, str) and t.strip()]
        if clean_tags:
            runtime_policy["tags"] = clean_tags
    if timeout_sec is not None and timeout_sec > 0:
        runtime_policy.setdefault("timeout_sec", int(timeout_sec))
    resources = copy.deepcopy(base_manifest.get("resources", {}))
    if not isinstance(resources, dict):
        resources = {}
    resources.setdefault("omp_num_threads", _default_omp_threads())

    return SimulationSpec(
        case_id=str(base_manifest.get("case_id", source_case_dir.name)),
        mode=str(base_manifest.get("mode", "static")),
        input=input_obj,
        resources=resources,
        runtime_policy=runtime_policy,
    ), warnings


def _libxc_available() -> bool:
    try:
        import materialdft_cpp_core

        probe = materialdft_cpp_core.test_libxc_lda([0.05])
        return bool(probe.get("available", False))
    except Exception:
        return False


def _output_has_real_fields(output: dict[str, Any]) -> tuple[bool, str]:
    if output.get("status") != "ok":
        return False, "status!=ok"
    energy = output.get("energy_free_ev")
    if not isinstance(energy, (int, float)):
        return False, "missing energy_free_ev"
    forces = output.get("forces_ev_per_a")
    if not (isinstance(forces, list) and forces and all(isinstance(row, list) and len(row) == 3 for row in forces)):
        return False, "missing forces_ev_per_a"
    stress = output.get("stress_kbar")
    if not (
        isinstance(stress, list)
        and len(stress) == 3
        and all(isinstance(row, list) and len(row) == 3 for row in stress)
    ):
        return False, "missing stress_kbar"
    return True, "ok"


def _validate_schema(manifest: dict[str, Any], validator: Draft202012Validator) -> tuple[bool, str]:
    errors = sorted(validator.iter_errors(manifest), key=lambda e: list(e.path))
    if not errors:
        return True, "ok"
    first = errors[0]
    path = "/".join(str(x) for x in first.path)
    return False, f"/{path}: {first.message}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run cpp_core backend on covered training cases (NC-PP or PAW) and evaluate schema pass rate."
    )
    parser.add_argument("--cases-root", type=Path, required=True, help="Root containing training case manifests.")
    parser.add_argument("--replica-root", type=Path, required=True, help="Output root for generated replica manifests.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/eval_bridge/backend_runs"))
    parser.add_argument("--schema", type=Path, default=Path("schema/contract.schema.json"))
    parser.add_argument("--upf-root", type=Path, default=Path("data/pseudopotentials/sg15"))
    parser.add_argument("--potential-mode", choices=["NC_PP", "PAW"], default="NC_PP")
    parser.add_argument("--potcar-root", type=Path, help="PAW potential root directory.")
    parser.add_argument("--potcar-set", help="Optional PAW potential set subdirectory under potcar-root.")
    parser.add_argument(
        "--paw-runtime-experimental",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable experimental PAW runtime in cpp_core execute_case.",
    )
    parser.add_argument("--evaluate-batch", type=Path, help="Optional path to tools/evaluate_batch.py")
    parser.add_argument("--evaluate-out", type=Path, help="Optional output JSON for evaluate_batch summary")
    parser.add_argument("--python-bin", default=sys.executable, help="Python executable for evaluate_batch")
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=EVAL_BRIDGE_TIMEOUT_SEC,
        help=(
            "Per-case cpp_core timeout passed through runtime_policy.timeout_sec; "
            "set <=0 to leave unset."
        ),
    )
    parser.add_argument(
        "--clean-replica-root",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clean replica output root before writing generated manifests.",
    )
    args = parser.parse_args()

    cases_root = args.cases_root.resolve()
    replica_root = args.replica_root.resolve()
    runs_dir = args.runs_dir.resolve()
    schema_path = args.schema.resolve()
    upf_root = args.upf_root.resolve()
    potential_mode = str(args.potential_mode).upper()
    potcar_root = args.potcar_root.resolve() if args.potcar_root else None
    potcar_set = str(args.potcar_set).strip() if args.potcar_set else None

    if not cases_root.exists():
        print(f"cases root not found: {cases_root}", file=sys.stderr)
        return 1
    if not schema_path.exists():
        print(f"schema not found: {schema_path}", file=sys.stderr)
        return 1
    if potential_mode == "NC_PP":
        if not upf_root.exists():
            print(f"upf root not found: {upf_root}", file=sys.stderr)
            return 1
    else:
        if potcar_root is None:
            print("PAW mode requires --potcar-root", file=sys.stderr)
            return 1
        if not potcar_root.exists():
            print(f"potcar root not found: {potcar_root}", file=sys.stderr)
            return 1
        if potcar_set:
            set_dir = potcar_root / potcar_set
            if not (set_dir.exists() and set_dir.is_dir()):
                print(
                    f"WARN: potcar_set={potcar_set!r} not found under {potcar_root}; "
                    "falling back to potcar_root for POTCAR discovery.",
                    file=sys.stderr,
                )

    manifests = _discover_case_manifests(cases_root)
    if not manifests:
        print(f"no manifests discovered under: {cases_root}", file=sys.stderr)
        return 1

    if args.clean_replica_root:
        replica_root.mkdir(parents=True, exist_ok=True)
        for child in replica_root.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink(missing_ok=True)
    else:
        replica_root.mkdir(parents=True, exist_ok=True)

    if GATE_BOUNDED_PROFILE:
        print(
            "Gate bounded profile enabled: "
            f"ENCUT<= {GATE_MAX_ENCUT_EV:.1f} eV, Monkhorst-Pack grid <= {GATE_MAX_MP_GRID}, "
            f"EDIFF>= {GATE_MIN_EDIFF:.3e}, NELM>= {GATE_MIN_NELM}, "
            f"ISPIN forced to 1={GATE_FORCE_ISPIN1}, "
            f"XC fallback to NONE={GATE_ALLOW_XC_FALLBACK}."
        )

    validator = Draft202012Validator(_load_json(schema_path))
    store = RunStore(runs_dir)
    executor = RunExecutionService(
        store=store,
        vasp_bin=default_vasp_bin(),
        default_potcar_root=potcar_root,
        default_potcar_set=potcar_set,
        backend_name="cpp_core",
    )

    covered = 0
    generated = 0
    schema_pass = 0
    compute_pass = 0
    errors: list[str] = []
    skipped: list[str] = []

    if potential_mode == "PAW" and potcar_root is None:
        print("internal error: PAW mode selected but potcar_root is None", file=sys.stderr)
        return 1

    for manifest_path in manifests:
        base = _load_json(manifest_path)
        case_id = str(base.get("case_id", manifest_path.parent.name))
        if potential_mode == "PAW":
            covered_case = _has_paw_for_all_species(
                base,
                source_case_dir=manifest_path.parent,
                potcar_root=potcar_root,
                potcar_set=potcar_set,
            )
        else:
            covered_case = _has_nc_pp_for_all_species(base, source_case_dir=manifest_path.parent, upf_root=upf_root)
        if not covered_case:
            skipped.append(case_id)
            continue
        covered += 1

        spec, prep_warnings = _make_spec(
            base,
            source_case_dir=manifest_path.parent,
            upf_root=upf_root,
            potential_mode=potential_mode,
            potcar_root=potcar_root,
            potcar_set=potcar_set,
            paw_runtime_experimental=bool(args.paw_runtime_experimental),
            timeout_sec=args.timeout_sec if args.timeout_sec > 0 else None,
        )
        for message in prep_warnings:
            print(f"WARN: {case_id}: {message}", file=sys.stderr)
        summary = store.create_run(spec)
        executor.execute_run(summary.run_id)
        result = store.get_result(summary.run_id)
        contract = result.contract

        ok_schema, schema_msg = _validate_schema(contract, validator)
        if ok_schema:
            schema_pass += 1
        else:
            errors.append(f"{case_id}: schema validation failed: {schema_msg}")

        output = contract.get("output", {})
        ok_compute, compute_msg = _output_has_real_fields(output if isinstance(output, dict) else {})
        if ok_compute:
            compute_pass += 1
        else:
            errors.append(f"{case_id}: output quality check failed: {compute_msg}")

        out_path = replica_root / case_id / "manifest.json"
        _dump_json(out_path, contract)
        generated += 1

    schema_rate = (100.0 * schema_pass / covered) if covered > 0 else 100.0
    print(
        f"Processed {len(manifests)} case(s): covered={covered}, skipped={len(skipped)}, generated={generated}. "
        f"schema_pass={schema_pass}/{covered} ({schema_rate:.1f}%), compute_pass={compute_pass}/{covered}."
    )
    if skipped:
        skipped_kind = "missing PAW POTCAR" if potential_mode == "PAW" else "missing NC-PP"
        print(f"Skipped ({skipped_kind}): " + ", ".join(sorted(skipped)))
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)

    if args.evaluate_batch:
        eval_script = args.evaluate_batch.resolve()
        if not eval_script.exists():
            print(f"evaluate_batch script not found: {eval_script}", file=sys.stderr)
            return 1
        cmd = [
            args.python_bin,
            str(eval_script),
            "--oracle-root",
            str(cases_root),
            "--replica-root",
            str(replica_root),
        ]
        if args.evaluate_out:
            cmd.extend(["--out", str(args.evaluate_out.resolve())])
        print("Running:", " ".join(cmd))
        completed = subprocess.run(cmd, check=False)
        if completed.returncode != 0:
            return completed.returncode

    if covered == 0:
        if potential_mode == "PAW":
            detail = f"--potcar-root={potcar_root}"
            if potcar_set:
                detail += f" --potcar-set={potcar_set}"
            print(f"No PAW-covered cases found under current {detail}.", file=sys.stderr)
        else:
            print("No NC-PP-covered cases found under current --upf-root.", file=sys.stderr)
        return 1
    if schema_pass != covered:
        return 1
    if compute_pass != covered:
        return 1
    if errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
