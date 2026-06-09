from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from materialdft.core.store import RunPaths
from materialdft.models import SimulationSpec


def file_sha256(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest(), path.stat().st_size


def _file_ref(path: Path, base_dir: Path) -> dict[str, Any]:
    sha, nbytes = file_sha256(path)
    return {
        "path": str(path.relative_to(base_dir)),
        "sha256": sha,
        "bytes": nbytes,
    }


def _output_files_refs(paths: RunPaths) -> dict[str, Any]:
    mapping = {
        "vasprun_xml": paths.artifacts_dir / "vasprun.xml",
        "OUTCAR": paths.artifacts_dir / "OUTCAR",
        "OSZICAR": paths.artifacts_dir / "OSZICAR",
        "CELTOT_ITER": paths.artifacts_dir / "CELTOT_ITER",
        "CONTCAR": paths.artifacts_dir / "CONTCAR",
        "EIGENVAL": paths.artifacts_dir / "EIGENVAL",
        "DOSCAR": paths.artifacts_dir / "DOSCAR",
    }
    out: dict[str, Any] = {}
    for key, path in mapping.items():
        if path.exists():
            out[key] = _file_ref(path, paths.run_dir)
    return out


def _sanitize_output_for_contract(output: dict[str, Any]) -> dict[str, Any]:
    # Keep contract output schema-compatible even when backends expose extra
    # diagnostics in direct execution payloads.
    allowed_keys = {
        "status",
        "converged_electronic",
        "electronic_stop_reason",
        "converged_ionic",
        "ionic_stop_reason",
        "energy_free_ev",
        "energy_no_entropy_ev",
        "energy_sigma0_ev",
        "energy_per_atom_ev",
        "energy_per_atom_kind",
        "enthalpy_correction_ev",
        "forces_ev_per_a",
        "forces_semantics",
        "stress_kbar",
        "stress_voigt_kbar",
        "stress_convention",
        "scf_steps",
        "ionic_steps",
        "final_structure",
        "warnings",
        "error",
        "raw_vasp_termination_msg",
        "files",
    }
    return {k: v for k, v in output.items() if k in allowed_keys}


def build_manifest(
    spec: SimulationSpec,
    output: dict[str, Any],
    paths: RunPaths,
    oracle_version: str,
    run_env: dict[str, Any],
) -> dict[str, Any]:
    out = _sanitize_output_for_contract(dict(output))
    files = dict(out.get("files", {}))
    files.update(_output_files_refs(paths))
    if files:
        out["files"] = files

    manifest: dict[str, Any] = {
        "schema_version": "vasp-contract-v0",
        "case_id": spec.case_id,
        "mode": spec.mode,
        "input": spec.input,
        "oracle": {
            "code": "VASP",
            "version": oracle_version,
            "run_env": run_env,
        },
        "output": out,
    }

    if "description" in spec.runtime_policy:
        manifest["description"] = spec.runtime_policy["description"]
    if "tags" in spec.runtime_policy:
        manifest["tags"] = spec.runtime_policy["tags"]

    return manifest
