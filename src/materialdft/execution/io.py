from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from materialdft.models import SimulationSpec


REQUIRED_INPUT_NAMES = ("INCAR", "POSCAR", "KPOINTS")


class PreparationError(RuntimeError):
    def __init__(self, message: str, error_type: str, stage: str = "PREPARE"):
        super().__init__(message)
        self.error_type = error_type
        self.stage = stage


@dataclass
class PreparedInputs:
    workdir: Path
    incar: Path
    poscar: Path
    kpoints: Path
    potcar: Path


def _source_case_dir(spec: SimulationSpec) -> Path:
    raw = spec.runtime_policy.get("source_case_dir")
    if not raw:
        raise PreparationError(
            "runtime_policy.source_case_dir is required to resolve input files",
            error_type="INPUT_INVALID",
        )
    path = Path(str(raw)).resolve()
    if not path.exists():
        raise PreparationError(f"source case dir does not exist: {path}", error_type="INPUT_INVALID")
    return path


def _file_ref_path(spec: SimulationSpec, source_case_dir: Path, name: str) -> Path:
    files = spec.input.get("files", {})
    ref = files.get(name)
    if not isinstance(ref, dict):
        raise PreparationError(f"input.files.{name} is missing", error_type="INPUT_INVALID")

    raw = ref.get("path")
    if not raw:
        raise PreparationError(f"input.files.{name}.path is missing", error_type="INPUT_INVALID")

    path = Path(str(raw))
    if not path.is_absolute():
        path = source_case_dir / path
    path = path.resolve()
    if not path.exists():
        raise PreparationError(f"input file does not exist: {path}", error_type="INPUT_INVALID")
    return path


def _resolve_potcar_root(spec: SimulationSpec, default_root: Path | None, default_set: str | None) -> Path:
    raw_root = spec.runtime_policy.get("potcar_root")
    raw_set = spec.runtime_policy.get("potcar_set")

    root = Path(str(raw_root)).resolve() if raw_root else default_root
    if root is None:
        raise PreparationError(
            "POTCAR root is not configured (set runtime_policy.potcar_root or MaterialDFT_POTCAR_ROOT/POTCAR_LIB)",
            error_type="POTENTIAL_MISSING",
        )
    if not root.exists():
        raise PreparationError(f"POTCAR root not found: {root}", error_type="POTENTIAL_MISSING")

    potcar_set = str(raw_set) if raw_set else default_set
    if potcar_set:
        candidate = root / potcar_set
        if candidate.exists():
            root = candidate

    if not root.exists():
        raise PreparationError(f"resolved POTCAR root not found: {root}", error_type="POTENTIAL_MISSING")
    return root


def _poscar_species(poscar_path: Path, spec: SimulationSpec) -> list[str]:
    lines = poscar_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(lines) >= 6:
        tokens = lines[5].split()
        if tokens and all(any(ch.isalpha() for ch in token) for token in tokens):
            return tokens

    atoms = spec.input.get("structure", {}).get("atoms", [])
    species: list[str] = []
    for atom in atoms:
        element = atom.get("element") if isinstance(atom, dict) else None
        if not element:
            continue
        if element not in species:
            species.append(str(element))
    if species:
        return species

    raise PreparationError("unable to infer species order from POSCAR or structure", error_type="INPUT_INVALID")


def _potential_hint_map(spec: SimulationSpec) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in spec.input.get("potentials", []):
        if not isinstance(item, dict):
            continue
        element = item.get("element")
        tag = item.get("tag")
        if not element or not tag:
            continue
        token = str(tag).split()[-1]
        out[str(element)] = token
    return out


def _build_potcar(spec: SimulationSpec, poscar_path: Path, potcar_root: Path, target_path: Path) -> None:
    species = _poscar_species(poscar_path, spec)
    hints = _potential_hint_map(spec)

    chunks: list[bytes] = []
    for element in species:
        candidates: list[str] = []
        if element in hints:
            candidates.append(hints[element])
        candidates.append(element)

        potcar_path: Path | None = None
        for name in candidates:
            candidate = potcar_root / name / "POTCAR"
            if candidate.exists():
                potcar_path = candidate
                break

        if potcar_path is None:
            raise PreparationError(
                f"missing POTCAR for element={element} under {potcar_root}",
                error_type="POTENTIAL_MISSING",
            )
        chunks.append(potcar_path.read_bytes())

    target_path.write_bytes(b"".join(chunks))


def prepare_inputs(
    spec: SimulationSpec,
    workdir: Path,
    default_potcar_root: Path | None,
    default_potcar_set: str | None,
) -> PreparedInputs:
    workdir.mkdir(parents=True, exist_ok=True)
    source_case_dir = _source_case_dir(spec)

    copied: dict[str, Path] = {}
    for name in REQUIRED_INPUT_NAMES:
        src = _file_ref_path(spec, source_case_dir, name)
        dst = workdir / name
        dst.write_bytes(src.read_bytes())
        copied[name] = dst

    potcar_root = _resolve_potcar_root(spec, default_potcar_root, default_potcar_set)
    potcar_path = workdir / "POTCAR"
    _build_potcar(spec, copied["POSCAR"], potcar_root, potcar_path)

    return PreparedInputs(
        workdir=workdir,
        incar=copied["INCAR"],
        poscar=copied["POSCAR"],
        kpoints=copied["KPOINTS"],
        potcar=potcar_path,
    )
