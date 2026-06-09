from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from materialdft.config import BEHAVIOR_TARGET, CONTRACT_VERSION
from materialdft.contracts.manifest import file_sha256

VASP_DEFAULT_EDIFF = 1.0e-4


REQUIRED_VASP_INPUTS = ("INCAR", "KPOINTS", "POSCAR")


def _file_ref(path: Path, base_dir: Path) -> dict[str, Any]:
    sha, nbytes = file_sha256(path)
    return {"path": str(path.relative_to(base_dir)), "sha256": sha, "bytes": nbytes}


def _strip_comment(line: str) -> str:
    for marker in ("!", "#"):
        if marker in line:
            line = line.split(marker, 1)[0]
    return line.strip()


def _parse_bool(value: str) -> bool | None:
    lowered = value.strip().strip(".").lower()
    if lowered in {"true", "t", "yes", "y"}:
        return True
    if lowered in {"false", "f", "no", "n"}:
        return False
    return None


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    bool_value = _parse_bool(value)
    if bool_value is not None:
        return bool_value
    try:
        if re.fullmatch(r"[-+]?\d+", value):
            return int(value)
        return float(value.replace("D", "E").replace("d", "e"))
    except ValueError:
        return value


def _parse_value(value: str) -> Any:
    tokens = value.split()
    if len(tokens) <= 1:
        return _parse_scalar(value)
    parsed = [_parse_scalar(token) for token in tokens]
    return parsed


def parse_incar(path: Path) -> dict[str, Any]:
    raw_settings: dict[str, Any] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        cleaned = _strip_comment(raw_line)
        if not cleaned:
            continue
        for chunk in cleaned.split(";"):
            if "=" not in chunk:
                continue
            key, value = chunk.split("=", 1)
            key = key.strip().upper()
            value = value.strip()
            if key:
                raw_settings[key] = _parse_value(value)

    settings: dict[str, Any] = {}
    mapping = {
        "ENCUT": "encut_ev",
        "EDIFF": "ediff",
        "EDIFFG": "ediffg",
        "ISPIN": "ispin",
        "ISMEAR": "ismear",
        "SIGMA": "sigma_ev",
        "ALGO": "algo",
        "NELM": "nelm",
        "NELMDL": "nelmdl",
        "NSW": "nsw",
        "IBRION": "ibrion",
        "ISIF": "isif",
        "PSTRESS": "pstress_kbar",
        "NCORE": "ncore",
        "KPAR": "kpar",
        "NPAR": "npar",
        "NBANDS": "nbands",
        "ISYM": "isym",
        "AMIX": "amix",
        "BMIX": "bmix",
        "IMIX": "imix",
        "LREAL": "lreal",
        "PREC": "prec",
        "MAGMOM": "magmom",
    }
    for incar_key, settings_key in mapping.items():
        if incar_key in raw_settings:
            settings[settings_key] = raw_settings[incar_key]

    gga = raw_settings.get("GGA")
    if isinstance(gga, str) and gga.upper() == "PE":
        settings["xc"] = "PBE"
    elif isinstance(gga, str):
        settings["xc"] = gga
    else:
        settings.setdefault("xc", "PBE")

    if "ismear" in settings:
        sigma = settings.get("sigma_ev")
        smearing: dict[str, Any]
        ismear = int(settings["ismear"])
        if ismear == 0:
            smearing = {"type": "Gaussian"}
        elif ismear == -1:
            smearing = {"type": "Fermi-Dirac"}
        elif ismear > 0:
            smearing = {"type": "Methfessel-Paxton", "mp_order": ismear}
        elif ismear == -4:
            smearing = {"type": "Tetrahedron-NoBloechl"}
        elif ismear in {-5, -14, -15}:
            smearing = {"type": "Tetrahedron-Bloechl"}
        else:
            smearing = {"type": "Fixed"}
        if isinstance(sigma, (int, float)):
            smearing["sigma_ev"] = float(sigma)
        settings["smearing"] = smearing

    return settings


def _parse_float_vec(line: str, count: int) -> list[float]:
    values = [float(token.replace("D", "E").replace("d", "e")) for token in line.split()[:count]]
    if len(values) != count:
        raise ValueError(f"expected {count} numeric values, got {line!r}")
    return values


def parse_poscar(path: Path) -> dict[str, Any]:
    lines = [line.rstrip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()]
    if len(lines) < 8:
        raise ValueError("POSCAR is too short")
    scale = float(lines[1].split()[0])
    lattice = []
    for idx in range(2, 5):
        lattice.append([value * scale for value in _parse_float_vec(lines[idx], 3)])

    species_line = lines[5].split()
    count_line_index = 6
    if all(re.fullmatch(r"[-+]?\d+", token) for token in species_line):
        species = [f"X{i + 1}" for i in range(len(species_line))]
        counts = [int(token) for token in species_line]
        coord_index = 6
    else:
        species = species_line
        counts = [int(token) for token in lines[count_line_index].split()]
        coord_index = 7

    selective = False
    if lines[coord_index].strip().lower().startswith("s"):
        selective = True
        coord_index += 1
    coord_mode_raw = lines[coord_index].strip()
    coordinate_mode = "Cartesian" if coord_mode_raw.lower().startswith(("c", "k")) else "Direct"
    pos_start = coord_index + 1

    atoms: list[dict[str, Any]] = []
    for element, count in zip(species, counts):
        for _ in range(count):
            if pos_start >= len(lines):
                raise ValueError("POSCAR ended before all atomic positions were read")
            tokens = lines[pos_start].split()
            pos = [float(tokens[i].replace("D", "E").replace("d", "e")) for i in range(3)]
            atom: dict[str, Any] = {"element": element, "position": pos}
            if selective and len(tokens) >= 6:
                atom["selective_dynamics"] = [
                    tokens[3].lower().startswith("t"),
                    tokens[4].lower().startswith("t"),
                    tokens[5].lower().startswith("t"),
                ]
            atoms.append(atom)
            pos_start += 1

    return {"lattice": lattice, "coordinate_mode": coordinate_mode, "atoms": atoms}


def parse_kpoints(path: Path) -> dict[str, Any]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
    if len(lines) < 4:
        raise ValueError("KPOINTS is too short")
    count = int(float(lines[1].split()[0]))
    if count > 0:
        points = []
        weights = []
        for line in lines[3 : 3 + count]:
            vals = _parse_float_vec(line, 4)
            points.append(vals[:3])
            weights.append(vals[3])
        return {"scheme": "Explicit", "points": points, "weights": weights}

    scheme_raw = lines[2].lower()
    scheme = "Monkhorst-Pack" if scheme_raw.startswith("m") else "Gamma"
    grid = [int(float(token)) for token in lines[3].split()[:3]]
    shift = [0.0, 0.0, 0.0]
    if len(lines) >= 5:
        shift = _parse_float_vec(lines[4], 3)
    return {"scheme": scheme, "grid": grid, "shift": shift}


def _species_order(atoms: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for atom in atoms:
        element = str(atom.get("element", "")).strip()
        if element and element not in out:
            out.append(element)
    return out


def _resolve_potcar_entry(potcar_root: Path, element: str, potcar_set: str | None) -> dict[str, Any]:
    candidates = []
    if potcar_set:
        candidates.append(potcar_root / potcar_set / element / "POTCAR")
    candidates.append(potcar_root / element / "POTCAR")
    found = next((path for path in candidates if path.exists() and path.is_file()), None)

    title = f"PAW_PBE {element}" if potcar_set and "PBE" in potcar_set.upper() else f"PAW {element}"
    entry: dict[str, Any] = {
        "element": element,
        "title": title,
        "potcar_set": potcar_set,
        "path_hint": f"{potcar_set + '/' if potcar_set else ''}{element}/POTCAR",
    }
    if found is not None:
        sha, _nbytes = file_sha256(found)
        entry["sha256"] = sha
        entry["path"] = str(found)
        first = found.read_text(encoding="utf-8", errors="ignore").splitlines()
        if first:
            entry["title"] = first[0].strip() or title
    else:
        entry["sha256"] = None
    return entry


def _write_potcar_meta(case_dir: Path, species: list[str], potcar_root: Path, potcar_set: str | None) -> dict[str, Any]:
    meta_path = case_dir / "POTCAR.meta.json"
    meta = {
        "potcar_set": potcar_set or potcar_root.name,
        "entries": [_resolve_potcar_entry(potcar_root, element, potcar_set) for element in species],
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _mode_from_settings(settings: dict[str, Any]) -> str:
    nsw = settings.get("nsw")
    try:
        return "relax" if int(nsw) > 0 else "static"
    except (TypeError, ValueError):
        return "static"


def _potentials_from_meta(meta: dict[str, Any], settings: dict[str, Any]) -> list[dict[str, Any]]:
    entries = meta.get("entries", [])
    potentials = []
    if not isinstance(entries, list):
        return potentials
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        element = entry.get("element")
        if not isinstance(element, str) or not element:
            continue
        tag = f"PAW_PBE {element}" if "PBE" in str(settings.get("xc", "PBE")).upper() else f"PAW {element}"
        pot: dict[str, Any] = {"element": element, "tag": tag}
        if isinstance(entry.get("sha256"), str):
            pot["sha256"] = entry["sha256"]
        potentials.append(pot)
    return potentials


def build_manifest_from_vasp_inputs(
    case_dir: Path,
    potcar_root: Path,
    *,
    potcar_set: str | None = None,
    manifest_path: Path | None = None,
    overwrite: bool = False,
) -> Path:
    case_dir = case_dir.expanduser().resolve()
    potcar_root = potcar_root.expanduser().resolve()
    manifest_path = manifest_path or (case_dir / "manifest.json")
    if manifest_path.exists() and not overwrite:
        return manifest_path

    missing = [name for name in REQUIRED_VASP_INPUTS if not (case_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"case directory is missing required VASP input(s): {', '.join(missing)}")
    if not potcar_root.exists() or not potcar_root.is_dir():
        raise FileNotFoundError(f"POTCAR root does not exist or is not a directory: {potcar_root}")

    structure = parse_poscar(case_dir / "POSCAR")
    settings = parse_incar(case_dir / "INCAR")
    settings.setdefault("ediff", VASP_DEFAULT_EDIFF)
    settings["kpoints"] = parse_kpoints(case_dir / "KPOINTS")
    mode = _mode_from_settings(settings)
    potcar_meta = _write_potcar_meta(case_dir, _species_order(structure["atoms"]), potcar_root, potcar_set)

    files = {
        "POSCAR": _file_ref(case_dir / "POSCAR", case_dir),
        "INCAR": _file_ref(case_dir / "INCAR", case_dir),
        "KPOINTS": _file_ref(case_dir / "KPOINTS", case_dir),
        "POTCAR_META": _file_ref(case_dir / "POTCAR.meta.json", case_dir),
    }
    manifest = {
        "schema_version": CONTRACT_VERSION,
        "case_id": case_dir.name,
        "mode": mode,
        "input": {
            "structure": structure,
            "settings": settings,
            "files": files,
            "potentials": _potentials_from_meta(potcar_meta, settings),
        },
        "runtime_policy": {
            "source_case_dir": str(case_dir),
            "potcar_root": str(potcar_root),
        },
        "oracle": {"code": "VASP", "version": BEHAVIOR_TARGET},
        "output": {
            "status": "error",
            "error": {
                "type": "INPUT_INVALID",
                "stage": "PREPARE",
                "message": "Manifest generated from VASP input files; run a backend to populate output fields",
            },
        },
    }
    if potcar_set:
        manifest["runtime_policy"]["potcar_set"] = potcar_set

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path
