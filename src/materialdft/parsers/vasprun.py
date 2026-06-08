from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

DEFAULT_NELM = 60


class ParserError(RuntimeError):
    pass


def _parse_numbers(text: str) -> list[float]:
    return [float(x) for x in text.split()]


def _parse_varray(node: ET.Element | None) -> list[list[float]]:
    if node is None:
        return []
    rows: list[list[float]] = []
    for v in node.findall("./v"):
        if v.text:
            rows.append(_parse_numbers(v.text.strip()))
    return rows


def _find_i(root: ET.Element, name: str) -> str | None:
    nodes = root.findall(f".//parameters//i[@name='{name}']")
    if not nodes:
        nodes = root.findall(f".//i[@name='{name}']")
    if not nodes:
        return None
    text = nodes[-1].text
    if text is None:
        return None
    return text.strip()


def _find_int(root: ET.Element, name: str) -> int | None:
    text = _find_i(root, name)
    if text is None:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _find_float(root: ET.Element, name: str) -> float | None:
    text = _find_i(root, name)
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _find_str(root: ET.Element, name: str) -> str | None:
    return _find_i(root, name)


def _normalize_token(text: str) -> str:
    return "".join(ch for ch in text.strip() if ch.isalnum()).upper()


def _canonical_prec_value(value: Any) -> str:
    if isinstance(value, str):
        normalized = _normalize_token(value)
        if not normalized or normalized == "NORMAL":
            return "Normal"
        if normalized == "LOW":
            return "Low"
        if normalized == "MEDIUM":
            return "Medium"
        if normalized == "HIGH":
            return "High"
        if normalized == "SINGLE":
            return "Single"
        if normalized == "ACCURATE":
            return "Accurate"
        cleaned = value.strip()
        if cleaned:
            return cleaned
    return "Normal"


def _canonical_lreal_value(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        normalized = _normalize_token(value)
        if not normalized or normalized in {"FALSE", "F"}:
            return "False"
        if normalized in {"TRUE", "T"}:
            return "True"
        if normalized in {"AUTO", "A"}:
            return "Auto"
        cleaned = value.strip()
        if cleaned:
            return cleaned
    return "False"


def _extract_energy(calc: ET.Element, key: str) -> float | None:
    direct = calc.findall(f"./energy/i[@name='{key}']")
    nodes = direct if direct else calc.findall(f".//energy/i[@name='{key}']")
    if not nodes:
        return None
    text = nodes[-1].text
    if text is None:
        return None
    try:
        return float(text.strip())
    except ValueError:
        return None


def _extract_varray(calc: ET.Element, name: str) -> list[list[float]]:
    node = calc.find(f"./varray[@name='{name}']")
    if node is None:
        node = calc.find(f".//varray[@name='{name}']")
    return _parse_varray(node)


def _parse_elements(root: ET.Element) -> list[str]:
    symbols: list[str] = []
    for rc in root.findall(".//atominfo/array[@name='atoms']//set//rc"):
        c = rc.find("./c")
        if c is not None and c.text:
            symbols.append(c.text.strip())
    return symbols


def _parse_structure(struct_node: ET.Element | None, symbols: list[str]) -> dict[str, Any] | None:
    if struct_node is None:
        return None

    lattice = _parse_varray(struct_node.find("./crystal/varray[@name='basis']"))
    positions = _parse_varray(struct_node.find("./varray[@name='positions']"))

    if len(lattice) != 3 or any(len(row) != 3 for row in lattice):
        return None

    atoms: list[dict[str, Any]] = []
    for i, pos in enumerate(positions):
        if len(pos) != 3:
            continue
        element = symbols[i] if i < len(symbols) else "X"
        atoms.append({"element": element, "position": pos})

    if not atoms:
        return None

    return {
        "lattice": lattice,
        "coordinate_mode": "Direct",
        "atoms": atoms,
    }


def _max_force_norm(forces: list[list[float]]) -> float | None:
    if not forces:
        return None
    return max(math.sqrt(f[0] ** 2 + f[1] ** 2 + f[2] ** 2) for f in forces if len(f) == 3)


def _lattice_volume_ang3(lattice: list[list[float]]) -> float | None:
    if len(lattice) != 3 or any(len(row) != 3 for row in lattice):
        return None
    a1, a2, a3 = lattice
    det = (
        a1[0] * (a2[1] * a3[2] - a2[2] * a3[1])
        - a1[1] * (a2[0] * a3[2] - a2[2] * a3[0])
        + a1[2] * (a2[0] * a3[1] - a2[1] * a3[0])
    )
    return abs(det)


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _setting_value_case_insensitive(settings: dict[str, Any], key: str) -> Any:
    key_lower = key.lower()
    for existing_key, value in settings.items():
        if isinstance(existing_key, str) and existing_key.lower() == key_lower:
            return value
    return None


def _resolve_setting_int(settings: dict[str, Any], root: ET.Element, key: str) -> int | None:
    raw = _setting_value_case_insensitive(settings, key)
    value = _as_int(raw)
    if value is not None:
        return value
    return _find_int(root, key.upper())


def _resolve_setting_float(settings: dict[str, Any], root: ET.Element, key: str) -> float | None:
    raw = _setting_value_case_insensitive(settings, key)
    value = _as_float(raw)
    if value is not None:
        return value
    return _find_float(root, key.upper())


def _resolve_setting_str(settings: dict[str, Any], root: ET.Element, key: str) -> str | None:
    value = _setting_value_case_insensitive(settings, key)
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            return cleaned
    text = _find_str(root, key.upper())
    if text is None:
        return None
    cleaned = text.strip()
    return cleaned or None


def extract_effective_settings_from_vasprun(
    vasprun_path: Path,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tree = ET.parse(vasprun_path)
    root = tree.getroot()
    resolved_settings = settings if isinstance(settings, dict) else {}

    prec_raw = _find_str(root, "PREC")
    if prec_raw is None:
        prec_raw = _setting_value_case_insensitive(resolved_settings, "prec")
    lreal_raw: Any = _find_str(root, "LREAL")
    if lreal_raw is None:
        lreal_raw = _setting_value_case_insensitive(resolved_settings, "lreal")

    return {
        "prec_effective": _canonical_prec_value(prec_raw),
        "lreal_effective": _canonical_lreal_value(lreal_raw),
    }


def _parse_materialdft_converged_electronic(root: ET.Element) -> bool | None:
    raw = _find_str(root, "MaterialDFT_CONVERGED_ELECTRONIC")
    if raw is None:
        return None
    normalized = _normalize_token(raw)
    if normalized in {"TRUE", "T", "1"}:
        return True
    if normalized in {"FALSE", "F", "0"}:
        return False
    return None


def _parse_materialdft_electronic_stop_reason(root: ET.Element) -> str | None:
    raw = _find_str(root, "MaterialDFT_ELECTRONIC_STOP_REASON")
    if raw is None:
        return None
    cleaned = raw.strip()
    if cleaned in {"ediff_reached", "nelm_reached_unconverged", "stopcar", "other"}:
        return cleaned
    return None


def _parse_relax_convergence(
    calculations: list[ET.Element],
    forces: list[list[float]],
    energy_free: float | None,
    nsw: int | None,
    ediffg: float | None,
) -> tuple[bool, str, int]:
    ionic_steps = len(calculations)

    converged_ionic = True
    ionic_stop_reason = "other"

    if nsw is not None and ionic_steps < nsw:
        converged_ionic = True
        if ediffg is not None and ediffg < 0:
            ionic_stop_reason = "force_threshold"
        elif ediffg is not None and ediffg > 0:
            ionic_stop_reason = "energy_threshold"
    elif nsw is not None and ionic_steps >= nsw:
        if ediffg is not None and ediffg < 0:
            max_force = _max_force_norm(forces)
            if max_force is not None and max_force <= abs(ediffg):
                converged_ionic = True
                ionic_stop_reason = "force_threshold"
            else:
                converged_ionic = False
                ionic_stop_reason = "nsw_limit"
        elif ediffg is not None and ediffg > 0 and len(calculations) >= 2:
            prev_e = _extract_energy(calculations[-2], "e_fr_energy")
            if prev_e is not None and energy_free is not None and abs(energy_free - prev_e) <= ediffg:
                converged_ionic = True
                ionic_stop_reason = "energy_threshold"
            else:
                converged_ionic = False
                ionic_stop_reason = "nsw_limit"
        else:
            converged_ionic = False
            ionic_stop_reason = "nsw_limit"
    elif ediffg is not None and ediffg < 0:
        max_force = _max_force_norm(forces)
        if max_force is not None and max_force <= abs(ediffg):
            converged_ionic = True
            ionic_stop_reason = "force_threshold"
        else:
            converged_ionic = False
            ionic_stop_reason = "other"
    elif ediffg is not None and ediffg > 0 and len(calculations) >= 2:
        prev_e = _extract_energy(calculations[-2], "e_fr_energy")
        if prev_e is not None and energy_free is not None and abs(energy_free - prev_e) <= ediffg:
            converged_ionic = True
            ionic_stop_reason = "energy_threshold"
        else:
            converged_ionic = False
            ionic_stop_reason = "other"

    return converged_ionic, ionic_stop_reason, ionic_steps


def _validate_required_ok_fields(output: dict[str, Any], mode: str) -> None:
    required = [
        "converged_electronic",
        "electronic_stop_reason",
        "energy_free_ev",
        "energy_no_entropy_ev",
        "energy_sigma0_ev",
        "energy_per_atom_ev",
        "energy_per_atom_kind",
        "forces_ev_per_a",
        "forces_semantics",
        "scf_steps",
    ]
    if mode == "relax":
        required.extend(["converged_ionic", "ionic_steps", "final_structure", "ionic_stop_reason"])

    missing = [key for key in required if key not in output]
    if missing:
        raise ParserError(f"missing required output fields for status=ok: {', '.join(missing)}")


def parse_vasprun_output(
    vasprun_path: Path,
    mode: str,
    settings: dict[str, Any],
    atom_count: int,
) -> dict[str, Any]:
    if atom_count <= 0:
        raise ParserError("atom_count must be > 0")

    tree = ET.parse(vasprun_path)
    root = tree.getroot()
    calculations = root.findall(".//calculation")
    if not calculations:
        raise ParserError(f"no <calculation> blocks found in {vasprun_path}")

    last_calc = calculations[-1]
    scf_steps = len(last_calc.findall("./scstep"))
    if scf_steps == 0:
        scf_steps = len(last_calc.findall(".//scstep"))

    energy_free = _extract_energy(last_calc, "e_fr_energy")
    energy_no_entropy = _extract_energy(last_calc, "e_wo_entrp")
    energy_sigma0 = _extract_energy(last_calc, "e_0_energy")
    forces = _extract_varray(last_calc, "forces")
    stress = _extract_varray(last_calc, "stress")

    if energy_free is None or energy_no_entropy is None or energy_sigma0 is None:
        raise ParserError("missing required energy tags in vasprun.xml")
    if not forces:
        raise ParserError("missing forces in vasprun.xml")

    nelm = _resolve_setting_int(settings, root, "nelm")
    if nelm is None:
        nelm = DEFAULT_NELM
    nsw = _resolve_setting_int(settings, root, "nsw")
    ediffg = _resolve_setting_float(settings, root, "ediffg")
    algo = _resolve_setting_str(settings, root, "algo")
    pstress = _as_float(_setting_value_case_insensitive(settings, "pstress_kbar"))
    if pstress is None:
        pstress = _find_float(root, "PSTRESS")

    converged_electronic_meta = _parse_materialdft_converged_electronic(root)
    electronic_stop_reason_meta = _parse_materialdft_electronic_stop_reason(root)
    if electronic_stop_reason_meta is not None or converged_electronic_meta is not None:
        electronic_stop_reason = electronic_stop_reason_meta or "other"
        if converged_electronic_meta is not None:
            converged_electronic = converged_electronic_meta
        else:
            converged_electronic = electronic_stop_reason not in {"nelm_reached_unconverged", "stopcar"}
    else:
        converged_electronic = True
        electronic_stop_reason = "ediff_reached"
        if nelm is not None and nelm > 0 and scf_steps >= nelm:
            converged_electronic = False
            electronic_stop_reason = "nelm_reached_unconverged"

    effective_atom_count = atom_count
    if len(forces) > 0 and atom_count != len(forces):
        effective_atom_count = len(forces)

    output: dict[str, Any] = {
        "status": "ok",
        "converged_electronic": converged_electronic,
        "electronic_stop_reason": electronic_stop_reason,
        "scf_steps": scf_steps,
        "energy_free_ev": energy_free,
        "energy_no_entropy_ev": energy_no_entropy,
        "energy_sigma0_ev": energy_sigma0,
        "energy_per_atom_ev": energy_sigma0 / effective_atom_count,
        "energy_per_atom_kind": "sigma0",
        "forces_ev_per_a": [row[:3] for row in forces],
        "forces_semantics": "raw_physical_pre_constraint_projection",
    }

    if len(stress) == 3 and all(len(row) >= 3 for row in stress):
        s = [[stress[i][j] for j in range(3)] for i in range(3)]
        output["stress_kbar"] = s
        output["stress_voigt_kbar"] = [s[0][0], s[1][1], s[2][2], s[0][1], s[1][2], s[2][0]]
        output["stress_convention"] = "vasp_default_positive_compressive"

    symbols = _parse_elements(root)
    final_structure = _parse_structure(root.find(".//structure[@name='finalpos']"), symbols)
    if final_structure is None:
        structures = root.findall(".//structure")
        final_structure = _parse_structure(structures[-1], symbols) if structures else None

    if pstress is not None and abs(pstress) > 0.0 and final_structure is not None:
        lattice = final_structure.get("lattice")
        volume_ang3 = _lattice_volume_ang3(lattice) if isinstance(lattice, list) else None
        if volume_ang3 is not None:
            evtoj = 1.602176634e-19
            output["enthalpy_correction_ev"] = pstress * volume_ang3 / (evtoj * 1.0e22)

    if mode == "relax":
        converged_ionic, ionic_stop_reason, ionic_steps = _parse_relax_convergence(
            calculations=calculations,
            forces=forces,
            energy_free=energy_free,
            nsw=nsw,
            ediffg=ediffg,
        )
        output["converged_ionic"] = bool(converged_ionic)
        output["ionic_stop_reason"] = ionic_stop_reason
        output["ionic_steps"] = ionic_steps
        if final_structure is not None:
            output["final_structure"] = final_structure

        if converged_electronic and not converged_ionic:
            output["status"] = "error"
            output["error"] = {
                "type": "IONIC_NOT_CONVERGED",
                "stage": "IONIC",
                "message": "Ionic optimization stopped before convergence criteria were met",
            }

    if not converged_electronic:
        if electronic_stop_reason == "stopcar":
            message = "Electronic SCF stopped by STOPCAR before convergence"
        elif electronic_stop_reason == "other":
            message = "Electronic SCF stopped before convergence"
        else:
            message = "Electronic SCF reached NELM before convergence"
        if algo:
            message = f"{message} (ALGO={algo})"
        output["status"] = "error"
        output["error"] = {
            "type": "SCF_NOT_CONVERGED",
            "stage": "SCF",
            "message": message,
        }

    if output["status"] == "ok":
        _validate_required_ok_fields(output, mode)

    return output
