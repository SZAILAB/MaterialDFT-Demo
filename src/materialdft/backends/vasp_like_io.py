from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from materialdft.contracts.manifest import file_sha256


HA_TO_EV = 27.211386245988
VASP_HA_TO_EV = 2.0 * 13.605826
BOHR_TO_ANG = 0.529177249

VASP_LIKE_CORE_STATIC_OUTPUTS: tuple[tuple[str, str], ...] = (
    ("vasprun_xml", "vasprun.xml"),
    ("CONTCAR", "CONTCAR"),
    ("CHGCAR", "CHGCAR"),
    ("OUTCAR", "OUTCAR"),
    ("OSZICAR", "OSZICAR"),
    ("EIGENVAL", "EIGENVAL"),
    ("DOSCAR", "DOSCAR"),
)


def static_vasp_like_core_output_files() -> list[dict[str, str]]:
    return [
        {"artifact_key": artifact_key, "filename": filename}
        for artifact_key, filename in VASP_LIKE_CORE_STATIC_OUTPUTS
    ]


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


def _frac_from_cart(cart: list[float], lattice: list[list[float]]) -> list[float]:
    # cart = A * frac, where A columns are lattice vectors from row-wise lattice.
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
    # cart = A * frac, where A columns are lattice vectors from row-wise lattice.
    return [
        lattice[0][0] * frac[0] + lattice[1][0] * frac[1] + lattice[2][0] * frac[2],
        lattice[0][1] * frac[0] + lattice[1][1] * frac[1] + lattice[2][1] * frac[2],
        lattice[0][2] * frac[0] + lattice[1][2] * frac[1] + lattice[2][2] * frac[2],
    ]


def _as_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _as_float_or_none(x: Any) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _as_int_or_none(x: Any) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _as_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def _setting_value_case_insensitive(settings: dict[str, Any], key: str, default: Any = None) -> Any:
    key_lower = key.lower()
    for existing_key, value in settings.items():
        if isinstance(existing_key, str) and existing_key.lower() == key_lower:
            return value
    return default


def _effective_isym(settings: dict[str, Any], run_meta: dict[str, Any]) -> int:
    raw = _setting_value_case_insensitive(settings, "isym", run_meta.get("isym"))
    if raw is None:
        raw = run_meta.get("isym")
    return _as_int(raw, 2)


def _final_structure(spec_input: dict[str, Any], output: dict[str, Any]) -> dict[str, Any]:
    structure = output.get("final_structure")
    if isinstance(structure, dict):
        return structure
    source = spec_input.get("structure", {})
    if not isinstance(source, dict):
        return {"lattice": [], "coordinate_mode": "Direct", "atoms": []}
    return source


def _structure_as_direct(structure: dict[str, Any]) -> tuple[list[list[float]], list[dict[str, Any]]]:
    lattice_raw = structure.get("lattice")
    if not (
        isinstance(lattice_raw, list)
        and len(lattice_raw) == 3
        and all(isinstance(row, list) and len(row) == 3 for row in lattice_raw)
    ):
        raise ValueError("structure.lattice must be 3x3")
    lattice = [[float(v) for v in row] for row in lattice_raw]

    atoms_raw = structure.get("atoms")
    if not isinstance(atoms_raw, list):
        raise ValueError("structure.atoms must be a list")
    mode = str(structure.get("coordinate_mode", "Direct"))

    atoms: list[dict[str, Any]] = []
    for atom in atoms_raw:
        if not isinstance(atom, dict):
            continue
        element = atom.get("element")
        position = atom.get("position")
        if not isinstance(element, str) or not isinstance(position, list) or len(position) != 3:
            continue
        cart_or_frac = [float(position[0]), float(position[1]), float(position[2])]
        if mode == "Cartesian":
            frac = _frac_from_cart(cart_or_frac, lattice)
        else:
            frac = cart_or_frac
        atoms.append({"element": element, "position": frac})
    return lattice, atoms


def _species_order_and_counts(atoms: list[dict[str, Any]]) -> tuple[list[str], list[int], list[dict[str, Any]]]:
    order: list[str] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for atom in atoms:
        el = atom["element"]
        if el not in grouped:
            grouped[el] = []
            order.append(el)
        grouped[el].append(atom)
    counts = [len(grouped[el]) for el in order]
    ordered_atoms: list[dict[str, Any]] = []
    for el in order:
        ordered_atoms.extend(grouped[el])
    return order, counts, ordered_atoms


def _fmt_vec(v: list[float]) -> str:
    return f"{v[0]:20.16f} {v[1]:20.16f} {v[2]:20.16f}"


def _write_contcar(path: Path, structure: dict[str, Any]) -> None:
    lattice, atoms = _structure_as_direct(structure)
    order, counts, ordered_atoms = _species_order_and_counts(atoms)
    lines: list[str] = []
    lines.append("MaterialDFT generated CONTCAR")
    lines.append("1.0")
    for row in lattice:
        lines.append(_fmt_vec(row))
    lines.append(" ".join(order))
    lines.append(" ".join(str(c) for c in counts))
    lines.append("Direct")
    for atom in ordered_atoms:
        pos = atom["position"]
        lines.append(_fmt_vec([pos[0], pos[1], pos[2]]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _lattice_volume_from_rows(lattice: list[list[float]]) -> float:
    return abs(
        lattice[0][0] * (lattice[1][1] * lattice[2][2] - lattice[1][2] * lattice[2][1])
        - lattice[0][1] * (lattice[1][0] * lattice[2][2] - lattice[1][2] * lattice[2][0])
        + lattice[0][2] * (lattice[1][0] * lattice[2][1] - lattice[1][1] * lattice[2][0])
    )


def _fft_grid_from_density(
    run_meta: dict[str, Any],
    rho_count: int,
    output: dict[str, Any] | None = None,
) -> tuple[int, int, int]:
    for key in ("fft_size_fine", "support_fft_size", "fft_size_soft"):
        for source in (run_meta, output or {}):
            raw = source.get(key)
            if isinstance(raw, (list, tuple)) and len(raw) == 3:
                try:
                    grid = (int(raw[0]), int(raw[1]), int(raw[2]))
                except (TypeError, ValueError):
                    continue
                if grid[0] > 0 and grid[1] > 0 and grid[2] > 0 and grid[0] * grid[1] * grid[2] == rho_count:
                    return grid
    raise ValueError("rho_r size does not match an available FFT grid")


def _format_chgcar_value(value: float) -> str:
    text = f"{value:.11E}".replace("E", "E")
    mantissa, exponent = text.split("E", 1)
    if mantissa.startswith("-0."):
        mantissa = "-." + mantissa[3:]
    elif mantissa.startswith("0."):
        mantissa = "." + mantissa[2:]
    return f"{mantissa}E{int(exponent):+03d}"


def _write_chgcar(
    path: Path,
    structure: dict[str, Any],
    output: dict[str, Any],
    run_meta: dict[str, Any],
) -> None:
    lattice, atoms = _structure_as_direct(structure)
    species_order, counts, ordered_atoms = _species_order_and_counts(atoms)
    rho_raw = output.get("rho_r")
    if not isinstance(rho_raw, list) or not rho_raw:
        raise ValueError("cpp_core output missing rho_r required for CHGCAR")
    rho = [float(value) for value in rho_raw]
    grid = _fft_grid_from_density(run_meta, len(rho), output)
    volume_bohr3 = _lattice_volume_from_rows(lattice) / (BOHR_TO_ANG**3)
    title = str(run_meta.get("case_id") or run_meta.get("system") or "MaterialDFT generated CHGCAR")

    lines: list[str] = []
    lines.append(title)
    lines.append("   1.0000000000000000")
    for row in lattice:
        lines.append(f" {row[0]:11.6f} {row[1]:11.6f} {row[2]:11.6f}")
    lines.append("   " + " ".join(species_order))
    lines.append("   " + " ".join(str(c) for c in counts))
    lines.append("Direct")
    for atom in ordered_atoms:
        pos = atom["position"]
        lines.append(f"   {float(pos[0]):.6f}  {float(pos[1]):.6f}  {float(pos[2]):.6f}")
    lines.append("")
    lines.append(f"   {grid[0]:d}   {grid[1]:d}   {grid[2]:d}")

    scaled_values = [value * volume_bohr3 for value in rho]
    for idx in range(0, len(scaled_values), 5):
        lines.append(" ".join(_format_chgcar_value(value) for value in scaled_values[idx : idx + 5]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_celtot_iter(path: Path, output: dict[str, Any]) -> bool:
    text = output.get("celtot_iter_text")
    if not isinstance(text, str) or not text.strip():
        return False
    if not text.endswith("\n"):
        text = text + "\n"
    path.write_text(text, encoding="utf-8")
    return True


def _stress_to_vasp_convention(output: dict[str, Any]) -> list[list[float]] | None:
    raw = output.get("stress_kbar")
    if not (
        isinstance(raw, list)
        and len(raw) == 3
        and all(isinstance(row, list) and len(row) == 3 for row in raw)
    ):
        return None
    stress = [[float(raw[r][c]) for c in range(3)] for r in range(3)]
    if output.get("stress_convention") == "positive_tensile_fd_dE_deps":
        stress = [[-value for value in row] for row in stress]
    return stress


def _split_potcar_blocks(text: str) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in text.splitlines():
        current.append(line)
        if line.strip() == "End of Dataset":
            blocks.append(current)
            current = []
    if current and any(line.strip() for line in current):
        blocks.append(current)
    return blocks


def _read_potcar_block(path: Path, titel: str) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    blocks = _split_potcar_blocks(text)
    if not blocks:
        return []
    for block in blocks:
        first_nonempty = next((line.strip() for line in block if line.strip()), "")
        titel_line = next(
            (line.split("=", 1)[1].strip() for line in block if line.strip().startswith("TITEL")),
            "",
        )
        if titel and (first_nonempty == titel or titel_line == titel):
            return block
    return blocks[0]


def _extract_potcar_display_metadata(block_lines: list[str]) -> list[str]:
    out: list[str] = []
    in_section = False
    for raw_line in block_lines:
        stripped = raw_line.strip()
        lower = stripped.lower()
        if lower == "parameters from psctr are:":
            in_section = True
            continue
        if not in_section:
            continue
        if lower.startswith("error from kinetic energy argument"):
            break
        if lower.startswith("end of psctr-controll parameters"):
            break
        out.append(raw_line)
    while out and not out[0].strip():
        out.pop(0)
    while out and not out[-1].strip():
        out.pop()
    return out


def _potcar_has_marker(block_lines: list[str], marker: str) -> bool:
    marker_lower = marker.lower()
    return any(line.strip().lower().startswith(marker_lower) for line in block_lines)


def _potcar_nonlocal_entries(block_lines: list[str]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    number_re = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?")
    for idx, line in enumerate(block_lines):
        if line.strip().lower() != "non local part":
            continue
        if idx + 1 >= len(block_lines):
            continue
        nums = number_re.findall(block_lines[idx + 1])
        if len(nums) < 2:
            continue
        try:
            l_value = int(float(nums[0]))
            n_proj = int(float(nums[1]))
        except ValueError:
            continue
        out.append((l_value, n_proj))
    return out


def _write_potcar_section(
    lines: list[str],
    species_order: list[str],
    run_meta: dict[str, Any],
) -> None:
    """Append POTCAR metadata section to OUTCAR lines, matching VASP format."""
    titel_map = run_meta.get("paw_titel_by_element", {})
    potcar_map = run_meta.get("potcar_by_element", {})
    if not isinstance(titel_map, dict) or not titel_map:
        return

    for el in species_order:
        titel = titel_map.get(el, el)
        lines.append(f" POTCAR:    {titel}")
    for el in species_order:
        titel = titel_map.get(el, el)
        lines.append(f" POTCAR:    {titel}")

    eatom_map = run_meta.get("paw_eatom_ev_by_element", {})
    atomic_occ_count_map = run_meta.get("paw_atomic_occupancies_count_by_element", {})
    for el in species_order:
        titel = str(titel_map.get(el, el))
        potcar_path_raw = potcar_map.get(el) if isinstance(potcar_map, dict) else None
        potcar_block = (
            _read_potcar_block(Path(potcar_path_raw), titel)
            if isinstance(potcar_path_raw, str) and potcar_path_raw
            else []
        )
        for raw_line in _extract_potcar_display_metadata(potcar_block):
            lines.append(raw_line)

        if potcar_block:
            if _potcar_has_marker(potcar_block, "local part"):
                lines.append("  local pseudopotential read in")
            if _potcar_has_marker(potcar_block, "core charge-density"):
                lines.append("  partial core-charges read in")
            if _potcar_has_marker(potcar_block, "augmentation charges"):
                lines.append("  partial kinetic energy density read in")
            if _potcar_has_marker(potcar_block, "atomic pseudo charge-density"):
                lines.append("  atomic valenz-charges read in")
            for l_value, n_proj in _potcar_nonlocal_entries(potcar_block):
                for _ in range(max(n_proj, 0)):
                    lines.append(f"  non local Contribution for L= {l_value:11d}  read in")
                    lines.append("    real space projection operators read in")
            if _potcar_has_marker(potcar_block, "pseudo wavefunction") or _potcar_has_marker(
                potcar_block,
                "ae wavefunction",
            ):
                lines.append("    PAW grid and wavefunctions read in")
            lines.append("")

        eatom = _as_float(eatom_map.get(el))
        kinetic_error_map = run_meta.get("paw_kinetic_error_ev_by_element", {})
        kinetic_error = _as_float(kinetic_error_map.get(el))
        lines.append(f"  {titel}:")
        atom_index = 1 + species_order.index(el)
        lines.append(f" energy of atom  {atom_index:d}       EATOM=  {-abs(eatom):.4f}")
        lines.append(
            f" kinetic energy error for atom=    {kinetic_error:.4f} (will be added to EATOM!!)"
        )
        if _as_int(atomic_occ_count_map.get(el), 0) > 0:
            lines.append("")
    if lines and lines[-1] != "":
        lines.append("")


def _append_incar_section(lines: list[str], run_meta: dict[str, Any]) -> None:
    lines.append("")
    lines.append("")
    lines.append("--------------------------------------------------------------------------------------------------------")
    lines.append("")
    lines.append("")
    lines.append(" INCAR:")

    system = run_meta.get("system")
    if isinstance(system, str) and system.strip():
        lines.append(f"   SYSTEM = {system.strip()}")

    xc_func = str(run_meta.get("xc_effective_for_run") or "").strip()
    if xc_func:
        lines.append(f"   GGA = {xc_func}")

    encut_ev = _as_float(run_meta.get("encut_ev"))
    if encut_ev > 0.0:
        if abs(encut_ev - round(encut_ev)) <= 1.0e-9:
            lines.append(f"   ENCUT = {int(round(encut_ev))}")
        else:
            lines.append(f"   ENCUT = {encut_ev:g}")

    ediff = run_meta.get("ediff_ev_input")
    if ediff is not None:
        lines.append(f"   EDIFF = {float(ediff):g}")

    ispin = _as_int_or_none(run_meta.get("ispin"))
    if ispin is not None:
        lines.append(f"   ISPIN = {ispin}")

    ismear = _as_int_or_none(run_meta.get("ismear"))
    if ismear is not None:
        lines.append(f"   ISMEAR = {ismear}")

    sigma_ev = run_meta.get("smearing_sigma_ev")
    if sigma_ev is not None:
        lines.append(f"   SIGMA = {sigma_ev:g}")

    nsw = _as_int_or_none(run_meta.get("nsw"))
    if nsw is not None:
        lines.append(f"   NSW = {nsw}")

    ibrion = _as_int_or_none(run_meta.get("ibrion"))
    if ibrion is not None:
        lines.append(f"   IBRION = {ibrion}")

    isif = _as_int_or_none(run_meta.get("isif"))
    if isif is not None:
        lines.append(f"   ISIF = {isif}")

    lines.append("")


def _append_poscar_section(
    lines: list[str],
    atoms: list[dict[str, Any]],
    run_meta: dict[str, Any],
) -> None:
    system = run_meta.get("system")
    if isinstance(system, str) and system.strip():
        lines.append(f" POSCAR: {system.strip()}")
    else:
        lines.append(" POSCAR:")
    lines.append("  positions in direct lattice")
    lines.append("  No initial velocities read in")
    lines.append("")
    for atom in atoms:
        pos = atom["position"]
        lines.append(f"   {float(pos[0]):10.8f}  {float(pos[1]):10.8f}  {float(pos[2]):10.8f}")
    lines.append("")


def _append_primitive_cell_section(
    lines: list[str],
    run_meta: dict[str, Any],
) -> None:
    direct_vectors = run_meta.get("outcar_lattice_direct_vectors_ang")
    reciprocal_vectors = run_meta.get("outcar_lattice_reciprocal_vectors_ang_inv")
    direct_lengths = run_meta.get("outcar_lattice_direct_lengths_ang")
    reciprocal_lengths = run_meta.get("outcar_lattice_reciprocal_lengths_ang_inv")
    volume_ang3 = _as_float(run_meta.get("outcar_lattice_volume_ang3"))
    if not (
        isinstance(direct_vectors, list)
        and len(direct_vectors) == 3
        and isinstance(reciprocal_vectors, list)
        and len(reciprocal_vectors) == 3
        and isinstance(direct_lengths, list)
        and len(direct_lengths) == 3
        and isinstance(reciprocal_lengths, list)
        and len(reciprocal_lengths) == 3
    ):
        return

    lines.append("----------------------------------------------------------------------------------------")
    lines.append("")
    if volume_ang3 is not None:
        lines.append(f"  volume of cell : {volume_ang3:11.4f}")
        lines.append("")
    lines.append("  direct lattice vectors                    reciprocal lattice vectors")
    for drow, rrow in zip(direct_vectors, reciprocal_vectors):
        if isinstance(drow, list) and len(drow) == 3 and isinstance(rrow, list) and len(rrow) == 3:
            lines.append(
                f"     {float(drow[0]):12.9f} {float(drow[1]):12.9f} {float(drow[2]):12.9f}"
                f"     {float(rrow[0]):11.9f} {float(rrow[1]):12.9f} {float(rrow[2]):12.9f}"
            )
    lines.append("")
    lines.append("  length of vectors")
    lines.append(
        f"     {float(direct_lengths[0]):12.9f} {float(direct_lengths[1]):12.9f} {float(direct_lengths[2]):12.9f}"
        f"     {float(reciprocal_lengths[0]):11.9f} {float(reciprocal_lengths[1]):12.9f} {float(reciprocal_lengths[2]):12.9f}"
    )
    lines.append("")


def _append_k_lattice_section(lines: list[str], run_meta: dict[str, Any]) -> None:
    cart_vectors = run_meta.get("k_lattice_cart_vectors_ang_inv")
    frac_vectors = run_meta.get("k_lattice_frac_vectors")
    cart_lengths = run_meta.get("k_lattice_cart_lengths_ang_inv")
    if not (
        isinstance(cart_vectors, list)
        and len(cart_vectors) == 3
        and isinstance(frac_vectors, list)
        and len(frac_vectors) == 3
        and isinstance(cart_lengths, list)
        and len(cart_lengths) == 3
    ):
        return

    lines.append(" Generating k-lattice:")
    lines.append("")
    lines.append("  Cartesian coordinates                     Fractional coordinates (reciprocal lattice)")
    for crow, frow in zip(cart_vectors, frac_vectors):
        if isinstance(crow, list) and len(crow) == 3 and isinstance(frow, list) and len(frow) == 3:
            lines.append(
                f"     {float(crow[0]):11.9f}  {float(crow[1]):11.9f}  {float(crow[2]):11.9f}"
                f"     {float(frow[0]):11.9f}  {float(frow[1]):11.9f}  {float(frow[2]):11.9f}"
            )
    lines.append("")
    lines.append("  Length of vectors")
    lines.append(
        f"     {float(cart_lengths[0]):11.9f}  {float(cart_lengths[1]):11.9f}  {float(cart_lengths[2]):11.9f}"
    )
    lines.append("")


def _term_float(terms: dict[str, Any], key: str, default: float | None = None) -> float | None:
    value = _as_float_or_none(terms.get(key))
    return default if value is None else value


def _append_outcar_free_energy_block(
    lines: list[str],
    output: dict[str, Any],
    run_meta: dict[str, Any],
    *,
    scf_step: int | None = None,
    energy_terms_ev: dict[str, Any] | None = None,
    energy_free_ev: float | None = None,
    energy_no_entropy_ev: float | None = None,
    energy_sigma0_ev: float | None = None,
    entropy_t_s_eentro_ev: float | None = None,
    eigenvalues_ebands_ev: float | None = None,
) -> bool:
    terms = energy_terms_ev if isinstance(energy_terms_ev, dict) else output.get("vasp_energy_terms_ev")
    if not isinstance(terms, dict):
        return False

    energy_free = _as_float(energy_free_ev, _as_float(output.get("energy_free_ev")))
    energy_no_entropy = _as_float(
        energy_no_entropy_ev,
        _as_float(output.get("energy_no_entropy_ev"), energy_free),
    )
    energy_sigma0 = _as_float(
        energy_sigma0_ev,
        _as_float(output.get("energy_sigma0_ev"), energy_no_entropy),
    )
    eentro_default = energy_free - energy_no_entropy
    eentro = (
        float(entropy_t_s_eentro_ev)
        if entropy_t_s_eentro_ev is not None
        else _term_float(terms, "entropy_t_s_eentro", eentro_default)
    )
    if entropy_t_s_eentro_ev is None and eentro is not None and abs(-eentro - eentro_default) < abs(eentro - eentro_default):
        eentro = -eentro
    ebands = (
        float(eigenvalues_ebands_ev)
        if eigenvalues_ebands_ev is not None
        else _term_float(terms, "eigenvalues_ebands", 0.0)
    )

    paw_left = _term_float(terms, "paw_double_counting_left")
    paw_right = _term_float(terms, "paw_double_counting_right")
    if paw_left is None or paw_right is None:
        paw_left = _term_float(terms, "paw_double_counting_total", 0.0)
        paw_right = 0.0

    scf_step = max(1, _as_int(scf_step, _as_int(output.get("scf_steps"), 1)))
    n_electrons = _as_float_or_none(run_meta.get("n_electrons"))
    magnetization = _as_float_or_none(output.get("magnetization_mu_b"))
    if magnetization is None:
        magnetization = 0.0

    lines.append(f"--------------------------------------- Iteration {scf_step:6d}({scf_step:4d})  ---------------------------------------")
    lines.append("")
    if n_electrons is not None:
        lines.append(f" number of electron {n_electrons:15.7f} magnetization {magnetization:12.7f}")
        lines.append(f" augmentation part  {n_electrons:15.7f} magnetization {magnetization:12.7f}")
        lines.append("")
    lines.append(" Free energy of the ion-electron system (eV)")
    lines.append("  ---------------------------------------------------")
    lines.append(f"  alpha Z        PSCENC = {_term_float(terms, 'alpha_z_pscenc', 0.0):18.8f}")
    lines.append(f"  Ewald energy   TEWEN  = {_term_float(terms, 'ewald_tewen', 0.0):18.8f}")
    lines.append(f"  -Hartree energ DENC   = {_term_float(terms, 'hartree_denc', 0.0):18.8f}")
    lines.append(f"  -exchange      EXHF   = {_term_float(terms, 'exchange_exhf', 0.0):18.8f}")
    lines.append(f"  -V(xc)+E(xc)   XCENC  = {_term_float(terms, 'xcenc', 0.0):18.8f}")
    lines.append(f"  PAW double counting   = {paw_left:18.8f} {paw_right:15.8f}")
    lines.append(f"  entropy T*S    EENTRO = {eentro:18.8f}")
    lines.append(f"  eigenvalues    EBANDS = {ebands:18.8f}")
    lines.append(f"  atomic energy  EATOM  = {_term_float(terms, 'atomic_energy_eatom', 0.0):18.8f}")
    lines.append(f"  Solvation  Ediel_sol  = {_term_float(terms, 'solvation_ediel_sol', 0.0):18.8f}")
    lines.append("  ---------------------------------------------------")
    lines.append(f"  free energy    TOTEN  = {energy_free:18.8f} eV")
    lines.append("")
    lines.append(
        f"  energy without entropy = {energy_no_entropy:17.8f}"
        f"  energy(sigma->0) = {energy_sigma0:17.8f}"
    )
    lines.append("")
    return True


def _outcar_scf_energy_rows(output: dict[str, Any], diagnostics: dict[str, Any]) -> list[dict[str, float | int]]:
    scf = diagnostics.get("scf", {})
    explicit_rows = scf.get("outcar_energy_rows_ev") if isinstance(scf, dict) else None
    if isinstance(explicit_rows, list) and explicit_rows:
        rows: list[dict[str, float | int | dict[str, float]]] = []
        for idx, raw_row in enumerate(explicit_rows, start=1):
            if not isinstance(raw_row, dict):
                continue
            free_ev = _as_float_or_none(raw_row.get("energy_free_ev"))
            no_entropy_ev = _as_float_or_none(raw_row.get("energy_no_entropy_ev"))
            sigma0_ev = _as_float_or_none(raw_row.get("energy_sigma0_ev"))
            if free_ev is None or no_entropy_ev is None or sigma0_ev is None:
                continue
            terms_raw = raw_row.get("vasp_energy_terms_ev")
            terms: dict[str, float] = {}
            if isinstance(terms_raw, dict):
                for key, value in terms_raw.items():
                    numeric = _as_float_or_none(value)
                    if numeric is not None:
                        terms[str(key)] = numeric
            row: dict[str, Any] = {
                "scf_step": _as_int(raw_row.get("scf_step"), idx),
                "energy_free_ev": free_ev,
                "energy_no_entropy_ev": no_entropy_ev,
                "energy_sigma0_ev": sigma0_ev,
            }
            eentro_ev = _as_float_or_none(raw_row.get("entropy_t_s_eentro_ev"))
            if eentro_ev is not None:
                row["entropy_t_s_eentro_ev"] = eentro_ev
            ebands_ev = _as_float_or_none(raw_row.get("eigenvalues_ebands_ev"))
            if ebands_ev is not None:
                row["eigenvalues_ebands_ev"] = ebands_ev
            if terms:
                row["vasp_energy_terms_ev"] = terms
            rows.append(row)
        if rows:
            return rows

    history_ha = scf.get("free_energy_history_ha") if isinstance(scf, dict) else None
    if not isinstance(history_ha, list) or not history_ha:
        return []

    final_free = _as_float(output.get("energy_free_ev"))
    final_no_entropy = _as_float(output.get("energy_no_entropy_ev"), final_free)
    final_sigma0 = _as_float(output.get("energy_sigma0_ev"), final_no_entropy)
    terms = output.get("vasp_energy_terms_ev")
    final_eentro = final_free - final_no_entropy
    final_ebands = None
    if isinstance(terms, dict):
        final_eentro = _term_float(terms, "entropy_t_s_eentro", final_eentro)
        final_ebands = _term_float(terms, "eigenvalues_ebands")

    e_band_raw_history_ha = scf.get("e_band_raw_history_ha") if isinstance(scf, dict) else None
    entropy_history_ha = scf.get("entropy_history_ha") if isinstance(scf, dict) else None
    if (
        isinstance(e_band_raw_history_ha, list)
        and isinstance(entropy_history_ha, list)
        and final_ebands is not None
    ):
        n_rows = min(len(history_ha), len(e_band_raw_history_ha), len(entropy_history_ha))
        if n_rows > 0:
            try:
                ismear = int(output.get("ismear", -1))
            except (TypeError, ValueError):
                ismear = -1
            sigma0_divisor = 2.0 if ismear == -1 else (float(ismear + 2) if ismear >= 0 else 1.0)
            fixed_terms_ev = final_free - float(final_ebands) - float(final_eentro)
            rows: list[dict[str, float | int]] = []
            for idx in range(n_rows):
                try:
                    ebands_ev = float(e_band_raw_history_ha[idx]) * VASP_HA_TO_EV
                    eentro_ev = -float(entropy_history_ha[idx]) * VASP_HA_TO_EV
                except (TypeError, ValueError):
                    continue
                free_ev = fixed_terms_ev + ebands_ev + eentro_ev
                rows.append(
                    {
                        "scf_step": idx + 1,
                        "energy_free_ev": free_ev,
                        "energy_no_entropy_ev": free_ev - eentro_ev,
                        "energy_sigma0_ev": free_ev - eentro_ev / sigma0_divisor,
                        "entropy_t_s_eentro_ev": eentro_ev,
                        "eigenvalues_ebands_ev": ebands_ev,
                    }
                )
            if rows:
                return rows

    no_entropy_offset = final_no_entropy - final_free
    sigma0_offset = final_sigma0 - final_free
    valid_history_ev: list[float] = []
    for value in history_ha:
        try:
            valid_history_ev.append(float(value) * HA_TO_EV)
        except (TypeError, ValueError):
            continue
    if not valid_history_ev:
        return []
    final_shift_ev = final_free - valid_history_ev[-1]
    rows: list[dict[str, float | int]] = []
    for idx, raw_free_ev in enumerate(valid_history_ev, start=1):
        free_ev = raw_free_ev + final_shift_ev
        rows.append(
            {
                "scf_step": idx,
                "energy_free_ev": free_ev,
                "energy_no_entropy_ev": free_ev + no_entropy_offset,
                "energy_sigma0_ev": free_ev + sigma0_offset,
            }
        )
    return rows


def _write_outcar(
    path: Path,
    structure: dict[str, Any],
    output: dict[str, Any],
    diagnostics: dict[str, Any],
    run_meta: dict[str, Any],
) -> None:
    lattice, atoms = _structure_as_direct(structure)
    species_order, counts, _ = _species_order_and_counts(atoms)
    forces = output.get("forces_ev_per_a")
    if not isinstance(forces, list):
        forces = []
    energy_free = _as_float(output.get("energy_free_ev"))
    energy_sigma0 = _as_float(output.get("energy_sigma0_ev"))
    stress = _stress_to_vasp_convention(output)

    lines: list[str] = []
    lines.append("MaterialDFT OUTCAR-compatible summary")
    prec_effective = run_meta.get("prec_effective")
    if prec_effective is not None:
        lines.append(f" PREC  = {prec_effective}")
    lreal_effective = run_meta.get("lreal_effective")
    if lreal_effective is not None:
        lines.append(f" LREAL = {lreal_effective}")
    lines.append(f" ISYM  = {_as_int(run_meta.get('isym'), 2):6d}    0-nonsym 1-usesym 2-fastsym")
    if prec_effective is not None or lreal_effective is not None:
        lines.append("")

    total_ranks = _as_int(run_meta.get("total_ranks"), 1)
    ncore = _as_int(run_meta.get("ncore"), 1)
    kpar = _as_int(run_meta.get("kpar"), 1)
    npar = _as_int(run_meta.get("npar"), 1)
    modeled_total_ranks = max(1, total_ranks)
    modeled_cores_per_kgroup = max(1, modeled_total_ranks // max(1, kpar))
    lines.append(f" running {modeled_total_ranks:4d} mpi-ranks, with    1 threads/rank, on    1 nodes")
    lines.append(f" distrk:  each k-point on {modeled_cores_per_kgroup:4d} cores, {max(1, kpar):4d} groups")
    lines.append(f" distr:  one band on NCORE={max(1, ncore):4d} cores, {max(1, npar):4d} groups")

    _append_incar_section(lines, run_meta)

    # POTCAR section
    _write_potcar_section(lines, species_order, run_meta)

    _append_poscar_section(lines, atoms, run_meta)

    # --- KPOINTS sections ---
    kpoints_scheme = run_meta.get("kpoints_scheme", "")
    kpoints_grid = run_meta.get("kpoints_grid")
    kpoints_shift = run_meta.get("kpoints_shift")
    kpoints_frac = output.get("kpoints_frac")
    kpoint_weights = output.get("kpoint_weights")
    n_kpoints = _as_int_or_none(run_meta.get("n_kpoints"))
    n_kpoints_full = _as_int_or_none(run_meta.get("n_kpoints_full"))
    nbands = _as_int_or_none(output.get("nbands"))
    isym_val = _as_int_or_none(run_meta.get("isym"))
    sym_op_count = _as_int_or_none(run_meta.get("symmetry_operation_count"))
    encut_ev = _as_float(run_meta.get("encut_ev"))

    # Section A: symmetry / primitive cell summary
    if isym_val is not None:
        lines.append(f"   ISYM   =      {isym_val}    0-nonsym 1-usesym 2-fastsym")
    if sym_op_count is not None:
        lines.append(f"   Found {sym_op_count:6d} space group operations")
        lines.append("")
    _append_primitive_cell_section(lines, run_meta)

    # Section B: KPOINTS header + mesh generation info
    if kpoints_scheme in ("Gamma", "Monkhorst-Pack") and isinstance(kpoints_grid, (list, tuple)) and len(kpoints_grid) == 3:
        mesh_label = "Gamma-centered mesh" if kpoints_scheme == "Gamma" else "Automatic mesh"
        lines.append("")
        lines.append(f" KPOINTS: {mesh_label}")
        lines.append("")
        lines.append("Automatic generation of k-mesh.")
        lines.append(" Grid dimensions read from file:")
        lines.append(f" generate k-points for: {int(kpoints_grid[0]):4d} {int(kpoints_grid[1]):4d} {int(kpoints_grid[2]):4d}")
        lines.append("")
        _append_k_lattice_section(lines, run_meta)
        if isinstance(kpoints_shift, (list, tuple)) and len(kpoints_shift) == 3:
            # VASP displays the total shift w.r.t. Gamma in k-lattice coordinates.
            # For MP, the formula has an inherent 0.5 offset; for Gamma, no offset.
            mp_offset = 0.5 if kpoints_scheme == "Monkhorst-Pack" else 0.0
            s0 = (float(kpoints_shift[0]) + mp_offset) % 1.0
            s1 = (float(kpoints_shift[1]) + mp_offset) % 1.0
            s2 = (float(kpoints_shift[2]) + mp_offset) % 1.0
            lines.append("")
            lines.append(" Shift w.r.t. Gamma in fractional coordinates (k-lattice)")
            lines.append(f"    {s0:.9f}  {s1:.9f}  {s2:.9f}")
        lines.append("")

    # Section C: IBZ k-points with weights
    if isinstance(kpoints_frac, list) and isinstance(kpoint_weights, list) and len(kpoints_frac) > 0:
        nk = len(kpoints_frac)
        nk_full = n_kpoints_full if n_kpoints_full is not None else nk
        lines.append(" Subroutine IBZKPT returns following result:")
        lines.append(" ===========================================")
        lines.append("")
        lines.append(f" Found {nk:6d} irreducible k-points:")
        lines.append("")
        lines.append(" Following reciprocal coordinates:")
        lines.append("            Coordinates               Weight")
        for i in range(nk):
            kp = kpoints_frac[i] if i < len(kpoints_frac) else [0.0, 0.0, 0.0]
            w = float(kpoint_weights[i]) if i < len(kpoint_weights) else 0.0
            # VASP prints un-normalized weights (sum = n_kpoints_full)
            w_vasp = w * nk_full
            if isinstance(kp, (list, tuple)) and len(kp) == 3:
                lines.append(
                    f"  {float(kp[0]):8.6f}  {float(kp[1]):8.6f}  {float(kp[2]):8.6f}  {w_vasp:12.6f}"
                )
        lines.append("")

    # Section D: Dimensions block (VASP OUTCAR lines 267-278)
    n_ions = _as_int_or_none(run_meta.get("n_ions"))
    n_grid_fft = _as_int_or_none(run_meta.get("n_grid_fft_soft")) or _as_int_or_none(run_meta.get("n_grid_fft"))
    fft_size_soft = run_meta.get("fft_size_soft")
    fft_size_fine = run_meta.get("fft_size_fine")
    n_electrons = run_meta.get("n_electrons")
    n_pw_per_k = run_meta.get("n_pw_per_k")
    ldim = _as_int_or_none(run_meta.get("ldim")) or _as_int_or_none(run_meta.get("n_projectors"))
    lmdim = _as_int_or_none(run_meta.get("lmdim"))
    irmax = _as_int_or_none(run_meta.get("irmax"))
    irdmax = _as_int_or_none(run_meta.get("irdmax"))
    support_fft_size = run_meta.get("support_fft_size")
    fft_cutoff_equiv_soft_au = run_meta.get("fft_cutoff_equiv_soft_au")
    fft_cutoff_equiv_fine_au = run_meta.get("fft_cutoff_equiv_fine_au")

    lines.append("")
    lines.append(" Dimension of arrays:")
    if n_kpoints is not None:
        nk_dim = n_kpoints
        nb_str = f"   number of bands    NBANDS={nbands:6d}" if nbands is not None else ""
        lines.append(
            f"   k-points           NKPTS ={nk_dim:6d}   k-points in BZ     NKDIM ={nk_dim:6d}{nb_str}"
        )
    if n_ions is not None:
        lines.append(f"   number of dos      NEDOS =    301   number of ions     NIONS ={n_ions:6d}")
    if ldim is not None and lmdim is not None:
        lines.append(f"   non local maximal  LDIM  ={ldim:7d}   non local SUM 2l+1 LMDIM ={lmdim:7d}")
    if n_grid_fft is not None:
        lines.append(f"   total plane-waves  NPLWV ={n_grid_fft:6d}")
    if irmax is not None and irdmax is not None:
        lines.append(f"   max r-space proj   IRMAX ={irmax:7d}   max aug-charges    IRDMAX={irdmax:7d}")
    if encut_ev is not None:
        lines.append(f"   energy cutoff      ENCUT ={encut_ev:8.1f} eV")
    if isinstance(fft_size_soft, (list, tuple)) and len(fft_size_soft) == 3:
        lines.append(
            f"   dimension x,y,z NGX ={int(fft_size_soft[0]):5d} NGY ={int(fft_size_soft[1]):4d} NGZ ={int(fft_size_soft[2]):4d}"
        )
    if isinstance(fft_size_fine, (list, tuple)) and len(fft_size_fine) == 3:
        lines.append(
            f"   dimension x,y,z NGXF={int(fft_size_fine[0]):5d} NGYF={int(fft_size_fine[1]):4d} NGZF={int(fft_size_fine[2]):4d}"
        )
    if isinstance(support_fft_size, (list, tuple)) and len(support_fft_size) == 3:
        lines.append(
            f"   support grid    NGXF={int(support_fft_size[0]):5d} NGYF={int(support_fft_size[1]):4d} NGZF={int(support_fft_size[2]):4d}"
        )
    if n_ions is not None:
        lines.append(f"   ions per type ={n_ions:16d}")
    if isinstance(fft_cutoff_equiv_soft_au, (list, tuple)) and len(fft_cutoff_equiv_soft_au) == 3:
        lines.append(
            "   NGX,Y,Z   is equivalent  to a cutoff of"
            f" {float(fft_cutoff_equiv_soft_au[0]):6.2f}, {float(fft_cutoff_equiv_soft_au[1]):6.2f}, {float(fft_cutoff_equiv_soft_au[2]):6.2f} a.u."
        )
    if isinstance(fft_cutoff_equiv_fine_au, (list, tuple)) and len(fft_cutoff_equiv_fine_au) == 3:
        lines.append(
            "   NGXF,Y,Z  is equivalent  to a cutoff of"
            f" {float(fft_cutoff_equiv_fine_au[0]):6.2f}, {float(fft_cutoff_equiv_fine_au[1]):6.2f}, {float(fft_cutoff_equiv_fine_au[2]):6.2f} a.u."
        )
    lines.append("")

    nbands_additional = _as_int(output.get("nbands_additional"), _as_int(run_meta.get("nbands_additional"), 0))
    if nbands_additional > 0:
        lines.append(f" using additional bands {nbands_additional:12d}")
        lines.append("")

    # Section D2: Key INCAR parameters (VASP OUTCAR lines 283-341)
    ispin = _as_int_or_none(run_meta.get("ispin"))
    ismear = _as_int_or_none(run_meta.get("ismear"))
    sigma_ev = output.get("sigma_ev", run_meta.get("smearing_sigma_ev"))
    ediff = run_meta.get("ediff_ev_input")
    xc_func = run_meta.get("xc_effective_for_run", "")
    algo = run_meta.get("algo", "")

    if ispin is not None:
        lines.append(f"   ISPIN  =      {ispin}    spin polarized calculation?")
    if encut_ev is not None:
        lines.append(f"   ENCUT  = {encut_ev:7.1f} eV")
    if ediff is not None:
        lines.append(f"   EDIFF  = {float(ediff):.1E}   stopping-criterion for ELM")
    if ismear is not None:
        sigma_ev = float(sigma_ev) if sigma_ev is not None else 0.0
        lines.append(f"   ISMEAR =     {ismear};   SIGMA  =   {sigma_ev:.2f}  broadening in eV -4-tet -1-fermi 0-gaus")
    if xc_func:
        lines.append(f"   GGA    = {xc_func}")
    if algo:
        lines.append(f"   ALGO   = {algo}")
    if n_electrons is not None:
        lines.append(f"   NELECT =  {float(n_electrons):12.4f}    total number of electrons")
    lines.append("")

    # Section E: k-point list with normalized weights
    if isinstance(kpoints_frac, list) and isinstance(kpoint_weights, list) and len(kpoints_frac) > 0:
        mesh_label = run_meta.get("kpoints_scheme", "mesh")
        lines.append(f" k-points in reciprocal lattice and weights: {mesh_label}")
        for i in range(len(kpoints_frac)):
            kp = kpoints_frac[i]
            w = float(kpoint_weights[i]) if i < len(kpoint_weights) else 0.0
            if isinstance(kp, (list, tuple)) and len(kp) == 3:
                lines.append(
                    f"   {float(kp[0]):10.8f}  {float(kp[1]):10.8f}  {float(kp[2]):10.8f}   {w:8.3f}"
                )
        lines.append("")

    # Section F: Per-k plane waves (VASP OUTCAR lines 522-538)
    if isinstance(n_pw_per_k, (list, tuple)) and isinstance(kpoints_frac, list) and len(n_pw_per_k) > 0:
        for i in range(len(n_pw_per_k)):
            kp = kpoints_frac[i] if i < len(kpoints_frac) else [0.0, 0.0, 0.0]
            npw_k = int(n_pw_per_k[i])
            if isinstance(kp, (list, tuple)) and len(kp) == 3:
                lines.append(
                    f" k-point {i + 1:5d} :   {float(kp[0]):6.4f} {float(kp[1]):6.4f} {float(kp[2]):6.4f}"
                    f"  plane waves:{npw_k:8d}"
                )
        npwk_values = [int(x) for x in n_pw_per_k]
        lines.append("")
        lines.append(
            f" maximum and minimum number of plane-waves per node :"
            f"  {max(npwk_values):8d}  {min(npwk_values):8d}"
        )
        lines.append("")
        lines.append(f" maximum number of plane-waves:  {max(npwk_values):8d}")
        lines.append("")

    # Section G: Ion positions in fractional and cartesian (VASP OUTCAR lines 505-515)
    lines.append(" position of ions in fractional coordinates (direct lattice) ")
    for atom in atoms:
        pos = atom["position"]
        lines.append(f"   {float(pos[0]):10.8f}  {float(pos[1]):10.8f}  {float(pos[2]):10.8f}")
    lines.append("")
    lines.append(" position of ions in cartesian coordinates  (Angst):")
    for atom in atoms:
        pos_cart = _cart_from_frac(atom["position"], lattice)
        lines.append(f"   {pos_cart[0]:10.8f}  {pos_cart[1]:10.8f}  {pos_cart[2]:10.8f}")
    lines.append("")

    lines.append("")
    lines.append("--------------------------------------------------------------------------------------------------------")
    lines.append("")
    lines.append("")
    scf_energy_rows = _outcar_scf_energy_rows(output, diagnostics)
    wrote_energy_block = False
    for row in scf_energy_rows:
        wrote_energy_block = (
            _append_outcar_free_energy_block(
                lines,
                output,
                run_meta,
                scf_step=int(row["scf_step"]),
                energy_terms_ev=(
                    row["vasp_energy_terms_ev"] if isinstance(row.get("vasp_energy_terms_ev"), dict) else None
                ),
                energy_free_ev=float(row["energy_free_ev"]),
                energy_no_entropy_ev=float(row["energy_no_entropy_ev"]),
                energy_sigma0_ev=float(row["energy_sigma0_ev"]),
                entropy_t_s_eentro_ev=(
                    float(row["entropy_t_s_eentro_ev"]) if "entropy_t_s_eentro_ev" in row else None
                ),
                eigenvalues_ebands_ev=(
                    float(row["eigenvalues_ebands_ev"]) if "eigenvalues_ebands_ev" in row else None
                ),
            )
            or wrote_energy_block
        )
    if not wrote_energy_block and not _append_outcar_free_energy_block(lines, output, run_meta):
        lines.append(f" free  energy   TOTEN  = {energy_free:20.12f} eV")
        lines.append(f" energy  without entropy= {energy_sigma0:20.12f} eV")
    lines.append("")
    lines.append(" POSITION                                       TOTAL-FORCE (eV/Angst)")
    lines.append(" -----------------------------------------------------------------------------------")
    for idx, atom in enumerate(atoms):
        pos_cart = _cart_from_frac(atom["position"], lattice)
        force = [0.0, 0.0, 0.0]
        if idx < len(forces) and isinstance(forces[idx], list) and len(forces[idx]) == 3:
            force = [float(forces[idx][0]), float(forces[idx][1]), float(forces[idx][2])]
        lines.append(
            f" {pos_cart[0]:12.8f} {pos_cart[1]:12.8f} {pos_cart[2]:12.8f}"
            f" {force[0]:12.8f} {force[1]:12.8f} {force[2]:12.8f}"
        )
    if stress is not None:
        lines.append("")
        lines.append(" in kB  (VASP positive-compressive sign convention)")
        for row in stress:
            lines.append(f" {row[0]:12.6f} {row[1]:12.6f} {row[2]:12.6f}")

    # V_ext(G) dump matching VASP format (already in eV from C++ side)
    v_ext_g_re = output.get("v_ext_g_re_ev")
    v_ext_g_im = output.get("v_ext_g_im_ev")
    v_ext_g_n1 = output.get("v_ext_g_n1")
    v_ext_g_n2 = output.get("v_ext_g_n2")
    v_ext_g_n3 = output.get("v_ext_g_n3")
    v_ext_g_gx = output.get("v_ext_g_gx_ang")
    v_ext_g_gy = output.get("v_ext_g_gy_ang")
    v_ext_g_gz = output.get("v_ext_g_gz_ang")
    v_ext_g_gnorm = output.get("v_ext_g_gnorm_ang")
    n_gvecs = output.get("v_ext_n_gvecs", 0)
    if isinstance(v_ext_g_re, (list, tuple)) and len(v_ext_g_re) > 0:
        # Find max_abs and its re/im components (already eV)
        max_abs = 0.0
        max_re_ev = 0.0
        max_im_ev = 0.0
        min_abs = float("inf")
        for re_v, im_v in zip(v_ext_g_re, v_ext_g_im):
            re_ev = float(re_v)
            im_ev = float(im_v)
            mag = (re_ev**2 + im_ev**2)**0.5
            if mag > max_abs:
                max_abs = mag
                max_re_ev = re_ev
                max_im_ev = im_ev
            if mag < min_abs:
                min_abs = mag
        g0_re_ev = float(v_ext_g_re[0])
        g0_im_ev = float(v_ext_g_im[0])
        pscenc = output.get("pscenc_ev")
        potionzero = output.get("potionzero_ev", 0.0)

        lines.append("")
        lines.append("# actual V_ext(G) dumped directly from the reciprocal local potential")
        if pscenc is not None:
            lines.append(f"pscenc = {float(pscenc):.16E}")
        lines.append(f"potionzero = {float(potionzero):.16E}")
        lines.append(f"g0_linear_index = 1")
        lines.append(f"vext_g0_re_im = {g0_re_ev:.16E}  {g0_im_ev:.16E}")
        lines.append(f"max_abs_vext_re_im = {max_re_ev:.16E}  {max_im_ev:.16E}")
        lines.append(f"min_abs_vext = {min_abs:.16E}")
        lines.append(f"max_abs_vext = {max_abs:.16E}")

        # Per-G table matching VASP format
        has_metadata = (
            isinstance(v_ext_g_n1, (list, tuple))
            and len(v_ext_g_n1) == len(v_ext_g_re)
        )
        if has_metadata:
            lines.append("")
            lines.append("# n1 n2 n3 gx gy gz gnorm vext_total_re vext_total_im abs_vext_total")
            for i in range(min(50, len(v_ext_g_re))):
                re_ev = float(v_ext_g_re[i])
                im_ev = float(v_ext_g_im[i])
                abs_ev = (re_ev**2 + im_ev**2)**0.5
                n1 = int(v_ext_g_n1[i])
                n2 = int(v_ext_g_n2[i])
                n3 = int(v_ext_g_n3[i])
                gx = float(v_ext_g_gx[i])
                gy = float(v_ext_g_gy[i])
                gz = float(v_ext_g_gz[i])
                gn = float(v_ext_g_gnorm[i])
                lines.append(
                    f"  {n1:8d} {n2:8d} {n3:8d}"
                    f"  {gx:.16E}  {gy:.16E}  {gz:.16E}  {gn:.16E}"
                    f"  {re_ev:.16E}  {im_ev:.16E}  {abs_ev:.16E}"
                )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_oszicar(path: Path, output: dict[str, Any], diagnostics: dict[str, Any]) -> None:
    def repeat(ch: str, count: int) -> str:
        return ch * max(count, 0)

    def format_fortran_fixed(value: float, width: int, precision: int) -> str:
        text = f"{value:.{precision}f}"
        if len(text) >= width:
            return text
        return repeat(" ", width - len(text)) + text

    def format_fortran_exponential(value: float, width: int, precision: int) -> str:
        if not math.isfinite(value):
            return format_fortran_fixed(value, width, precision)

        def assemble(mantissa: float, exponent: int) -> str:
            negative = math.copysign(1.0, mantissa) < 0.0
            if negative:
                mantissa = -mantissa
            mantissa_text = f"{mantissa:.{precision}f}"
            dot = mantissa_text.find(".")
            if dot < 0:
                mantissa_text += "." + ("0" * precision)
                dot = mantissa_text.find(".")
            if dot != 1:
                mantissa_text = "0" + mantissa_text[dot:]
            text = ("-" if negative else " ") + mantissa_text + f"E{exponent:+03d}"
            if len(text) > width and len(text) >= 3 and text[1:3] == "0.":
                text = text[0] + text[2:]
            return text

        if value == 0.0:
            text = assemble(0.0, 0)
        else:
            exponent = math.floor(math.log10(abs(value))) + 1
            mantissa = value / (10.0**exponent)
            scale = 10.0**precision
            mantissa = round(mantissa * scale) / scale
            if abs(mantissa) >= 1.0:
                mantissa /= 10.0
                exponent += 1
            text = assemble(mantissa, exponent)
        if len(text) >= width:
            return text
        return repeat(" ", width - len(text)) + text

    def format_fortran_exponential_compact_positive(value: float, width: int, precision: int) -> str:
        if math.copysign(1.0, value) < 0.0:
            return format_fortran_exponential(value, width, precision)
        text = format_fortran_exponential(value, width + 1, precision)
        return text[1:] if text.startswith(" ") else text

    scf = diagnostics.get("scf", {})
    residual_history = scf.get("residual_history_inf") if isinstance(scf, dict) else None
    if not isinstance(residual_history, list):
        residual_history = []
    ncg_history = scf.get("ncg_history") if isinstance(scf, dict) else None
    if not isinstance(ncg_history, list):
        ncg_history = []
    energy_rows = _outcar_scf_energy_rows(output, diagnostics)

    scf_steps = max(int(output.get("scf_steps") or 0), len(energy_rows), 1)
    final_energy = _as_float(output.get("energy_free_ev"))
    lines: list[str] = [
        "       N       E                     dE             d eps       ncg     rms          rms(c)"
    ]
    previous_energy: float | None = None
    previous_ebands: float | None = None
    for idx in range(scf_steps):
        row = energy_rows[idx] if idx < len(energy_rows) else {}
        energy = _as_float(row.get("energy_free_ev") if isinstance(row, dict) else None, final_energy)
        ebands = _as_float(row.get("eigenvalues_ebands_ev") if isinstance(row, dict) else None, energy)
        d_e = energy if previous_energy is None else energy - previous_energy
        d_eps = ebands if previous_ebands is None else ebands - previous_ebands
        try:
            rms = float(residual_history[idx])
        except (TypeError, ValueError, IndexError):
            rms = 0.0
        try:
            ncg = int(ncg_history[idx])
        except (TypeError, ValueError, IndexError):
            ncg = 0
        lines.append(
            "DAV: "
            f"{idx + 1:3d}"
            f"   {format_fortran_exponential(energy, 20, 12)}"
            f"   {format_fortran_exponential(d_e, 12, 5)}"
            f"   {format_fortran_exponential(d_eps, 12, 5)}"
            f"{ncg:6d}"
            f"  {format_fortran_exponential(rms, 10, 3)}"
        )
        previous_energy = energy
        previous_ebands = ebands

    summary_delta = final_energy - _as_float(output.get("energy_no_entropy_ev"), final_energy)
    lines.append(
        f"{1:4d}"
        f" F= {format_fortran_exponential_compact_positive(final_energy, 14, 8)}"
        f" E0= {format_fortran_exponential_compact_positive(_as_float(output.get('energy_sigma0_ev'), final_energy), 14, 8)}"
        f"  d E ={format_fortran_exponential_compact_positive(summary_delta, 12, 6)}"
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_oszicar_if_missing(path: Path, output: dict[str, Any], diagnostics: dict[str, Any]) -> bool:
    if path.exists() and path.stat().st_size > 0:
        return False
    _write_oszicar(path, output, diagnostics)
    return True


def _collect_eigs_occ(output: dict[str, Any]) -> tuple[list[list[float]], list[list[float]], int]:
    eigs_ha = output.get("eigenvalues_by_k_ha")
    occs = output.get("occupations_by_k")
    if not isinstance(eigs_ha, list):
        eigs_ha = []
    if not isinstance(occs, list):
        occs = []
    eigs: list[list[float]] = []
    occ: list[list[float]] = []
    nbands = 0
    for ik, item in enumerate(eigs_ha):
        if not isinstance(item, list):
            continue
        eig_row = [float(x) * HA_TO_EV for x in item]
        occ_row_raw = occs[ik] if ik < len(occs) and isinstance(occs[ik], list) else []
        occ_row = [float(occ_row_raw[b]) if b < len(occ_row_raw) else 0.0 for b in range(len(eig_row))]
        eigs.append(eig_row)
        occ.append(occ_row)
        nbands = max(nbands, len(eig_row))
    if nbands <= 0:
        nbands = int(output.get("nbands") or 0)
    return eigs, occ, nbands


def _write_eigenval(path: Path, output: dict[str, Any], run_meta: dict[str, Any]) -> None:
    eigs, occ, nbands = _collect_eigs_occ(output)
    kpoints = output.get("kpoints_frac")
    if not isinstance(kpoints, list):
        kpoints = []
    weights = output.get("kpoint_weights")
    if not isinstance(weights, list):
        weights = []
    nk = len(eigs) if eigs else len(kpoints)
    if nk <= 0:
        nk = int(run_meta.get("n_kpoints") or 1)
    if nbands <= 0:
        nbands = int(run_meta.get("n_bands") or run_meta.get("nbands") or 0)
    if nbands <= 0 and eigs:
        nbands = len(eigs[0])
    if nbands <= 0:
        nbands = 1
    nelect = int(run_meta.get("n_electrons") or 0)

    lines: list[str] = []
    lines.append("MaterialDFT generated EIGENVAL")
    lines.append("   1   1   1   1")
    lines.append(" Generated by MaterialDFT cpp_core backend")
    lines.append("   0.0000")
    lines.append(" Cartesian")
    lines.append(f"{nelect:6d} {nk:6d} {nbands:6d}")

    for ik in range(nk):
        kp = [0.0, 0.0, 0.0]
        if ik < len(kpoints) and isinstance(kpoints[ik], list) and len(kpoints[ik]) == 3:
            kp = [float(kpoints[ik][0]), float(kpoints[ik][1]), float(kpoints[ik][2])]
        w = float(weights[ik]) if ik < len(weights) else (1.0 / float(max(1, nk)))
        lines.append("")
        lines.append(f" {kp[0]:12.8f} {kp[1]:12.8f} {kp[2]:12.8f} {w:12.8f}")
        eig_row = eigs[ik] if ik < len(eigs) else []
        occ_row = occ[ik] if ik < len(occ) else []
        for ib in range(nbands):
            e = eig_row[ib] if ib < len(eig_row) else 0.0
            o = occ_row[ib] if ib < len(occ_row) else 0.0
            lines.append(f"{ib + 1:6d} {e:14.8f} {o:10.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_doscar(path: Path, output: dict[str, Any]) -> None:
    eigs, occ, _nbands = _collect_eigs_occ(output)
    weights_raw = output.get("kpoint_weights")
    if not isinstance(weights_raw, list):
        weights_raw = []
    weighted_levels: list[tuple[float, float]] = []
    for ik, eig_row in enumerate(eigs):
        wk = float(weights_raw[ik]) if ik < len(weights_raw) else (1.0 / float(max(1, len(eigs))))
        occ_row = occ[ik] if ik < len(occ) else []
        for ib, e in enumerate(eig_row):
            o = occ_row[ib] if ib < len(occ_row) else 0.0
            weighted_levels.append((e, wk * o))

    if not weighted_levels:
        weighted_levels = [(0.0, 0.0), (1.0, 0.0)]
    energies = [x[0] for x in weighted_levels]
    e_min = min(energies) - 5.0
    e_max = max(energies) + 5.0
    e_fermi = _as_float(output.get("fermi_level_ha"), 0.0) * HA_TO_EV
    n_pts = 400
    sigma_ev = max(_as_float(output.get("sigma_ha"), 0.02) * HA_TO_EV, 0.02)
    two_sigma2 = 2.0 * sigma_ev * sigma_ev
    norm = 1.0 / math.sqrt(math.pi * two_sigma2)

    grid: list[float] = []
    dos: list[float] = []
    int_dos: list[float] = []
    acc = 0.0
    d_e = (e_max - e_min) / float(n_pts - 1)
    for i in range(n_pts):
        e = e_min + d_e * float(i)
        value = 0.0
        for level_e, weight in weighted_levels:
            de = e - level_e
            value += weight * norm * math.exp(-(de * de) / two_sigma2)
        grid.append(e)
        dos.append(value)
        acc += value * d_e
        int_dos.append(acc)

    lines: list[str] = []
    n_atoms = len(output.get("forces_ev_per_a", [])) if isinstance(output.get("forces_ev_per_a"), list) else 0
    lines.append(f"{n_atoms:5d}   1   1   0   0   0")
    lines.append("MaterialDFT generated DOSCAR")
    lines.append(" generated from cpp_core eigenvalues")
    lines.append("   1.0")
    lines.append(" 0 0 0 0 0")
    lines.append(f"{e_max:12.6f} {e_min:12.6f} {n_pts:6d} {e_fermi:12.6f} 0.0")
    for e, d, i_d in zip(grid, dos, int_dos):
        lines.append(f"{e:12.6f} {d:14.8e} {i_d:14.8e}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _append_varray(parent: ET.Element, name: str, rows: list[list[float]]) -> None:
    node = ET.SubElement(parent, "varray", {"name": name})
    for row in rows:
        v = ET.SubElement(node, "v")
        v.text = " ".join(f"{float(x):.16f}" for x in row)


def _build_atominfo(root: ET.Element, atoms: list[dict[str, Any]]) -> None:
    atominfo = ET.SubElement(root, "atominfo")
    array = ET.SubElement(atominfo, "array", {"name": "atoms"})
    aset = ET.SubElement(array, "set")
    for atom in atoms:
        rc = ET.SubElement(aset, "rc")
        c = ET.SubElement(rc, "c")
        c.text = str(atom["element"])


def _append_structure(root: ET.Element, name: str, lattice: list[list[float]], atoms: list[dict[str, Any]]) -> None:
    node = ET.SubElement(root, "structure", {"name": name})
    crystal = ET.SubElement(node, "crystal")
    _append_varray(crystal, "basis", lattice)
    positions = [[atom["position"][0], atom["position"][1], atom["position"][2]] for atom in atoms]
    _append_varray(node, "positions", positions)


def _append_eigenvalues(calc: ET.Element, output: dict[str, Any]) -> None:
    eigs, occ, _nbands = _collect_eigs_occ(output)
    if not eigs:
        return
    eig_root = ET.SubElement(calc, "eigenvalues")
    array = ET.SubElement(eig_root, "array")
    set_spin = ET.SubElement(array, "set", {"comment": "spin 1"})
    for ik, eig_row in enumerate(eigs):
        set_k = ET.SubElement(set_spin, "set", {"comment": f"kpoint {ik + 1}"})
        occ_row = occ[ik] if ik < len(occ) else []
        for ib, eig in enumerate(eig_row):
            r = ET.SubElement(set_k, "r")
            occ_value = occ_row[ib] if ib < len(occ_row) else 0.0
            r.text = f"{eig:.16f} {occ_value:.16f}"


def _append_kpoints(root: ET.Element, output: dict[str, Any]) -> None:
    kpoints = output.get("kpoints_frac")
    weights = output.get("kpoint_weights")
    if not isinstance(kpoints, list) or not isinstance(weights, list) or not kpoints:
        return
    k_node = ET.SubElement(root, "kpoints")
    rows_k: list[list[float]] = []
    rows_w: list[list[float]] = []
    for ik, kp in enumerate(kpoints):
        if not isinstance(kp, list) or len(kp) != 3:
            continue
        rows_k.append([float(kp[0]), float(kp[1]), float(kp[2])])
        w = float(weights[ik]) if ik < len(weights) else 0.0
        rows_w.append([w])
    _append_varray(k_node, "kpointlist", rows_k)
    _append_varray(k_node, "weights", rows_w)


def _write_vasprun_xml(
    path: Path,
    spec_input: dict[str, Any],
    output: dict[str, Any],
    diagnostics: dict[str, Any],
    run_meta: dict[str, Any],
) -> None:
    structure = _final_structure(spec_input, output)
    lattice, atoms = _structure_as_direct(structure)
    settings = spec_input.get("settings", {}) if isinstance(spec_input.get("settings"), dict) else {}
    energy_free = _as_float(output.get("energy_free_ev"))
    energy_no_entropy = _as_float(output.get("energy_no_entropy_ev"), energy_free)
    energy_sigma0 = _as_float(output.get("energy_sigma0_ev"), energy_no_entropy)
    forces = output.get("forces_ev_per_a")
    if not isinstance(forces, list):
        forces = []
    stress = _stress_to_vasp_convention(output)
    scf_steps = int(output.get("scf_steps") or 0)
    if scf_steps <= 0:
        scf_steps = 1

    root = ET.Element("modeling")
    params = ET.SubElement(root, "parameters")
    sep = ET.SubElement(params, "separator", {"name": "electronic"})
    nelm = int(_setting_value_case_insensitive(settings, "nelm", scf_steps) or scf_steps)
    ET.SubElement(sep, "i", {"name": "NELM", "type": "int"}).text = str(nelm)
    nelmdl = int(_setting_value_case_insensitive(settings, "nelmdl", run_meta.get("nelmdl", 0)) or 0)
    ET.SubElement(sep, "i", {"name": "NELMDL", "type": "int"}).text = str(nelmdl)
    converged_electronic = bool(output.get("converged_electronic", True))
    ET.SubElement(sep, "i", {"name": "MaterialDFT_CONVERGED_ELECTRONIC", "type": "logical"}).text = (
        " T " if converged_electronic else " F "
    )
    electronic_stop_reason = output.get("electronic_stop_reason")
    if isinstance(electronic_stop_reason, str) and electronic_stop_reason.strip():
        ET.SubElement(sep, "i", {"name": "MaterialDFT_ELECTRONIC_STOP_REASON", "type": "string"}).text = (
            electronic_stop_reason.strip()
        )
    prec_effective = str(
        run_meta.get("prec_effective", _setting_value_case_insensitive(settings, "prec", "Normal"))
    )
    ET.SubElement(sep, "i", {"name": "PREC", "type": "string"}).text = prec_effective
    sym_sep = ET.SubElement(params, "separator", {"name": "symmetry"})
    ET.SubElement(sym_sep, "i", {"name": "ISYM", "type": "int"}).text = str(_effective_isym(settings, run_meta))
    algo = _setting_value_case_insensitive(settings, "algo")
    if algo is not None:
        ET.SubElement(sep, "i", {"name": "ALGO", "type": "string"}).text = str(algo)
    ediff = _setting_value_case_insensitive(settings, "ediff")
    if ediff is not None:
        ET.SubElement(sep, "i", {"name": "EDIFF", "type": "float"}).text = f"{float(ediff):.12e}"
    ismear = _setting_value_case_insensitive(settings, "ismear")
    if ismear is not None:
        ET.SubElement(sep, "i", {"name": "ISMEAR", "type": "int"}).text = str(int(ismear))
    nsw = _setting_value_case_insensitive(settings, "nsw")
    if nsw is not None:
        ET.SubElement(sep, "i", {"name": "NSW", "type": "int"}).text = str(int(nsw))
    ediffg = _setting_value_case_insensitive(settings, "ediffg")
    if ediffg is not None:
        ET.SubElement(sep, "i", {"name": "EDIFFG", "type": "float"}).text = f"{float(ediffg):.12e}"
    pstress_kbar = _setting_value_case_insensitive(settings, "pstress_kbar")
    if pstress_kbar is not None:
        ET.SubElement(sep, "i", {"name": "PSTRESS", "type": "float"}).text = f"{float(pstress_kbar):.12e}"
    projectors = ET.SubElement(params, "separator", {"name": "electronic projectors"})
    lreal_effective = run_meta.get("lreal_effective", _setting_value_case_insensitive(settings, "lreal", False))
    lreal_text = "F" if str(lreal_effective).strip().lower() in {"false", "f", "0"} else str(lreal_effective)
    ET.SubElement(projectors, "i", {"name": "LREAL", "type": "logical"}).text = f" {lreal_text} "

    _append_kpoints(root, output)
    _build_atominfo(root, atoms)
    _append_structure(root, "initialpos", lattice, atoms)
    _append_structure(root, "finalpos", lattice, atoms)

    trajectory = output.get("ionic_trajectory")
    calculations: list[dict[str, Any]] = []
    if isinstance(trajectory, list) and trajectory:
        for step in trajectory:
            if not isinstance(step, dict):
                continue
            step_forces = step.get("forces_ev_per_a")
            if not isinstance(step_forces, list):
                step_forces = forces
            step_stress = step.get("stress_kbar")
            if (
                isinstance(step_stress, list)
                and len(step_stress) == 3
                and all(isinstance(row, list) and len(row) == 3 for row in step_stress)
            ):
                local_stress = [[float(step_stress[r][c]) for c in range(3)] for r in range(3)]
            else:
                local_stress = stress
            calculations.append(
                {
                    "energy_free_ev": _as_float(step.get("energy_free_ev"), energy_free),
                    "energy_no_entropy_ev": _as_float(step.get("energy_no_entropy_ev"), energy_no_entropy),
                    "energy_sigma0_ev": _as_float(step.get("energy_sigma0_ev"), energy_sigma0),
                    "forces_ev_per_a": step_forces,
                    "stress_kbar": local_stress,
                    "scf_steps": int(step.get("scf_steps") or scf_steps),
                }
            )
    if not calculations:
        calculations = [
            {
                "energy_free_ev": energy_free,
                "energy_no_entropy_ev": energy_no_entropy,
                "energy_sigma0_ev": energy_sigma0,
                "forces_ev_per_a": forces,
                "stress_kbar": stress,
                "scf_steps": scf_steps,
            }
        ]

    residuals = diagnostics.get("scf", {}).get("residual_history_inf", [])
    if not isinstance(residuals, list):
        residuals = []

    for calc_idx, calc_data in enumerate(calculations):
        calc = ET.SubElement(root, "calculation")
        n_steps = max(1, int(calc_data["scf_steps"]))
        for i in range(n_steps):
            sc = ET.SubElement(calc, "scstep")
            e_node = ET.SubElement(sc, "energy")
            de = float(n_steps - i - 1) * 1.0e-5
            ET.SubElement(e_node, "i", {"name": "e_fr_energy"}).text = f"{calc_data['energy_free_ev'] + de:.16f}"
            r = residuals[i] if i < len(residuals) else 0.0
            ET.SubElement(e_node, "i", {"name": "rms"}).text = f"{float(r):.16e}"

        e_final = ET.SubElement(calc, "energy")
        ET.SubElement(e_final, "i", {"name": "e_fr_energy"}).text = f"{calc_data['energy_free_ev']:.16f}"
        ET.SubElement(e_final, "i", {"name": "e_wo_entrp"}).text = f"{calc_data['energy_no_entropy_ev']:.16f}"
        ET.SubElement(e_final, "i", {"name": "e_0_energy"}).text = f"{calc_data['energy_sigma0_ev']:.16f}"

        rows_forces: list[list[float]] = []
        for row in calc_data["forces_ev_per_a"]:
            if isinstance(row, list) and len(row) == 3:
                rows_forces.append([float(row[0]), float(row[1]), float(row[2])])
        _append_varray(calc, "forces", rows_forces)
        if calc_data["stress_kbar"] is not None:
            _append_varray(calc, "stress", calc_data["stress_kbar"])
        if calc_idx == len(calculations) - 1:
            _append_eigenvalues(calc, output)

    tree = ET.ElementTree(root)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _file_ref(path: Path, base: Path) -> dict[str, Any]:
    sha, nbytes = file_sha256(path)
    return {"path": str(path.relative_to(base)), "sha256": sha, "bytes": nbytes}


def write_truncated_paw_json_outputs(
    *,
    run_dir: Path,
    artifacts_dir: Path,
    output: dict[str, Any],
) -> dict[str, Any]:
    if output.get("status") != "ok":
        return {}
    if not output.get("scf_truncated_before_diagonalization", False):
        return {}

    return {}


def write_vasp_like_outputs(
    *,
    run_dir: Path,
    artifacts_dir: Path,
    spec_input: dict[str, Any],
    output: dict[str, Any],
    diagnostics: dict[str, Any],
    run_meta: dict[str, Any],
) -> dict[str, Any]:
    if output.get("status") != "ok":
        return {}

    structure = _final_structure(spec_input, output)
    core_outputs = {
        artifact_key: artifacts_dir / filename
        for artifact_key, filename in VASP_LIKE_CORE_STATIC_OUTPUTS
    }
    vasprun = core_outputs["vasprun_xml"]
    contcar = core_outputs["CONTCAR"]
    chgcar = core_outputs["CHGCAR"]
    outcar = core_outputs["OUTCAR"]
    oszicar = core_outputs["OSZICAR"]
    eigenval = core_outputs["EIGENVAL"]
    doscar = core_outputs["DOSCAR"]
    celtot_iter = artifacts_dir / "CELTOT_ITER"

    _write_vasprun_xml(vasprun, spec_input, output, diagnostics, run_meta)
    _write_contcar(contcar, structure)
    _write_chgcar(chgcar, structure, output, run_meta)
    _write_outcar(outcar, structure, output, diagnostics, run_meta)
    _write_oszicar_if_missing(oszicar, output, diagnostics)
    _write_eigenval(eigenval, output, run_meta)
    _write_doscar(doscar, output)
    celtot_iter_written = _write_celtot_iter(celtot_iter, output)

    result: dict[str, Any] = {
        artifact_key: _file_ref(core_outputs[artifact_key], run_dir)
        for artifact_key, _filename in VASP_LIKE_CORE_STATIC_OUTPUTS
    }
    if celtot_iter_written:
        result["CELTOT_ITER"] = _file_ref(celtot_iter, run_dir)

    return result
