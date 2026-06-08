#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


DEV_THRESHOLDS = {
    "energy_mev_per_atom": 10.0,
    # This threshold is applied to ||F_replica - F_oracle|| per atom.
    "force_norm_mev_per_a": 50.0,
    "stress_kbar": 5.0,
    "relax_rmsd_a": 0.05,
}
FINAL_THRESHOLDS = {
    "energy_mev_per_atom": 1.0,
    "force_norm_mev_per_a": 5.0,
    "stress_kbar": 1.0,
    "relax_rmsd_a": 0.01,
}


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def _discover_case_manifests(root: Path) -> tuple[dict[str, Path], list[dict[str, str]]]:
    """Discover case manifests keyed by case_id; keep first hit and record duplicates."""
    out: dict[str, Path] = {}
    duplicates: list[dict[str, str]] = []
    for manifest_path in sorted(root.rglob("manifest.json")):
        try:
            obj = _load_json(manifest_path)
        except Exception:
            continue
        case_id = str(obj.get("case_id", manifest_path.parent.name))
        if not case_id:
            continue
        if case_id in out:
            duplicates.append(
                {
                    "case_id": case_id,
                    "kept": str(out[case_id]),
                    "ignored": str(manifest_path),
                }
            )
            continue
        out[case_id] = manifest_path
    return out, duplicates


def _as_float(value: Any) -> float | None:
    """Return finite float value, else None."""
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _parse_forces(output: dict[str, Any]) -> list[tuple[float, float, float]] | None:
    """Parse forces matrix [N, 3] in eV/Ang."""
    rows = output.get("forces_ev_per_a")
    if not isinstance(rows, list) or not rows:
        return None
    out: list[tuple[float, float, float]] = []
    for row in rows:
        if not (isinstance(row, list) and len(row) == 3):
            return None
        x = _as_float(row[0])
        y = _as_float(row[1])
        z = _as_float(row[2])
        if x is None or y is None or z is None:
            return None
        out.append((x, y, z))
    return out


def _parse_stress(output: dict[str, Any]) -> list[list[float]] | None:
    """Parse 3x3 stress tensor in kbar."""
    rows = output.get("stress_kbar")
    if not (isinstance(rows, list) and len(rows) == 3):
        return None
    out: list[list[float]] = []
    for row in rows:
        if not (isinstance(row, list) and len(row) == 3):
            return None
        parsed_row: list[float] = []
        for v in row:
            fv = _as_float(v)
            if fv is None:
                return None
            parsed_row.append(fv)
        out.append(parsed_row)
    return out


def _atom_count_from_manifest(manifest: dict[str, Any]) -> int | None:
    """Extract atom count from input.structure.atoms."""
    input_obj = manifest.get("input")
    if not isinstance(input_obj, dict):
        return None
    structure = input_obj.get("structure")
    if not isinstance(structure, dict):
        return None
    atoms = structure.get("atoms")
    if not isinstance(atoms, list) or not atoms:
        return None
    return len(atoms)


def _mode_supports_sigma0_fallback(mode_raw: Any) -> bool:
    """Sigma0->per-atom fallback is valid only for static/relax-like single-structure runs."""
    mode = str(mode_raw or "").strip().lower()
    return mode in {"static", "relax", "relaxation", "vc-relax", "vc_relax", "opt"}


def _energy_per_atom_ev(manifest: dict[str, Any], output: dict[str, Any]) -> float | None:
    """Return energy_per_atom in eV, with guarded sigma0 fallback for static/relax modes only."""
    per_atom = _as_float(output.get("energy_per_atom_ev"))
    if per_atom is not None:
        return per_atom
    sigma0 = _as_float(output.get("energy_sigma0_ev"))
    if sigma0 is None:
        return None
    if not _mode_supports_sigma0_fallback(manifest.get("mode")):
        return None
    n_atoms = _atom_count_from_manifest(manifest)
    if n_atoms is None or n_atoms <= 0:
        return None
    return sigma0 / float(n_atoms)


def _extract_ismear(manifest: dict[str, Any]) -> int | None:
    """Extract input.settings.ismear as int, when available."""
    input_obj = manifest.get("input")
    if not isinstance(input_obj, dict):
        return None
    settings = input_obj.get("settings")
    if not isinstance(settings, dict):
        return None
    raw = settings.get("ismear")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _structure_to_cart_positions(structure: dict[str, Any]) -> list[tuple[float, float, float]] | None:
    """Convert structure positions to Cartesian Angstrom coordinates."""
    lattice = structure.get("lattice")
    atoms = structure.get("atoms")
    mode = str(structure.get("coordinate_mode", "")).strip().lower()
    if not (isinstance(lattice, list) and len(lattice) == 3 and isinstance(atoms, list)):
        return None
    r: list[list[float]] = []
    for row in lattice:
        if not (isinstance(row, list) and len(row) == 3):
            return None
        parsed = [_as_float(v) for v in row]
        if any(v is None for v in parsed):
            return None
        r.append([float(parsed[0]), float(parsed[1]), float(parsed[2])])
    cart: list[tuple[float, float, float]] = []
    for atom in atoms:
        if not isinstance(atom, dict):
            return None
        pos = atom.get("position")
        if not (isinstance(pos, list) and len(pos) == 3):
            return None
        p0 = _as_float(pos[0])
        p1 = _as_float(pos[1])
        p2 = _as_float(pos[2])
        if p0 is None or p1 is None or p2 is None:
            return None
        if mode == "direct":
            x = p0 * r[0][0] + p1 * r[1][0] + p2 * r[2][0]
            y = p0 * r[0][1] + p1 * r[1][1] + p2 * r[2][1]
            z = p0 * r[0][2] + p1 * r[1][2] + p2 * r[2][2]
            cart.append((x, y, z))
        else:
            cart.append((p0, p1, p2))
    return cart


def _extract_relax_rmsd_ang(oracle: dict[str, Any], replica: dict[str, Any]) -> float | None:
    """RMSD between final structures (Angstrom), when both are available."""
    o_out = oracle.get("output")
    r_out = replica.get("output")
    if not (isinstance(o_out, dict) and isinstance(r_out, dict)):
        return None
    o_final = o_out.get("final_structure")
    r_final = r_out.get("final_structure")
    if not (isinstance(o_final, dict) and isinstance(r_final, dict)):
        return None
    o_pos = _structure_to_cart_positions(o_final)
    r_pos = _structure_to_cart_positions(r_final)
    if not (o_pos and r_pos and len(o_pos) == len(r_pos)):
        return None
    accum = 0.0
    for (ox, oy, oz), (rx, ry, rz) in zip(o_pos, r_pos):
        dx = rx - ox
        dy = ry - oy
        dz = rz - oz
        accum += dx * dx + dy * dy + dz * dz
    return math.sqrt(accum / float(len(o_pos)))


def _compare_case(case_id: str, oracle: dict[str, Any], replica: dict[str, Any]) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "case_id": case_id,
        "replica_status": None,
        "delta_energy_mev_per_atom": None,
        "max_force_delta_mev_per_a": None,
        "max_stress_delta_kbar": None,
        "relax_rmsd_a": None,
        "development_pass": False,
        "final_pass": False,
        "reasons": [],
        "notes": [],
        "ismear_oracle": None,
        "ismear_replica": None,
        "ismear_changed": False,
    }

    o_out = oracle.get("output")
    r_out = replica.get("output")
    if not (isinstance(o_out, dict) and isinstance(r_out, dict)):
        rec["reasons"].append("missing output object")
        return rec
    rec["replica_status"] = r_out.get("status")
    if r_out.get("status") != "ok":
        rec["reasons"].append("replica output.status != ok")
        return rec

    o_e = _energy_per_atom_ev(oracle, o_out)
    r_e = _energy_per_atom_ev(replica, r_out)
    if o_e is None or r_e is None:
        rec["reasons"].append("missing comparable energy_per_atom")
        return rec
    delta_e_mev = abs(r_e - o_e) * 1000.0
    rec["delta_energy_mev_per_atom"] = delta_e_mev

    o_forces = _parse_forces(o_out)
    r_forces = _parse_forces(r_out)
    if not (o_forces and r_forces and len(o_forces) == len(r_forces)):
        rec["reasons"].append("missing comparable forces")
        return rec
    max_force_delta = 0.0
    for (ox, oy, oz), (rx, ry, rz) in zip(o_forces, r_forces):
        dx = rx - ox
        dy = ry - oy
        dz = rz - oz
        dnorm = math.sqrt(dx * dx + dy * dy + dz * dz)
        max_force_delta = max(max_force_delta, dnorm * 1000.0)
    rec["max_force_delta_mev_per_a"] = max_force_delta

    o_stress = _parse_stress(o_out)
    r_stress = _parse_stress(r_out)
    if not (o_stress and r_stress):
        rec["reasons"].append("missing comparable stress")
        return rec
    max_stress_delta = 0.0
    for i in range(3):
        for j in range(3):
            max_stress_delta = max(max_stress_delta, abs(r_stress[i][j] - o_stress[i][j]))
    rec["max_stress_delta_kbar"] = max_stress_delta

    rmsd = _extract_relax_rmsd_ang(oracle, replica)
    rec["relax_rmsd_a"] = rmsd

    o_ismear = _extract_ismear(oracle)
    r_ismear = _extract_ismear(replica)
    rec["ismear_oracle"] = o_ismear
    rec["ismear_replica"] = r_ismear
    if o_ismear is not None and r_ismear is not None and o_ismear != r_ismear:
        rec["ismear_changed"] = True
        if o_ismear in {-5, -4} and r_ismear == 0:
            rec["notes"].append("ISMEAR clamped from tetrahedron to 0 by bounded cpp_core profile.")
        else:
            rec["notes"].append(f"ISMEAR changed from {o_ismear} to {r_ismear}.")

    dev_ok = (
        delta_e_mev <= DEV_THRESHOLDS["energy_mev_per_atom"]
        and max_force_delta <= DEV_THRESHOLDS["force_norm_mev_per_a"]
        and max_stress_delta <= DEV_THRESHOLDS["stress_kbar"]
        and (rmsd is None or rmsd <= DEV_THRESHOLDS["relax_rmsd_a"])
    )
    final_ok = (
        delta_e_mev <= FINAL_THRESHOLDS["energy_mev_per_atom"]
        and max_force_delta <= FINAL_THRESHOLDS["force_norm_mev_per_a"]
        and max_stress_delta <= FINAL_THRESHOLDS["stress_kbar"]
        and (rmsd is None or rmsd <= FINAL_THRESHOLDS["relax_rmsd_a"])
    )
    rec["development_pass"] = dev_ok
    rec["final_pass"] = final_ok
    if not dev_ok:
        rec["reasons"].append("development thresholds exceeded")
    if not final_ok:
        rec["reasons"].append("final thresholds exceeded")
    return rec


def _summarize(
    records: list[dict[str, Any]],
    *,
    oracle_duplicates: list[dict[str, str]],
    replica_duplicates: list[dict[str, str]],
) -> dict[str, Any]:
    """Build aggregate parity summary."""
    total = len(records)
    dev_pass = sum(1 for r in records if r.get("development_pass"))
    final_pass = sum(1 for r in records if r.get("final_pass"))
    comparable = sum(1 for r in records if r.get("delta_energy_mev_per_atom") is not None)
    out = {
        "total_cases": total,
        "comparable_cases": comparable,
        "development_pass_cases": dev_pass,
        "final_pass_cases": final_pass,
        "development_pass_rate": (dev_pass / total) if total > 0 else 0.0,
        "final_pass_rate": (final_pass / total) if total > 0 else 0.0,
        "thresholds": {"development": DEV_THRESHOLDS, "final": FINAL_THRESHOLDS},
        "discovery_warnings": {
            "oracle_duplicate_case_ids": oracle_duplicates,
            "replica_duplicate_case_ids": replica_duplicates,
        },
        "cases": records,
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Step35 parity metrics between oracle and replica manifests.")
    parser.add_argument("--oracle-root", type=Path, required=True, help="Root directory containing oracle manifests.")
    parser.add_argument("--replica-root", type=Path, required=True, help="Root directory containing replica manifests.")
    parser.add_argument("--out", type=Path, help="Optional output JSON path.")
    args = parser.parse_args()

    oracle_root = args.oracle_root.resolve()
    replica_root = args.replica_root.resolve()
    if not oracle_root.exists():
        print(f"oracle root not found: {oracle_root}")
        return 1
    if not replica_root.exists():
        print(f"replica root not found: {replica_root}")
        return 1

    oracle_map, oracle_duplicates = _discover_case_manifests(oracle_root)
    replica_map, replica_duplicates = _discover_case_manifests(replica_root)
    for item in oracle_duplicates:
        print(
            f"WARN: duplicate case_id={item['case_id']!r} under oracle root; "
            f"keeping {item['kept']} and ignoring {item['ignored']}.",
        )
    for item in replica_duplicates:
        print(
            f"WARN: duplicate case_id={item['case_id']!r} under replica root; "
            f"keeping {item['kept']} and ignoring {item['ignored']}.",
        )
    common = sorted(set(oracle_map.keys()) & set(replica_map.keys()))
    if not common:
        print("no overlapping case_id manifests between oracle and replica roots")
        return 1

    records: list[dict[str, Any]] = []
    for case_id in common:
        oracle = _load_json(oracle_map[case_id])
        replica = _load_json(replica_map[case_id])
        records.append(_compare_case(case_id, oracle, replica))

    summary = _summarize(
        records,
        oracle_duplicates=oracle_duplicates,
        replica_duplicates=replica_duplicates,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Compared {summary['total_cases']} case(s): "
        f"development_pass={summary['development_pass_cases']}/{summary['total_cases']} "
        f"({100.0 * summary['development_pass_rate']:.1f}%), "
        f"final_pass={summary['final_pass_cases']}/{summary['total_cases']} "
        f"({100.0 * summary['final_pass_rate']:.1f}%)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
