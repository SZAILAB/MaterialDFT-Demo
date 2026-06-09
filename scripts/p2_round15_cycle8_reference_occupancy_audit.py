#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import json
import re
from pathlib import Path
from typing import Any

import materialdft_cpp_core

HA_TO_EV = 27.211386245988


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _last_pair(text: str, pattern: str) -> tuple[float, float]:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"missing pattern: {pattern}")
    left, right = matches[-1]
    return float(left), float(right)


def _parse_oracle_paw_dc_sum_ev(case_dir: Path) -> float:
    outcar_text = (case_dir / "oracle" / "OUTCAR").read_text(encoding="utf-8", errors="ignore")
    ae_ev, ps_ev = _last_pair(
        outcar_text,
        r"PAW double counting\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
    )
    return ae_ev + ps_ev


def _prepare_input(manifest: dict[str, Any]) -> dict[str, Any]:
    inp = copy.deepcopy(manifest["input"])
    settings = inp["settings"]
    settings["compute_stress"] = True
    settings["encut_ev"] = min(float(settings.get("encut_ev", 80.0)), 80.0)
    settings["ediff"] = max(float(settings.get("ediff", 5e-3)), 5e-3)
    settings["nelm"] = max(int(settings.get("nelm", 0) or 0), 60)
    settings.setdefault("mix_beta", 0.35)
    settings.setdefault("isym", 2)
    kpoints = settings.get("kpoints")
    if isinstance(kpoints, dict) and str(kpoints.get("scheme")) == "Monkhorst-Pack":
        kpoints["grid"] = [1, 1, 1]
    return inp


def _runtime_policy(
    *,
    case_dir: Path,
    potcar_root: Path,
    apply_nloc: bool,
    ref_scale: float,
) -> dict[str, Any]:
    return {
        "source_case_dir": str(case_dir),
        "potential_mode": "PAW",
        "paw_runtime_experimental": True,
        "paw_enable_onsite_correction": True,
        "paw_use_radial_onsite_energy_model": True,
        "paw_radial_onsite_core_mode": "hartree_and_xc",
        "paw_radial_onsite_hartree_ps_use_ae_core": True,
        "paw_apply_onsite_nuclear_local_terms": apply_nloc,
        "paw_radial_onsite_local_subtract_z_over_r": True,
        "paw_onsite_nuclear_local_reference_subtraction_scale": ref_scale,
        "paw_apply_alpha_z_correction": True,
        "paw_apply_eatom_reference_shift": True,
        "potcar_root": str(potcar_root),
        "gate_profile": {"name": "bounded", "force_ispin1": False},
    }


def _execute_case(
    *,
    case_dir: Path,
    potcar_root: Path,
    apply_nloc: bool,
    ref_scale: float,
) -> dict[str, Any]:
    manifest = _load_json(case_dir / "manifest.json")
    req = {
        "case_id": manifest.get("case_id", case_dir.name),
        "mode": manifest.get("mode", "static"),
        "input": _prepare_input(manifest),
        "resources": {"omp_num_threads": 1},
        "runtime_policy": _runtime_policy(
            case_dir=case_dir,
            potcar_root=potcar_root,
            apply_nloc=apply_nloc,
            ref_scale=ref_scale,
        ),
    }
    out = materialdft_cpp_core.execute_case(req)
    if out.get("output", {}).get("status") != "ok":
        raise RuntimeError(f"execute_case failed: {out.get('output')}")
    return out


def _parse_atomic_occupancy_matrix(potcar_path: Path, nproj: int) -> list[list[float]]:
    text_lines = potcar_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    start = -1
    for idx, line in enumerate(text_lines):
        normalized = line.strip().lower()
        if normalized in {"uccopancies in atom", "occupancies in atom"}:
            start = idx + 1
            break
    if start < 0:
        raise RuntimeError(f"occupancies block not found: {potcar_path}")

    values: list[float] = []
    stop_prefixes = (
        "grid",
        "aepotential",
        "core charge-density",
        "core charge-density (pseudized)",
        "pseudo wavefunction",
        "ae wavefunction",
        "non local part",
    )
    for line in text_lines[start:]:
        striped = line.strip().lower()
        if not striped:
            continue
        if striped.startswith(stop_prefixes):
            break
        values.extend(
            float(token)
            for token in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?", line)
        )

    expect = nproj * nproj
    if len(values) != expect:
        raise RuntimeError(
            f"occupancy matrix size mismatch for {potcar_path}: expected {expect}, got {len(values)}"
        )
    matrix: list[list[float]] = []
    for i in range(nproj):
        matrix.append(values[i * nproj : (i + 1) * nproj])
    return matrix


def _projector_l_sequence(potcar_path: Path) -> list[int]:
    parsed = materialdft_cpp_core.test_potcar_parse(str(potcar_path))
    datasets = parsed.get("datasets", [])
    if not datasets:
        raise RuntimeError(f"failed to parse POTCAR datasets: {potcar_path}")
    channels = datasets[0].get("nonlocal_channels", [])
    projector_l: list[int] = []
    for channel in channels:
        l_value = int(channel["l"])
        n_proj = int(channel["n_projectors"])
        projector_l.extend([l_value] * n_proj)
    if not projector_l:
        raise RuntimeError(f"no nonlocal projector channels parsed: {potcar_path}")
    return projector_l


def _to_per_atom_ev(total_ha: float, n_atoms: int) -> float:
    return total_ha * HA_TO_EV / float(n_atoms)


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cycle-8 reference-occupancy normalization audit for S01/S07."
    )
    parser.add_argument(
        "--cases-root",
        type=Path,
        default=Path("runs/eval_bridge_paw_p2_round2_20260304/common16_cases"),
    )
    parser.add_argument(
        "--potcar-root",
        type=Path,
        default=Path("/tmp/potpaw_PBE.64_extract"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/step35_p25_cycle8_reference_occupancy_audit_20260305"),
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=["S01_static_metal_bulk_mp_001", "S07_static_semiconductor_bulk_gauss_001"],
    )
    args = parser.parse_args()

    cases_root = args.cases_root.resolve()
    potcar_root = args.potcar_root.resolve()
    out_dir = args.out_dir.resolve()
    if not cases_root.exists():
        raise RuntimeError(f"cases root not found: {cases_root}")
    if not potcar_root.exists():
        raise RuntimeError(f"potcar root not found: {potcar_root}")

    ratio_rows: list[dict[str, Any]] = []
    mode_rows: list[dict[str, Any]] = []
    per_l_summary_rows: list[dict[str, Any]] = []

    for case_id in args.case_ids:
        case_dir = (cases_root / case_id).resolve()
        if not case_dir.exists():
            raise RuntimeError(f"case dir not found: {case_dir}")
        manifest = _load_json(case_dir / "manifest.json")
        atoms = manifest["input"]["structure"]["atoms"]
        elements = sorted({str(atom["element"]) for atom in atoms})
        if len(elements) != 1:
            raise RuntimeError(f"expected a single element for {case_id}, got {elements}")
        element = elements[0]
        n_atoms = len(atoms)
        oracle_paw_dc_sum_ev = _parse_oracle_paw_dc_sum_ev(case_dir)
        oracle_paw_dc_sum_ev_per_atom = oracle_paw_dc_sum_ev / float(n_atoms)

        potcar_path = (potcar_root / element / "POTCAR").resolve()
        if not potcar_path.exists():
            raise RuntimeError(f"POTCAR not found: {potcar_path}")
        projector_l = _projector_l_sequence(potcar_path)
        nproj = len(projector_l)
        occ_matrix = _parse_atomic_occupancy_matrix(potcar_path, nproj)

        base = _execute_case(case_dir=case_dir, potcar_root=potcar_root, apply_nloc=False, ref_scale=0.0)
        base_rm = base["run_meta"]
        rho_flat_by_atom = base_rm.get("paw_onsite_atom_rho_matrix_flat", [])
        if len(rho_flat_by_atom) != n_atoms:
            raise RuntimeError(
                f"unexpected rho matrix atom count for {case_id}: got {len(rho_flat_by_atom)}, expected {n_atoms}"
            )
        rho_diag_means: list[float] = []
        for ip in range(nproj):
            diag_values = [
                float(flat[ip * nproj + ip])
                for flat in rho_flat_by_atom
            ]
            rho_diag_means.append(sum(diag_values) / float(len(diag_values)))

        l_totals_occ: dict[int, float] = {}
        l_totals_rho: dict[int, float] = {}
        l_counts: dict[int, int] = {}
        for ip, l_value in enumerate(projector_l):
            occ_diag = float(occ_matrix[ip][ip])
            rho_diag = rho_diag_means[ip]
            ratio = rho_diag / occ_diag if abs(occ_diag) > 1e-14 else None
            ratio_rows.append(
                {
                    "case_id": case_id,
                    "element": element,
                    "projector_index": ip,
                    "l": l_value,
                    "occ_diag_potcar": occ_diag,
                    "rho_diag_runtime_mean": rho_diag,
                    "runtime_over_potcar_ratio": ratio if ratio is not None else "",
                }
            )
            l_totals_occ[l_value] = l_totals_occ.get(l_value, 0.0) + occ_diag
            l_totals_rho[l_value] = l_totals_rho.get(l_value, 0.0) + rho_diag
            l_counts[l_value] = l_counts.get(l_value, 0) + 1

        for l_value in sorted(l_totals_occ):
            occ_total = l_totals_occ[l_value]
            rho_total = l_totals_rho[l_value]
            ratio_total = rho_total / occ_total if abs(occ_total) > 1e-14 else None
            per_l_summary_rows.append(
                {
                    "case_id": case_id,
                    "element": element,
                    "l": l_value,
                    "n_projectors_in_l": l_counts[l_value],
                    "potcar_occ_diag_sum_l": occ_total,
                    "runtime_rho_diag_sum_l": rho_total,
                    "runtime_over_potcar_ratio_l": ratio_total if ratio_total is not None else "",
                }
            )

        for mode_name, apply_nloc, ref_scale in [
            ("ref0_diag", False, 0.0),
            ("ref1_diag", False, 1.0),
            ("ref1_apply", True, 1.0),
        ]:
            out = _execute_case(
                case_dir=case_dir,
                potcar_root=potcar_root,
                apply_nloc=apply_nloc,
                ref_scale=ref_scale,
            )
            ec = out["output"]["energy_components_ha"]
            run_meta = out["run_meta"]
            ref_norm_ratio_values = [float(v) for v in run_meta.get("paw_onsite_atom_ref_norm_ratio", [])]
            ref_norm_scale_values = [float(v) for v in run_meta.get("paw_onsite_atom_ref_norm_scale", [])]
            mean_ref_norm_ratio = (
                sum(ref_norm_ratio_values) / float(len(ref_norm_ratio_values))
                if ref_norm_ratio_values
                else 0.0
            )
            mean_ref_norm_scale = (
                sum(ref_norm_scale_values) / float(len(ref_norm_scale_values))
                if ref_norm_scale_values
                else 0.0
            )
            sq_paw_dc_sum_ev_per_atom = _to_per_atom_ev(
                float(ec["e_paw_onsite_double_counting_delta"]),
                n_atoms,
            )
            mode_rows.append(
                {
                    "case_id": case_id,
                    "mode": mode_name,
                    "apply_nloc": int(apply_nloc),
                    "ref_scale": ref_scale,
                    "oracle_paw_dc_sum_ev_per_atom": oracle_paw_dc_sum_ev_per_atom,
                    "sq_paw_dc_sum_ev_per_atom": sq_paw_dc_sum_ev_per_atom,
                    "gap_ev_per_atom": sq_paw_dc_sum_ev_per_atom - oracle_paw_dc_sum_ev_per_atom,
                    "dK_ev_per_atom": _to_per_atom_ev(
                        float(ec["e_paw_onsite_ae_kinetic"]) - float(ec["e_paw_onsite_ps_kinetic"]),
                        n_atoms,
                    ),
                    "dH_ev_per_atom": _to_per_atom_ev(
                        float(ec["e_paw_onsite_ae_hartree"]) - float(ec["e_paw_onsite_ps_hartree"]),
                        n_atoms,
                    ),
                    "dXC_ev_per_atom": _to_per_atom_ev(
                        float(ec["e_paw_onsite_ae_xc"]) - float(ec["e_paw_onsite_ps_xc"]),
                        n_atoms,
                    ),
                    "dNloc_ev_per_atom": _to_per_atom_ev(
                        float(ec["e_paw_onsite_ae_nuclear"]) - float(ec["e_paw_onsite_ps_local_potential"]),
                        n_atoms,
                    ),
                    "mean_ref_norm_ratio": mean_ref_norm_ratio,
                    "mean_ref_norm_scale": mean_ref_norm_scale,
                }
            )

    ratio_rows.sort(key=lambda r: (r["case_id"], int(r["projector_index"])))
    per_l_summary_rows.sort(key=lambda r: (r["case_id"], int(r["l"])))
    mode_rows.sort(key=lambda r: (r["case_id"], r["mode"]))

    ratio_csv = out_dir / "reference_occupancy_vs_runtime_rho_by_projector.csv"
    ratio_l_csv = out_dir / "reference_occupancy_vs_runtime_rho_by_l.csv"
    mode_csv = out_dir / "cycle8_refscale_gap_check.csv"
    _write_csv(ratio_csv, ratio_rows, list(ratio_rows[0].keys()))
    _write_csv(ratio_l_csv, per_l_summary_rows, list(per_l_summary_rows[0].keys()))
    _write_csv(mode_csv, mode_rows, list(mode_rows[0].keys()))

    key = {(row["case_id"], row["mode"]): row for row in mode_rows}
    info_lines = [
        "# Cycle-8 Reference Occupancy Audit",
        "",
        "## Occupancy Mismatch (POTCAR vs runtime rho_ij)",
    ]
    for case_id in args.case_ids:
        rows = [r for r in per_l_summary_rows if r["case_id"] == case_id]
        ratios = ", ".join(
            f"l={r['l']}: ratio={float(r['runtime_over_potcar_ratio_l']):.6f}"
            if r["runtime_over_potcar_ratio_l"] != ""
            else f"l={r['l']}: ratio=NA"
            for r in rows
        )
        info_lines.append(f"- {case_id}: {ratios}")

    info_lines.extend(
        [
            "",
            "## Ref-Scale Consistency Check",
        ]
    )
    for case_id in args.case_ids:
        r0 = key[(case_id, "ref0_diag")]
        r1 = key[(case_id, "ref1_diag")]
        ra = key[(case_id, "ref1_apply")]
        info_lines.append(
            "- "
            f"{case_id}: gap(ref0)={float(r0['gap_ev_per_atom']):.6f}, "
            f"gap(ref1)={float(r1['gap_ev_per_atom']):.6f}, "
            f"gap(ref1_apply)={float(ra['gap_ev_per_atom']):.6f}, "
            f"dNloc(ref0)={float(r0['dNloc_ev_per_atom']):.6f}, "
            f"dNloc(ref1)={float(r1['dNloc_ev_per_atom']):.6f}, "
            f"ref_norm_ratio={float(ra['mean_ref_norm_ratio']):.6f}, "
            f"ref_norm_scale={float(ra['mean_ref_norm_scale']):.6f}"
        )

    info_lines.extend(
        [
            "",
            "Artifacts:",
            f"- {ratio_csv}",
            f"- {ratio_l_csv}",
            f"- {mode_csv}",
        ]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "info.md").write_text("\n".join(info_lines) + "\n", encoding="utf-8")
    print(f"Wrote Cycle-8 audit artifacts under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
