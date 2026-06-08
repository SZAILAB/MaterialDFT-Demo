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


def _last_float(text: str, pattern: str) -> float:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"missing pattern: {pattern}")
    return float(matches[-1])


def _last_optional_float(text: str, pattern: str) -> float | None:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if not matches:
        return None
    return float(matches[-1])


def _last_pair(text: str, pattern: str) -> tuple[float, float]:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if not matches:
        raise RuntimeError(f"missing pair pattern: {pattern}")
    a, b = matches[-1]
    return float(a), float(b)


def _parse_outcar_terms(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    paw_ps_ev, paw_ae_ev = _last_pair(
        text,
        r"PAW double counting\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s+([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
    )
    return {
        "alpha_z_ev": _last_float(
            text,
            r"alpha Z\s+PSCENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        ),
        "tewen_ev": _last_float(
            text,
            r"Ewald energy\s+TEWEN\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        ),
        "denc_ev": _last_float(
            text,
            r"-Hartree energ DENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        ),
        "xcenc_ev": _last_float(
            text,
            r"-V\(xc\)\+E\(xc\)\s+XCENC\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        ),
        "paw_ps_dc_ev": paw_ps_ev,
        "paw_ae_dc_ev": paw_ae_ev,
        "paw_dc_sum_ev": paw_ps_ev + paw_ae_ev,
        "eatom_ev": _last_float(
            text,
            r"atomic energy\s+EATOM\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        ),
        "sigma0_ev": _last_float(
            text,
            r"energy\(sigma->0\)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)",
        ),
    }


def _parse_vasprun_terms(path: Path) -> dict[str, float | None]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    alpha_z = _last_optional_float(
        text,
        r"<i\s+name=\"alphaZ\">\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s*</i>",
    )
    paw_ps = _last_optional_float(
        text,
        r"<i\s+name=\"pawpsdc\">\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s*</i>",
    )
    paw_ae = _last_optional_float(
        text,
        r"<i\s+name=\"pawaedc\">\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s*</i>",
    )
    e_fr = _last_optional_float(
        text,
        r"<i\s+name=\"e_fr_energy\">\s*([-+]?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?)\s*</i>",
    )
    return {
        "alpha_z_ev": alpha_z,
        "paw_ps_dc_ev": paw_ps,
        "paw_ae_dc_ev": paw_ae,
        "paw_dc_sum_ev": (None if (paw_ps is None or paw_ae is None) else paw_ps + paw_ae),
        "e_fr_energy_ev": e_fr,
    }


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


def _runtime_policy(case_dir: Path, potcar_root: Path) -> dict[str, Any]:
    return {
        "source_case_dir": str(case_dir),
        "potential_mode": "PAW",
        "paw_runtime_experimental": True,
        "paw_enable_onsite_correction": True,
        "paw_use_radial_onsite_energy_model": False,
        "paw_apply_alpha_z_correction": True,
        "paw_apply_eatom_reference_shift": True,
        "potcar_root": str(potcar_root),
        "gate_profile": {"name": "bounded", "force_ispin1": False},
    }


def _execute_case(case_dir: Path, potcar_root: Path) -> dict[str, Any]:
    manifest = _load_json(case_dir / "manifest.json")
    req = {
        "case_id": manifest.get("case_id", case_dir.name),
        "mode": manifest.get("mode", "static"),
        "input": _prepare_input(manifest),
        "resources": {"omp_num_threads": 1},
        "runtime_policy": _runtime_policy(case_dir, potcar_root),
    }
    out = materialdft_cpp_core.execute_case(req)
    if out.get("output", {}).get("status") != "ok":
        raise RuntimeError(f"execute_case failed: {out.get('output')}")
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _rho_matrix_from_flat(flat: list[float], nproj: int) -> list[list[float]]:
    if nproj <= 0:
        raise ValueError(f"invalid nproj: {nproj}")
    if len(flat) != nproj * nproj:
        raise ValueError(f"rho matrix size mismatch: expected {nproj * nproj}, got {len(flat)}")
    out: list[list[float]] = []
    for i in range(nproj):
        out.append(flat[i * nproj : (i + 1) * nproj])
    return out


def _none_to_str(value: float | None) -> str:
    return "" if value is None else f"{value:.12f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Round-13 S01 PAW one-center channel audit")
    parser.add_argument(
        "--cases-root",
        type=Path,
        default=Path("runs/eval_bridge_paw_p2_round2_20260304/common16_cases"),
    )
    parser.add_argument("--case-id", default="S01_static_metal_bulk_mp_001")
    parser.add_argument("--potcar-root", type=Path, default=Path("/tmp/potpaw_PBE.64_extract"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/step35_p2_round13_s01_channel_audit_20260304"),
    )
    args = parser.parse_args()

    case_dir = (args.cases_root / args.case_id).resolve()
    potcar_root = args.potcar_root.resolve()
    out_dir = args.out_dir.resolve()
    if not case_dir.exists():
        raise RuntimeError(f"case not found: {case_dir}")
    if not potcar_root.exists():
        raise RuntimeError(f"potcar root not found: {potcar_root}")

    manifest = _load_json(case_dir / "manifest.json")
    atoms = manifest["input"]["structure"]["atoms"]
    elements = sorted({str(atom["element"]) for atom in atoms})
    if len(elements) != 1:
        raise RuntimeError(f"expected one element in S01, got {elements}")
    element = elements[0]
    potcar_path = (potcar_root / element / "POTCAR").resolve()
    if not potcar_path.exists():
        raise RuntimeError(f"POTCAR not found: {potcar_path}")

    outcar_terms = _parse_outcar_terms(case_dir / "oracle" / "OUTCAR")
    vasprun_terms = _parse_vasprun_terms(case_dir / "oracle" / "vasprun.xml")

    sq = _execute_case(case_dir, potcar_root)
    sq_out = sq["output"]
    sq_ec = sq_out["energy_components_ha"]
    sq_rm = sq["run_meta"]
    n_atoms = len(sq_out["forces_ev_per_a"])
    if n_atoms <= 0:
        raise RuntimeError("no atoms in output")

    sigma0_delta_mev_per_atom = (
        (float(sq_out["energy_sigma0_ev"]) - outcar_terms["sigma0_ev"]) * 1000.0 / float(n_atoms)
    )

    channels = {
        "kinetic": ("e_paw_onsite_ae_kinetic", "e_paw_onsite_ps_kinetic"),
        "hartree": ("e_paw_onsite_ae_hartree", "e_paw_onsite_ps_hartree"),
        "xc": ("e_paw_onsite_ae_xc", "e_paw_onsite_ps_xc"),
        "total": ("e_paw_onsite_ae_total", "e_paw_onsite_ps_total"),
    }
    ham_component_suffix = {
        "kinetic": "kin",
        "hartree": "hartree",
        "xc": "xc",
    }

    runtime_channel_ev: dict[str, dict[str, float]] = {}
    for ch, (ae_key, ps_key) in channels.items():
        ae_ev = float(sq_ec[ae_key]) * HA_TO_EV
        ps_ev = float(sq_ec[ps_key]) * HA_TO_EV
        delta_ev = ae_ev - ps_ev
        runtime_channel_ev[ch] = {
            "ae_ev": ae_ev,
            "ps_ev": ps_ev,
            "delta_ev": delta_ev,
            "delta_ev_per_atom": delta_ev / float(n_atoms),
        }

    ham_syn = materialdft_cpp_core.test_paw_hamiltonian_energy(
        str(potcar_path),
        dataset_index=0,
        n_atoms_reference=2,
    )
    ham_syn_nref = float(ham_syn["n_atoms_reference"])
    ham_syn_channel_ev: dict[str, dict[str, float]] = {}
    for ch in channels:
        if ch == "total":
            ae_ha = float(ham_syn["e1_ae_total_ha"])
            ps_ha = float(ham_syn["e1_ps_total_ha"])
        else:
            suffix = ham_component_suffix[ch]
            ae_ha = float(ham_syn[f"e1_ae_{suffix}_ha"])
            ps_ha = float(ham_syn[f"e1_ps_{suffix}_ha"])
        ae_ev = ae_ha * HA_TO_EV / ham_syn_nref * float(n_atoms)
        ps_ev = ps_ha * HA_TO_EV / ham_syn_nref * float(n_atoms)
        delta_ev = ae_ev - ps_ev
        ham_syn_channel_ev[ch] = {
            "ae_ev": ae_ev,
            "ps_ev": ps_ev,
            "delta_ev": delta_ev,
            "delta_ev_per_atom": delta_ev / float(n_atoms),
        }

    ham_runtime_rows: list[dict[str, Any]] = []
    ham_runtime_channel_sum = {
        "kinetic": {"ae_ev": 0.0, "ps_ev": 0.0},
        "hartree": {"ae_ev": 0.0, "ps_ev": 0.0},
        "xc": {"ae_ev": 0.0, "ps_ev": 0.0},
        "total": {"ae_ev": 0.0, "ps_ev": 0.0},
    }
    for ia in range(n_atoms):
        nproj = int(sq_rm["paw_onsite_atom_nproj"][ia])
        rho_flat = [float(v) for v in sq_rm["paw_onsite_atom_rho_matrix_with_ref_flat"][ia]]
        rho_mat = _rho_matrix_from_flat(rho_flat, nproj)
        ham_atom = materialdft_cpp_core.test_paw_hamiltonian_energy(
            str(potcar_path),
            dataset_index=0,
            n_atoms_reference=2,
            rho_ij_override=rho_mat,
        )
        nref = float(ham_atom["n_atoms_reference"])
        row = {
            "atom_index": ia,
            "element": element,
            "nproj": nproj,
            "rho_trace": float(sq_rm["paw_onsite_atom_rho_trace"][ia]),
            "rho_diag0": float(sq_rm["paw_onsite_atom_rho_diag0"][ia]),
            "q_contract_total": float(sq_rm["paw_onsite_atom_q_contract_total"][ia]),
            "ham_rho_q_single": float(ham_atom["rho_q_single"]),
        }
        for ch in ("kinetic", "hartree", "xc"):
            suffix = ham_component_suffix[ch]
            ae_ha = float(ham_atom[f"e1_ae_{suffix}_ha"])
            ps_ha = float(ham_atom[f"e1_ps_{suffix}_ha"])
            ae_ev_per_atom = ae_ha * HA_TO_EV / nref
            ps_ev_per_atom = ps_ha * HA_TO_EV / nref
            delta_ev_per_atom = ae_ev_per_atom - ps_ev_per_atom
            row[f"ae_{ch}_ev_per_atom"] = ae_ev_per_atom
            row[f"ps_{ch}_ev_per_atom"] = ps_ev_per_atom
            row[f"delta_{ch}_ev_per_atom"] = delta_ev_per_atom
            ham_runtime_channel_sum[ch]["ae_ev"] += ae_ev_per_atom
            ham_runtime_channel_sum[ch]["ps_ev"] += ps_ev_per_atom
        ae_tot_ev_per_atom = float(ham_atom["e1_ae_total_ha"]) * HA_TO_EV / nref
        ps_tot_ev_per_atom = float(ham_atom["e1_ps_total_ha"]) * HA_TO_EV / nref
        delta_tot_ev_per_atom = ae_tot_ev_per_atom - ps_tot_ev_per_atom
        row["ae_total_ev_per_atom"] = ae_tot_ev_per_atom
        row["ps_total_ev_per_atom"] = ps_tot_ev_per_atom
        row["delta_total_ev_per_atom"] = delta_tot_ev_per_atom
        ham_runtime_channel_sum["total"]["ae_ev"] += ae_tot_ev_per_atom
        ham_runtime_channel_sum["total"]["ps_ev"] += ps_tot_ev_per_atom
        ham_runtime_rows.append(row)

    ham_runtime_channel_ev: dict[str, dict[str, float]] = {}
    for ch in channels:
        ae_ev = ham_runtime_channel_sum[ch]["ae_ev"]
        ps_ev = ham_runtime_channel_sum[ch]["ps_ev"]
        delta_ev = ae_ev - ps_ev
        ham_runtime_channel_ev[ch] = {
            "ae_ev": ae_ev,
            "ps_ev": ps_ev,
            "delta_ev": delta_ev,
            "delta_ev_per_atom": delta_ev / float(n_atoms),
        }

    channel_rows: list[dict[str, Any]] = []
    for ch in ("kinetic", "hartree", "xc", "total"):
        vasp_ae = outcar_terms["paw_ae_dc_ev"] if ch == "total" else None
        vasp_ps = outcar_terms["paw_ps_dc_ev"] if ch == "total" else None
        vasp_delta = outcar_terms["paw_dc_sum_ev"] if ch == "total" else None
        row = {
            "channel": ch,
            "runtime_ae_ev": runtime_channel_ev[ch]["ae_ev"],
            "runtime_ps_ev": runtime_channel_ev[ch]["ps_ev"],
            "runtime_delta_ev": runtime_channel_ev[ch]["delta_ev"],
            "runtime_delta_ev_per_atom": runtime_channel_ev[ch]["delta_ev_per_atom"],
            "ham_runtime_rho_ae_ev": ham_runtime_channel_ev[ch]["ae_ev"],
            "ham_runtime_rho_ps_ev": ham_runtime_channel_ev[ch]["ps_ev"],
            "ham_runtime_rho_delta_ev": ham_runtime_channel_ev[ch]["delta_ev"],
            "ham_runtime_rho_delta_ev_per_atom": ham_runtime_channel_ev[ch]["delta_ev_per_atom"],
            "ham_synthetic_ae_ev": ham_syn_channel_ev[ch]["ae_ev"],
            "ham_synthetic_ps_ev": ham_syn_channel_ev[ch]["ps_ev"],
            "ham_synthetic_delta_ev": ham_syn_channel_ev[ch]["delta_ev"],
            "ham_synthetic_delta_ev_per_atom": ham_syn_channel_ev[ch]["delta_ev_per_atom"],
            "runtime_minus_ham_runtime_rho_delta_ev_per_atom": (
                runtime_channel_ev[ch]["delta_ev_per_atom"] - ham_runtime_channel_ev[ch]["delta_ev_per_atom"]
            ),
            "vasp_ae_ev": _none_to_str(vasp_ae),
            "vasp_ps_ev": _none_to_str(vasp_ps),
            "vasp_delta_ev": _none_to_str(vasp_delta),
            "runtime_minus_vasp_delta_ev_per_atom": (
                "" if vasp_delta is None else f"{(runtime_channel_ev[ch]['delta_ev'] - vasp_delta) / float(n_atoms):.12f}"
            ),
            "vasp_channel_available": (ch == "total"),
        }
        channel_rows.append(row)

    summary = {
        "case_id": args.case_id,
        "element": element,
        "n_atoms": n_atoms,
        "sigma0_oracle_ev": outcar_terms["sigma0_ev"],
        "sigma0_materialdft_ev": float(sq_out["energy_sigma0_ev"]),
        "sigma0_delta_mev_per_atom": sigma0_delta_mev_per_atom,
        "runtime_paw_dc_sum_ev": runtime_channel_ev["total"]["delta_ev"],
        "runtime_paw_dc_per_atom_ev": runtime_channel_ev["total"]["delta_ev_per_atom"],
        "oracle_paw_dc_sum_ev": outcar_terms["paw_dc_sum_ev"],
        "oracle_paw_dc_per_atom_ev": outcar_terms["paw_dc_sum_ev"] / float(n_atoms),
        "runtime_minus_oracle_paw_dc_ev_per_atom": (
            runtime_channel_ev["total"]["delta_ev"] - outcar_terms["paw_dc_sum_ev"]
        )
        / float(n_atoms),
        "runtime_minus_ham_runtime_rho_paw_dc_ev_per_atom": (
            runtime_channel_ev["total"]["delta_ev_per_atom"] - ham_runtime_channel_ev["total"]["delta_ev_per_atom"]
        ),
        "ham_runtime_rho_paw_dc_ev_per_atom": ham_runtime_channel_ev["total"]["delta_ev_per_atom"],
        "ham_synthetic_paw_dc_ev_per_atom": ham_syn_channel_ev["total"]["delta_ev_per_atom"],
        "runtime_kinetic_delta_ev_per_atom": runtime_channel_ev["kinetic"]["delta_ev_per_atom"],
        "runtime_hartree_delta_ev_per_atom": runtime_channel_ev["hartree"]["delta_ev_per_atom"],
        "runtime_xc_delta_ev_per_atom": runtime_channel_ev["xc"]["delta_ev_per_atom"],
        "vasp_channel_breakdown_available": False,
    }

    vasp_rows = []
    for source, terms in (("outcar", outcar_terms), ("vasprun", vasprun_terms)):
        for key, value in terms.items():
            vasp_rows.append(
                {
                    "source": source,
                    "term": key,
                    "value_ev": "" if value is None else f"{float(value):.12f}",
                }
            )

    _write_csv(out_dir / "s01_round13_summary.csv", [summary], list(summary.keys()))
    _write_csv(
        out_dir / "s01_round13_channel_compare.csv",
        channel_rows,
        list(channel_rows[0].keys()),
    )
    _write_csv(
        out_dir / "s01_round13_ham_runtime_rho_per_atom.csv",
        ham_runtime_rows,
        list(ham_runtime_rows[0].keys()),
    )
    _write_csv(
        out_dir / "s01_round13_vasp_terms.csv",
        vasp_rows,
        list(vasp_rows[0].keys()),
    )

    info = [
        "# Round 13 S01 Channel Audit",
        "",
        f"- case: {args.case_id}",
        f"- element: {element}",
        f"- sigma0 delta (meV/atom): {summary['sigma0_delta_mev_per_atom']:.6f}",
        f"- runtime PAW DC (eV/atom): {summary['runtime_paw_dc_per_atom_ev']:.6f}",
        f"- VASP PAW DC (eV/atom): {summary['oracle_paw_dc_per_atom_ev']:.6f}",
        f"- runtime - VASP PAW DC (eV/atom): {summary['runtime_minus_oracle_paw_dc_ev_per_atom']:.6f}",
        f"- runtime - ham(runtime-rho) PAW DC (eV/atom): {summary['runtime_minus_ham_runtime_rho_paw_dc_ev_per_atom']:.6f}",
        "",
        "Runtime channel deltas (eV/atom):",
        f"- kinetic: {summary['runtime_kinetic_delta_ev_per_atom']:.6f}",
        f"- hartree: {summary['runtime_hartree_delta_ev_per_atom']:.6f}",
        f"- xc: {summary['runtime_xc_delta_ev_per_atom']:.6f}",
        "",
        "VASP one-center availability:",
        "- OUTCAR/vasprun provide PAW AE/PS totals (pawaedc/pawpsdc) but not a kinetic/Hartree/XC split.",
        "- Channel-level VASP columns are therefore only populated for the total row.",
        "",
        "Artifacts:",
        f"- {out_dir / 's01_round13_summary.csv'}",
        f"- {out_dir / 's01_round13_channel_compare.csv'}",
        f"- {out_dir / 's01_round13_ham_runtime_rho_per_atom.csv'}",
        f"- {out_dir / 's01_round13_vasp_terms.csv'}",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "info.md").write_text("\n".join(info) + "\n", encoding="utf-8")
    print(f"Wrote diagnostics under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
