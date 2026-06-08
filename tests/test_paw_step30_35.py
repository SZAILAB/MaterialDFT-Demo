from __future__ import annotations

import math
import os
import re
import tarfile
from pathlib import Path

import pytest

import materialdft_cpp_core


BOHR_TO_ANG = 0.529177249
SC_A_ANG = 10.0 * BOHR_TO_ANG


def _resolve_archive(filename: str, env_var: str) -> Path | None:
    from_env = os.environ.get(env_var)
    if from_env:
        candidate = Path(from_env).expanduser().resolve()
        if candidate.exists():
            return candidate

    root_env = os.environ.get("MaterialDFT_POTPAW_ROOT")
    if root_env:
        candidate = Path(root_env).expanduser().resolve() / filename
        if candidate.exists():
            return candidate

    repo_root = Path(__file__).resolve().parents[1]
    for candidate in (
        repo_root.parent / "materialdft_bundle_20260309" / filename,
        repo_root.parent / filename,
        Path.cwd().resolve() / filename,
    ):
        if candidate.exists():
            return candidate
    return None


POTPAW_PBE_ARCHIVE = _resolve_archive("potpaw_PBE.64.tgz", "MaterialDFT_POTPAW_PBE_TGZ")
POTPAW_LDA_ARCHIVE = _resolve_archive("potpaw_LDA.64.tgz", "MaterialDFT_POTPAW_LDA_TGZ")


def _extract_potcar(tmp_path: Path, species: str, archive: Path | None = POTPAW_PBE_ARCHIVE) -> Path:
    if archive is None or not archive.exists():
        pytest.skip(
            "missing POTCAR archive; set MaterialDFT_POTPAW_PBE_TGZ/MaterialDFT_POTPAW_LDA_TGZ "
            "or MaterialDFT_POTPAW_ROOT"
        )

    with tarfile.open(archive, "r:gz") as tf:
        member_name = f"{species}/POTCAR"
        member = tf.getmember(member_name)
        raw = tf.extractfile(member)
        if raw is None:
            raise RuntimeError(f"failed to extract {member_name} from {archive}")
        data = raw.read()

    out = tmp_path / f"{species}.POTCAR"
    out.write_bytes(data)
    return out


def _extract_header_scalar(text: str, key: str) -> float | None:
    m = re.search(rf"{re.escape(key)}\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))", text, flags=re.IGNORECASE)
    if m is None:
        return None
    return float(m.group(1))


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step30_parse_concatenated_potcar_blocks_from_archive(tmp_path: Path) -> None:
    si = _extract_potcar(tmp_path, "Si")
    fe = _extract_potcar(tmp_path, "Fe")
    concat = tmp_path / "POTCAR"
    concat.write_bytes(si.read_bytes() + fe.read_bytes())

    parsed = materialdft_cpp_core.test_potcar_parse(str(concat))
    assert parsed["n_datasets"] == 2
    assert [item["element"] for item in parsed["datasets"]] == ["Si", "Fe"]


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step30_parse_si_reference_fields(tmp_path: Path) -> None:
    si = _extract_potcar(tmp_path, "Si")
    parsed = materialdft_cpp_core.test_potcar_parse(str(si))
    assert parsed["n_datasets"] == 1

    ds = parsed["datasets"][0]
    assert ds["element"] == "Si"
    assert ds["zval"] == pytest.approx(4.0, abs=1e-8)
    assert ds["enmax_ev"] == pytest.approx(245.345, abs=2.0)
    assert ds["mass_amu"] == pytest.approx(28.085, abs=1e-3)
    assert ds["has_eatom"] is True
    assert ds["eatom_ev"] > 10.0
    assert ds["has_dexc"] is True
    assert ds["dexc_ev"] == pytest.approx(0.0, abs=1e-12)
    # Step 30 reference: Si has two projector channels in standard PAW_PBE POTCAR.
    assert ds["n_nonlocal_channels"] == 2
    assert ds["n_projectors_total"] >= 2
    assert ds["atomic_occupancies_size"] == ds["n_projectors_total"] * ds["n_projectors_total"]
    assert ds["atomic_rho_size"] > 100
    assert ds["atomic_rho_has_uniform_q_grid"] is True
    assert ds["atomic_rho_qmax"] > 1.0
    assert ds["atomic_rho_g0"] == pytest.approx(ds["zval"], abs=1e-6)
    assert ds["n_pseudo_partial_waves"] == 4
    assert ds["n_ae_partial_waves"] == 4
    assert ds["radial_grid_size"] > 0
    assert ds["grid_size"] == ds["radial_grid_size"]
    assert ds["local_potential_size"] > 0
    assert ds["augmentation_size"] > 0
    for channel in ds["nonlocal_channels"]:
        n_proj = channel["n_projectors"]
        assert channel["d0_rows"] == n_proj
        assert channel["d0_cols"] == n_proj
        assert channel["n_projector_real"] == n_proj
        assert channel["n_projector_reciprocal"] == n_proj


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step30_parse_lda_archive_smoke(tmp_path: Path) -> None:
    si = _extract_potcar(tmp_path, "Si", archive=POTPAW_LDA_ARCHIVE)
    parsed = materialdft_cpp_core.test_potcar_parse(str(si))
    assert parsed["n_datasets"] == 1

    ds = parsed["datasets"][0]
    assert ds["element"] == "Si"
    assert ds["zval"] == pytest.approx(4.0, abs=1e-8)
    assert ds["n_nonlocal_channels"] >= 2


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step30_parse_fe_core_charge_nonzero(tmp_path: Path) -> None:
    fe = _extract_potcar(tmp_path, "Fe")
    parsed = materialdft_cpp_core.test_potcar_parse(str(fe))
    assert parsed["n_datasets"] == 1

    ds = parsed["datasets"][0]
    assert ds["element"] == "Fe"
    assert ds["zval"] == pytest.approx(8.0, abs=1e-8)
    assert ds["core_charge_size"] == ds["radial_grid_size"]
    assert ds["core_charge_nonzero"] is True
    assert ds["core_charge_max_abs"] > 0.0


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step30_parse_eatom_matches_manual_header_values_for_si_o_fe(tmp_path: Path) -> None:
    for species in ("Si", "O", "Fe"):
        potcar = _extract_potcar(tmp_path, species)
        text = potcar.read_text(encoding="utf-8", errors="ignore")
        manual_eatom = _extract_header_scalar(text, "EATOM")
        assert manual_eatom is not None

        parsed = materialdft_cpp_core.test_potcar_parse(str(potcar))
        assert parsed["n_datasets"] == 1
        ds = parsed["datasets"][0]
        assert ds["element"] == species
        assert ds["has_eatom"] is True
        assert ds["eatom_ev"] == pytest.approx(manual_eatom, abs=1e-6)

        manual_dexc = _extract_header_scalar(text, "DEXC")
        if manual_dexc is None:
            assert ds["has_dexc"] is False
            assert ds["dexc_ev"] == pytest.approx(0.0, abs=1e-12)
        else:
            assert ds["has_dexc"] is True
            assert ds["dexc_ev"] == pytest.approx(manual_dexc, abs=1e-8)

        manual_pscenc = _extract_header_scalar(text, "PSCENC")
        if manual_pscenc is None:
            assert ds["has_pscenc"] is False
            assert ds["pscenc_ev"] == pytest.approx(0.0, abs=1e-12)
        else:
            assert ds["has_pscenc"] is True
            assert ds["pscenc_ev"] == pytest.approx(manual_pscenc, abs=1e-8)


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step30_synthetic_dataset_packed_numbers_and_channel_consistency(tmp_path: Path) -> None:
    synthetic = """  PAW_PBE Xx 01Jan2000
   4.00000000000000
   TITEL  = PAW_PBE Xx 01Jan2000
   POMASS =   10.000; ZVAL   =    4.000; EATOM = 123.456; PSCENC = 7.890; DEXC = -0.125 mass and valenz
   ENMAX  =  200.000; ENMIN  =  150.000 eV
 local part
   3.50000000000000
   1.00000000E+00-2.00000000E+00  3.00000000E+00
 gradient corrections used for XC
           5
 PAW radial sets
         3  1.0
 grid
   0.10  0.20  0.30
 augmentation charges (non sperical)
   0.01  0.02  0.03
 uccopancies in atom
   0.0
 core charge-density
   0.10  0.00 -0.10
 core charge-density (pseudized)
   0.05  0.00 -0.05
 atomic pseudo charge-density
   4.0  3.0  2.0  1.0
 pseudo wavefunction
   0.10  0.20  0.30
 ae wavefunction
   0.10  0.20  0.30
 Non local Part
           0           2   1.00000000000000
   1.0  0.0  2.0
 Reciprocal Space Part
   1.0  2.0  3.0
 Real Space Part
   4.0  5.0  6.0
 Reciprocal Space Part
   7.0  8.0  9.0
 Real Space Part
   10.0  11.0  12.0
 End of Dataset
"""
    path = tmp_path / "synthetic.POTCAR"
    path.write_text(synthetic, encoding="utf-8")
    parsed = materialdft_cpp_core.test_potcar_parse(str(path))
    assert parsed["n_datasets"] == 1
    ds = parsed["datasets"][0]
    assert ds["element"] == "Xx"
    assert ds["zval"] == pytest.approx(4.0, abs=1e-12)
    assert ds["enmax_ev"] == pytest.approx(200.0, abs=1e-12)
    assert ds["mass_amu"] == pytest.approx(10.0, abs=1e-12)
    assert ds["has_eatom"] is True
    assert ds["eatom_ev"] == pytest.approx(123.456, abs=1e-12)
    assert ds["has_pscenc"] is True
    assert ds["pscenc_ev"] == pytest.approx(7.890, abs=1e-12)
    assert ds["has_dexc"] is True
    assert ds["dexc_ev"] == pytest.approx(-0.125, abs=1e-12)
    # Packed numeric sequence in local part must be parsed as 3 values, not 2.
    assert ds["local_potential_size"] == 3
    assert ds["atomic_rho_size"] == 4
    assert ds["atomic_rho_has_uniform_q_grid"] is True
    assert ds["local_potential_qmax_ang_inv"] == pytest.approx(3.5, abs=1e-12)
    assert ds["atomic_rho_qmax"] == pytest.approx(3.5 * BOHR_TO_ANG, abs=1e-12)
    assert ds["atomic_rho_g0"] == pytest.approx(4.0, abs=1e-12)
    assert ds["n_nonlocal_channels"] == 1
    channel = ds["nonlocal_channels"][0]
    assert channel["n_projectors"] == 2
    assert channel["d0_rows"] == 2
    assert channel["d0_cols"] == 2
    assert channel["n_projector_real"] == 2
    assert channel["n_projector_reciprocal"] == 2


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step30_strict_failure_on_incomplete_nonlocal_projector_blocks(tmp_path: Path) -> None:
    si = _extract_potcar(tmp_path, "Si")
    broken = tmp_path / "Si_broken.POTCAR"
    text = si.read_text(encoding="utf-8", errors="ignore")
    broken.write_text(text.replace(" Real Space Part", " Real Space Block", 1), encoding="utf-8")

    with pytest.raises(Exception):
        materialdft_cpp_core.test_potcar_parse(str(broken))


def _execute_static_paw_si(potcar_path: Path, atom_positions: list[list[float]]) -> dict:
    req = {
        "case_id": "step35_paw_runtime_locality",
        "mode": "static",
        "input": {
            "structure": {
                "lattice": [[SC_A_ANG, 0.0, 0.0], [0.0, SC_A_ANG, 0.0], [0.0, 0.0, SC_A_ANG]],
                "coordinate_mode": "Direct",
                "atoms": [{"element": "Si", "position": p} for p in atom_positions],
            },
            "settings": {
                "xc": "NONE",
                "encut_ev": 6.0 * 27.211386245988,
                "kpoints": {"scheme": "Gamma", "grid": [1, 1, 1], "shift": [0.0, 0.0, 0.0]},
                "ediff": 1e-6,
                "ismear": 0,
                "nelm": 30,
                "mix_beta": 0.4,
                "use_nonlocal": True,
            },
            "potentials": [{"element": "Si", "potcar_path": str(potcar_path)}],
            "files": {
                "POSCAR": {"path": "input/POSCAR", "sha256": "0" * 64},
                "INCAR": {"path": "input/INCAR", "sha256": "1" * 64},
                "KPOINTS": {"path": "input/KPOINTS", "sha256": "2" * 64},
            },
        },
        "resources": {},
        "runtime_policy": {"paw_runtime_experimental": True},
    }
    return materialdft_cpp_core.execute_case(req)


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step35_runtime_dij_uses_atom_local_potential_signal(tmp_path: Path) -> None:
    si = _extract_potcar(tmp_path, "Si")
    out_sym = _execute_static_paw_si(si, [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    out_asym = _execute_static_paw_si(si, [[0.0, 0.0, 0.0], [0.37, 0.19, 0.43]])

    for out in (out_sym, out_asym):
        assert out["run_meta"]["potential_mode"] == "PAW"
        assert out["run_meta"]["paw_augmentation_profile_mode"] == "dataset_partial_wave_qij"
        assert out["run_meta"]["paw_qij_profile_fallback_count"] >= 0
        if out["output"]["status"] != "ok":
            assert out["output"]["error"]["type"] == "SCF_NOT_CONVERGED"

    std_sym = float(out_sym["run_meta"]["paw_atom_veff_stddev_last"])
    std_asym = float(out_asym["run_meta"]["paw_atom_veff_stddev_last"])
    assert math.isfinite(std_sym)
    assert math.isfinite(std_asym)
    assert max(std_sym, std_asym) > 1e-6
    assert abs(std_asym - std_sym) > 1e-6
    assert out_asym["run_meta"]["paw_onsite_hamiltonian_update_abs_max"] >= 0.0


@pytest.mark.skipif(not materialdft_cpp_core.is_available(), reason="materialdft_cpp_core binary module unavailable")
def test_step35_runtime_augmentation_charge_closure_is_finite(tmp_path: Path) -> None:
    si = _extract_potcar(tmp_path, "Si")
    out = _execute_static_paw_si(si, [[0.0, 0.0, 0.0], [0.37, 0.19, 0.43]])
    if out["output"]["status"] != "ok":
        assert out["output"]["error"]["type"] == "SCF_NOT_CONVERGED"

    run_meta = out["run_meta"]
    q_matrix = float(run_meta["paw_aug_matrix_charge_last"])
    q_profile = float(run_meta["paw_aug_profile_charge_last"])
    q_grid = float(run_meta["paw_rho_aug_integral"])
    closure = float(run_meta["paw_aug_charge_closure_abs_last"])
    e_onsite = float(run_meta["paw_onsite_energy_ha"])
    e_onsite_kin = float(run_meta["paw_onsite_kinetic_ha"])
    e_onsite_h = float(run_meta["paw_onsite_hartree_ha"])
    e_onsite_xc = float(run_meta["paw_onsite_xc_ha"])
    assert math.isfinite(q_matrix)
    assert math.isfinite(q_profile)
    assert math.isfinite(q_grid)
    assert math.isfinite(closure)
    assert math.isfinite(e_onsite)
    assert math.isfinite(e_onsite_kin)
    assert math.isfinite(e_onsite_h)
    assert math.isfinite(e_onsite_xc)
    assert e_onsite == pytest.approx(e_onsite_kin + e_onsite_h + e_onsite_xc, abs=1e-10)
    ae_kin_list = [float(v) for v in run_meta["paw_onsite_atom_ae_kinetic_ha"]]
    ae_h_list = [float(v) for v in run_meta["paw_onsite_atom_ae_hartree_ha"]]
    ae_xc_list = [float(v) for v in run_meta["paw_onsite_atom_ae_xc_ha"]]
    ps_kin_list = [float(v) for v in run_meta["paw_onsite_atom_ps_kinetic_ha"]]
    ps_h_list = [float(v) for v in run_meta["paw_onsite_atom_ps_hartree_ha"]]
    ps_xc_list = [float(v) for v in run_meta["paw_onsite_atom_ps_xc_ha"]]
    rho_diag0_list = [float(v) for v in run_meta["paw_onsite_atom_rho_diag0"]]
    rho_trace_list = [float(v) for v in run_meta["paw_onsite_atom_rho_trace"]]
    nproj_list = [int(v) for v in run_meta["paw_onsite_atom_nproj"]]
    n_active_list = [int(v) for v in run_meta["paw_onsite_atom_n_active"]]
    rho_flat_list = [[float(x) for x in row] for row in run_meta["paw_onsite_atom_rho_matrix_flat"]]
    rho_with_ref_flat_list = [
        [float(x) for x in row] for row in run_meta["paw_onsite_atom_rho_matrix_with_ref_flat"]
    ]
    n_atoms = len(ae_kin_list)
    for values in (
        ae_kin_list,
        ae_h_list,
        ae_xc_list,
        ps_kin_list,
        ps_h_list,
        ps_xc_list,
        rho_diag0_list,
        rho_trace_list,
    ):
        assert len(values) == n_atoms
        assert all(math.isfinite(v) for v in values)
    assert len(nproj_list) == n_atoms
    assert len(n_active_list) == n_atoms
    assert len(rho_flat_list) == n_atoms
    assert len(rho_with_ref_flat_list) == n_atoms
    for nproj, n_active, rho_flat, rho_with_ref_flat in zip(
        nproj_list, n_active_list, rho_flat_list, rho_with_ref_flat_list
    ):
        assert nproj >= 0
        assert n_active >= 0
        assert n_active <= nproj
        assert len(rho_flat) == nproj * nproj
        assert len(rho_with_ref_flat) == nproj * nproj
        assert all(math.isfinite(v) for v in rho_flat)
        assert all(math.isfinite(v) for v in rho_with_ref_flat)
    ae_total = sum(ae_kin_list) + sum(ae_h_list) + sum(ae_xc_list)
    ps_total = sum(ps_kin_list) + sum(ps_h_list) + sum(ps_xc_list)
    delta_total = ae_total - ps_total
    assert float(run_meta["paw_onsite_ae_total_ha"]) == pytest.approx(ae_total, abs=1e-10)
    assert float(run_meta["paw_onsite_ps_total_ha"]) == pytest.approx(ps_total, abs=1e-10)
    assert float(run_meta["paw_onsite_double_counting_delta_ha"]) == pytest.approx(delta_total, abs=1e-10)

    if out["output"]["status"] == "ok":
        energy_components = out["output"].get("energy_components_ha", {})
        assert "e_component_sum_diff" in energy_components
        assert "e_total_path1" in energy_components
        closure_diff = float(energy_components["e_component_sum_diff"])
        e_total = float(energy_components["e_total_path1"])
        assert math.isfinite(closure_diff)
        assert math.isfinite(e_total)
        assert abs(closure_diff) <= max(1e-8, 0.1 * abs(e_total))

    scale = max(1e-8, abs(q_matrix), abs(q_profile), abs(q_grid))
    assert closure / scale < 0.2
